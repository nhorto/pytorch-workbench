"""The dataflow graph of a model: which layer or op feeds which, as plain JSON-able data.

`describe()` lists layers and per-line shapes; this adds the edges, so a residual
`x = x + self.block(x)` or a two-branch model can be drawn (node canvas, layer stack,
3D stage with skip arcs, 2D transformer blocks).

How it is captured: the model runs once on the meta device (shapes only, like trace.py)
with forward hooks on every submodule and a `TorchFunctionMode` that sees every torch
function, tensor method and operator (F.relu, torch.cat, `+`, `@`, view, softmax, ...).
Each tensor value gets an id when it is produced, so every consumer can be linked to its
producer. In-place ops (`x += y`, `relu_`) produce a new value of the same tensor object.

Nodes
    kind    "input" | "module" | "function" | "method" | "param" | "const" | "output"
            input: one per forward() input, named after its argument, first in the list
            (`forward(self, x, mask)` has two). module: a call of a built-in torch.nn layer (the layer is the node; the ops
            inside its forward are not separate nodes). function: F.* / torch.* calls.
            method: tensor methods and operators (`+` is "add", `@` is "matmul").
            param: a parameter or buffer used directly in forward() (e.g. `x + self.pos`).
            const: any other tensor that comes from outside the graph.
    name    "conv1", "features.0", "F.relu", "add", "view", "pos", ...
    module  the module path for module nodes, else None
    type    the module class name for module nodes, else None
    line    the forward() line it came from (the innermost frame in the model file)
    shape   output shape, batch dim stripped for values that carry the batch; a list of
            shapes when a node has several tensor outputs (e.g. split)
    group   id of the innermost group it belongs to, or None at the top level
    rank    longest-path depth from the inputs (inputs = 0); nodes that don't depend on an
            input (params, constants) sit one rank before their first consumer
    lane    0 on the main chain (the longest input-to-output path), 1, 2, ... for branches
    minor   True for ops with no tensor inputs (torch.arange, torch.zeros, ...)
    params  parameter count of a module node, else None
    mismatch (only when present) {"param", "written", "needed"}: a size mismatch the trace
            worked around, like describe()'s "mismatches"

Edges: {"src", "dst", "src_port", "dst_port", "shape", "kind"}; ports index the tensor
outputs/inputs of a node in argument order (so torch.cat([a, b]) has b on port 1).

Skip edges. An edge u -> v carrying activations (u depends on the input) is "skip" when it
jumps over layers (module nodes):
  (a) v can also be reached from u by another path with at least one layer between them:
      the edge runs parallel to that chain (an identity residual `x + f(x)`, a DenseNet
      concat `torch.cat([x, conv(x)])`), or
  (b) v is an add, the edge spans more than one rank, and v's other input comes through a
      layer ranked after u: the shortcut side of a residual whose shortcut has layers of its
      own (a 1x1 projection conv, which sits on its own lane).
Everything else is "data". Not skips: two branches merging with torch.cat (each has its
own layers), attention's value path into `att @ v` (no layer bypassed, not an add), gates
and hand-written norms like `x * torch.sigmoid(x)` or `x * rsqrt(mean(x**2))` (they bypass
only tensor ops), parameters or constants feeding in (`x + self.pos`), and edges into the
output node (`return logits, features`).

Groups. A call of a user-defined module (or a torch.nn container like Sequential, or a
composite like nn.TransformerEncoderLayer whose forward calls its children) is a group:
{"id", "module", "type", "parent", "line", "nodes", "repeat", "expanded", "members"}.
`nodes` lists every shown node inside it, nested groups included. A run of consecutive
sibling groups with identical structure (12 transformer layers) is collapsed: only the
first is shown, with repeat 12, expanded False and the ids of all 12 in `members`.

Noise. Ops that return no tensor (size(), dim(), .shape) are dropped; ops that only change
dtype, device or memory layout (contiguous, to, float, detach, clone, ...) are dropped and
their output treated as their input. A graph bigger than `max_nodes` is cut to the first
`max_nodes` nodes in execution order and says so in "capped".

Not handled: data-dependent control flow (only the path taken for this one input is
recorded), modules called via .forward() (no hooks: their ops appear ungrouped), and
tensors created without tensor inputs that carry a batch dim (their shapes are shown
unstripped).
"""
from __future__ import annotations

import os
import sys
import time
from collections import Counter
from functools import partial

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from .source import Parsed
from .trace import _adapt, build_model, call_args, error_info, resolve_inputs

FORMAT = "wb.graph/1"

# Ops that only change dtype, device or memory layout: dropped, output = input.
PASSTHROUGH = frozenset({
    "contiguous", "detach", "detach_", "clone", "to", "type", "type_as", "float", "double",
    "half", "bfloat16", "int", "long", "short", "bool", "cpu", "cuda", "requires_grad_", "data",
})
ADDS = frozenset({"add", "add_", "torch.add"})
_ALIAS = {
    "radd": "add", "iadd": "add_", "rsub": "rsub", "isub": "sub_", "rmul": "mul", "imul": "mul_",
    "truediv": "div", "rtruediv": "div", "rdiv": "div", "itruediv": "div_", "idiv": "div_",
    "floordiv": "floor_divide", "rfloordiv": "floor_divide", "rmatmul": "matmul",
    "imatmul": "matmul_", "rpow": "pow", "ipow": "pow_",
}


# --------------------------------------------------------------------------- recording


def _tensors(v, out=None) -> list[torch.Tensor]:
    """Every tensor in a value (nested tuples, lists and dict values), in order."""
    out = [] if out is None else out
    if isinstance(v, torch.Tensor):
        out.append(v)
    elif isinstance(v, (tuple, list)):
        for e in v:
            _tensors(e, out)
    elif isinstance(v, dict):
        for e in v.values():
            _tensors(e, out)
    return out


def op_name(func) -> tuple[str, str]:
    """(kind, name) for a function seen by the mode: ("function", "F.relu"), ("method", "add")."""
    name = getattr(func, "__name__", None) or type(func).__name__
    if name == "__get__":  # a tensor property such as x.T
        return "method", getattr(getattr(func, "__self__", None), "__name__", "attr")
    qual = getattr(func, "__qualname__", "") or ""
    if qual.startswith(("TensorBase.", "Tensor.", "_TensorBase.")):
        if name.startswith("__") and name.endswith("__"):
            name = name[2:-2]
        return "method", _ALIAS.get(name, name)
    module = getattr(func, "__module__", None) or ""
    if module == "torch.nn.functional" or getattr(F, name, None) is func:
        return "function", "F." + name.lstrip("_")
    if getattr(torch, name, None) is func or module == "torch":
        return "function", "torch." + name
    return "function", f"{module}.{name}" if module else name


def _builtin(cls) -> bool:
    """A torch.nn module whose forward() comes from torch itself (Conv2d, Sequential, ...)."""
    return (getattr(getattr(cls, "forward", None), "__module__", "") or "").startswith("torch.")


class _Call:
    """One call of a submodule, as seen by its forward hooks."""

    __slots__ = ("id", "path", "mod", "parent", "ordinal", "line", "ins", "outs", "batched",
                 "builtin", "skip_ops", "child_called", "fix", "atomic", "swallowed", "node")

    def __init__(self, cid, path, mod, parent, ordinal):
        self.id, self.path, self.mod, self.parent, self.ordinal = cid, path, mod, parent, ordinal
        self.line = None
        self.ins: list[int] = []
        self.outs: list[tuple[int | None, int]] = []  # (value before, new value) per output
        self.batched = False
        self.builtin = _builtin(type(mod))
        self.skip_ops = self.builtin and not mod._modules  # surely one node: don't record inside
        self.child_called = False
        self.fix = None
        self.atomic = self.swallowed = False
        self.node = None


class _Recorder:
    """Events of one forward pass: module enters/exits and ops, with tensor value ids."""

    def __init__(self, filename: str, names: dict[int, str], tolerant: bool):
        self.filename = filename
        self.names = names          # id(parameter or buffer) -> qualified name
        self.tolerant = tolerant
        self.events: list[tuple] = []
        self.calls: list[_Call] = []
        self.stack: list[_Call] = []
        self.ordinals: Counter = Counter()
        self.cur: dict[int, int] = {}      # id(tensor) -> its current value id
        self.alive: list[torch.Tensor] = []  # keeps recorded tensors alive so id() stays unique
        self.vshape: list[list[int]] = []
        self.vbatched: list[bool] = []
        self.external: dict[int, str | None] = {}  # value id -> param name (None: unknown tensor)
        self.busy = False

    def new_value(self, t: torch.Tensor, batched: bool) -> int:
        v = len(self.vshape)
        self.vshape.append(list(t.shape))
        self.vbatched.append(batched)
        self.cur[id(t)] = v
        self.alive.append(t)
        return v

    def value(self, t: torch.Tensor) -> int:
        """The value id of a tensor being consumed; a new external value if never seen."""
        v = self.cur.get(id(t))
        if v is None:
            v = self.new_value(t, False)
            self.external[v] = self.names.get(id(t))
        return v

    def line(self) -> int | None:
        f = sys._getframe(1)
        while f is not None:
            if f.f_code.co_filename == self.filename:
                return f.f_lineno
            f = f.f_back
        return None

    def op(self, func, args, kwargs, out):
        outs = _tensors(out)
        kind, name = op_name(func)
        if not outs:
            if name == "setitem" and args and isinstance(args[0], torch.Tensor):
                outs = [args[0]]  # x[...] = y changes x in place
            else:
                return            # size(), dim(), .shape, ...: no tensor, no node
        ins = [self.value(t) for t in _tensors((args, kwargs))]
        batched = any(self.vbatched[v] for v in ins)
        new = [self.new_value(t, batched) for t in outs]
        top = self.stack[-1].id if self.stack else None
        self.events.append(("op", kind, name, ins, new, self.line(), top))

    def pre(self, path, mod, args, kwargs):
        if self.busy:
            return
        self.busy = True
        try:
            parent = self.stack[-1] if self.stack else None
            if parent is not None:
                parent.child_called = True
            self.ordinals[path] += 1
            c = _Call(len(self.calls), path, mod, parent, self.ordinals[path])
            ins = _tensors((args, kwargs))
            if self.tolerant and c.builtin and ins:
                fix = _adapt(mod, ins[0])
                if fix:
                    c.fix = {"param": fix[0], "written": fix[1], "needed": fix[2]}
            c.ins = [self.value(t) for t in ins]
            c.batched = any(self.vbatched[v] for v in c.ins)
            c.line = self.line()
            self.calls.append(c)
            self.stack.append(c)
            self.events.append(("enter", c))
        finally:
            self.busy = False

    def post(self, path, mod, args, out):
        if self.busy or not self.stack or self.stack[-1].mod is not mod:
            return
        self.busy = True
        try:
            c = self.stack.pop()
            c.outs = [(self.cur.get(id(t)), self.new_value(t, c.batched)) for t in _tensors(out)]
            self.events.append(("exit", c))
        finally:
            self.busy = False


class _Mode(TorchFunctionMode):
    def __init__(self, rec: _Recorder):
        super().__init__()
        self.rec = rec

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        rec = self.rec
        if not rec.busy and not (rec.stack and rec.stack[-1].skip_ops):
            rec.busy = True
            try:
                rec.op(func, args, kwargs, out)
            finally:
                rec.busy = False
        return out


# --------------------------------------------------------------------------- assembling


class _Builder:
    """Turns recorded events into nodes, edges and groups (indices; ids come at the end)."""

    def __init__(self, rec: _Recorder):
        self.rec = rec
        self.nodes: list[dict] = []
        self.edges: list[dict] = []
        self.groups: dict[str, dict] = {}
        self.group_of: dict[int, str] = {}         # call id -> group id
        self.producer: dict[int, tuple[int, int]] = {}  # value id -> (node index, port)
        self.alias: dict[int, int] = {}            # value id -> the value it is the same as
        self.ext_nodes: dict[tuple, int] = {}
        self.dropped = 0

    def resolve(self, v: int) -> int:
        while v in self.alias:
            v = self.alias[v]
        return v

    def shape(self, v: int):
        s = self.rec.vshape[v]
        return s[1:] if self.rec.vbatched[v] and s else list(s)

    def group(self, c: _Call | None) -> str | None:
        if c is None:
            return None
        gid = self.group_of.get(c.id)
        if gid is None:
            parent = self.group(c.parent)
            gid = c.path if c.ordinal == 1 else f"{c.path}#{c.ordinal}"
            self.group_of[c.id] = gid
            self.groups[gid] = {"id": gid, "module": c.path, "type": type(c.mod).__name__,
                                "parent": parent, "line": c.line, "repeat": 1, "expanded": True,
                                "members": [gid]}
        return gid

    def add(self, kind, name, line, group, outs=(), **extra) -> int:
        i = len(self.nodes)
        shapes = [self.shape(v) for v in outs]
        self.nodes.append({"kind": kind, "name": name, "module": None, "type": None, "line": line,
                           "shape": shapes[0] if len(shapes) == 1 else (shapes or None),
                           "group": group, "minor": False, "params": None, **extra})
        for port, v in enumerate(outs):
            self.producer[v] = (i, port)
        return i

    def sources(self, values, group: str | None, line) -> list[tuple[int, int, int]]:
        """(node, port, value) feeding each value; call before adding the consumer, so that
        parameter nodes made here come first and node order stays topological."""
        out = []
        for v in values:
            v = self.resolve(v)
            src = self.producer.get(v)
            if src is None:  # a parameter, buffer or outside tensor: one node per group using it
                key = (v, group)
                if key not in self.ext_nodes:
                    pname = self.rec.external.get(v)
                    self.ext_nodes[key] = self.add("param" if pname else "const", pname or "const", line, group)
                    self.nodes[-1]["shape"] = list(self.rec.vshape[v])
                src = (self.ext_nodes[key], 0)
            out.append((*src, v))
        return out

    def link(self, sources, dst: int):
        for port, (src, src_port, v) in enumerate(sources):
            self.edges.append({"src": src, "dst": dst, "src_port": src_port, "dst_port": port,
                               "shape": self.shape(v), "kind": "data"})

    def run(self, inputs, input_line, out_values, out_line):
        """inputs: [(value id, name)], one "input" node each (nodes 0..len(inputs)-1)."""
        for c in self.rec.calls:
            c.atomic = c.builtin and not c.child_called
            c.swallowed = c.parent is not None and (c.parent.atomic or c.parent.swallowed)
        for value, name in inputs:
            self.add("input", name, input_line, None, [value])
        for ev in self.rec.events:
            if ev[0] == "op":
                _, kind, name, ins, outs, line, top = ev
                c = self.rec.calls[top] if top is not None else None
                if c is not None and (c.atomic or c.swallowed):
                    continue
                if name in PASSTHROUGH and len(ins) == 1 and len(outs) == 1:
                    self.alias[outs[0]] = ins[0]
                    self.dropped += 1
                    continue
                g = self.group(c)
                src = self.sources(ins, g, line)
                self.link(src, self.add(kind, name, line, g, outs, minor=not ins))
                continue
            c = ev[1]
            if c.swallowed:
                continue
            if ev[0] == "enter" and c.atomic:
                g = self.group(c.parent)
                src = self.sources(c.ins, g, c.line)
                c.node = self.add("module", c.path, c.line, g, module=c.path, type=type(c.mod).__name__,
                                  params=sum(p.numel() for p in c.mod.parameters()),
                                  _sig=type(c.mod).__name__ + "(" + c.mod.extra_repr() + ")")
                if c.fix:
                    self.nodes[c.node]["mismatch"] = c.fix
                self.link(src, c.node)
            elif ev[0] == "exit" and c.atomic:
                shapes = [self.shape(new) for _, new in c.outs]
                self.nodes[c.node]["shape"] = shapes[0] if len(shapes) == 1 else (shapes or None)
                for port, (_, new) in enumerate(c.outs):
                    self.producer[new] = (c.node, port)
            elif ev[0] == "exit":  # a group returns values made inside it (or passed through)
                for before, new in c.outs:
                    if before is not None:
                        self.alias[new] = before
        if out_values is not None:
            src = self.sources(out_values, None, out_line)
            i = self.add("output", "output", out_line, None)
            outs = [self.shape(v) for _, _, v in src]
            self.nodes[i]["shape"] = outs[0] if len(outs) == 1 else outs
            self.link(src, i)


# --------------------------------------------------------------------------- analysis


def _adjacency(n: int, edges, keep=None):
    preds = [[] for _ in range(n)]
    succs = [[] for _ in range(n)]
    for e in edges:
        s, d = e["src"], e["dst"]
        if keep is None or (s in keep and d in keep):
            preds[d].append((e["dst_port"], s))
            succs[s].append(d)
    return [[s for _, s in sorted(p)] for p in preds], succs


def _ranks(order, preds, succs, starts) -> tuple[dict, dict]:
    """Longest-path rank from the `starts` (the input nodes; `order` is a topological order),
    and reachability.

    Nodes that don't depend on any start go one rank before their earliest consumer."""
    reach: dict[int, bool] = {}
    rank: dict[int, int | None] = {}
    for i in order:
        reach[i] = i in starts or any(reach.get(p, False) for p in preds[i])
        if reach[i]:
            rank[i] = max((rank[p] for p in preds[i] if reach.get(p)), default=-1) + 1
    for i in reversed(order):
        if not reach[i]:
            r = [rank[s] for s in succs[i] if rank.get(s) is not None]
            rank[i] = min(r) - 1 if r else None
    for i in order:
        if rank[i] is None:  # a dead end that doesn't depend on the input
            rank[i] = max((rank[p] for p in preds[i]), default=-1) + 1
    low = min(rank.values(), default=0)
    if low < 0:
        rank = {i: r - low for i, r in rank.items()}
    return rank, reach


def _mark_skips(nodes, edges, starts):
    """Set kind "skip" on edges that jump over layers (rule in the module docstring)."""
    n = len(nodes)
    order = list(range(n))
    preds, succs = _adjacency(n, edges)
    rank, reach = _ranks(order, preds, succs, starts)
    layer = [nd["kind"] == "module" for nd in nodes]
    below = [0] * n    # bitset: every node reachable from i
    below_l = [0] * n  # bitset: nodes reachable from i by a path with a layer strictly between
    for i in reversed(order):
        b = bl = 0
        for s in set(succs[i]):
            b |= (1 << s) | below[s]
            bl |= below[s] if layer[s] else below_l[s]
        below[i], below_l[i] = b, bl
    above = [0] * n    # bitset: i and every node it depends on
    for i in order:
        a = 1 << i
        for p in preds[i]:
            a |= above[p]
        above[i] = a
    layers = [i for i in order if layer[i]]
    for e in edges:
        s, d = e["src"], e["dst"]
        if not reach[s] or nodes[d]["kind"] == "output":
            continue  # parameters and constants feed in; a second output taken early is no skip
        if (below_l[s] >> d) & 1:
            e["kind"] = "skip"  # (a) a longer path through a layer also goes from s to d
        elif nodes[d]["name"] in ADDS and rank[d] - rank[s] > 1 and any(
                p != s and any(rank[m] > rank[s] and (above[p] >> m) & 1 for m in layers)
                for p in preds[d]):
            e["kind"] = "skip"  # (b) the shortcut side of a residual whose shortcut has layers


def _descendants(nodes, groups, alive) -> dict[str, list[int]]:
    out = {g: [] for g in groups}
    for i in sorted(alive):
        g = nodes[i]["group"]
        while g is not None:
            out[g].append(i)
            g = groups[g]["parent"]
    return out


def _collapse_repeats(nodes, edges, groups, alive) -> tuple[list[dict], int]:
    """Show one of each run of identical consecutive sibling groups (repeat = run length)."""
    hidden = 0

    def depth(g):
        d = 0
        while groups[g]["parent"] is not None:
            g, d = groups[g]["parent"], d + 1
        return d

    parents = [None] + sorted(groups, key=depth)
    for parent in parents:
        if parent is not None and parent not in groups:
            continue
        members = _descendants(nodes, groups, alive)
        items = [(members[g][0], "g", g) for g in groups
                 if groups[g]["parent"] == parent and members[g]]
        items += [(i, "n", i) for i in alive if nodes[i]["group"] == parent]
        items.sort()
        by_dst: dict[int, list[dict]] = {}
        for e in edges:
            by_dst.setdefault(e["dst"], []).append(e)

        def signature(g):
            idx = members[g]
            pos = {i: k for k, i in enumerate(idx)}
            pre = groups[g]["module"] + "."
            gid = groups[g]["id"]

            def rel(s):
                return s[len(pre):] if isinstance(s, str) and s.startswith(pre) else s

            body = tuple((nodes[i]["kind"], rel(nodes[i]["name"]), nodes[i]["type"], repr(nodes[i]["shape"]),
                          "" if nodes[i]["group"] == gid else rel(nodes[i]["group"]),
                          nodes[i].get("_sig")) for i in idx)
            wires = tuple(sorted((pos.get(e["src"], -1), pos[i], e["src_port"], e["dst_port"], e["kind"])
                                 for i in idx for e in by_dst.get(i, ())))
            return body, wires

        def linked(a, b):
            inside = set(members[a])
            return any(e["src"] in inside for i in members[b] for e in by_dst.get(i, ()))

        runs, run = [], []
        for _, kind, key in items + [(None, "n", None)]:
            if kind == "g" and run and signature(key) == signature(run[-1]) and linked(run[-1], key):
                run.append(key)
                continue
            if len(run) > 1:
                runs.append(run)
            run = [key] if kind == "g" else []
        for run in runs:
            rep = members[run[0]]
            member, mapping = {}, {}
            for m, g in enumerate(run):
                for j, i in enumerate(members[g]):
                    member[i] = m
                    if m:
                        mapping[i] = rep[j]
            kept, seen = [], set()
            for e in edges:
                ms, md = member.get(e["src"]), member.get(e["dst"])
                if ms is not None and md is not None and (ms != md or ms > 0):
                    continue
                e = {**e, "src": mapping.get(e["src"], e["src"]), "dst": mapping.get(e["dst"], e["dst"])}
                key = (e["src"], e["dst"], e["src_port"], e["dst_port"])
                if key not in seen:
                    seen.add(key)
                    kept.append(e)
            edges = kept
            gone = set(mapping)
            hidden += len(gone)
            alive -= gone
            drop = set(run[1:])
            for g in list(groups):
                p = g
                while p is not None and p not in drop:
                    p = groups[p]["parent"]
                if p is not None:
                    del groups[g]
            groups[run[0]].update(repeat=len(run), expanded=False, members=list(run))
    return edges, hidden


def _layout(nodes, edges, alive, starts):
    """rank and lane for every shown node; returns the main chain (node indices)."""
    order = sorted(alive)
    n = len(nodes)
    preds, succs = _adjacency(n, edges, alive)
    rank, reach = _ranks(order, preds, succs, set(starts) & alive)
    ends = [i for i in order if nodes[i]["kind"] == "output"] or \
        sorted((i for i in order if reach[i]), key=lambda i: (rank[i], i))[-1:]
    main = []
    i = ends[-1] if ends else None
    while i is not None:
        main.append(i)
        cands = [p for p in preds[i] if reach.get(p)]
        best = max((rank[p] for p in cands), default=None)
        i = next((p for p in cands if rank[p] == best), None)  # ties: the first argument
    main.reverse()
    lane = {i: 0 for i in main}
    segs: list[list[int]] = []
    tail: dict[int, int] = {}
    for i in order:
        if i in lane:
            continue
        k = next((tail.pop(p) for p in preds[i] if p not in lane and p in tail), None)
        if k is None:
            segs.append([])
            k = len(segs) - 1
        segs[k].append(i)
        tail[i] = k
    used: dict[int, list[tuple[int, int]]] = {}
    for seg in sorted(segs, key=lambda s: (min(rank[i] for i in s), s[0])):
        lo, hi = min(rank[i] for i in seg), max(rank[i] for i in seg)
        ln = 1
        while any(not (hi < a or lo > b) for a, b in used.get(ln, ())):
            ln += 1
        used.setdefault(ln, []).append((lo, hi))
        for i in seg:
            lane[i] = ln
    for i in order:
        nodes[i]["rank"], nodes[i]["lane"] = rank[i], lane[i]
    return main


# --------------------------------------------------------------------------- public


def build_graph(code: str, class_name: str | None = None, input_shape=None,
                filename: str = "model.py", max_nodes: int | None = 200,
                collapse: bool = True) -> dict:
    """The dataflow graph of the model in `code` (see the module docstring for the schema).

    collapse=False keeps every repeated block expanded.
    """
    return graph_of(Parsed(code, class_name), input_shape, filename, max_nodes, collapse)


def graph_of(parsed: Parsed, input_shape=None, filename: str = "model.py",
             max_nodes: int | None = 200, collapse: bool = True, tolerant: bool = True) -> dict:
    """build_graph() for an already parsed file."""
    clock = time.perf_counter
    t0 = clock()
    timings: dict[str, float] = {}
    inputs = resolve_inputs(parsed, input_shape)
    filename = os.path.abspath(filename)
    first = inputs[0].to_dict() if inputs else {"shape": [], "dtype": None}
    res = {"format": FORMAT, "class": parsed.class_name, "input_shape": first["shape"],
           "input_dtype": first["dtype"], "inputs": [i.to_dict() for i in inputs],
           "nodes": [], "edges": [], "groups": [],
           "main": [], "counts": {}, "capped": None, "error": None, "timings_ms": timings}

    ret_line = []

    def ret(line, val):
        ret_line.append(line)
        return val

    try:
        model = build_model(parsed, filename, lambda *a: None, ret, device="meta")
    except Exception as exc:
        res["error"] = error_info(exc, filename)
        timings["total"] = round((clock() - t0) * 1000, 2)
        return res
    model.eval()
    t = clock()
    timings["build"] = round((t - t0) * 1000, 2)

    names = {id(v): k for k, v in model.named_buffers()}
    names.update({id(v): k for k, v in model.named_parameters()})
    rec = _Recorder(filename, names, tolerant)
    handles = []
    for path, mod in model.named_modules():
        if path:
            handles.append(mod.register_forward_pre_hook(partial(rec.pre, path), with_kwargs=True))
            handles.append(mod.register_forward_hook(partial(rec.post, path)))
    in_values = []

    def make(i):
        t = torch.empty((1, *i.shape), device="meta", dtype=i.dtype)
        in_values.append((rec.new_value(t, True), i.name))
        return t

    args, kwargs = call_args(inputs, make)
    out_values = None
    try:
        # torch.device: tensors made in forward() without a device (torch.zeros(...)) land on
        # meta too, instead of failing to mix with meta tensors
        with torch.no_grad(), torch.device("meta"), _Mode(rec):
            out = model(*args, **kwargs)
        out_values = [rec.value(v) for v in _tensors(out)]
    except Exception as exc:
        res["error"] = error_info(exc, filename)
    finally:
        for h in handles:
            h.remove()
    t1 = clock()
    timings["forward"] = round((t1 - t) * 1000, 2)

    fwd = parsed.forward
    b = _Builder(rec)
    b.run(in_values, parsed.line(fwd) if fwd is not None else None, out_values,
          ret_line[-1] if ret_line else None)
    nodes, edges, groups = b.nodes, b.edges, b.groups
    starts = set(range(len(in_values)))  # the input nodes come first
    _mark_skips(nodes, edges, starts)

    alive = set(range(len(nodes)))
    hidden = 0
    if collapse:
        edges, hidden = _collapse_repeats(nodes, edges, groups, alive)
    total = len(alive)
    if max_nodes is not None and total > max_nodes:
        alive = set(sorted(alive)[:max_nodes])
        res["capped"] = {"shown": len(alive), "total": total,
                         "note": f"showing the first {len(alive)} of {total} nodes in execution order; "
                                 "pass a larger max_nodes to see the rest"}
    edges = [e for e in edges if e["src"] in alive and e["dst"] in alive]
    main = _layout(nodes, edges, alive, starts)

    members = _descendants(nodes, groups, alive)
    nid = lambda i: f"n{i}"  # noqa: E731  (ids follow execution order and stay stable when collapsing)
    for i in sorted(alive):
        node = {"id": nid(i), **{k: v for k, v in nodes[i].items() if not k.startswith("_")}}
        res["nodes"].append(node)
    for e in edges:
        res["edges"].append({**e, "src": nid(e["src"]), "dst": nid(e["dst"])})
    for g, info in groups.items():
        if members[g]:
            res["groups"].append({**info, "nodes": [nid(i) for i in members[g]]})
    res["main"] = [nid(i) for i in main]
    kinds = Counter(n["kind"] for n in res["nodes"])
    res["counts"] = {
        "nodes": len(res["nodes"]), "edges": len(res["edges"]),
        "skip_edges": sum(e["kind"] == "skip" for e in res["edges"]), "groups": len(res["groups"]),
        "modules": kinds["module"], "ops": kinds["function"] + kinds["method"],
        "traced": len(nodes), "hidden_by_repeat": hidden, "dropped_ops": b.dropped,
    }
    timings["graph"] = round((clock() - t1) * 1000, 2)
    timings["total"] = round((clock() - t0) * 1000, 2)
    return res
