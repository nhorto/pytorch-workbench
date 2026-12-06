"""Typed edits to a model file: set an argument, add, remove or rename a layer.

Every edit runs as three small LibCST passes:
1. the edit itself;
2. the ripple: a layer whose input size changed gets its size argument rewritten,
   e.g. fc1 = nn.Linear(32 * 6 * 6, 10) -> nn.Linear(64 * 6 * 6, 10);
3. shape comments in forward() (`# [32, 12, 12]`) are refreshed.
Everything else in the file stays byte-for-byte the same.
"""
from __future__ import annotations

import difflib
import inspect
import keyword
import math
import re
from dataclasses import dataclass, field

import libcst as cst
import libcst.matchers as m

from .source import (SHAPE_COMMENT, LayerRef, Parsed, WorkbenchError, nn_params, nn_type,
                     parent_body)
from .trace import TraceResult, is_dims, trace


@dataclass
class Options:
    class_name: str | None = None
    input_shape: tuple[int, ...] | None = None
    filename: str = "model.py"


@dataclass
class Note:
    kind: str  # edit | ripple | shape | warning
    text: str
    line: int | None = None


@dataclass
class EditResult:
    old_code: str
    new_code: str
    notes: list[Note]
    trace: TraceResult
    changed: bool = field(init=False)

    def __post_init__(self):
        self.changed = self.old_code != self.new_code

    def changed_lines(self) -> list[int]:
        """Line numbers (in the new code) that differ from the old code."""
        a, b = self.old_code.splitlines(), self.new_code.splitlines()
        out: list[int] = []
        for tag, _i1, _i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if tag != "equal":
                out.extend(range(j1 + 1, j2 + 1))
        return out

    def diff(self, name: str = "model.py") -> str:
        return "".join(difflib.unified_diff(
            self.old_code.splitlines(keepends=True), self.new_code.splitlines(keepends=True),
            fromfile=f"a/{name}", tofile=f"b/{name}"))

    def to_dict(self) -> dict:
        return {
            "changed": self.changed,
            "code": self.new_code,
            "changed_lines": self.changed_lines(),
            "notes": [n.__dict__ for n in self.notes],
            "trace": self.trace.to_dict(),
        }


# --------------------------------------------------------------------------- plumbing


class _Replace(cst.CSTTransformer):
    """Swap nodes by identity. A value may be a node, a sentinel, or fn(updated_node)."""

    def __init__(self, repl: dict[int, object]):
        self.repl = repl

    def on_leave(self, original, updated):
        r = self.repl.get(id(original))
        if r is None:
            return updated
        return r(updated) if callable(r) else r


def _apply(p: Parsed, repl: dict[int, object]) -> str:
    return p.module.visit(_Replace(repl)).code if repl else p.code


def _insert_after(items, i: int, new):
    """Insert `new` after items[i] in an Arg/Element list, keeping comma style."""
    items = list(items)
    anchor = items[i]
    if i + 1 < len(items):
        new = new.with_changes(comma=anchor.comma)
    else:  # anchor was last: it now needs a separator, new item takes its trailing comma
        prev = items[i - 1].comma if i > 0 else None
        sep = prev if isinstance(prev, cst.Comma) else cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))
        new = new.with_changes(comma=anchor.comma)
        items[i] = anchor.with_changes(comma=sep)
    items.insert(i + 1, new)
    return items


def _remove_item(items, i: int):
    items = list(items)
    if i == len(items) - 1 and i > 0:
        items[i - 1] = items[i - 1].with_changes(comma=items[i].comma)
    del items[i]
    return items


def _container_edit(ref: LayerRef, fn):
    """(node id, replacement) that applies fn(items, index) to the layer's container."""
    if isinstance(ref.item, cst.Arg):
        idx = [a for a in ref.container.args if a.keyword is None and a.star == ""].index(ref.item)
        return id(ref.container), lambda u: u.with_changes(args=fn(u.args, idx))
    seq = ref.container.args[0].value
    idx = list(seq.elements).index(ref.item)
    return id(seq), lambda u: u.with_changes(elements=fn(u.elements, idx))


def _stmt_owner(p: Parsed) -> dict[int, cst.SimpleStatementLine]:
    owner = {}
    for st in p.forward_lines():
        for c in m.findall(st, m.Call()):
            owner[id(c)] = st
    return owner


def _whole_rhs(st: cst.SimpleStatementLine, call: cst.Call) -> str | None:
    """`x = self.fc1(x)` -> "x" when the call is the entire right-hand side."""
    if len(st.body) != 1:
        return None
    a = st.body[0]
    if isinstance(a, cst.Assign) and len(a.targets) == 1 and isinstance(a.targets[0].target, cst.Name) \
            and a.value is call:
        return a.targets[0].target.value
    return None


def _remove_stmt(p: Parsed, root, st, repl) -> None:
    block, i = parent_body(root, st)
    if len(block.body) == 1:
        repl[id(st)] = cst.parse_statement("pass\n")
        return
    repl[id(st)] = cst.RemovalSentinel.REMOVE
    if st.leading_lines and i + 1 < len(block.body):
        nxt = block.body[i + 1]
        repl[id(nxt)] = lambda u, ll=st.leading_lines: u.with_changes(
            leading_lines=list(ll) + list(u.leading_lines))


def _class_attrs(p: Parsed) -> set[str]:
    return {a.attr.value for a in m.findall(p.cls, m.Attribute(value=m.Name("self")))}


def _fmt(shape) -> str:
    return "[" + ", ".join(map(str, shape)) + "]" if is_dims(shape) else str(shape)


# --------------------------------------------------------------------------- ripple


def _int_leaves(expr) -> list[cst.Integer] | None:
    if isinstance(expr, cst.Integer):
        return [expr]
    if isinstance(expr, cst.BinaryOperation) and isinstance(expr.operator, cst.Multiply):
        left, right = _int_leaves(expr.left), _int_leaves(expr.right)
        if left is not None and right is not None:
            return left + right
    return None


def _rewrite_dim(expr, new: int, candidates: list[list[int]]) -> list[tuple[cst.Integer, int]] | None:
    """Which integer literals to change so `expr` evaluates to `new`, keeping its form.

    `32 * 6 * 6` with new=2304 and an earlier shape [64, 6, 6] -> change 32 to 64.
    Returns None when the expression is not a plain number or product of numbers.
    """
    leaves = _int_leaves(expr)
    if leaves is None:
        return None
    vals = [int(leaf.value, 0) for leaf in leaves]
    if len(vals) == 1:
        target = [new]
    else:
        target = next((c for c in reversed(candidates) if len(c) == len(vals) and math.prod(c) == new), None)
        if target is None:  # change a single factor if that works out exactly
            for i in range(len(vals)):
                rest = math.prod(vals[:i] + vals[i + 1:])
                if rest and new % rest == 0:
                    target = vals[:i] + [new // rest] + vals[i + 1:]
                    break
        if target is None:
            return None
    return [(leaf, v) for leaf, v, old in zip(leaves, target, vals) if v != old]


def _ripple(p: Parsed, t: TraceResult, protect: set) -> tuple[str, list[Note], dict]:
    repl: dict[int, object] = {}
    notes: list[Note] = []
    why: dict[tuple[str, str], str] = {}
    for fx in t.fixes:
        key = (fx.path, fx.param)
        if key in protect:
            continue
        ref = p.layers.get(fx.path)
        if ref is None or not ref.known:
            why[key] = "it is not built by a line Build mode can edit"
            continue
        arg = p.bind(ref).get(fx.param)
        if arg is None:
            why[key] = f"its {fx.param} argument was not found"
            continue
        change = _rewrite_dim(arg.value, fx.new, t.shapes_before(fx.path))
        if change is None:
            why[key] = f"`{p.text(arg.value)}` is not a plain number"
            continue
        sub = {id(leaf): leaf.with_changes(value=str(v)) for leaf, v in change}
        repl.update(sub)
        old_text = p.text(arg.value)
        new_text = p.module.code_for_node(arg.value.visit(_Replace(sub)))
        notes.append(Note("ripple", f"{fx.path}.{fx.param}: {old_text} → {new_text}  "
                                    f"(its input is now {_fmt(t.modules[fx.path].get('in'))})",
                          p.line(arg)))
    return _apply(p, repl), notes, why


def _refresh_comments(p: Parsed, t: TraceResult) -> tuple[str, list[Note]]:
    repl: dict[int, object] = {}
    notes: list[Note] = []
    for st in p.forward_lines():
        c = st.trailing_whitespace.comment
        hit = SHAPE_COMMENT.match(c.value) if c is not None else None
        line = p.line(st)
        s = t.line_shapes.get(line)
        if not hit or not is_dims(s):
            continue
        new = f"#{hit.group(1)}{_fmt(s)}{hit.group(2)}"
        if new != c.value:
            repl[id(c)] = c.with_changes(value=new)
            notes.append(Note("shape", f"{c.value} → {new}", line))
    return _apply(p, repl), notes


def _finish(old_code: str, code1: str, notes: list[Note], protect: set, o: Options) -> EditResult:
    p1 = Parsed(code1, o.class_name)
    t1 = trace(p1, o.input_shape, o.filename)
    code2, more, why = _ripple(p1, t1, protect)
    notes += more
    if code2 != code1:
        p2 = Parsed(code2, o.class_name)
        t2 = trace(p2, o.input_shape, o.filename)
    else:
        p2, t2 = p1, t1
    code3, shape_notes = _refresh_comments(p2, t2)
    notes += shape_notes
    for fx in t2.fixes:
        reason = why.get((fx.path, fx.param))
        tail = f"; not updated automatically because {reason}" if reason else ""
        ref = p2.layers.get(fx.path)
        notes.append(Note("warning", f"{fx.path}.{fx.param} is {fx.old} but its input has {fx.new}; "
                                     f"the model will fail there as written{tail}",
                          p2.line(ref.call) if ref else None))
    if t2.error:
        notes.append(Note("warning", f"the model fails: {t2.error['message']}", t2.error["line"]))
    return EditResult(old_code, code3, notes, t2)


def _opts(kw) -> Options:
    return Options(**{k: v for k, v in kw.items() if v is not None})


# --------------------------------------------------------------------------- operations


def set_arg(code: str, path: str, param: str, value: str, **opts) -> EditResult:
    """Set one constructor argument, e.g. set_arg(code, "conv2", "out_channels", "64")."""
    o = _opts(opts)
    p = Parsed(code, o.class_name)
    ref = p.layer(path)
    bound = p.bind(ref)
    names = [x.name for x in nn_params(ref.type)]
    if param not in names:
        raise WorkbenchError(f"{ref.type} has no parameter {param!r} (it takes: {', '.join(names)})")
    value = value.strip()
    try:
        expr = cst.parse_expression(value)
    except Exception:
        raise WorkbenchError(f"{value!r} is not a Python expression") from None

    arg = bound.get(param)
    repl: dict[int, object] = {}
    if arg is not None:
        old = p.text(arg.value)
        if old == value:
            return EditResult(code, code, [Note("edit", f"{path}.{param} is already {value}")],
                              trace(p, o.input_shape, o.filename))
        repl[id(arg.value)] = expr
        text = f"{path}.{param}: {old} → {value}"
    else:
        new_arg = cst.Arg(value=expr, keyword=cst.Name(param),
                          equal=cst.AssignEqual(whitespace_before=cst.SimpleWhitespace(""),
                                                whitespace_after=cst.SimpleWhitespace("")))
        repl[id(ref.call)] = lambda u: u.with_changes(
            args=_insert_after(u.args, len(u.args) - 1, new_arg) if u.args else [new_arg])
        text = f"{path}.{param}: (default) → {value}"
    notes = [Note("edit", text, p.line(ref.call))]
    return _finish(code, _apply(p, repl), notes, {(path, param)}, o)


# Arguments filled from the incoming shape when adding a layer (index into the shape).
_AUTO_IN = {"in_features": -1, "in_channels": 0, "num_features": 0, "num_channels": 0,
            "normalized_shape": -1, "embed_dim": -1}
_AUTO_OUT = {"out_features": "in_features", "out_channels": "in_channels"}
_POSITIONAL = {"in_features", "out_features", "in_channels", "out_channels", "num_features",
               "normalized_shape", "p", "num_embeddings", "embedding_dim", "embed_dim", "num_heads"}
_PREFIX = [("BatchNorm", "bn"), ("ConvTranspose", "deconv"), ("Conv", "conv"), ("Linear", "fc"),
           ("Dropout", "dropout"), ("MaxPool", "pool"), ("AvgPool", "pool"), ("AdaptiveAvgPool", "pool"),
           ("LayerNorm", "norm"), ("GroupNorm", "gn"), ("Embedding", "embed"), ("Flatten", "flatten")]


def build_call(type_name: str, prefix: str, in_shape, user_args: dict[str, str]) -> str:
    """House-style constructor call for a new layer, e.g. `nn.BatchNorm2d(16)`."""
    params = nn_params(type_name)
    names = {x.name for x in params}
    unknown = set(user_args) - names
    if unknown:
        raise WorkbenchError(f"{type_name} has no parameter {', '.join(sorted(unknown))} "
                             f"(it takes: {', '.join(x.name for x in params)})")
    values: dict[str, str] = {}
    missing: list[str] = []
    for x in params:
        if x.name in user_args:
            values[x.name] = user_args[x.name]
        elif x.name in _AUTO_IN and in_shape:
            values[x.name] = str(in_shape[_AUTO_IN[x.name]])
        elif x.name in _AUTO_OUT and _AUTO_OUT[x.name] in values:
            values[x.name] = values[_AUTO_OUT[x.name]]
        elif x.name == "kernel_size" and x.default is inspect.Parameter.empty:
            pooling = "Pool" in type_name
            values[x.name] = "2" if pooling else "3"
            if type_name.startswith("Conv") and "Transpose" not in type_name and "padding" not in user_args:
                user_args = {**user_args, "padding": "1"}  # keeps the spatial size
        elif x.default is inspect.Parameter.empty:
            missing.append(x.name)
    if missing:
        raise WorkbenchError(f"{type_name} needs {', '.join(missing)}: pass it as an argument "
                             f"(e.g. {missing[0]}=...)")
    parts: list[str] = []
    positional = True
    for i, x in enumerate(params):
        if x.name not in values:
            positional = False
            continue
        if positional and x.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD and (
                x.name in _POSITIONAL or (i == 0 and x.default is inspect.Parameter.empty)):
            parts.append(values[x.name])
        else:
            positional = False
            parts.append(f"{x.name}={values[x.name]}")
    return f"{prefix}{type_name}({', '.join(parts)})"


def _nn_prefix(p: Parsed, type_name: str) -> str:
    for local, full in p.alias.items():
        if full == "torch.nn":
            return local + "."
    if p.alias.get(type_name) == f"torch.nn.{type_name}":
        return ""
    if p.alias.get("torch") == "torch":
        return "torch.nn."
    raise WorkbenchError("add `import torch.nn as nn` to the file first")


def _pick_name(p: Parsed, type_name: str, after: str) -> str:
    prefix = next((v for k, v in _PREFIX if type_name.startswith(k)), type_name.lower())
    used = set(p.layers) | _class_attrs(p)
    digits = re.search(r"(\d+)$", after.split(".")[0])
    if digits and f"{prefix}{digits.group(1)}" not in used:
        return f"{prefix}{digits.group(1)}"
    n = 1
    while f"{prefix}{n}" in used:
        n += 1
    return f"{prefix}{n}"


def _forward_line(p: Parsed, anchor: cst.SimpleStatementLine, text: str) -> cst.SimpleStatementLine:
    """A new forward() line; copies the anchor's shape comment, lined up with it."""
    new = cst.parse_statement(text + "\n")
    c = anchor.trailing_whitespace.comment
    if c is not None and SHAPE_COMMENT.match(c.value):
        raw = p.lines[p.line(anchor) - 1]
        col = raw.rfind(c.value)
        indent = len(raw) - len(raw.lstrip())
        pad = max(2, col - indent - len(text)) if col >= 0 else 2
        new = new.with_changes(trailing_whitespace=cst.TrailingWhitespace(
            whitespace=cst.SimpleWhitespace(" " * pad), comment=c, newline=cst.Newline()))
    return new


def insert_layer(code: str, after: str, type_name: str, args: dict[str, str] | None = None,
                 name: str | None = None, **opts) -> EditResult:
    """Add a torch.nn layer right after another one, in __init__ and in forward()."""
    o = _opts(opts)
    p = Parsed(code, o.class_name)
    anchor = p.layer(after)
    if nn_type(f"torch.nn.{type_name}") is None:
        raise WorkbenchError(f"torch.nn has no layer called {type_name!r}")
    t0 = trace(p, o.input_shape, o.filename)
    out = t0.modules.get(after, {}).get("out")
    call_code = build_call(type_name, _nn_prefix(p, type_name), out if is_dims(out) else None,
                           dict(args or {}))
    code1, notes, _ = _insert_raw(p, o, after, call_code, name or _pick_name(p, type_name, after)
                                  if anchor.container is None else None)
    return _finish(code, code1, notes, set(), o)


def _insert_raw(p: Parsed, o: Options, after: str, call_code: str, name: str | None,
                verb: str = "added") -> tuple[str, list[Note], str]:
    """Put `call_code` in as a new layer after `after` (no ripple). Returns code, notes, path."""
    anchor = p.layer(after)
    new_call = cst.parse_expression(call_code)
    repl: dict[int, object] = {}
    notes: list[Note] = []

    if anchor.container is not None:
        item = (cst.Arg if isinstance(anchor.item, cst.Arg) else cst.Element)(value=new_call)
        key, fn = _container_edit(anchor, lambda items, i: _insert_after(items, i, item))
        repl[key] = fn
        new_path = f"{anchor.attr}.{int(after.rsplit('.', 1)[1]) + 1}"
    else:
        if not name.isidentifier() or keyword.iskeyword(name):
            raise WorkbenchError(f"{name!r} is not a valid Python name")
        if name in p.layers or name in _class_attrs(p):
            raise WorkbenchError(f"self.{name} already exists")
        new_stmt = cst.parse_statement(f"self.{name} = {call_code}\n")
        repl[id(anchor.stmt)] = lambda u: cst.FlattenSentinel([u, new_stmt])
        owner = _stmt_owner(p)
        calls = p.calls.get(after, [])
        if not calls:
            notes.append(Note("warning", f"{after} is never called in forward(); "
                                         f"added self.{name} to __init__ only"))
        for call in calls:
            st = owner[id(call)]
            target = _whole_rhs(st, call)
            if target:
                line = _forward_line(p, st, f"{target} = self.{name}({target})")
                repl[id(st)] = lambda u, line=line: cst.FlattenSentinel([u, line])
            else:
                repl[id(call)] = lambda u: cst.Call(cst.Attribute(cst.Name("self"), cst.Name(name)),
                                                    [cst.Arg(u)])
        new_path = name

    code1 = _apply(p, repl)
    p1 = Parsed(code1, o.class_name)
    notes.insert(0, Note("edit", f"{verb} {new_path} = {call_code} after {after}",
                         p1.line(p1.layer(new_path).call)))
    return code1, notes, new_path


def remove_layer(code: str, path: str, **opts) -> EditResult:
    """Delete a layer from __init__ and take its call out of forward()."""
    o = _opts(opts)
    code1, notes = _remove_raw(Parsed(code, o.class_name), path)
    return _finish(code, code1, notes, set(), o)


def _remove_raw(p: Parsed, path: str) -> tuple[str, list[Note]]:
    """Take a layer out of __init__ and forward() (no ripple)."""
    ref = p.layer(path)
    repl: dict[int, object] = {}
    notes = [Note("edit", f"removed {path} = {p.text(ref.call)}", p.line(ref.call))]

    if ref.container is not None:
        key, fn = _container_edit(ref, _remove_item)
        repl[key] = fn
        notes.append(Note("warning", f"layers after it in {ref.attr} move up one index; "
                                     "checkpoints saved before this name them by the old index"))
    else:
        if len(ref.stmt.body) == 1:
            _remove_stmt(p, p.init, ref.stmt, repl)
        else:
            raise WorkbenchError(f"line {p.line(ref.stmt)} holds several statements; edit it in code")
        owner = _stmt_owner(p)
        handled = set()
        for call in p.calls.get(path, []):
            st = owner[id(call)]
            if len(call.args) != 1 or call.args[0].keyword or call.args[0].star:
                raise WorkbenchError(f"line {p.line(call)}: `{p.text(call)}` takes several inputs; "
                                     "can't tell what to put in its place, so edit it in code")
            inner = call.args[0].value
            target = _whole_rhs(st, call)
            if target and isinstance(inner, cst.Name) and inner.value == target:
                _remove_stmt(p, p.forward, st, repl)
            else:
                repl[id(call)] = lambda u: u.args[0].value
            handled.add(id(call.func))
        small = ref.stmt.body[0]
        handled.add(id(small.targets[0].target if isinstance(small, cst.Assign) else small.target))
        for a in m.findall(p.cls, m.Attribute(value=m.Name("self"), attr=m.Name(path))):
            if id(a) in handled:
                continue
            notes.append(Note("warning", f"self.{path} is still used here", p.line(a)))
    return _apply(p, repl), notes


def move_layer(code: str, path: str, after: str, **opts) -> EditResult:
    """Move a layer so it runs right after `after`, keeping its name and arguments.

    Inside one nn.Sequential/ModuleList this reorders the items (layout and commas stay put).
    For self.<name> layers it takes the layer out (as remove_layer does) and puts the same
    constructor back after `after` (as insert_layer does); then the ripple runs once.
    """
    o = _opts(opts)
    p = Parsed(code, o.class_name)
    ref, anchor = p.layer(path), p.layer(after)
    if path == after:
        raise WorkbenchError("a layer can't be moved after itself")
    if ref.container is not None or anchor.container is not None:
        if ref.container is None or anchor.container is None or ref.attr != anchor.attr:
            raise WorkbenchError("layers inside an nn.Sequential can only move within it; "
                                 "remove and add the layer instead")
        i, j = int(path.rsplit(".", 1)[1]), int(after.rsplit(".", 1)[1])
        new_index = (j if j < i else j - 1) + 1  # anchor's index once the moved item is out, plus one

        def reorder(items, _idx):
            values = [it.value for it in items]
            values.insert(new_index, values.pop(i))
            return [it.with_changes(value=v) for it, v in zip(items, values)]

        key, fn = _container_edit(ref, reorder)
        notes = [Note("edit", f"moved {path} → {ref.attr}.{new_index} (after {after})", p.line(ref.call)),
                 Note("warning", f"layers in {ref.attr} are named by position, so checkpoints saved "
                                 "before this name them by the old index")]
        return _finish(code, _apply(p, {key: fn}), notes, set(), o)

    call_code = p.text(ref.call)
    code1, notes1 = _remove_raw(p, path)
    p1 = Parsed(code1, o.class_name)
    code2, notes2, _ = _insert_raw(p1, o, after, call_code, path, verb="moved")
    notes = notes2[:1] + [n for n in notes1[1:] + notes2[1:] if n.kind == "warning"]
    return _finish(code, code2, notes, set(), o)


def rename_layer(code: str, path: str, new_name: str, **opts) -> EditResult:
    """Rename self.<path> everywhere in the model class."""
    o = _opts(opts)
    p = Parsed(code, o.class_name)
    ref = p.layer(path)
    if ref.container is not None:
        raise WorkbenchError(f"{path} is inside {ref.attr}; layers there are named by position")
    if not new_name.isidentifier() or keyword.iskeyword(new_name):
        raise WorkbenchError(f"{new_name!r} is not a valid Python name")
    if new_name in _class_attrs(p):
        raise WorkbenchError(f"self.{new_name} already exists")
    repl = {id(a.attr): cst.Name(new_name)
            for a in m.findall(p.cls, m.Attribute(value=m.Name("self"), attr=m.Name(path)))}
    notes = [Note("edit", f"renamed {path} → {new_name} ({len(repl)} places)", p.line(ref.call)),
             Note("warning", f"other files that use model.{path} are not changed; checkpoints saved "
                             f"before this store it as {path}.*")]
    return _finish(code, _apply(p, repl), notes, set(), o)
