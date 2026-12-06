"""Read a PyTorch model file into a layer table that points back at the exact code.

Nothing in this module runs the model. It only parses the file with LibCST,
which keeps every space, comment and newline, so edits can be written back
without touching anything else in the file.
"""
from __future__ import annotations

import inspect
import re
from dataclasses import dataclass
from typing import Iterator

import libcst as cst
import libcst.matchers as m
from libcst.metadata import MetadataWrapper, PositionProvider

from .errors import WorkbenchError  # noqa: F401  (re-exported)

INPUT_COMMENT = re.compile(r"#\s*\w+\s*:\s*\[([\d\s,]+)\]")
INPUT_DTYPE_COMMENT = re.compile(r"#\s*\w+\s*:\s*\[[\d\s,]+\]\s*([A-Za-z]\w*)")  # x: [16] long
SHAPE_COMMENT = re.compile(r"^#(\s*)\[[\d\s,]*\](.*)$", re.S)




# --------------------------------------------------------------------------- names


def dotted(node: cst.CSTNode | None) -> str | None:
    """`nn.Conv2d` -> "nn.Conv2d"; anything that is not a plain dotted name -> None."""
    if isinstance(node, cst.Name):
        return node.value
    if isinstance(node, cst.Attribute):
        base = dotted(node.value)
        return f"{base}.{node.attr.value}" if base else None
    return None


def _import_aliases(module: cst.Module) -> dict[str, str]:
    """Local name -> fully qualified name, from the file's import statements."""
    alias: dict[str, str] = {}
    for node in m.findall(module, m.Import()):
        for a in node.names:
            full = dotted(a.name)
            if a.asname is not None:
                alias[a.asname.name.value] = full
            else:
                top = full.split(".")[0]
                alias[top] = top
    for node in m.findall(module, m.ImportFrom()):
        if node.relative or node.module is None or isinstance(node.names, cst.ImportStar):
            continue
        mod = dotted(node.module)
        for a in node.names:
            name = dotted(a.name)
            local = a.asname.name.value if a.asname is not None else name
            alias[local] = f"{mod}.{name}"
    return alias


def nn_type(qualname: str) -> str | None:
    """"torch.nn.Conv2d" -> "Conv2d" when it is a real torch.nn module class."""
    if not qualname.startswith("torch.nn.") or qualname.count(".") != 2:
        return None
    name = qualname.rsplit(".", 1)[1]
    import torch.nn

    cls = getattr(torch.nn, name, None)
    if isinstance(cls, type) and issubclass(cls, torch.nn.Module):
        return name
    return None


def nn_params(type_name: str) -> list[inspect.Parameter]:
    """Constructor parameters of a torch.nn class, in order (no *args/**kwargs)."""
    import torch.nn

    sig = inspect.signature(getattr(torch.nn, type_name))
    keep = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY)
    return [p for p in sig.parameters.values() if p.kind in keep]


# --------------------------------------------------------------------------- blocks


def simple_statements(block: cst.CSTNode) -> Iterator[cst.SimpleStatementLine]:
    """Every one-line statement inside a block, descending into if/for/with/try."""
    for st in block.body:
        if isinstance(st, cst.SimpleStatementLine):
            yield st
        else:
            for child in _child_blocks(st):
                yield from simple_statements(child)


def _child_blocks(node: cst.CSTNode) -> Iterator[cst.IndentedBlock]:
    for c in node.children:
        if isinstance(c, cst.IndentedBlock):
            yield c
        elif isinstance(c, (cst.Else, cst.If, cst.ExceptHandler, cst.ExceptStarHandler, cst.Finally)):
            yield from _child_blocks(c)


def parent_body(root: cst.CSTNode, stmt: cst.CSTNode) -> tuple[cst.IndentedBlock, int] | None:
    """The block that directly holds `stmt`, and its index there."""
    blocks = [root.body] if isinstance(root, (cst.FunctionDef, cst.ClassDef)) else [root]
    while blocks:
        b = blocks.pop()
        for i, st in enumerate(b.body):
            if st is stmt:
                return b, i
            if not isinstance(st, cst.SimpleStatementLine):
                blocks.extend(_child_blocks(st))
    return None


# --------------------------------------------------------------------------- layers


@dataclass
class LayerRef:
    path: str                      # "conv1", or "features.0" inside a Sequential
    attr: str                      # the self.<attr> that owns it
    call: cst.Call                 # nn.Conv2d(16, 32, kernel_size=3)
    stmt: cst.SimpleStatementLine  # the __init__ line that creates it
    qualname: str                  # "torch.nn.Conv2d"
    container: cst.Call | None = None   # parent nn.Sequential(...) / nn.ModuleList([...]) call
    item: cst.CSTNode | None = None     # the Arg/Element in that container

    @property
    def type(self) -> str:
        return self.qualname.rsplit(".", 1)[-1]

    @property
    def known(self) -> bool:
        return nn_type(self.qualname) is not None

    @property
    def items(self) -> list[cst.CSTNode] | None:
        """Children of a Sequential/ModuleList layer, as Arg/Element nodes."""
        return _container_items(self.call, self.qualname)


def _container_items(call: cst.Call, qualname: str) -> list[cst.CSTNode] | None:
    if qualname == "torch.nn.Sequential":
        return [a for a in call.args if a.keyword is None and a.star == ""]
    if qualname == "torch.nn.ModuleList" and call.args:
        seq = call.args[0].value
        if isinstance(seq, (cst.List, cst.Tuple)):
            return list(seq.elements)
    return None


class Parsed:
    """One parse of a model file, with the model class, its layers and positions."""

    def __init__(self, code: str, class_name: str | None = None):
        try:
            module = cst.parse_module(code)
        except cst.ParserSyntaxError as e:
            raise WorkbenchError(f"model file has a syntax error: {e}") from None
        if module.code != code:
            raise WorkbenchError("this file does not round-trip exactly through LibCST; refusing to edit it")
        self.code = code
        self.module = module
        # unsafe_skip_copy keeps node identity, so positions and edits use the same nodes
        self.pos = MetadataWrapper(module, unsafe_skip_copy=True).resolve(PositionProvider)
        self.lines = code.splitlines()
        self.alias = _import_aliases(module)

        self.classes = self._module_classes()
        if not self.classes:
            raise WorkbenchError("no nn.Module subclass found in this file")
        self.cls = self._pick(class_name)
        self.class_name = self.cls.name.value
        self.init = self._method("__init__")
        self.forward = self._method("forward")

        self.layers: dict[str, LayerRef] = {}
        if self.init is not None:
            self._collect_layers()
        self.calls: dict[str, list[cst.Call]] = {}
        if self.forward is not None:
            pattern = m.Call(func=m.Attribute(value=m.Name("self")))
            for call in m.findall(self.forward, pattern):
                self.calls.setdefault(call.func.attr.value, []).append(call)

    # -- helpers

    def line(self, node: cst.CSTNode) -> int:
        return self.pos[node].start.line

    def end_line(self, node: cst.CSTNode) -> int:
        return self.pos[node].end.line

    def qualify(self, node: cst.CSTNode) -> str:
        d = dotted(node)
        if d is None:
            return ""
        head, _, rest = d.partition(".")
        base = self.alias.get(head)
        if base is None:
            return d
        return base + ("." + rest if rest else "")

    def text(self, node: cst.CSTNode) -> str:
        return self.module.code_for_node(node)

    def _module_classes(self) -> list[cst.ClassDef]:
        classes = [c for c in self.module.body if isinstance(c, cst.ClassDef)]
        found: list[cst.ClassDef] = []
        names: set[str] = set()
        changed = True
        while changed:
            changed = False
            for c in classes:
                if c in found:
                    continue
                for base in c.bases:
                    q = self.qualify(base.value)
                    if q == "torch.nn.Module" or q in names:
                        found.append(c)
                        names.add(c.name.value)
                        changed = True
                        break
        return [c for c in classes if c in found]

    def _pick(self, class_name: str | None) -> cst.ClassDef:
        if class_name:
            for c in self.classes:
                if c.name.value == class_name:
                    return c
            have = ", ".join(c.name.value for c in self.classes)
            raise WorkbenchError(f"no nn.Module class named {class_name!r} (found: {have})")
        used: set[str] = set()
        for c in self.classes:
            for call in m.findall(c, m.Call()):
                d = dotted(call.func)
                if d:
                    used.add(d.rsplit(".", 1)[-1])
        tops = [c for c in self.classes if c.name.value not in used]
        return (tops or self.classes)[-1]

    def _method(self, name: str) -> cst.FunctionDef | None:
        for st in self.cls.body.body:
            if isinstance(st, cst.FunctionDef) and st.name.value == name:
                return st
        return None

    def _collect_layers(self) -> None:
        for stmt in simple_statements(self.init.body):
            for small in stmt.body:
                if isinstance(small, cst.Assign) and len(small.targets) == 1:
                    target, value = small.targets[0].target, small.value
                elif isinstance(small, cst.AnnAssign) and small.value is not None:
                    target, value = small.target, small.value
                else:
                    continue
                if not (isinstance(target, cst.Attribute) and isinstance(target.value, cst.Name)
                        and target.value.value == "self" and isinstance(value, cst.Call)):
                    continue
                attr = target.attr.value
                ref = LayerRef(attr, attr, value, stmt, self.qualify(value.func))
                self.layers[attr] = ref
                for i, item in enumerate(ref.items or []):
                    if isinstance(item.value, cst.Call):
                        path = f"{attr}.{i}"
                        self.layers[path] = LayerRef(path, attr, item.value, stmt,
                                                     self.qualify(item.value.func),
                                                     container=value, item=item)

    # -- public

    def layer(self, path: str) -> LayerRef:
        ref = self.layers.get(path)
        if ref is None:
            have = ", ".join(self.layers) or "none"
            raise WorkbenchError(f"no layer {path!r} in {self.class_name} (layers: {have})")
        return ref

    def bind(self, ref: LayerRef) -> dict[str, cst.Arg]:
        """Constructor parameter name -> the Arg node that sets it (only those present)."""
        if not ref.known:
            raise WorkbenchError(f"{ref.path} is a {ref.type}, which is not a torch.nn layer; "
                                 "edit it in code")
        params = nn_params(nn_type(ref.qualname))
        positional = [p for p in params if p.kind != inspect.Parameter.KEYWORD_ONLY]
        names = {p.name for p in params}
        out: dict[str, cst.Arg] = {}
        i = 0
        for a in ref.call.args:
            if a.star:
                raise WorkbenchError(f"{ref.path} uses *args/**kwargs; edit it in code")
            if a.keyword is None:
                if i >= len(positional):
                    raise WorkbenchError(f"{ref.path} has more positional arguments than {ref.type} takes")
                out[positional[i].name] = a
                i += 1
            elif a.keyword.value in names:
                out[a.keyword.value] = a
        return out

    def input_shape(self) -> tuple[int, ...] | None:
        """From `def forward(self, x):  # x: [1, 28, 28]`, or a module-level INPUT_SHAPE."""
        if self.forward is not None:
            comment = self.forward.body.header.comment
            if comment is not None:
                hit = INPUT_COMMENT.search(comment.value)
                if hit:
                    return tuple(int(v) for v in hit.group(1).replace(" ", "").split(",") if v)
        for st in self.module.body:
            if not isinstance(st, cst.SimpleStatementLine):
                continue
            for small in st.body:
                if (isinstance(small, cst.Assign) and len(small.targets) == 1
                        and isinstance(small.targets[0].target, cst.Name)
                        and small.targets[0].target.value == "INPUT_SHAPE"
                        and isinstance(small.value, (cst.Tuple, cst.List))):
                    try:
                        return tuple(int(e.value.value, 0) for e in small.value.elements)
                    except (AttributeError, ValueError):
                        return None
        return None

    def input_dtype(self) -> str | None:
        """The input's dtype name, for inputs that are not float (e.g. token ids).

        From `def forward(self, x):  # x: [16] long`, or a module-level `INPUT_DTYPE = "long"`.
        None means the default (float32).
        """
        if self.forward is not None:
            comment = self.forward.body.header.comment
            if comment is not None:
                hit = INPUT_DTYPE_COMMENT.search(comment.value)
                if hit:
                    return hit.group(1)
        for st in self.module.body:
            if not isinstance(st, cst.SimpleStatementLine):
                continue
            for small in st.body:
                if (isinstance(small, cst.Assign) and len(small.targets) == 1
                        and isinstance(small.targets[0].target, cst.Name)
                        and small.targets[0].target.value == "INPUT_DTYPE"
                        and isinstance(small.value, cst.SimpleString)):
                    return small.value.evaluated_value
        return None

    def forward_lines(self) -> list[cst.SimpleStatementLine]:
        return list(simple_statements(self.forward.body)) if self.forward is not None else []

    # -- what gets executed

    def skipped(self) -> list[dict]:
        """Top-level statements that are NOT run when the workbench builds the model.

        Building a model only needs definitions: imports, classes, functions, and the
        assignments they use. Everything else at the top level (a training loop, plotting,
        `model = Net()`, a dataset download, notebook cells) is skipped, so clicking around
        in the GUI never starts a training run by accident. `if __name__ == "__main__":`
        blocks are skipped too. Returns [{"line", "end_line", "code"}], first line of each.
        """
        if hasattr(self, "_skipped"):
            return self._skipped
        body = list(self.module.body)
        keep = [_definition_like(st) for st in body]
        # Assignments that call something run only if a kept definition needs their name.
        needed: set[str] = set()
        for st, k in zip(body, keep):
            if k is True:
                needed |= _names_used(st)
        changed = True
        while changed:
            changed = False
            for i, st in enumerate(body):
                if keep[i] == "if-needed" and _names_assigned(st) & needed:
                    keep[i] = True
                    needed |= _names_used(st)
                    changed = True
        out = []
        for st, k in zip(body, keep):
            if k is not True:
                start, end = self.pos[st].start.line, self.pos[st].end.line
                if self.pos[st].end.column == 0 and end > start:
                    end -= 1
                out.append({"line": start, "end_line": end, "code": self.lines[start - 1].strip()})
        self._skipped = out
        return out

    def runnable(self, text: str | None = None) -> str:
        """`text` (default: the code; may be an instrumented copy with the same lines) with the
        skipped top-level statements blanked out. Line numbers stay the same."""
        text = self.code if text is None else text
        drop = set()
        for s in self.skipped():
            drop.update(range(s["line"], s["end_line"] + 1))
        if not drop:
            return text
        lines = text.splitlines(keepends=True)
        for n in drop:
            if n <= len(lines):
                ln = lines[n - 1]
                lines[n - 1] = ln[len(ln.rstrip("\r\n")):]  # keep only the line ending
        return "".join(lines)


_KEEP_ALWAYS = {"INPUT_SHAPE", "INPUT_DTYPE", "__all__"}


def _definition_like(st) -> bool | str:
    """True: always run. "if-needed": an assignment that calls something. False: skip."""
    if isinstance(st, (cst.ClassDef, cst.FunctionDef)):
        return True
    if isinstance(st, cst.If):
        test = st.test
        if (isinstance(test, cst.Comparison) and isinstance(test.left, cst.Name)
                and test.left.value == "__name__"):
            return False  # if __name__ == "__main__":
        return _all_definitions(st)
    if isinstance(st, cst.Try):
        return _all_definitions(st)  # try: import x / except ImportError: x = None
    if isinstance(st, cst.SimpleStatementLine):
        verdicts = [_small_kind(s) for s in st.body]
        if all(v is True for v in verdicts):
            return True
        if all(v in (True, "if-needed") for v in verdicts):
            return "if-needed"
        return False
    return False  # for / while / with / match at the top level


def _small_kind(s) -> bool | str:
    if isinstance(s, (cst.Import, cst.ImportFrom, cst.Pass)):
        return True
    if isinstance(s, cst.Expr):  # a docstring is fine; a call is not
        return isinstance(s.value, (cst.SimpleString, cst.ConcatenatedString))
    if isinstance(s, (cst.Assign, cst.AnnAssign, cst.AugAssign)):
        value = s.value
        if value is None:
            return True
        targets = _names_assigned_small(s)
        if targets & _KEEP_ALWAYS:
            return True
        return "if-needed" if m.findall(value, m.Call() | m.Await() | m.Lambda()) else True
    return False


def _all_definitions(st) -> bool:
    for child in _child_blocks(st):
        for inner in child.body:
            k = _definition_like(inner)
            if k is False:
                return False
    return True


def _names_assigned_small(s) -> set[str]:
    targets = []
    if isinstance(s, cst.Assign):
        targets = [t.target for t in s.targets]
    elif isinstance(s, (cst.AnnAssign, cst.AugAssign)):
        targets = [s.target]
    out = set()
    for t in targets:
        out |= {n.value for n in m.findall(t, m.Name())}
    return out


def _names_assigned(st) -> set[str]:
    out = set()
    if isinstance(st, cst.SimpleStatementLine):
        for s in st.body:
            out |= _names_assigned_small(s)
    return out


def _names_used(st) -> set[str]:
    return {n.value for n in m.findall(st, m.Name())}
