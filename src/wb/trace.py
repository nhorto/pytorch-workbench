"""Run a model file on PyTorch's meta device to learn every shape.

The meta device tracks shapes and dtypes without allocating memory or doing math,
so this is fast even for big models. The model's forward() is run with a few
recording calls added to the end of each line (on the same line, so tracebacks
still point at the user's real line numbers).

In tolerant mode, a layer whose input size no longer matches (e.g. fc1 after
conv2 got more channels) is resized in memory so the trace can finish. Each such
resize is reported as a "fix"; the edit layer turns fixes into code (the ripple).
"""
from __future__ import annotations

import contextlib
import math
import os
import sys
import traceback
from dataclasses import dataclass, field
from functools import partial

import libcst as cst
import torch
import torch.nn as nn

from .source import Parsed, WorkbenchError

Shape = list  # list[int] without the batch dim, or a list of shapes for tuples


def shape_of(v):
    if isinstance(v, torch.Tensor):
        return list(v.shape[1:]) if v.dim() >= 1 else []
    if isinstance(v, (tuple, list)):
        return [shape_of(x) for x in v]
    return None


def is_dims(s) -> bool:
    return isinstance(s, list) and all(isinstance(d, int) for d in s)


@dataclass
class Fix:
    path: str
    param: str
    old: int
    new: int


@dataclass
class TraceResult:
    input_shape: list[int]
    output_shape: Shape | None = None
    line_shapes: dict[int, Shape] = field(default_factory=dict)
    modules: dict[str, dict] = field(default_factory=dict)  # path -> type/in/out/params
    order: list[str] = field(default_factory=list)          # module paths in call order
    events: list[Shape] = field(default_factory=list)       # every shape seen, in order
    first_event: dict[str, int] = field(default_factory=dict)
    fixes: list[Fix] = field(default_factory=list)
    error: dict | None = None                               # {"line", "message"}
    total_params: int = 0
    inputs: list[dict] = field(default_factory=list)        # [{name, shape, dtype}] per forward() input

    def shapes_before(self, path: str) -> list[list[int]]:
        """Plain shapes seen before `path` first ran, oldest first."""
        end = self.first_event.get(path, len(self.events))
        return [s for s in self.events[:end] if is_dims(s)]

    def to_dict(self) -> dict:
        return {
            "input_shape": self.input_shape,
            "inputs": self.inputs,
            "output_shape": self.output_shape,
            "line_shapes": {str(k): v for k, v in sorted(self.line_shapes.items())},
            "modules": self.modules,
            "order": self.order,
            "fixes": [f.__dict__ for f in self.fixes],
            "error": self.error,
            "total_params": self.total_params,
        }


# --------------------------------------------------------------------------- instrument


class _Instrument(cst.CSTTransformer):
    """Append `__wb_rec__(line, x)` to each assignment in forward(), on the same line."""

    def __init__(self, parsed: Parsed):
        self.p = parsed
        self.active = False
        self.depth = 0

    def visit_FunctionDef(self, node):
        if node is self.p.forward:
            self.active, self.depth = True, 0
        elif self.active:
            self.depth += 1

    def leave_FunctionDef(self, original, updated):
        if original is self.p.forward:
            self.active = False
        elif self.active:
            self.depth -= 1
        return updated

    def leave_SimpleStatementLine(self, original, updated):
        if not self.active or self.depth:
            return updated
        line = self.p.line(original)
        body = list(updated.body)
        last = body[-1]
        if isinstance(last, cst.Return) and last.value is not None:
            value = last.value
            if isinstance(value, cst.Tuple) and not value.lpar:  # `return a, b` is one argument
                value = value.with_changes(lpar=[cst.LeftParen()], rpar=[cst.RightParen()])
            wrapped = cst.Call(cst.Name("__wb_ret__"),
                               [cst.Arg(cst.Integer(str(line))), cst.Arg(value)])
            body[-1] = last.with_changes(value=wrapped)
            return updated.with_changes(body=body)
        names = assigned_names(updated)
        if not names:
            return updated
        args = [cst.Arg(cst.Integer(str(line)))] + [cst.Arg(cst.Name(n)) for n in names]
        body.append(cst.Expr(cst.Call(cst.Name("__wb_rec__"), args)))
        return updated.with_changes(body=body)


def assigned_names(stmt: cst.SimpleStatementLine) -> list[str]:
    """Names assigned on one line, in the order `__wb_rec__(line, ...)` receives their values."""
    names: list[str] = []
    for small in stmt.body:
        if isinstance(small, cst.Assign):
            for t in small.targets:
                names += _target_names(t.target)
        elif isinstance(small, (cst.AugAssign, cst.AnnAssign)):
            names += _target_names(small.target)
    return names


def _target_names(t) -> list[str]:
    if isinstance(t, cst.Name):
        return [t.value]
    if isinstance(t, (cst.Tuple, cst.List)):
        out = []
        for e in t.elements:
            out += _target_names(e.value)
        return out
    return []


# --------------------------------------------------------------------------- tolerant resize


def _adapt(mod: nn.Module, x) -> tuple[str, int, int] | None:
    """Resize a layer whose input size disagrees with x. Returns (param, old, new)."""
    if not isinstance(x, torch.Tensor) or x.dim() == 0:
        return None
    dev = x.device
    if isinstance(mod, nn.Linear):
        need = x.shape[-1]
        if mod.in_features != need:
            old, mod.in_features = mod.in_features, need
            mod.weight = nn.Parameter(torch.empty(mod.out_features, need, device=dev))
            return "in_features", old, need
    elif isinstance(mod, nn.modules.conv._ConvNd):
        nd = len(mod.kernel_size)
        if x.dim() < nd + 1 or mod.groups != 1:
            return None
        need = x.shape[-(nd + 1)]
        if mod.in_channels != need:
            old, mod.in_channels = mod.in_channels, need
            if mod.transposed:
                shape = (need, mod.out_channels, *mod.kernel_size)
            else:
                shape = (mod.out_channels, need, *mod.kernel_size)
            mod.weight = nn.Parameter(torch.empty(shape, device=dev))
            return "in_channels", old, need
    elif isinstance(mod, nn.modules.batchnorm._BatchNorm):
        if x.dim() < 2:
            return None
        need = x.shape[1]
        if mod.num_features != need:
            old, mod.num_features = mod.num_features, need
            if mod.affine:
                mod.weight = nn.Parameter(torch.empty(need, device=dev))
                mod.bias = nn.Parameter(torch.empty(need, device=dev))
            if mod.track_running_stats:
                mod.running_mean = torch.zeros(need, device=dev)
                mod.running_var = torch.ones(need, device=dev)
            return "num_features", old, need
    elif isinstance(mod, nn.GroupNorm):
        if x.dim() < 2:
            return None
        need = x.shape[1]
        if mod.num_channels != need and need % mod.num_groups == 0:
            old, mod.num_channels = mod.num_channels, need
            if mod.affine:
                mod.weight = nn.Parameter(torch.empty(need, device=dev))
                mod.bias = nn.Parameter(torch.empty(need, device=dev))
            return "num_channels", old, need
    elif isinstance(mod, nn.LayerNorm):
        if len(mod.normalized_shape) == 1 and mod.normalized_shape[0] != x.shape[-1]:
            need = x.shape[-1]
            old, mod.normalized_shape = mod.normalized_shape[0], (need,)
            if mod.weight is not None:
                mod.weight = nn.Parameter(torch.empty(need, device=dev))
            if mod.bias is not None:
                mod.bias = nn.Parameter(torch.empty(need, device=dev))
            return "normalized_shape", old, need
    return None


# --------------------------------------------------------------------------- run


@dataclass
class ModelInput:
    """One tensor that forward() is called with (shape without the batch dim)."""
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    keyword: bool = False  # passed as name=tensor (after a skipped optional argument, or keyword-only)

    def to_dict(self) -> dict:
        return {"name": self.name, "shape": list(self.shape), "dtype": dtype_name(self.dtype)}


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


def to_dtype(name) -> torch.dtype:
    """A torch dtype from a name ("long", "bool", "torch.float16"); None means float32."""
    if isinstance(name, torch.dtype):
        return name
    if not name:
        return torch.float32
    found = getattr(torch, str(name).removeprefix("torch."), None)
    if not isinstance(found, torch.dtype):
        raise WorkbenchError(f"unknown input dtype {name!r} (use a torch dtype name like long, int, float, bool)")
    return found


def resolve_inputs(parsed: Parsed, input_shape=None) -> list[ModelInput]:
    """Every input forward() is run with, in argument order (see Parsed.input_spec).

    `input_shape` overrides the file: a shape for the first input, or several inputs by name
    (wb.inputs). Optional arguments without a shape are left to their defaults; the inputs
    after such a gap are passed by keyword.
    """
    spec = {a.name: e for a, e in parsed.input_spec(input_shape)}
    out: list[ModelInput] = []
    gap = False
    for a in parsed.forward_args():
        e = spec.get(a.name)
        if e is None:  # an optional argument left to its default
            gap = gap or a.kind != "keyword"
            continue
        if gap and a.kind == "posonly":
            raise WorkbenchError(f"forward() argument {a.name!r} is positional-only and comes after an "
                                 "optional argument without a shape; give that one a shape too")
        out.append(ModelInput(a.name, tuple(e.shape), to_dtype(e.dtype), a.kind == "keyword" or gap))
    return out


def call_args(inputs: list[ModelInput], make) -> tuple[list, dict]:
    """(args, kwargs) for forward(), with make(input) building each tensor."""
    args, kwargs = [], {}
    for i in inputs:
        if i.keyword:
            kwargs[i.name] = make(i)
        else:
            args.append(make(i))
    return args, kwargs


def resolve_input_shape(parsed: Parsed, input_shape=None) -> tuple[int, ...]:
    """The first input's shape without batch: the argument, else the forward() comment / INPUT_SHAPE."""
    inputs = resolve_inputs(parsed, input_shape)
    if not inputs:
        raise WorkbenchError("forward() takes no input")
    return inputs[0].shape


def resolve_input_dtype(parsed: Parsed, dtype=None) -> torch.dtype:
    """The first input's dtype: the argument, else `# x: [16] long` / INPUT_DTYPE, else float32.

    Names are torch dtype names: "long" (int64, e.g. token ids for nn.Embedding), "int",
    "float", "half", "bool", ...
    """
    return to_dtype(dtype or parsed.input_dtype())


def error_info(exc: BaseException, filename: str) -> dict:
    """{"line", "message"} for an exception, with the deepest line inside the user's file."""
    filename = os.path.abspath(filename)
    line = None
    for fr in traceback.extract_tb(exc.__traceback__):
        if os.path.abspath(fr.filename) == filename:
            line = fr.lineno
    msg = f"{type(exc).__name__}: {str(exc).strip().splitlines()[0] if str(exc).strip() else ''}"
    return {"line": line, "message": msg}


def build_model(parsed: Parsed, filename: str, rec, ret, device: str | None = None) -> nn.Module:
    """Run the user's file with forward() instrumented and instantiate the model class.

    `rec(line, *values)` is called after each assignment in forward() and `ret(line, value)`
    wraps each returned value. The file runs with `__name__` set to "__wb_model__" and its
    folder on sys.path (so sibling imports work). Exceptions from the user's code propagate.
    """
    filename = os.path.abspath(filename)
    # only definitions run: top-level training loops, plots, downloads etc. are blanked out
    instrumented = parsed.runnable(parsed.module.visit(_Instrument(parsed)).code)
    ns = {"__name__": "__wb_model__", "__file__": filename, "__wb_rec__": rec, "__wb_ret__": ret}
    folder = os.path.dirname(filename)
    sys.path.insert(0, folder)
    try:
        exec(compile(instrumented, filename, "exec"), ns)
        with torch.device(device) if device else contextlib.nullcontext():
            return ns[parsed.class_name]()
    finally:
        sys.path.remove(folder)


def trace(parsed: Parsed, input_shape=None, filename: str = "model.py",
          tolerant: bool = True) -> TraceResult:
    inputs = resolve_inputs(parsed, input_shape)
    res = TraceResult(input_shape=list(inputs[0].shape) if inputs else [],
                      inputs=[i.to_dict() for i in inputs])
    filename = os.path.abspath(filename)

    def rec(line, *vals):
        s = shape_of(vals[0]) if len(vals) == 1 else [shape_of(v) for v in vals]
        res.line_shapes.setdefault(line, s)
        res.events.append(s)

    def ret(line, val):
        rec(line, val)
        return val

    def fail(exc: BaseException):
        res.error = error_info(exc, filename)
        return res

    try:
        model = build_model(parsed, filename, rec, ret, device="meta")
    except Exception as exc:  # the user's code failed to build
        return fail(exc)

    model.eval()

    def pre(path, mod, args):
        if path not in res.first_event:
            res.first_event[path] = len(res.events)
            res.order.append(path)
        x = args[0] if args else None
        info = res.modules.setdefault(path, {"type": type(mod).__name__})
        info.setdefault("in", shape_of(x))
        if tolerant and not info.get("fixed"):
            fix = _adapt(mod, x)
            if fix:
                info["fixed"] = True
                res.fixes.append(Fix(path, *fix))

    def post(path, mod, args, out):
        s = shape_of(out)
        res.modules[path].setdefault("out", s)
        res.events.append(s)

    for path, mod in model.named_modules():
        if path:
            mod.register_forward_pre_hook(partial(pre, path))
            mod.register_forward_hook(partial(post, path))

    try:
        with torch.no_grad():
            args, kwargs = call_args(
                inputs, lambda i: torch.empty((1, *i.shape), device="meta", dtype=i.dtype))
            out = model(*args, **kwargs)
        res.output_shape = shape_of(out)
    except Exception as exc:
        fail(exc)

    for path, mod in model.named_modules():
        if path:
            info = res.modules.setdefault(path, {"type": type(mod).__name__})
            info["params"] = sum(p.numel() for p in mod.parameters())
    res.total_params = sum(p.numel() for p in model.parameters())
    return res


def product(xs) -> int:
    return math.prod(xs)
