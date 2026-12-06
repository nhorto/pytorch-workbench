"""Input specs: what the model's forward() takes, by name, shape (no batch dim) and dtype.

This module only handles text and plain data (no torch, no LibCST), so the command line
can parse `--input` without importing either.

An input override (the `input_shape=` argument everywhere, `--input` on the command line,
`input` in a server request) can be:

- a shape, `(1, 28, 28)`: the first forward() argument, as before;
- a string in the `--input` syntax: entries `[NAME=]DIMS[:DTYPE]`, separated by `;` or by
  spaces before a `NAME=`, e.g. `1,28,28`, `x=16:long`, `img=3,32,32 meta=10`;
- a dict `{name: spec}` where spec is a shape, a `"DIMS[:DTYPE]"` string or
  `{"shape": [...], "dtype": "long"}`;
- a list of entries: shapes (filling arguments in order), `"[NAME=]DIMS[:DTYPE]"` strings or
  `{"name"?, "shape"?, "dtype"?}` dicts.

Entries without a name fill the forward() arguments that no entry names, in order.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .errors import WorkbenchError

_SPLIT = re.compile(r"\s*;\s*|\s+(?=[A-Za-z_]\w*\s*=)")
_NAME = re.compile(r"^[A-Za-z_]\w*$")
SYNTAX = "1,28,28, x=16:long or img=3,32,32 meta=10"


@dataclass(frozen=True)
class Entry:
    """One input given by the user or the file: a name (None: next unnamed argument),
    a shape without batch (None: not given) and a dtype name (None: not given)."""
    name: str | None = None
    shape: tuple[int, ...] | None = None
    dtype: str | None = None


def _dims(text: str, what: str) -> tuple[int, ...]:
    body = text.strip()
    if body.startswith("[") and body.endswith("]"):
        body = body[1:-1]
    try:
        return tuple(int(v) for v in body.split(",") if v.strip())
    except ValueError:
        raise WorkbenchError(f"{what} should look like {SYNTAX} (got {text!r})") from None


def parse_entry(text: str, what: str = "--input") -> Entry:
    """`img=3,32,32:float` -> Entry("img", (3, 32, 32), "float"); name and dtype are optional."""
    raw = text.strip()
    name = None
    if "=" in raw:
        name, _, raw = raw.partition("=")
        name = name.strip()
        if not _NAME.match(name):
            raise WorkbenchError(f"{what}: {name!r} is not an argument name (got {text!r})")
    dims, colon, dtype = raw.partition(":")
    dtype = dtype.strip() or None
    if colon and (dtype is None or not _NAME.match(dtype)):
        raise WorkbenchError(f"{what}: the dtype after ':' should be a name like long or bool (got {text!r})")
    if not dims.strip() and not dtype:
        raise WorkbenchError(f"{what} should look like {SYNTAX} (got {text!r})")
    shape = _dims(dims, what) if dims.strip() else None
    return Entry(name, shape, dtype)


def parse(text: str | list[str] | tuple[str, ...] | None, what: str = "--input") -> list[Entry]:
    """Entries from one or several `--input` strings."""
    if text is None:
        return []
    texts = [text] if isinstance(text, str) else list(text)
    out: list[Entry] = []
    for t in texts:
        for part in _SPLIT.split(t.strip()):
            if part.strip():
                out.append(parse_entry(part, what))
    return out


def _is_shape(v) -> bool:
    return isinstance(v, (list, tuple)) and all(isinstance(d, int) and not isinstance(d, bool) for d in v)


def _spec(name: str | None, v, what: str) -> Entry:
    """One entry from a dict/list value: a shape, a "DIMS[:DTYPE]" string or a {shape, dtype} dict."""
    if _is_shape(v):
        return Entry(name, tuple(v), None)
    if isinstance(v, str):
        e = parse_entry(v, what)
        if name is not None and e.name not in (None, name):
            raise WorkbenchError(f"{what}: {v!r} is given for {name!r}")
        return Entry(name if name is not None else e.name, e.shape, e.dtype)
    if isinstance(v, dict):
        extra = set(v) - {"name", "shape", "dtype"}
        if extra:
            raise WorkbenchError(f"{what}: unknown key(s) {', '.join(sorted(extra))} "
                                 "(an input is {name, shape, dtype})")
        shape = v.get("shape")
        if shape is not None and not _is_shape(shape):
            raise WorkbenchError(f"{what}: shape should be a list of integers (got {shape!r})")
        dtype = v.get("dtype")
        if dtype is not None and (not isinstance(dtype, str) or not _NAME.match(dtype.removeprefix("torch."))):
            raise WorkbenchError(f"{what}: dtype should be a name like long or bool (got {dtype!r})")
        nm = v.get("name", name)
        if nm is not None and (not isinstance(nm, str) or not _NAME.match(nm)):
            raise WorkbenchError(f"{what}: {nm!r} is not an argument name")
        return Entry(nm, tuple(shape) if shape is not None else None, dtype)
    raise WorkbenchError(f"{what} should look like {SYNTAX} (got {v!r})")


def normalize(obj, what: str = "--input") -> list[Entry]:
    """Any accepted override form (see the module docstring) as a list of entries."""
    if obj is None:
        return []
    if isinstance(obj, Entry):
        return [obj]
    if isinstance(obj, str):
        return parse(obj, what)
    if _is_shape(obj):
        return [Entry(None, tuple(obj), None)] if len(obj) else []
    if isinstance(obj, dict):
        return [_spec(str(k), v, what) for k, v in obj.items()]
    if isinstance(obj, (list, tuple)):
        out = []
        for v in obj:
            if isinstance(v, Entry):
                out.append(v)
            elif isinstance(v, str):
                out += parse(v, what)
            else:
                out.append(_spec(None, v, what))
        return out
    raise WorkbenchError(f"{what} should look like {SYNTAX} (got {obj!r})")


def to_json(entries: list[Entry]) -> list[dict]:
    return [{"name": e.name, "shape": list(e.shape) if e.shape is not None else None, "dtype": e.dtype}
            for e in entries]


def format_entries(entries: list[Entry]) -> str:
    """Entries back in the `--input` syntax, e.g. "img=3,32,32; meta=10:long"."""
    parts = []
    for e in entries:
        s = ",".join(map(str, e.shape)) if e.shape else ("[]" if e.shape == () else "")
        if e.dtype:
            s += f":{e.dtype}"
        parts.append(f"{e.name}={s}" if e.name else s)
    return "; ".join(parts)


def cli_value(text) -> tuple[int, ...] | list[dict] | None:
    """What `--input` (given once or several times) becomes in the options: a plain shape
    tuple for the classic single `--input 1,28,28` (so old callers see what they always saw),
    otherwise a JSON-able list of {name, shape, dtype}."""
    entries = parse(text)
    if not entries:
        return None
    if len(entries) == 1 and entries[0].name is None and entries[0].dtype is None:
        return entries[0].shape
    return to_json(entries)


# --------------------------------------------------------------------------- assigning


@dataclass(frozen=True)
class Arg:
    """One forward() argument after `self`."""
    name: str
    required: bool
    kind: str  # "positional" | "posonly" | "keyword" (keyword-only)


def assign(entries: list[Entry], args: list[Arg], what: str, strict: bool = True,
           unnamed_to_required: bool = False) -> dict[str, Entry]:
    """Map entries to argument names. Named entries go to that argument; unnamed ones fill the
    arguments no entry names, in order (only required ones if `unnamed_to_required`).

    strict: an unknown name or too many unnamed entries is an error; else they are ignored.
    """
    names = [a.name for a in args]
    out: dict[str, Entry] = {}
    for e in entries:
        if e.name is None:
            continue
        if e.name not in names:
            if strict:
                raise WorkbenchError(f"{what} names {e.name!r}, but forward() takes "
                                     f"{', '.join(names) or 'no arguments'}")
            continue
        out[e.name] = _merge(out.get(e.name), e)
    free = [a.name for a in args if a.name not in out and (a.required or not unnamed_to_required)]
    unnamed = [e for e in entries if e.name is None]
    if len(unnamed) > len(free) and strict:
        raise WorkbenchError(f"{what} gives {len(unnamed)} unnamed input(s) but forward() has "
                             f"{len(free)} argument(s) left to fill ({', '.join(free) or 'none'}); "
                             "name them, e.g. img=3,32,32")
    for name, e in zip(free, unnamed):
        out[name] = Entry(name, e.shape, e.dtype)
    return out


def _merge(low: Entry | None, high: Entry) -> Entry:
    if low is None:
        return high
    return Entry(high.name or low.name, high.shape if high.shape is not None else low.shape,
                 high.dtype if high.dtype is not None else low.dtype)


def combine(layers: list[dict[str, Entry]]) -> dict[str, Entry]:
    """Field-wise merge of assigned entries, lowest priority first."""
    out: dict[str, Entry] = {}
    for layer in layers:
        for name, e in layer.items():
            out[name] = _merge(out.get(name), e)
    return out
