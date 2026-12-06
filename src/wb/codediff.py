"""What changed in the model code between two runs, in layer words.

    code_changes(old, new)["summary"]  ->  "conv2.out_channels 32→64, fc1.in_features 32 * 6 * 6→64 * 6 * 6"

Both versions are read with describe() (step 1). Layers are matched by path; for each
layer the constructor arguments are compared by parameter name, so `nn.Conv2d(16, 32, 3)`
and `nn.Conv2d(16, out_channels=32, kernel_size=3)` count as the same. When the code
changed but no layer did (a forward() edit, a comment), the summary falls back to a line
count, and the unified diff is always included.
"""
from __future__ import annotations

import contextlib
import difflib
import io


def _layers(code: str) -> tuple[dict | None, str]:
    """path -> {"type", "args": {name: code}}, plus the input shape and forward lines, or None."""
    try:
        from .describe import describe

        with contextlib.redirect_stdout(io.StringIO()):
            d = describe(code)
        return d, "describe"
    except Exception:
        pass
    try:  # no input shape, or the model fails to build: the parse alone still knows the layers
        from .source import Parsed
        p = Parsed(code)
        layers = []
        for path, ref in p.layers.items():
            args = []
            if ref.known:
                try:
                    args = [{"name": n, "code": p.text(a.value)} for n, a in p.bind(ref).items()]
                except Exception:
                    args = []
            layers.append({"path": path, "type": ref.type, "args": args, "code": p.text(ref.call)})
        fwd = [{"code": p.lines[p.line(st) - 1].strip()} for st in p.forward_lines()]
        return {"class": p.class_name, "input_shape": list(p.input_shape() or []) or None,
                "layers": layers, "forward": fwd}, "parse"
    except Exception:
        return None, "lines"


def _compact(code: str) -> str:
    """`32 * 6 * 6` -> `32*6*6` for the one-line summary (the layer entries keep the exact code)."""
    return " ".join(code.split()).replace(" * ", "*").replace(" // ", "//").replace(" + ", "+")


def _fmt_shape(s) -> str:
    return "[" + ", ".join(map(str, s)) + "]" if s else "?"


def code_changes(old: str, new: str, a_name: str = "a", b_name: str = "b", *,
                 line_only: bool = False) -> dict:
    """Report a summary and unified diff, with layer changes unless line_only is set."""
    delta = difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                 f"{a_name}/model.py", f"{b_name}/model.py")
    diff = "".join(line if line.endswith(("\n", "\r")) else line + "\n\\ No newline at end of file\n"
                   for line in delta)
    added = sum(1 for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff.splitlines() if l.startswith("-") and not l.startswith("---"))
    same = old == new
    out = {"same": same, "layers": [], "lines": {"added": added, "removed": removed},
           "diff": diff, "summary": "same code" if same else f"+{added} −{removed} lines", "method": "lines"}
    if same or line_only:
        return out

    da, ma = _layers(old)
    db, mb = _layers(new)
    changes: list[dict] = []
    if da is not None and db is not None:
        out["method"] = "describe" if ma == mb == "describe" else "parse"
        if da.get("class") != db.get("class"):
            changes.append({"kind": "class", "old": da.get("class"), "new": db.get("class"),
                            "text": f"class {da.get('class')}→{db.get('class')}"})
        if da.get("input_shape") != db.get("input_shape") and da.get("input_shape") and db.get("input_shape"):
            changes.append({"kind": "input", "old": da["input_shape"], "new": db["input_shape"],
                            "text": f"input {_fmt_shape(da['input_shape'])}→{_fmt_shape(db['input_shape'])}"})
        la = {l["path"]: l for l in da["layers"]}
        lb = {l["path"]: l for l in db["layers"]}
        for path, l in la.items():
            if path not in lb:
                changes.append({"kind": "removed", "path": path, "type": l["type"], "text": f"−{path}"})
        for path, l in lb.items():
            if path not in la:
                changes.append({"kind": "added", "path": path, "type": l["type"],
                                "text": f"+{path} {l['type']}"})
                continue
            o = la[path]
            if o["type"] != l["type"]:
                changes.append({"kind": "type", "path": path, "old": o["type"], "new": l["type"],
                                "text": f"{path} {o['type']}→{l['type']}"})
                continue
            ao = {a["name"]: a["code"] for a in o["args"]}
            an = {a["name"]: a["code"] for a in l["args"]}
            if not ao and not an and o.get("code") != l.get("code"):
                changes.append({"kind": "code", "path": path, "old": o.get("code"), "new": l.get("code"),
                                "text": f"{path} changed"})
            for name in list(ao) + [n for n in an if n not in ao]:
                if ao.get(name) != an.get(name):
                    old_v, new_v = ao.get(name, "default"), an.get(name, "default")
                    changes.append({"kind": "arg", "path": path, "param": name, "old": old_v, "new": new_v,
                                    "text": f"{path}.{name} {_compact(old_v)}→{_compact(new_v)}"})
        fa = [f["code"] for f in da.get("forward", [])]
        fb = [f["code"] for f in db.get("forward", [])]
        if fa != fb:
            sm = difflib.SequenceMatcher(a=fa, b=fb)
            n = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal")
            changes.append({"kind": "forward", "lines": n,
                            "text": f"forward: {n} line{'s' if n != 1 else ''} changed"})
    out["layers"] = changes
    if changes:
        out["summary"] = ", ".join(c["text"] for c in changes)
    return out
