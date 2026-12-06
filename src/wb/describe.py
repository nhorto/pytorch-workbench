"""Describe a model file: layers, arguments, shapes, parameter counts, line numbers.

This is the read side that every front end draws from (3D stage, layer list,
editor shape hints). The output is plain JSON-able data.
"""
from __future__ import annotations

import inspect

from .graph import FORMAT as GRAPH_FORMAT, graph_of
from .source import Parsed, WorkbenchError, nn_params
from .trace import trace


def describe(code: str, class_name: str | None = None, input_shape=None,
             filename: str = "model.py") -> dict:
    p = Parsed(code, class_name)
    # Tolerant: a size mismatch is reported in plain words, and shapes after it still show.
    t = trace(p, input_shape, filename, tolerant=True)
    mismatches = []
    for fx in t.fixes:
        calls = p.calls.get(fx.path.split(".")[0], [])
        mismatches.append({
            "path": fx.path, "param": fx.param, "written": fx.old, "needed": fx.new,
            "line": p.line(calls[0]) if calls else None,
            "message": f"{fx.path}.{fx.param} is {fx.old} but its input has {fx.new}",
        })
    error = t.error or (mismatches[0] if mismatches else None)

    layers = []
    for path, ref in p.layers.items():
        info = t.modules.get(path, {})
        args = []
        if ref.known:
            try:
                args = [{"name": n, "code": p.text(a.value), "keyword": a.keyword is not None}
                        for n, a in p.bind(ref).items()]
            except WorkbenchError:
                pass
        signature = []
        if ref.known and ref.items is None:
            try:  # every constructor parameter, for editor completion of `wb set layer.<param>`
                signature = [{"name": q.name,
                              "default": None if q.default is inspect.Parameter.empty else repr(q.default)}
                             for q in nn_params(ref.type)]
            except (AttributeError, TypeError, ValueError):
                pass
        layers.append({
            "path": path,
            "type": ref.type,
            "qualname": ref.qualname,
            "known": ref.known,
            "container": ref.items is not None,
            "code": p.text(ref.call),
            "line": p.line(ref.call),
            "end_line": p.end_line(ref.call),
            "args": args,
            "signature": signature,
            "calls": [p.line(c) for c in p.calls.get(path, [])],
            "in": info.get("in"),
            "out": info.get("out"),
            "params": info.get("params"),
        })

    forward = []
    for st in p.forward_lines():
        line = p.line(st)
        raw = p.lines[line - 1]
        c = st.trailing_whitespace.comment
        text = raw[: raw.rfind(c.value)] if c is not None and c.value in raw else raw
        forward.append({"line": line, "code": text.strip(), "shape": t.line_shapes.get(line)})

    try:  # the dataflow graph (graph.py); never let it break the rest of describe()
        graph = graph_of(p, input_shape, filename)
    except Exception as exc:
        graph = {"format": GRAPH_FORMAT, "nodes": [], "edges": [], "groups": [],
                 "error": {"line": None, "message": f"{type(exc).__name__}: {exc}"}}

    return {
        "class": p.class_name,
        "class_line": p.line(p.cls.name),
        "classes": [c.name.value for c in p.classes],
        "input_shape": t.input_shape,  # the first input's, for single-input clients
        "inputs": t.inputs,            # every forward() input: [{name, shape, dtype}]
        "output_shape": t.output_shape,
        "total_params": t.total_params,
        "layers": layers,
        "forward": forward,
        "mismatches": mismatches,
        "skipped": p.skipped(),  # top-level code that is not run when building the model
        "error": error and {"line": error["line"], "message": error["message"]},
        "graph": graph,
    }
