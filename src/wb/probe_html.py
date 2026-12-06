"""A single self-contained HTML page for a probe result: a quick visual check.

Feature maps are drawn with viridis on black as inline PNG data URIs (no scripts, no
network). Each tensor's maps share one colour scale (the tensor's kept min..max), so a
dead channel looks dark instead of being stretched. This is not the product UI.
"""
from __future__ import annotations

import base64
import html
import io

import numpy as np

from .probe import decode, step_label
from .probe_cli import sample_label

# matplotlib's viridis at 0, 0.1, ..., 1
_VIRIDIS = ["440154", "482475", "414487", "355f8d", "2a788e", "21918c",
            "22a884", "44bf70", "7ad151", "bddf26", "fde725"]


def _make_lut() -> np.ndarray:
    anchors = np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in _VIRIDIS], np.float64)
    pos = np.linspace(0, 1, len(anchors))
    x = np.linspace(0, 1, 256)
    return np.stack([np.interp(x, pos, anchors[:, c]) for c in range(3)], axis=1).round().astype(np.uint8)


LUT = _make_lut()


def viridis(v01: np.ndarray) -> np.ndarray:
    """Values in [0, 1] -> uint8 RGB."""
    return LUT[np.clip(np.rint(np.nan_to_num(v01) * 255), 0, 255).astype(np.uint8)]


def _png_uri(rgb: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb), "RGB").save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _mosaic(tiles: np.ndarray, cols: int, gap: int = 1) -> np.ndarray:
    """tiles [N, h, w, 3] -> one image, `cols` per row, black gaps."""
    n, h, w, _ = tiles.shape
    cols = max(1, min(cols, n))
    rows = -(-n // cols)
    out = np.zeros((rows * (h + gap) - gap, cols * (w + gap) - gap, 3), np.uint8)
    for i in range(n):
        r, c = divmod(i, cols)
        out[r * (h + gap):r * (h + gap) + h, c * (w + gap):c * (w + gap) + w] = tiles[i]
    return out


def _scaled(v: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)


def _img(rgb: np.ndarray, scale: int, alt: str, width: int | None = None, height: int | None = None) -> str:
    w = width or rgb.shape[1] * scale
    h = height or rgb.shape[0] * scale
    return f'<img src="{_png_uri(rgb)}" width="{w}" height="{h}" alt="{html.escape(alt)}">'


def tensor_figure(td: dict, alt: str = "") -> str:
    """An <img> for one encoded tensor ("" when there is nothing to draw)."""
    data = td.get("data")
    if not data:
        return ""
    v = decode(data)
    lo, hi = min(data["min"]), max(data["max"])
    kind = td["kind"]
    if kind == "maps":
        c, h, w = v.shape
        tiles = viridis(_scaled(v, lo, hi))
        cols = 8 if w <= 32 else 4
        scale = int(np.clip(round(84 / max(h, w)), 1, 12))
        return _img(_mosaic(tiles, cols), scale, alt)
    if kind == "rows":
        c, n = v.shape
        rgb = _mosaic(viridis(_scaled(v, lo, hi))[:, None], 1)
        return _img(rgb, 1, alt, width=min(720, max(n * 4, 240)), height=rgb.shape[0] * 6)
    if kind == "vector":
        n = v.shape[0]
        cols = n if n <= 32 else int(np.ceil(np.sqrt(n) * 1.5))
        rows = -(-n // cols)
        grid = np.full(rows * cols, np.nan, np.float32)
        grid[:n] = _scaled(v, lo, hi)
        rgb = viridis(grid.reshape(rows, cols))
        rgb[np.isnan(grid.reshape(rows, cols))] = 0
        scale = int(np.clip(480 // cols, 4, 24))
        return _img(rgb, scale, alt)
    return ""


def _input_figure(td: dict) -> str:
    data = td.get("data")
    if not data or td["kind"] != "maps":
        return tensor_figure(td, "probe input")
    v = decode(data)
    lo, hi = min(data["min"]), max(data["max"])
    g = _scaled(v, lo, hi)
    rgb = (np.clip(g.transpose(1, 2, 0), 0, 1) * 255).round().astype(np.uint8)
    if g.shape[0] != 3:
        rgb = np.repeat(rgb[..., :1], 3, axis=2)
    scale = int(np.clip(round(224 / max(rgb.shape[:2])), 1, 8))
    return _img(rgb, scale, "probe input")


def _kernel_figure(k: dict) -> str:
    v = decode(k["data"])                    # [O, I, *k]
    if v.ndim != 4:
        v = v[..., None, :] if v.ndim == 3 else v
    o, i, kh, kw = v.shape
    q = np.stack([_scaled(f, f.min(), f.max()) for f in v])  # each filter on its own scale
    if i == 3 and k["in_channels_total"] == 3:
        tiles = (q.transpose(0, 2, 3, 1) * 255).round().astype(np.uint8)
        cols = 8
    elif i == 1:
        tiles = viridis(q[:, 0])
        cols = 8
    else:
        tiles = viridis(q.reshape(o * i, kh, kw))
        cols = i
    scale = int(np.clip(round(30 / max(kh, kw)), 2, 12))
    return _img(_mosaic(tiles, cols, gap=1), scale, "kernels")


def _fmt(x) -> str:
    if x is None:
        return "–"
    return f"{x:.3g}"


def _stats_line(s: dict) -> str:
    parts = [f"mean {_fmt(s['mean'])}", f"std {_fmt(s['std'])}",
             f"min {_fmt(s['min'])}", f"max {_fmt(s['max'])}",
             f"zero {s['zero_frac'] * 100:.1f}%"]
    bad = ""
    if s["nan"] or s["inf"]:
        bad = f' <span class="bad">NaN {s["nan"]} · inf {s["inf"]}</span>'
    return " · ".join(parts) + bad


def _shape(s) -> str:
    return "[" + ", ".join(map(str, s)) + "]"


CSS = """
:root { color-scheme: dark; --bg:#0b0c0f; --card:#14171c; --line:#252a31; --text:#e7e9ec;
        --muted:#9aa3ad; --accent:#f2a33a; --bad:#ff6b6b; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--text);
       font-family:"IBM Plex Sans","Segoe UI",system-ui,-apple-system,Roboto,sans-serif; font-size:14px; }
main { max-width:1100px; margin:0 auto; padding:24px 16px 48px; }
h1 { font-size:20px; margin:0 0 4px; font-weight:600; }
h2 { font-size:15px; margin:32px 0 12px; color:var(--muted); font-weight:600; text-transform:uppercase;
     letter-spacing:.06em; }
.mono, code { font-family:"IBM Plex Mono",ui-monospace,"Cascadia Mono",Consolas,monospace; }
.muted { color:var(--muted); }
.bad { color:var(--bad); }
.row { display:flex; gap:16px; flex-wrap:wrap; align-items:flex-start; }
.card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px 14px;
        margin:0 0 12px; overflow-x:auto; }
.card h3 { font-size:14px; margin:0 0 4px; font-weight:600; }
.card h3 .mono { font-weight:500; }
.meta { font-size:12px; color:var(--muted); margin:0 0 8px; }
.note { font-size:12px; color:var(--accent); margin:0 0 8px; }
img { display:block; image-rendering:pixelated; background:#000; max-width:100%; height:auto; }
.same { font-size:12px; color:var(--muted); padding:2px 14px 10px; }
table { border-collapse:collapse; font-size:13px; }
td { padding:2px 10px 2px 0; }
.bar { height:10px; background:var(--accent); border-radius:2px; }
ul { margin:4px 0 0; padding-left:18px; } li { margin:2px 0; }
"""


def to_html(r: dict, title: str | None = None) -> str:
    """The whole page as one string."""
    e = html.escape
    t = r["tensors"]
    title = title or f"wb probe · {r['class']}"
    out = [f"<!doctype html><html lang=en><head><meta charset=utf-8>"
           f"<meta name=viewport content='width=device-width,initial-scale=1'>"
           f"<title>{e(title)}</title><style>{CSS}</style></head><body><main>"]
    w = r.get("weights") or {}
    wtxt = (f"random init, seed {r['seed']}" if w.get("source") == "random"
            else f"{w.get('path', 'state_dict')} ({w.get('loaded', 0)} tensors loaded)")
    out.append(f"<h1>{e(r['class'])} <span class='muted mono'>{e(str(r.get('file', '')))}</span></h1>")
    out.append(f"<p class='meta mono'>input {_shape(r['input_shape'])} → output "
               f"{_shape(r['output_shape']) if r['output_shape'] is not None else '–'} · weights: {e(wtxt)}"
               f" · {r.get('timings_ms', {}).get('total', 0):.0f} ms</p>")
    if r["error"]:
        ln = r["error"]["line"]
        out.append(f"<div class='card bad'>error{f' at line {ln}' if ln else ''}: {e(r['error']['message'])}</div>")
    for key, label in (("missing", "missing keys"), ("unexpected", "unexpected keys")):
        if w.get(key):
            out.append(f"<div class='card'><span class='note'>{label}:</span> "
                       f"<span class='mono'>{e(', '.join(w[key]))}</span></div>")
    if w.get("mismatched"):
        items = ", ".join(f"{m['key']} {m['got']}≠{m['expected']}" for m in w["mismatched"])
        out.append(f"<div class='card'><span class='note'>shape mismatches (not loaded):</span> "
                   f"<span class='mono'>{e(items)}</span></div>")

    # input + prediction
    inp = r.get("input") or {}
    out.append("<div class='row'>")
    if inp.get("tensor") in t:
        src = inp.get("source")
        what = {"digit": f"synthetic digit {inp.get('digit')}", "image": inp.get("path", "image"),
                "npy": inp.get("path", ".npy"), "sample": sample_label(inp), "noise": "seeded noise"}.get(src, src)
        notes = "".join(f"<li>{e(n)}</li>" for n in inp.get("notes", []))
        out.append(f"<div class='card'><h3>probe input</h3><p class='meta'>{e(str(what))} · normalize "
                   f"{e(str(inp.get('normalize')))}</p>{_input_figure(t[inp['tensor']])}"
                   f"{f'<ul class=meta>{notes}</ul>' if notes else ''}</div>")
    pred = r.get("prediction")
    if pred:
        rows = "".join(
            f"<tr><td class=mono>{p['class']}</td><td class=mono>{p['prob'] * 100:5.1f}%</td>"
            f"<td style='width:160px'><div class=bar style='width:{max(1, p['prob'] * 160):.0f}px'></div></td></tr>"
            for p in pred["top"])
        out.append(f"<div class='card'><h3>prediction</h3><p class='meta'>softmax top {len(pred['top'])} of "
                   f"{pred['classes']} classes</p><table>{rows}</table></div>")
    out.append("</div>")

    b = r.get("budget")
    if b:
        over = (" Even stats only, the report is still over budget." if b["over"] else "")
        steps = "".join(f"<li>{e(a)}</li>" for a in b["applied"])
        out.append(f"<div class='card'><h3>size budget</h3><p class='meta'>{b['used_bytes']:,} of "
                   f"{b['max_bytes']:,} bytes. To fit, the probe took these steps and hid the values of "
                   f"{len(b['dropped'])} tensors or kernels to save space (stats are kept).{over}</p>"
                   f"<ul>{steps}</ul></div>")
    if r["capped"]:
        caps = "".join(f"<li><span class=mono>{e(c['where'])}</span>: {e('; '.join(c['notes']))}</li>"
                       for c in r["capped"])
        c = r["caps"]
        out.append(f"<div class='card'><h3>what was capped</h3><p class='meta'>at most {c['max_channels']} "
                   f"channels (evenly spaced), maps pooled to ≤{c['max_hw']} px, vectors to ≤{c['max_vector']} "
                   f"values. Stats are over all values.</p><ul>{caps}</ul></div>")

    out.append("<h2>activations, in execution order</h2>")
    shown: dict[str, str] = {}
    for step in r["steps"]:
        if step["kind"] == "input":
            for tid in step["values"].values():
                shown.setdefault(tid, "the probe input")
            continue
        ids = step["outputs"] if step["kind"] == "module" else \
            [x for v in step["values"].values() for x in (v if isinstance(v, list) else [v]) if x]
        label = step_label(step)
        fresh = [tid for tid in ids if tid in t and tid not in shown]
        if not fresh:
            if ids and ids[0] in shown:
                out.append(f"<div class='same mono'>{e(label)} → same values as {e(shown[ids[0]])}</div>")
            continue
        for tid in fresh:
            td = t[tid]
            shown[tid] = label
            calls = f" · first of {step['calls']} calls" if step.get("calls") else ""
            if step["kind"] == "module":
                head = f"<span class=mono>{e(step['path'])}</span> <span class=muted>{e(step['type'])}</span>"
            else:
                head = f"<span class=muted>line {step['line']}</span> <span class=mono>{e(step['code'])}</span>"
            notes = "".join(f"<p class=note>{e(n)}</p>" for n in td["notes"])
            if td.get("dropped"):
                notes += "<p class=note>values hidden to save space (size budget); stats are over all values</p>"
            out.append(f"<div class='card'><h3>{head}</h3><p class='meta mono'>{_shape(td['shape'])} · "
                       f"{_stats_line(td['stats'])}{calls}</p>{notes}{tensor_figure(td, label)}</div>")

    kernels = [(p, p["params"]["weight"]["kernels"]) for p in r["params"]
               if "weight" in p["params"] and "kernels" in p["params"]["weight"]]
    if kernels:
        out.append("<h2>conv kernels</h2>")
        for p, k in kernels:
            notes = "".join(f"<p class=note>{e(n)}</p>" for n in k["notes"])
            s = p["params"]["weight"]["stats"]
            out.append(f"<div class='card'><h3><span class=mono>{e(p['path'])}</span> "
                       f"<span class=muted>{e(p['type'])} weight {_shape(p['params']['weight']['shape'])}</span></h3>"
                       f"<p class='meta mono'>{_stats_line(s)}</p>{notes}"
                       f"<p class=meta>one tile per filter{' (RGB)' if k['in_channels_total'] == 3 else ''}"
                       f"{'' if len(k['in_channels_shown']) in (1, 3) else ', one row per filter, one column per input channel'}"
                       f", each on its own scale</p>{_kernel_figure(k)}</div>")
    others = [p for p in r["params"] if p not in [k[0] for k in kernels]]
    if others:
        rows = "".join(
            f"<tr><td class=mono>{e(p['path'])}.{e(n)}</td><td class=mono>{_shape(v['shape'])}</td>"
            f"<td class='mono muted'>{_stats_line(v['stats'])}</td></tr>"
            for p in others for n, v in p["params"].items())
        out.append(f"<h2>other weights</h2><div class='card'><table>{rows}</table></div>")
    out.append("<p class='meta'>wb probe · viridis per tensor (shared scale across its maps) · "
               f"{e(r['format'])}</p></main></body></html>")
    return "\n".join(out)
