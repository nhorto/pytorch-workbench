"""A self-contained, read-only HTML export of a saved training run."""
from __future__ import annotations

import io
import json
import keyword
import math
import tokenize
from html import escape

from .runs import Run, RunStore, number, summarize

_METRICS = ("train/loss", "val/loss", "train/acc", "val/acc")


def _display(value) -> str:
    if value is None:
        return "—"
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _percent(value, digits=2) -> str:
    value = number(value)
    if value is None:
        return "—"
    return f"{value:.{digits}%}" if math.isfinite(value) else str(value)


def _duration(seconds) -> str:
    if seconds is None:
        return "—"
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02}m {seconds:02}s" if hours else f"{minutes}m {seconds:02}s"


def _table(headers, rows, classes="") -> str:
    if not rows:
        return '<p class="subtle">None recorded.</p>'
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(_display(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f'<div class="scroll"><table class="{classes}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _header(run: Run, prev: dict | None, changes: dict) -> str:
    meta = run.meta
    summary = summarize(meta)
    cfg = meta.get("config") or {}
    trainer = meta.get("trainer") or {}
    status = escape(_display(summary["status"]))
    parent = summary["parent"]
    params = trainer.get("params")
    step = summary["step"]
    facts = (
        ("Model", meta.get("model_class")), ("Parameters", f"{params:,}" if params is not None else None),
        ("Dataset", cfg.get("dataset")), ("Optimizer", cfg.get("optimizer")),
        ("Learning rate", cfg.get("lr")), ("Batch size", cfg.get("batch_size")),
        ("Steps", f"{step:,}" if step is not None else None), ("Duration", _duration(summary["duration_s"])),
        ("Final val acc", _percent(summary["final_val_acc"])), ("Best val acc", _percent(summary["best_val_acc"])),
    )
    fact_html = "".join(
        f'<div><dt>{label}</dt><dd class="{"score" if label.endswith("val acc") else ""}">'
        f'{escape(_display(value))}</dd></div>' for label, value in facts
    )
    parent_text = escape(f"{parent['run']}@{parent['step']}") if parent else "None"
    previous_text = (f"{escape(prev['name'])} · {escape(changes['summary'])}"
                     if prev else "No previous run")
    issue = summary["error"] or summary["stop_reason"]
    issue_html = f'<p class="issue">{escape(issue)}</p>' if issue else ""
    return f"""
<header class="hero">
  <p class="eyebrow">wb / Run report</p>
  <div class="title"><h1>{escape(run.name)}</h1><span class="status {status}">{status}</span></div>
  <dl class="facts">{fact_html}</dl>
  <p class="subtle">Parent run · {parent_text}</p>
  <p class="subtle">Code changed vs previous run · {previous_text}</p>
  {issue_html}
</header>"""


def _metric_rows(run: Run) -> list[list]:
    # Train and validation can be logged on separate rows at the same step.
    by_step: dict[int, dict] = {}
    for row in run.metrics():
        step = row.get("step")
        if not isinstance(step, int) or step < 0:
            continue
        values = {key: row[key] for key in _METRICS if number(row.get(key)) is not None}
        if values:
            by_step.setdefault(step, {}).update(values)
    return [[step, *(values.get(key) for key in _METRICS)] for step, values in sorted(by_step.items())]


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def _chart(title: str, rows: list[list], series: int, max_step: int,
           checkpoints: list[int], diverged: int | None) -> str:
    accuracy = series == 2
    left, right, top, bottom = 88, 602, 18, 172
    width = right - left
    values = [v for row in rows for v in row[series + 1:series + 3] if _finite(v)]
    low = min([0, *values])
    high = max([1 if accuracy or not values else 0, *values])
    if high == low:
        high = low + 1

    def x(step):
        return left + width * step / max_step

    def y(value):
        return bottom - (bottom - top) * (value - low) / (high - low)

    svg = []
    for index in range(5):
        value = low * (1 - index / 4) + high * (index / 4)
        py = y(value)
        label = f"{value:.0%}" if accuracy else f"{value:.3g}"
        svg.append(f'<line class="gridline" x1="{left}" x2="{right}" y1="{py:.2f}" y2="{py:.2f}"/>'
                   f'<text x="{left - 9}" y="{py + 5:.2f}" text-anchor="end">{label}</text>')
    svg.append(f'<line class="axis" x1="{left}" x2="{right}" y1="{bottom}" y2="{bottom}"/>')
    for step in sorted({round(max_step * index / 4) for index in range(5)}):
        svg.append(f'<text x="{x(step):.2f}" y="206" text-anchor="middle">{step}</text>')
    svg.append(f'<text x="{(left + right) / 2}" y="231" text-anchor="middle">Step</text>')
    for step in checkpoints:
        px = x(step)
        svg.append(f'<line class="checkpoint" x1="{px:.2f}" x2="{px:.2f}" y1="{bottom - 4}" y2="{bottom + 8}">'
                   f'<title>Checkpoint at step {step}</title></line>')

    for offset, css_class in enumerate(("train", "validation")):
        key = series + offset + 1
        segments: list[list[tuple[float, float]]] = [[]]
        for row in rows:
            value = row[key]
            if _finite(value):
                segments[-1].append((x(row[0]), y(value)))
            elif value is not None and segments[-1]:
                segments.append([])
        svg.append(f'<g class="{css_class}">')
        paths = ["M" + "L".join(f"{px:.2f},{py:.2f}" for px, py in segment)
                 for segment in segments if len(segment) > 1]
        if paths:
            svg.append(f'<path class="series" d="{"".join(paths)}"/>')
        for segment in segments:
            if css_class == "validation" or len(segment) == 1:
                for px, py in segment:
                    svg.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3"/>')
        svg.append("</g>")

    diverged_key = ""
    if diverged is not None:
        px = x(diverged)
        svg.append(f'<line class="divergence" x1="{px:.2f}" x2="{px:.2f}" y1="{top}" y2="{bottom}" '
                   f'data-step="{diverged}"><title>Diverged at step {diverged}</title></line>'
                   f'<path class="divergence-tip" d="M{px - 5:.2f},{top}h10l-5,8Z"/>')
        diverged_key = f'<span class="score">▲ Diverged at step {diverged}</span>'
    svg.append(f'<line class="crosshair" x1="{left}" x2="{left}" y1="{top}" y2="{bottom}" visibility="hidden"/>')
    cp_key = '<span class="axis-note">│ Checkpoint</span>' if checkpoints else ""
    prompt = "Inspect values with your pointer or arrow keys." if rows else "No metric samples recorded."
    return f"""
<figure class="panel chart">
  <h3>{title}</h3>
  <div class="chart-key"><span class="train">━ Train</span><span class="validation">━ Validation</span>
  {cp_key}{diverged_key}</div>
  <svg viewBox="0 0 640 240" tabindex="0" aria-label="{title} by step" data-series="{series}"
       data-left="{left}" data-width="{width}">{"".join(svg)}</svg>
  <p class="chart-readout">{prompt}</p>
</figure>"""


def _map_data(tensor: dict) -> dict | None:
    return tensor.get("data") if tensor.get("kind") == "maps" else None


def _probe_data(run: Run) -> dict | None:
    steps = run.probes()
    if not steps:
        return None
    layers: dict[tuple[str, int], dict] = {}
    predictions, kernels = [], []
    image, note, budget = None, "", None
    for index, step in enumerate(steps):
        snapshot = run.probe_at(step)
        tensors = snapshot["tensors"]
        if snapshot.get("budget") and budget is None:  # maps shrunk or hidden to fit the size budget
            budget = snapshot["budget"]["max_bytes"]
        info = snapshot.get("input") or {}
        if image is None:
            image = _map_data(tensors.get(info.get("tensor"), {}))
            note = " · ".join(info.get("notes", []))
        top = (snapshot.get("prediction") or {}).get("top", [])[:3]
        predictions.append([f"Class {p['class']} · {_percent(p.get('prob'), 1)}" for p in top])
        for record in snapshot["steps"]:
            if record["kind"] != "module":
                continue
            for output, tid in enumerate(record["outputs"]):
                tensor = tensors.get(tid, {})
                data = _map_data(tensor)
                if not data:
                    continue
                path = record["path"]
                label = f"{path} · {record['type']}"
                if len(record["outputs"]) > 1:
                    label += f" · output {output + 1}"
                layer = layers.setdefault((path, output), {"label": label, "frames": [None] * len(steps)})
                layer["frames"][index] = {"data": data, "channels": tensor["channels_shown"]}
        if index in (0, len(steps) - 1):
            for param in snapshot["params"]:
                kernel = param["params"].get("weight", {}).get("kernels")
                if param["path"].split(".")[-1] == "conv1" and kernel:
                    kernels.append({"step": step, "path": param["path"], "data": kernel["data"],
                                    "channels": kernel["channels_shown"], "inputs": kernel["in_channels_shown"]})
                    break
    return {"steps": steps, "image": image, "note": note, "layers": list(layers.values()), "kernels": kernels,
            "predictions": predictions, "budget": budget}


def _feature_maps(probe: dict | None) -> str:
    if not probe:
        return '<p class="panel subtle">No feature-map snapshots were saved for this run.</p>'
    steps = probe["steps"]
    predictions = [(step, *(top + [None] * (3 - len(top)))) for step, top in zip(steps, probe["predictions"])]
    caption = probe["note"] or ("Fixed probe input" if probe["image"] else "No spatial input was recorded.")
    disabled = " disabled" if len(steps) == 1 else ""
    trimmed = ""
    if probe.get("budget"):
        trimmed = (f'\n<p class="subtle probe-subhead">Some maps were shrunk or hidden to keep each snapshot '
                   f'under {probe["budget"]:,} bytes (training setting probe_max_bytes).</p>')
    if probe["layers"]:
        maps = """
<h3 class="probe-subhead">Current feature maps</h3>
<div id="current-maps" class="current"></div>
<h3 class="probe-subhead">Snapshot history</h3>
<p class="subtle section-head">Steps across, channels down.
  <span class="scale" aria-hidden="true"></span> Each layer and step has a shared low-to-high scale.</p>
<div id="map-history"></div>"""
    else:
        maps = """
<p class="subtle probe-subhead">No spatial layer outputs were recorded.</p>
<div id="current-maps" hidden></div><div id="map-history" hidden></div>"""
    return f"""
<div class="probe-controls panel">
  <figure id="probe-image"><figcaption>{escape(caption)}</figcaption></figure>
  <div>
    <div class="slider-label"><label for="snapshot-slider">Snapshot step</label>
    <output id="active-step" for="snapshot-slider">Step {steps[-1]}</output></div>
    <input type="range" id="snapshot-slider" min="0" max="{len(steps) - 1}" value="{len(steps) - 1}"{disabled}>
    <div class="range-ends axis-note"><span>{steps[0]}</span><span>{steps[-1]}</span></div>
    <p id="active-predictions" aria-live="polite"></p>
  </div>
</div>
{trimmed}{maps}
<details><summary>Top 3 predictions by step</summary>
  {_table(("Step", "First", "Second", "Third"), predictions, "predictions")}
</details>
<div id="kernels" hidden><h3 class="probe-subhead kernel-title">Conv1 kernels</h3>
  <div id="kernel-maps" class="grid kernels"></div>
</div>
<noscript><p class="subtle">Enable JavaScript to view the saved maps.</p></noscript>"""


def _highlight(code: str) -> str:
    """Colour Python tokens while preserving indentation and line numbering."""
    code = code.replace("\r\n", "\n").replace("\r", "\n")
    lines = code.removesuffix("\n").split("\n")
    styles = {tokenize.COMMENT: "comment", tokenize.NUMBER: "number", tokenize.STRING: "string"}
    spans: list[list[tuple[int, int, str]]] = [[] for line in lines]
    try:
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            style = styles.get(token.type)
            if token.type == tokenize.NAME and keyword.iskeyword(token.string):
                style = "keyword"
            if not style:
                continue
            first, start = token.start
            last, end = token.end
            for row in range(first, last + 1):
                line = lines[row - 1]
                spans[row - 1].append((start if row == first else 0, end if row == last else len(line), style))
    except (tokenize.TokenError, SyntaxError):
        pass  # A failed run can have an incomplete or invalid source snapshot.

    result = []
    for number, (line, ranges) in enumerate(zip(lines, spans), 1):
        start = 0
        parts = [f'<span class="code-line"><span class="line-no" aria-hidden="true">{number}</span>']
        for left, right, css_class in ranges:
            parts.append(escape(line[start:left]))
            parts.append(f'<span class="{css_class}">{escape(line[left:right])}</span>')
            start = right
        parts.extend((escape(line[start:]), "</span>"))
        result.append("".join(parts))
    return "".join(result)


def _code_section(code: bytes | None, prev: dict | None, changes: dict) -> str:
    if code is None:
        content = '<p class="subtle">No model snapshot was saved.</p>'
    else:
        highlighted = _highlight(code.decode("utf-8-sig", errors="replace"))
        content = f'<div class="scroll" tabindex="0" aria-label="model.py"><pre><code>{highlighted}</code></pre></div>'
    if not prev:
        return content
    diff = changes.get("diff")
    label = f"Diff vs {escape(prev['name'])}"
    if not diff:
        return f'{content}<p class="subtle">{label} · {escape(changes["summary"])}</p>'
    classes = {"+": "add", "-": "remove", "@": "hunk"}
    lines = "\n".join(f'<span class="{classes.get(line[:1], "")}">{escape(line)}</span>'
                      for line in diff.splitlines())
    return (f'{content}<details><summary>{label}</summary>'
            f'<div class="scroll" tabindex="0" aria-label="Unified diff"><pre>{lines}</pre></div></details>')


def build_report(run: Run, store: RunStore) -> str:
    """Build standalone HTML without loading weights or running the model."""
    prev = store.previous(run.meta)
    changes = store.changes(prev, run.meta, line_only=True) if prev else {}
    rows = _metric_rows(run)
    checkpoints = run.checkpoints
    cp_steps = sorted({c["step"] for c in checkpoints})
    step = run.meta.get("step") or 0
    max_step = max([1, step, *cp_steps, *(row[0] for row in rows)])
    diverged = step if run.status == "diverged" else None
    if rows or cp_steps or diverged is not None:
        charts = "".join(_chart(title, rows, series, max_step, cp_steps, diverged)
                         for title, series in (("Loss", 0), ("Accuracy", 2)))
        metrics = f'<div class="grid">{charts}</div>'
    else:
        metrics = '<p class="panel subtle">No metric samples were recorded.</p>'
    probe = _probe_data(run)
    config = sorted((run.meta.get("config") or {}).items())
    checkpoint_rows = [(c["step"], c.get("epoch"), _percent((c.get("metrics") or {}).get("val/acc")),
                        c.get("weights"), c.get("state")) for c in checkpoints]
    configs = _table(("Setting", "Value"), config)
    cp_table = _table(("Step", "Epoch", "Val acc", "Weights", "State"), checkpoint_rows)
    payload = json.dumps({"metrics": rows, "max_step": max_step, "probe": probe}, separators=(",", ":"))
    # A run can contain arbitrary code, config and probe notes. Keep JSON inside its script element.
    payload = payload.replace("<", "\\u003c")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(run.name)} · wb run report</title>
<style>{_STYLE}</style>
</head>
<body>
<main>
{_header(run, prev, changes)}
<section><h2 class="section-head">Metrics</h2>{metrics}</section>
<section><h2 class="section-head">Feature maps over training</h2>{_feature_maps(probe)}</section>
<section><h2 class="section-head">Model code</h2>{_code_section(run.code(), prev, changes)}</section>
<div class="grid">
  <section><h2 class="section-head">Config</h2><div class="panel">{configs}</div></section>
  <section><h2 class="section-head">Checkpoints</h2><div class="panel">{cp_table}</div></section>
</div>
</main>
<script id="report-data" type="application/json">{payload}</script>
<script>{_SCRIPT}</script>
</body>
</html>
"""


_STYLE = """
:root {
  color-scheme: dark;
  --bg: #10100f;
  --panel: #181816;
  --inset: #121210;
  --border: #35312c;
  --axis: #948979;
  --ink: #f5f1e8;
  --muted: #b8afa3;
  --gold: #ffd35a;
  --orange: #eb8423;
  --train: #42c28a;
  --val: #d9e43d;
  --mono: "IBM Plex Mono", Consolas, "Liberation Mono", monospace;
  font-family: "IBM Plex Sans", system-ui, sans-serif;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); line-height: 1.55; }
main { max-width: 1460px; margin: auto; padding: clamp(16px, 4vw, 60px); }
h1, h2, h3, p, figure, dl { margin: 0; }
h1 { font-size: clamp(2.1rem, 5vw, 4.4rem); font-weight: 650; letter-spacing: -.055em; line-height: 1.1; }
h2 { font-size: clamp(1.55rem, 3vw, 2.25rem); font-weight: 620; letter-spacing: -.035em; }
h3 { font-size: 1.06rem; font-weight: 650; }
section { margin-top: clamp(34px, 5vw, 66px); }
header, section, article, figure, .panel { min-width: 0; overflow-wrap: anywhere; }
.eyebrow, dt, th, .axis-note, .snapshot-label { font: .76rem/1.4 var(--mono); color: var(--muted); }
.eyebrow { color: var(--gold); letter-spacing: .13em; text-transform: uppercase; margin-bottom: 9px; }
.title { display: flex; flex-wrap: wrap; align-items: center; gap: 12px 24px; }
.status { border: 1px solid currentColor; border-radius: 24px; color: var(--gold); padding: 4px 11px; font: .8rem var(--mono); }
.status.finished { color: var(--train); }
.status.failed, .status.diverged { color: #ff9a7f; }
.hero { padding-bottom: 24px; border-bottom: 1px solid var(--border); }
.facts { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 14px; margin-top: 22px; }
.facts > div { border-top: 1px solid var(--border); padding-top: 10px; }
dd { margin: 4px 0 0; font-size: 1.08rem; font-weight: 620; font-variant-numeric: tabular-nums; }
.score { color: var(--gold); }
.subtle, figcaption { color: var(--muted); font-size: .88rem; }
.hero .subtle { margin-top: 12px; }
.issue { color: #ffad94; margin-top: 8px; }
.section-head { margin-bottom: 16px; }
.grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
.panel, .layer { padding: clamp(12px, 2vw, 20px); border: 1px solid var(--border); border-radius: 12px; background: var(--panel); }
.chart svg { display: block; width: 100%; height: auto; overflow: visible; outline-offset: 3px; touch-action: pan-y; }
.chart svg text { fill: var(--muted); font: 16px var(--mono); }
.gridline { stroke: var(--axis); opacity: .26; }
.axis, .checkpoint { stroke: var(--axis); }
.train { color: var(--train); }
.validation { color: var(--val); }
.series { stroke: currentColor; stroke-width: 2.5; stroke-linejoin: round; fill: none; }
circle { fill: currentColor; }
.divergence { stroke: var(--gold); stroke-dasharray: 5 4; }
.divergence-tip { fill: var(--gold); }
.crosshair { stroke: var(--ink); opacity: .7; }
.chart-key { display: flex; flex-wrap: wrap; gap: 3px 14px; font: .78rem/1.5 var(--mono); margin: 5px 0; }
.chart-readout { min-height: 1.5em; color: var(--muted); font: .79rem/1.5 var(--mono); }
.probe-controls { display: grid; grid-template-columns: minmax(85px, 130px) 1fr; gap: 18px; align-items: center; }
.probe-controls figure { margin: 0; }
.probe-controls figcaption { margin-top: 7px; }
.probe-controls canvas { display: block; width: min(100%, 112px); height: auto; }
.slider-label { display: flex; flex-wrap: wrap; justify-content: space-between; column-gap: 10px; }
#active-step { color: var(--gold); font: 600 1.08rem var(--mono); }
#snapshot-slider { width: 100%; margin: 10px 0; accent-color: var(--gold); }
.range-ends { display: flex; justify-content: space-between; gap: 6px; }
#active-predictions { color: var(--ink); margin-top: 10px; font: .85rem/1.55 var(--mono); }
.probe-subhead { margin: 20px 0 8px; }
.current { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 315px), 1fr)); gap: 12px; }
.layer h3 { margin-bottom: 6px; }
.layer + .layer { margin-top: 12px; }
.current .layer { margin: 0; }
.map-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 62px), 1fr)); gap: 6px; }
.map-grid figure { text-align: center; }
.map-grid figcaption { font: .72rem/1.4 var(--mono); margin-top: 3px; }
canvas { background: #000; image-rendering: pixelated; }
.map-grid canvas { width: 100%; max-width: 105px; height: auto; display: block; margin: auto; }
.strip, .scroll { overflow-x: auto; }
.strip { background: #000; border-radius: 6px; }
.strip-grid { display: grid; grid-auto-flow: column; grid-auto-columns: minmax(50px, 1fr); gap: 6px; padding: 6px; }
.strip-col { display: grid; grid-template-rows: auto repeat(var(--rows), 34px); gap: 3px; text-align: center; border: 1px solid transparent; border-radius: 4px; padding: 3px 1px; }
.strip-col[data-active="true"] { border-color: var(--gold); }
.strip-col[data-active="true"] .snapshot-label { color: var(--gold); }
.strip-col canvas { display: block; height: 34px; max-width: 100%; width: auto; margin: auto; object-fit: contain; }
.strip-col .snapshot-label { white-space: nowrap; }
.scale { display: inline-block; width: 65px; height: 6px; border-radius: 3px; margin: 0 5px 2px; background: linear-gradient(90deg, #440154, #355f8d, #21918c, #44bf70, #fde725); }
.predictions th, .predictions td { white-space: nowrap; }
.kernel-title { color: var(--orange); }
.kernels { margin-top: 12px; }
details { border: 1px solid var(--border); border-radius: 10px; background: var(--panel); margin-top: 10px; }
summary { cursor: pointer; padding: 11px 15px; }
pre { margin: 0; padding: 14px; background: var(--inset); font: .83rem/1.6 var(--mono); tab-size: 4; }
.code-line { display: block; min-height: 1.6em; }
.line-no { display: inline-block; width: 4ch; text-align: right; margin-right: 2ch; color: var(--axis); user-select: none; }
.keyword { color: #c5a2f0; }
.string { color: #c9df86; }
.number { color: #f2b16f; }
.comment { color: #a2998e; }
.add { color: #a9df9f; }
.remove { color: #ffad94; }
.hunk { color: #85cad3; }
table { border-collapse: collapse; width: 100%; font-size: .9rem; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 8px; border-bottom: 1px solid var(--border); vertical-align: top; }
tbody tr:last-child > * { border-bottom: 0; }
td code { font: .83rem var(--mono); }
@media (max-width: 760px) {
  .grid { grid-template-columns: minmax(0, 1fr); }
  .facts { grid-template-columns: repeat(auto-fit, minmax(min(100%, 105px), 1fr)); }
  .chart svg text { font-size: 19px; }
  .probe-controls { gap: 10px; }
}
@media (max-width: 370px) {
  .probe-controls { grid-template-columns: minmax(0, 1fr); }
}
"""

_SCRIPT = r"""
"use strict";
const report = JSON.parse(document.getElementById("report-data").textContent);

for (const chart of document.querySelectorAll(".chart svg")) {
  const series = Number(chart.dataset.series);
  const rows = report.metrics;
  const labels = ["Train", "Validation"];
  const rule = chart.querySelector(".crosshair");
  const readout = chart.closest(".chart").querySelector(".chart-readout");
  let selected = rows.length - 1;

  function inspect(index) {
    selected = index;
    const [step, ...values] = rows[index];
    const x = Number(chart.dataset.left) + Number(chart.dataset.width) * step / report.max_step;
    rule.setAttribute("x1", x);
    rule.setAttribute("x2", x);
    rule.removeAttribute("visibility");
    const fields = labels.map((label, i) => {
      const value = values[series + i];
      const display = typeof value !== "number" ? (value ?? "—") :
        series === 2 ? (value * 100).toFixed(2) + "%" : Number(value.toPrecision(5));
      return label + " " + display;
    });
    readout.textContent = "Step " + step + " · " + fields.join(" · ");
  }

  if (rows.length) {
    chart.addEventListener("pointermove", event => {
      const pointer = new DOMPoint(event.clientX, event.clientY).matrixTransform(chart.getScreenCTM().inverse());
      const target = (pointer.x - Number(chart.dataset.left)) / Number(chart.dataset.width) * report.max_step;
      let lo = 0, hi = rows.length - 1;
      while (lo < hi) {
        const mid = Math.floor((lo + hi) / 2);
        if (rows[mid][0] < target) lo = mid + 1;
        else hi = mid;
      }
      inspect(lo > 0 && target - rows[lo - 1][0] < rows[lo][0] - target ? lo - 1 : lo);
    });
    chart.addEventListener("focus", () => inspect(selected));
    chart.addEventListener("keydown", event => {
      const offset = {ArrowLeft: -1, ArrowRight: 1}[event.key];
      if (offset) {
        event.preventDefault();
        inspect(Math.max(0, Math.min(rows.length - 1, selected + offset)));
      }
    });
  }
}

function drawProbes(data) {
  const {steps, layers, image, predictions, kernels} = data;
  const slider = document.getElementById("snapshot-slider");
  const current = document.getElementById("current-maps");
  const history = document.getElementById("map-history");
  const cache = new WeakMap();
  const viridis = [
    [68,1,84], [72,36,117], [65,68,135], [53,95,141], [42,120,142], [33,145,140],
    [34,168,132], [68,191,112], [122,209,81], [189,223,38], [253,231,37]
  ];

  function element(tag, className, text) {
    const node = document.createElement(tag);
    node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function raster(data, group, offset, width, height, palette, bounds) {
    if (!cache.has(data)) cache.set(data, Uint8Array.from(atob(data.b64), char => char.charCodeAt(0)));
    const bytes = cache.get(data);
    const canvas = element("canvas", "");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    const pixels = ctx.createImageData(width, height);
    const [low, high] = bounds;
    const min = data.min[group], span = data.max[group] - min;
    for (let i = 0; i < width * height; i++) {
      const value = min + bytes[offset + i] / 255 * span;
      const unit = high > low ? Math.max(0, Math.min(1, (value - low) / (high - low))) : 0;
      const color = unit * (palette.length - 1);
      const a = Math.floor(color), b = Math.min(a + 1, palette.length - 1);
      for (let c = 0; c < 3; c++) {
        pixels.data[4 * i + c] = palette[a][c] + (color - a) * (palette[b][c] - palette[a][c]);
      }
      pixels.data[4 * i + 3] = 255;
    }
    ctx.putImageData(pixels, 0, 0);
    return canvas;
  }

  function activation(tile, i, bounds) {
    const [, height, width] = tile.data.shape;
    const node = raster(tile.data, i, i * height * width, width, height, viridis, bounds);
    node.title = "Channel " + tile.channels[i];
    node.setAttribute("aria-label", node.title);
    return node;
  }

  function bounds(data) {
    return [Math.min(...data.min), Math.max(...data.max)];
  }

  function tileFigure(canvas, label) {
    const fig = element("figure", "");
    fig.append(canvas, element("figcaption", "", label));
    return fig;
  }

  if (image) {
    const [, height, width] = image.shape;
    const node = raster(image, 0, 0, width, height, viridis, [image.min[0], image.max[0]]);
    if (image.shape[0] === 3) {
      const ctx = node.getContext("2d");
      const rgb = ctx.getImageData(0, 0, width, height);
      const bytes = cache.get(image);
      const [lo, hi] = bounds(image);
      for (let i = 0; i < width * height; i++) {
        for (let c = 0; c < 3; c++) {
          const value = image.min[c] + bytes[c * width * height + i] / 255 * (image.max[c] - image.min[c]);
          rgb.data[i * 4 + c] = hi > lo ? 255 * (value - lo) / (hi - lo) : 0;
        }
      }
      ctx.putImageData(rgb, 0, 0);
    }
    node.setAttribute("aria-label", "Fixed probe input");
    document.getElementById("probe-image").prepend(node);
  }

  const strips = layers.map(layer => {
    const panel = element("article", "layer");
    const scroll = element("div", "strip");
    scroll.tabIndex = 0;
    scroll.setAttribute("aria-label", layer.label + " snapshot steps");
    const grid = element("div", "strip-grid");
    const rows = Math.max(...layer.frames.map(frame => frame?.channels.length || 0));
    const columns = layer.frames.map((frame, index) => {
      const col = element("div", "strip-col");
      col.style.setProperty("--rows", rows);
      const title = element("div", "snapshot-label", String(steps[index]));
      title.title = "Step " + steps[index];
      col.append(title);
      if (frame) {
        const range = bounds(frame.data);
        frame.channels.forEach((_, i) => col.append(activation(frame, i, range)));
      }
      grid.append(col);
      return col;
    });
    scroll.append(grid);
    panel.append(element("h3", "", layer.label), scroll);
    history.append(panel);
    return columns;
  });

  function update() {
    const index = Number(slider.value);
    const step = "Step " + steps[index];
    document.getElementById("active-step").textContent = step;
    slider.setAttribute("aria-valuetext", step);
    document.getElementById("active-predictions").textContent = predictions[index].join("  |  ") || "No prediction recorded.";
    current.replaceChildren();
    layers.forEach((layer, l) => {
      strips[l].forEach((column, i) => { column.dataset.active = i === index; });
      const panel = element("article", "layer");
      panel.append(element("h3", "", layer.label));
      const frame = layer.frames[index];
      if (!frame) {
        panel.append(element("p", "subtle", "No spatial output at this step."));
      } else {
        const range = bounds(frame.data);
        const grid = element("div", "map-grid");
        frame.channels.forEach((channel, i) => {
          grid.append(tileFigure(activation(frame, i, range), "ch " + channel));
        });
        panel.append(grid);
      }
      current.append(panel);
    });
  }

  slider.addEventListener("input", update);
  update();

  const kernelView = document.getElementById("kernel-maps");
  if (kernels.length) {
    document.getElementById("kernels").hidden = false;
    const peak = Math.max(...kernels.flatMap(({data}) => bounds(data).map(Math.abs)));
    const orange = [[0,0,0], [235,132,35]];
    for (const {step, path, data, channels, inputs} of kernels) {
      const [, inputCount, h, w] = data.shape;
      const height = w === undefined ? 1 : h;
      const width = w ?? h;
      const area = width * height;
      const panel = element("article", "panel");
      panel.append(element("h3", "kernel-title", path + " · Step " + step));
      const grid = element("div", "map-grid");
      channels.forEach((channel, filter) => inputs.forEach((input, i) => {
        const node = raster(data, filter, (filter * inputCount + i) * area, width, height, orange, [-peak, peak]);
        grid.append(tileFigure(node, "f" + channel + " / in" + input));
      }));
      panel.append(grid);
      kernelView.append(panel);
    }
  }
}

if (report.probe) drawProbes(report.probe);
"""
