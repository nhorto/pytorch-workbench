"""`wb train`, `wb runs`, `wb show`, `wb report`, `wb compare`, `wb restore`, `wb stop`, `wb delete`.

    wb train --max-steps 900                 # train ./model.py on MNIST, recorded in ./runs/
    wb runs                                  # table of runs, with what changed in the code
    wb show calm-otter                       # config, metrics, checkpoints
    wb report calm-otter                     # export an offline HTML report
    wb compare calm-otter brisk-heron        # config diff, code diff, metrics side by side
    wb restore calm-otter@400                # code + weights back (the current file is backed up)
    wb stop calm-otter                       # ask a running run to stop (it saves a checkpoint)
    wb delete slow-newt --yes

Runs live in runs/ next to the model file (-f), or in --runs DIR.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import sys
from dataclasses import fields
from pathlib import Path

from .runs import RunStore, clean, number, restore, summarize
from .errors import WorkbenchError
from .probe_cli import parse_bytes


def register(sub, common: argparse.ArgumentParser) -> None:
    """Add the run commands to the `wb` parser (sub = its subparsers, common = shared options)."""
    store = argparse.ArgumentParser(add_help=False)
    store.add_argument("--runs", metavar="DIR", help="runs folder (default: runs/ next to the model file)")
    parents = [common, store]

    t = sub.add_parser("train", parents=parents, help="train the model and record the run",
                       description="Train the model in model.py with the built-in trainer. Settings left out "
                                   "use the defaults (or, with --resume, the parent run's settings).")
    t.add_argument("--dataset", choices=["mnist", "fashion-mnist", "fake"], help="default: mnist")
    t.add_argument("--epochs", type=int, help="default: 1")
    t.add_argument("--max-steps", type=int, help="stop after this many steps in total (overrides --epochs)")
    t.add_argument("--lr", type=float, help="learning rate (default: 0.01)")
    t.add_argument("--optimizer", choices=["sgd", "adam", "adamw"], help="default: sgd")
    t.add_argument("--momentum", type=float, help="SGD momentum (default: 0.9)")
    t.add_argument("--weight-decay", type=float, help="default: the optimizer's own")
    t.add_argument("--batch-size", type=int, help="default: 64")
    t.add_argument("--seed", type=int, help="default: 1")
    t.add_argument("--checkpoint-every", type=int, help="steps between checkpoints (default: 200)")
    t.add_argument("--eval-every", type=int, help="steps between validation checks (default: 200)")
    t.add_argument("--log-every", type=int, help="steps between train metric rows (default: 20)")
    t.add_argument("--eval-size", type=int, help="validation images per mid-run check (default: all of the "
                                                 "validation split; the final check always uses all)")
    t.add_argument("--loss", choices=["auto", "ce", "nll"],
                   help="auto (default): nll if forward() returns log-probabilities, else cross-entropy")
    t.add_argument("--device", help="default: cpu")
    t.add_argument("--threads", type=int, help="CPU threads for torch (default: 4)")
    t.add_argument("--name", help="run name (default: a new adjective-animal name)")
    t.add_argument("--no-probe", dest="probe", action="store_false", default=None,
                   help="don't save feature-map snapshots at checkpoints")
    t.add_argument("--probe-channels", type=int, help="channels kept per tensor in snapshots (default: 8)")
    t.add_argument("--probe-max-bytes", type=parse_bytes, metavar="N",
                   help="size budget per snapshot, e.g. 500k (default: 1M; 0: none); over it, maps "
                        "are shrunk and some values kept as stats only")
    t.add_argument("--resume", metavar="RUN[@STEP]", help="continue from a run's checkpoint (default: its last)")
    t.set_defaults(func=_guard(cmd_train))

    r = sub.add_parser("runs", parents=parents, help="list runs")
    r.add_argument("--status", choices=["running", "finished", "failed", "stopped", "diverged"])
    r.set_defaults(func=_guard(cmd_runs))

    s = sub.add_parser("show", parents=parents, help="details of one run")
    s.add_argument("run", help="run name (or a unique prefix, or 'latest')")
    s.set_defaults(func=_guard(cmd_show))

    h = sub.add_parser("report", parents=[store], help="export one run as a self-contained HTML file")
    h.add_argument("run", help="run name (or a unique prefix, or 'latest')")
    h.add_argument("-f", "--file", default="model.py", help="model file used to locate runs/ (default: model.py)")
    h.add_argument("--html", metavar="OUT", type=Path, help="output file (default: runs/<name>/report.html)")
    h.set_defaults(func=_guard(cmd_report))

    c = sub.add_parser("compare", parents=parents, help="compare two runs: config, code, metrics")
    c.add_argument("a")
    c.add_argument("b")
    c.set_defaults(func=_guard(cmd_compare))

    rs = sub.add_parser("restore", parents=parents, help="bring back a run's code and/or weights",
                        description="Write a run's code snapshot over the model file (the current file is first "
                                    "saved to .wb/backups/) and/or copy its checkpoint to <model>.safetensors "
                                    "next to it. With neither --code nor --weights, both.")
    rs.add_argument("run", metavar="RUN[@STEP]")
    rs.add_argument("--code", action="store_true", help="restore the code snapshot")
    rs.add_argument("--weights", action="store_true", help="restore the checkpoint weights (default: the last)")
    rs.add_argument("--to", metavar="PATH", help="write the code here instead of the model file "
                                                 "(the weights go next to it as <stem>.safetensors)")
    rs.set_defaults(func=_guard(cmd_restore))

    st = sub.add_parser("stop", parents=parents, help="ask a running run to stop (writes its STOP file)")
    st.add_argument("run")
    st.set_defaults(func=_guard(cmd_stop))

    d = sub.add_parser("delete", parents=parents, help="delete a run folder")
    d.add_argument("run")
    d.add_argument("--yes", action="store_true", help="don't ask")
    d.add_argument("--force", action="store_true", help="delete even if it looks like it is still running")
    d.set_defaults(func=_guard(cmd_delete))


# --------------------------------------------------------------------------- plumbing


def _guard(fn):
    def run(args) -> int:
        try:
            return fn(args)
        except (WorkbenchError, UnicodeDecodeError) as e:
            if getattr(args, "json", False):
                print(json.dumps({"error": str(e)}))
            else:
                print(f"wb: {e}", file=sys.stderr)
            return 2
    return run


def _store(args) -> RunStore:
    if getattr(args, "runs", None):
        return RunStore(args.runs)
    return RunStore.for_model(args.file)


def _color(args) -> bool:
    return sys.stdout.isatty() and not args.json and not os.environ.get("NO_COLOR")


def _paint(text: str, code: str, on: bool) -> str:
    return f"\x1b[{code}m{text}\x1b[0m" if on else text


_STATUS_COLOR = {"running": "36", "finished": "32", "failed": "31", "stopped": "33", "diverged": "35"}


def _when(iso: str | None) -> str:
    if not iso:
        return "-"
    try:
        t = _dt.datetime.fromisoformat(iso)
    except ValueError:
        return iso
    if t.date() == _dt.datetime.now(t.tzinfo).date():
        return t.strftime("%H:%M:%S")
    return t.strftime("%m-%d %H:%M")


def _dur(s) -> str:
    if s is None:
        return "-"
    s = int(round(s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _pct(v) -> str:
    x = number(v)
    return "-" if x is None else f"{x * 100:.2f}%"


def _num(v, digits=4) -> str:
    x = number(v)
    if x is None:
        return "-" if v is None else str(v)
    if x != x or x in (float("inf"), float("-inf")):
        return str(v)
    return f"{x:.{digits}g}" if abs(x) >= 1e4 or (x and abs(x) < 1e-3) else f"{x:.{digits}f}"


def _fmt_metric(key: str, v) -> str:
    return _pct(v) if "acc" in key else _num(v)


def _table(rows: list[tuple], right: set[int] = frozenset()) -> list[str]:
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    out = []
    for r in rows:
        cells = [str(c).rjust(w) if i in right else str(c).ljust(w) for i, (c, w) in enumerate(zip(r, widths))]
        out.append("  ".join(cells).rstrip())
    return out


def _cut(s: str, n: int) -> str:
    return s if len(s) <= n else s[: max(n - 1, 1)] + "…"


def _parse_input(s):
    """`--input` for training: one shape (`1,28,28` or `x=1,28,28`)."""
    from .inputs import parse

    return train_input_shape(parse(s))


def train_input_shape(entries) -> list[int] | None:
    """The one input shape the trainer can use from input entries (wb.inputs). The trainer
    feeds one float input, so several inputs or a dtype are refused with a clear message."""
    from .inputs import format_entries

    if not entries:
        return None
    if len(entries) > 1:
        raise WorkbenchError(f"wb train supports models with one input (got --input {format_entries(entries)}); "
                             "train a multi-input model with your own loop and wb.init()/wb.log()")
    if entries[0].dtype or entries[0].shape is None:
        raise WorkbenchError(f"wb train feeds float inputs, so --input takes a shape only "
                             f"(got {format_entries(entries)})")
    return list(entries[0].shape)


# --------------------------------------------------------------------------- train


def cmd_train(args) -> int:
    from .train import TrainConfig, event_printer, train

    cfg = {}
    for f in fields(TrainConfig):
        v = getattr(args, f.name, None)
        if v is not None:
            cfg[f.name] = v
    if args.class_name:
        cfg["class_name"] = args.class_name
    if args.input:
        cfg["input_shape"] = _parse_input(args.input)
    if args.stdin:
        source = sys.stdin.buffer.read()
        model_file = args.file
    else:
        if not os.path.exists(args.file):
            raise WorkbenchError(f"{args.file} not found (use -f to point at your model file)")
        source, model_file = Path(args.file), None
    events = event_printer(sys.stdout) if args.json else None
    try:
        run = train(source, cfg, name=args.name, resume=args.resume, runs_dir=args.runs,
                    model_file=model_file, verbose=not args.json, events=events)
    except KeyboardInterrupt:
        return 130
    except WorkbenchError:
        raise
    except Exception as e:  # the user's model failed while training; the run is marked failed
        msg = f"training failed: {type(e).__name__}: {e}"
        if args.json:
            print(json.dumps({"event": "error", "error": msg}))
        else:
            print(f"wb: {msg}", file=sys.stderr)
        return 1
    return 0 if run.status in ("finished", "stopped") else 1


# --------------------------------------------------------------------------- runs / show


def cmd_runs(args) -> int:
    store = _store(args)
    rows = store.table(status=args.status)
    if args.json:
        print(json.dumps(clean({"runs_dir": str(store.root), "runs": rows}), indent=2))
        return 0
    if not rows:
        print(f"no runs yet in {store.root} (start one with: wb train)")
        return 0
    color = _color(args)
    head = ("name", "status", "steps", "best val", "final loss", "started", "duration", "code change")
    width = shutil.get_terminal_size((120, 20)).columns
    body = []
    for r in rows:
        change = r["changes"]
        if r.get("parent"):
            change = f"resumed {r['parent']['run']}@{r['parent']['step']}" + \
                     ("" if change == "same code" else f"; {change}")
        body.append([r["name"], r["status"], "-" if r["step"] is None else str(r["step"]), _pct(r["best_val_acc"]),
                     _num(r["final_loss"]), _when(r["started_at"]), _dur(r["duration_s"]), change])
    if sys.stdout.isatty():  # fit the code-change column to the terminal; piped output keeps it whole
        fixed = sum(max(len(row[i]) for row in [head, *body]) + 2 for i in range(len(head) - 1))
        room = max(width - fixed - 1, 30)
        for b in body:
            b[-1] = _cut(b[-1], room)
    lines = _table([head] + [tuple(b) for b in body], right={2, 3, 4, 6})
    print(lines[0])
    for line, r in zip(lines[1:], rows):
        st = r["status"]
        if color:
            line = line.replace(st, _paint(st, _STATUS_COLOR.get(st, "0"), True), 1)
        print(line)
    return 0


def _show_data(store: RunStore, run) -> dict:
    runs = store.list()
    meta = next((m for m in runs if m["name"] == run.name), run.meta)
    prev = store.previous(meta, runs)
    changes = store.changes(prev, meta) if prev else None
    cps = []
    for c in meta.get("checkpoints", []):
        w = run.dir / c["weights"]
        cps.append({**c, "path": str(w), "bytes": w.stat().st_size if w.is_file() else None,
                    "state_path": str(run.dir / c["state"]) if c.get("state") else None})
    rows = run.metrics()
    return {"run": meta, "dir": str(run.dir), "summary": summarize(meta),
            "compared_to": prev["name"] if prev else None, "changes": changes,
            "checkpoints": cps, "metrics_rows": len(rows), "last_metrics": rows[-1] if rows else None,
            "stop_requested": run.stop_requested()}


def cmd_show(args) -> int:
    store = _store(args)
    run, _ = store.resolve(args.run)
    d = _show_data(store, run)
    if args.json:
        print(json.dumps(clean(d), indent=2))
        return 0
    m, color = d["run"], _color(args)
    st = m["status"]
    print(f"{m['name']}  {_paint(st, _STATUS_COLOR.get(st, '0'), color)}   {d['dir']}")
    tr = m.get("trainer") or {}
    rows = [
        ("model", f"{m.get('model_file') or '-'}  ({m.get('model_class') or '?'}, {(m.get('code_hash') or '-')[:19]})"),
        ("started", f"{m.get('started_at')}   ended {m.get('ended_at') or '-'}   duration {_dur(d['summary']['duration_s'])}"),
        ("host", f"{(m.get('host') or {}).get('hostname', '-')}  torch {(m.get('host') or {}).get('torch', '-')}"),
        ("source", m.get("source") or "-"),
        ("steps", f"{m.get('step') if m.get('step') is not None else '-'}"
                  + (f" of {tr['total_steps']}" if tr.get("total_steps") else "")
                  + (f"   epoch {m['epoch']:.2f}" if isinstance(m.get("epoch"), (int, float)) else "")
                  + (f"   {tr['steps_per_second']} steps/s" if tr.get("steps_per_second") else "")),
    ]
    if m.get("parent"):
        rows.append(("parent", f"{m['parent']['run']}@{m['parent']['step']}"))
    if tr:
        rows.append(("trainer", f"loss {tr.get('loss')}  {tr.get('params', 0):,} params  "
                                f"{tr.get('train_size', 0):,} train / {tr.get('val_size', 0):,} val"))
    if m.get("stop_reason"):
        rows.append(("stopped", m["stop_reason"]))
    if m.get("error"):
        rows.append(("error", _paint(m["error"], "31", color)))
    for k, v in rows:
        print(f"  {k:<9} {v}")
    print()
    print("config")
    for k, v in (m.get("config") or {}).items():
        if v is not None:
            print(f"  {k:<17} {v}")
    print()
    keys = list(dict.fromkeys(list(m.get("final_metrics", {})) + list(m.get("best_metrics", {}))))
    if keys:
        t = [("metric", "final", "best", "at step")]
        for k in keys:
            b = m.get("best_metrics", {}).get(k) or {}
            t.append((k, _fmt_metric(k, m["final_metrics"].get(k)), _fmt_metric(k, b.get("value")) if b else "-",
                      str(b.get("step", "-"))))
        print("\n".join("  " + l for l in _table(t, right={1, 2, 3})))
        print()
    if d["compared_to"]:
        print(f"code vs {d['compared_to']}: {d['changes']['summary']}")
        print()
    if d["checkpoints"]:
        t = [("step", "epoch", "val acc", "size", "file")]
        for c in d["checkpoints"]:
            ep = c.get("epoch")
            t.append((str(c["step"]), f"{ep:.2f}" if isinstance(ep, (int, float)) else "-",
                      _pct(c.get("metrics", {}).get("val/acc")),
                      f"{c['bytes'] / 1024:.0f} KB" if c.get("bytes") else "-", c["weights"]))
        print("checkpoints")
        print("\n".join("  " + l for l in _table(t, right={0, 1, 2, 3})))
    else:
        print("checkpoints  none")
    return 0


def cmd_report(args) -> int:
    from tempfile import NamedTemporaryFile

    from .report import build_report

    store = _store(args)
    run, step = store.resolve(args.run)
    if step is not None:
        raise WorkbenchError("report takes a run name without @STEP")
    path = args.html if args.html is not None else run.dir / "report.html"
    temporary = None
    try:
        page = build_report(run, store)
        with NamedTemporaryFile(mode="w", dir=path.parent, suffix=".wb-tmp", delete=False,
                                encoding="utf-8", newline="\n") as stream:
            temporary = Path(stream.name)
            stream.write(page)
        temporary.replace(path)
    except OSError as exc:
        raise WorkbenchError(f"cannot export report to {path}: {exc}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(path)
    return 0


# --------------------------------------------------------------------------- compare


def compare_data(store: RunStore, a, b) -> dict:
    ma, mb = a.meta, b.meta
    ca, cb = ma.get("config") or {}, mb.get("config") or {}
    config = [{"key": k, "a": ca.get(k), "b": cb.get(k)} for k in dict.fromkeys(list(ca) + list(cb))
              if ca.get(k) != cb.get(k)]
    code = store.changes(ma, mb)
    keys = list(dict.fromkeys([*ma.get("final_metrics", {}), *mb.get("final_metrics", {})]))
    metrics = {}
    for k in keys:
        metrics[k] = {
            "a_final": ma.get("final_metrics", {}).get(k), "b_final": mb.get("final_metrics", {}).get(k),
            "a_best": (ma.get("best_metrics", {}).get(k) or {}).get("value"),
            "b_best": (mb.get("best_metrics", {}).get(k) or {}).get("value"),
        }
    ea = {r["step"]: r for r in a.metrics() if "val/acc" in r or "val/loss" in r}
    eb = {r["step"]: r for r in b.metrics() if "val/acc" in r or "val/loss" in r}
    evals = []
    for s in sorted(set(ea) | set(eb)):
        evals.append({"step": s,
                      "a": {k: ea[s][k] for k in ("val/acc", "val/loss") if s in ea and k in ea[s]} or None,
                      "b": {k: eb[s][k] for k in ("val/acc", "val/loss") if s in eb and k in eb[s]} or None})
    return {"a": summarize(ma), "b": summarize(mb), "config": config, "code": code, "metrics": metrics,
            "evals": evals}


def cmd_compare(args) -> int:
    store = _store(args)
    a, _ = store.resolve(args.a)
    b, _ = store.resolve(args.b)
    d = compare_data(store, a, b)
    if args.json:
        print(json.dumps(clean(d), indent=2))
        return 0
    color = _color(args)
    A, B = a.name, b.name
    print(f"{A} ({d['a']['status']})  vs  {B} ({d['b']['status']})")
    print()
    print("config")
    if d["config"]:
        print("\n".join("  " + l for l in _table([("setting", A, B)] +
                                                [(c["key"], str(c["a"]), str(c["b"])) for c in d["config"]])))
    else:
        print("  same settings")
    print()
    print("code")
    code = d["code"]
    if code["layers"]:
        for ch in code["layers"]:
            print(f"  {ch['text']}")
    else:
        print(f"  {code['summary']}")
    if code.get("diff"):
        print()
        for line in code["diff"].splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                line = _paint(line, "32", color)
            elif line.startswith("-") and not line.startswith("---"):
                line = _paint(line, "31", color)
            print("  " + line)
    print()
    print("metrics")
    t = [("metric", f"{A} final", f"{B} final", f"{A} best", f"{B} best")]
    t.append(("steps", str(d["a"]["step"]), str(d["b"]["step"]), "", ""))
    t.append(("duration", _dur(d["a"]["duration_s"]), _dur(d["b"]["duration_s"]), "", ""))
    for k, v in d["metrics"].items():
        t.append((k, _fmt_metric(k, v["a_final"]), _fmt_metric(k, v["b_final"]),
                  _fmt_metric(k, v["a_best"]) if v["a_best"] is not None else "-",
                  _fmt_metric(k, v["b_best"]) if v["b_best"] is not None else "-"))
    print("\n".join("  " + l for l in _table(t, right={1, 2, 3, 4})))
    if d["evals"]:
        print()
        print("validation over time")
        t = [("step", f"{A} val acc", f"{B} val acc", f"{A} val loss", f"{B} val loss")]
        for e in d["evals"]:
            ra, rb = e["a"] or {}, e["b"] or {}
            t.append((str(e["step"]), _pct(ra.get("val/acc")), _pct(rb.get("val/acc")),
                      _num(ra.get("val/loss")), _num(rb.get("val/loss"))))
        print("\n".join("  " + l for l in _table(t, right={0, 1, 2, 3, 4})))
    return 0


# --------------------------------------------------------------------------- restore / stop / delete


def cmd_restore(args) -> int:
    store = _store(args)
    run, step = store.resolve(args.run)
    code = args.code or not args.weights
    weights = args.weights or not args.code
    target = args.to
    if target is None:
        # the model file the user points at (-f), else the one the run was trained from
        given = Path(args.file)
        target = given if (given.exists() or args.file != "model.py") else (run.meta.get("model_file") or given)
    res = restore(run, step, code=code, weights=weights, target=target)
    if args.json:
        print(json.dumps(res, indent=2))
        return 0
    if res["code"]:
        c = res["code"]
        if not c["changed"]:
            print(f"code     {c['path']} is already {run.name}'s code; nothing to do")
        else:
            print(f"code     wrote {run.name}'s model.py to {c['path']}")
            if c["backup"]:
                print(f"         the previous file is saved as {c['backup']}")
    if res["weights"]:
        w = res["weights"]
        print(f"weights  copied {run.name}@{w['step']} to {w['path']}")
        if w["backup"]:
            print(f"         the previous weights are saved as {w['backup']}")
        print(f"         (to keep training from here instead: wb train --resume {run.name}@{w['step']})")
    return 0


def cmd_stop(args) -> int:
    store = _store(args)
    run, _ = store.resolve(args.run)
    store.stop(run.name)
    if args.json:
        print(json.dumps({"run": run.name, "stop_file": str(run.stop_path)}))
    else:
        print(f"asked {run.name} to stop; it will save a checkpoint and end as 'stopped'")
    return 0


def cmd_delete(args) -> int:
    store = _store(args)
    run, _ = store.resolve(args.run)
    if not args.yes:
        if args.json or not sys.stdin.isatty():
            raise WorkbenchError(f"add --yes to delete {run.name} ({run.dir})")
        answer = input(f"delete {run.name} and everything in {run.dir}? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("not deleted")
            return 1
    store.delete(run.name, force=args.force)
    if args.json:
        print(json.dumps({"deleted": run.name}))
    else:
        print(f"deleted {run.name}")
    return 0
