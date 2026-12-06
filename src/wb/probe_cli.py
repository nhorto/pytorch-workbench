"""`wb probe`: run the model on one probe input and show what each layer sees.

    wb probe                              # ./model.py, random weights (seed 0), digit 7
    wb probe --weights run.safetensors --digit 3
    wb probe --image photo.png --html probe.html
    wb probe --sample mnist:123           # a real dataset example (also fashion-mnist, fake)
    wb probe --json                       # everything, for front ends
    wb probe --max-bytes 500k             # a smaller size budget for the whole report (default 2M)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .errors import WorkbenchError


def register(sub, common) -> None:
    """Add the `probe` subcommand to an argparse subparsers object."""
    p = sub.add_parser("probe", parents=[common],
                       help="run the model on a probe input; show activations per layer")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--digit", type=int, choices=range(10), metavar="0-9",
                     help="synthetic hand-drawn digit to feed in (default 7)")
    src.add_argument("--image", metavar="PATH", help=".png/.jpg (resized to fit) or a model-ready .npy")
    src.add_argument("--sample", metavar="NAME[:SPLIT]:INDEX",
                     help="a real dataset example, e.g. mnist:123 or fashion-mnist:train:5 "
                          "(datasets: mnist, fashion-mnist, fake; split: train, val or test, default test)")
    p.add_argument("--weights", metavar="PATH", help=".safetensors or .pt state_dict (default: random init)")
    p.add_argument("--run", metavar="RUN[@STEP]",
                   help="use a run's checkpoint (default: its last) and its code snapshot")
    p.add_argument("--current-code", action="store_true",
                   help="with --run: use the current model file instead of the run's code snapshot")
    p.add_argument("--runs", metavar="DIR", help="runs folder (default: runs/ next to the model file)")
    p.add_argument("--seed", type=int, default=0, help="seed for random init and noise (default 0)")
    p.add_argument("--max-channels", type=int, default=16, help="channels kept per tensor (default 16)")
    p.add_argument("--max-hw", type=int, default=64, help="largest map side kept (default 64)")
    p.add_argument("--max-vector", type=int, default=4096, help="longest vector kept (default 4096)")
    p.add_argument("--max-bytes", type=parse_bytes, metavar="N",
                   help="size budget for the whole report as JSON, e.g. 500k or 2M (default 2M; 0: none). "
                        "Over it, maps are shrunk and then some values kept as stats only")
    p.add_argument("--html", metavar="OUT", help="also write a self-contained HTML page of the feature maps")
    p.set_defaults(handler=run)


def run(args, code: str, opts: dict) -> int:
    from .probe import probe

    weights = args.weights
    if args.run:
        from .runs import RunStore

        if args.weights:
            raise WorkbenchError("use either --run or --weights, not both")
        store = RunStore(args.runs) if args.runs else RunStore.for_model(os.path.abspath(opts["filename"]))
        found, step = store.resolve(args.run)
        cp = found.checkpoint_at(step)
        weights = str(found.dir / cp["weights"])
        if not args.current_code:
            snap = found.code()
            if snap is not None:
                code = snap.decode("utf-8-sig")
                opts = {**opts, "filename": str(found.dir / "model.py")}

    budget = {} if args.max_bytes is None else {"max_bytes": args.max_bytes}
    r = probe(code, **opts, weights=weights, seed=args.seed, digit=args.digit, image=args.image,
              sample=args.sample, max_channels=args.max_channels, max_hw=args.max_hw,
              max_vector=args.max_vector, **budget)
    if args.html:
        from .probe_html import to_html

        with open(args.html, "w", encoding="utf-8", newline="\n") as f:
            f.write(to_html(r))
    if args.json:
        print(json.dumps(r, separators=(",", ":")))
    else:
        print_table(r, opts.get("filename", ""))
        if args.html:
            print(f"\nwrote {os.path.abspath(args.html)}")
    if args.json and args.html:
        print(f"wrote {os.path.abspath(args.html)}", file=sys.stderr)
    return 1 if r["error"] else 0


def parse_bytes(text: str) -> int:
    """"2000000", "500k", "2M", "1.5MB" -> bytes (k = 1000)."""
    t = str(text).strip().lower().removesuffix("b")
    mult = {"k": 1000, "m": 1000 ** 2, "g": 1000 ** 3}.get(t[-1:], 1)
    try:
        n = float(t[:-1] if mult > 1 else t)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a size: {text!r} (try 500k or 2M)") from None
    if n < 0:
        raise argparse.ArgumentTypeError("the size should not be negative")
    return int(n * mult)


def _shape(s) -> str:
    return "-" if s is None else "[" + ", ".join(map(str, s)) + "]"


def _num(x) -> str:
    return "-" if x is None else f"{x:.3g}"


def sample_label(inp: dict) -> str:
    """How to name a sample input: "mnist test #123" for a dataset example, else "sample"."""
    if inp.get("dataset") is None:
        return "sample"
    return f"{inp['dataset']} {inp.get('split')} #{inp.get('index')}"


def print_table(r: dict, path: str) -> None:
    inp = r["input"] or {}
    def what(i):
        return {"digit": f"digit {i.get('digit')}", "image": i.get("path"), "npy": i.get("path"),
                "sample": sample_label(i), "noise": "noise", "tokens": "token ids",
                "mask": "mask"}.get(i.get("source"), "-")

    w = r["weights"] or {}
    wtxt = f"random (seed {r['seed']})" if w.get("source") == "random" else w.get("path", "state_dict")
    many = r.get("inputs") or []
    if len(many) > 1:
        given = "inputs " + ", ".join(f"{i['name']} {_shape(i['shape'])} {i['dtype']} ({what(i)})" for i in many)
    else:
        given = f"input {_shape(r['input_shape'])} ({what(inp)}, normalize {inp.get('normalize')})"
    print(f"{r['class']}  {path}   {given} → output {_shape(r['output_shape'])}   weights {wtxt}")
    for key in ("missing", "unexpected"):
        if w.get(key):
            print(f"  {key} keys: {', '.join(w[key])}")
    for m in w.get("mismatched", []):
        print(f"  not loaded (shape): {m['key']} file {_shape(m['got'])} vs model {_shape(m['expected'])}")
    for i in many if len(many) > 1 else [inp]:
        for n in i.get("notes", []):
            print(f"  input{' ' + i['name'] if len(many) > 1 else ''}: {n}")
    print()
    t = r["tensors"]
    rows = [("step", "shape", "mean", "std", "zero%", "kept")]
    seen = set()
    pairs = []  # (row name, tensor id): the first tensor of each step, every input
    for step in r["steps"]:
        if step["kind"] == "module":
            pairs += [(f"{step['path']} ({step['type']})", tid) for tid in step["outputs"][:1]]
        elif step["kind"] == "line":
            ids = [v for v in step["values"].values() if isinstance(v, str)]
            pairs += [(f"L{step['line']}  {step['code']}", tid) for tid in ids[:1]]
        else:
            vals = step["values"]
            pairs += [(f"input {k}" if len(vals) > 1 else "input", tid) for k, tid in vals.items()]
    for name, tid in pairs:
        if len(name) > 44:
            name = name[:43] + "…"
        td = t[tid]
        s = td["stats"]
        kept = "same" if tid in seen else ""
        if not kept and td.get("dropped"):
            kept = "stats only"
        elif not kept and td.get("channels_total") and len(td.get("channels_shown", [])) < td["channels_total"]:
            kept = f"{len(td.get('channels_shown', []))}/{td['channels_total']} ch"
        if s["nan"] or s["inf"]:
            kept += f" NaN {s['nan']} inf {s['inf']}"
        seen.add(tid)
        rows.append((name, _shape(td["shape"]), _num(s["mean"]), _num(s["std"]),
                     f"{s['zero_frac'] * 100:.1f}", kept.strip()))
    widths = [max(len(r_[i]) for r_ in rows) for i in range(len(rows[0]))]
    for row in rows:
        cells = [row[0].ljust(widths[0]), row[1].ljust(widths[1])] + \
                [c.rjust(wd) for c, wd in zip(row[2:5], widths[2:5])] + [row[5]]
        print("  ".join(cells).rstrip())
    b = r.get("budget")
    if b:
        print(f"\nsize budget  {b['used_bytes']:,} of {b['max_bytes']:,} bytes"
              f"{' (still over: stats alone are bigger)' if b['over'] else ''}: {'; '.join(b['applied'])}")
    if r["prediction"]:
        top = "   ".join(f"{p['class']}: {p['prob'] * 100:.1f}%" for p in r["prediction"]["top"])
        print(f"\nprediction  {top}")
    if r["error"]:
        ln = r["error"]["line"]
        print(f"\nerror{f' at line {ln}' if ln else ''}: {r['error']['message']}")
    tm = r["timings_ms"]
    print("\ntimings (ms)  " + "  ".join(f"{k} {v:.1f}" for k, v in tm.items()))
