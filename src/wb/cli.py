"""`wb` command line: inspect and edit a model file without any UI.

    wb inspect                          # reads ./model.py
    wb set conv2.out_channels 64        # edits it, with the ripple
    wb add BatchNorm2d --after conv1
    wb remove dropout
    wb rename fc1 head
    wb move dropout --after fc1
Add --dry-run to see the diff without writing, --json for front ends.
"""
from __future__ import annotations

import argparse
import codecs
import json
import os
import sys

from . import probe_cli
from typing import TYPE_CHECKING

from .errors import WorkbenchError

if TYPE_CHECKING:  # torch is imported lazily so `wb runs`/`wb stop`/`--help` start fast
    from .edits import EditResult

_COLOR = {"edit": "36", "ripple": "33", "shape": "90", "warning": "31"}


def _read(path: str) -> tuple[str, bool]:
    with open(path, "rb") as f:
        raw = f.read()
    bom = raw.startswith(codecs.BOM_UTF8)
    return raw[3 if bom else 0:].decode("utf-8"), bom


def _write(path: str, code: str, bom: bool) -> None:
    tmp = path + ".wb-tmp"
    with open(tmp, "wb") as f:
        f.write((codecs.BOM_UTF8 if bom else b"") + code.encode("utf-8"))
    os.replace(tmp, path)


def _shape(s) -> str:
    if s is None:
        return "-"
    if isinstance(s, list) and all(isinstance(d, int) for d in s):
        return "[" + ", ".join(map(str, s)) + "]"
    return str(s)


def _paint(text: str, code: str, on: bool) -> str:
    return f"\x1b[{code}m{text}\x1b[0m" if on else text


def _format_describe(d: dict, path: str, color: bool) -> str:
    inputs = d.get("inputs") or []
    if len(inputs) > 1:
        given = "inputs " + ", ".join(f"{i['name']} {_shape(i['shape'])}"
                                      + ("" if i["dtype"] == "float32" else f" {i['dtype']}") for i in inputs)
    else:
        given = f"input {_shape(d['input_shape'])}"
    out = [f"{d['class']}  {path}:{d['class_line']}   {given} → "
           f"output {_shape(d['output_shape'])}   {d['total_params']:,} params", ""]
    rows = [("line", "layer", "type", "arguments", "in", "out", "params")]
    for l in d["layers"]:
        args = ", ".join(f"{a['name']}={a['code']}" if a["keyword"] else a["code"] for a in l["args"])
        if not l["known"]:
            args = "(not a torch.nn layer)"
        elif l["container"]:
            args = "(container)"
        params = "-" if l["params"] is None else f"{l['params']:,}"
        rows.append((str(l["line"]), l["path"], l["type"], args, _shape(l["in"]), _shape(l["out"]), params))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        cells = [r[0].rjust(widths[0])] + [c.ljust(w) for c, w in zip(r[1:-1], widths[1:-1])] + \
                [r[-1].rjust(widths[-1])]
        out.append("  ".join(cells).rstrip())
    out += ["", "forward"]
    w = max((len(f["code"]) for f in d["forward"]), default=0)
    for f in d["forward"]:
        out.append(f"  {f['line']:>4}  {f['code'].ljust(w)}   {_shape(f['shape'])}")
    if d["error"]:
        line = d["error"]["line"]
        out += ["", _paint(f"error{f' at line {line}' if line else ''}: {d['error']['message']}", "31", color)]
    return "\n".join(out) + "\n"


def _print_describe(d: dict, path: str, color: bool) -> None:
    print(_format_describe(d, path, color), end="")


def _print_edit(r: EditResult, path: str, dry: bool, color: bool) -> None:
    shapes = [n for n in r.notes if n.kind == "shape"]
    for n in r.notes:
        if n.kind == "shape":
            continue
        where = f"  (line {n.line})" if n.line else ""
        print(_paint(f"{n.kind:<8}", _COLOR[n.kind], color) + n.text + where)
    if shapes:
        print(_paint(f"{'shapes':<8}", _COLOR["shape"], color) +
              f"{len(shapes)} shape comment{'s' if len(shapes) != 1 else ''} updated")
    if not r.changed:
        return
    print()
    for line in r.diff(os.path.basename(path)).splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            line = _paint(line, "32", color)
        elif line.startswith("-") and not line.startswith("---"):
            line = _paint(line, "31", color)
        print(line)
    print()
    print("dry run: nothing written" if dry else f"wrote {path}")


def _parse_input(s: str | list[str] | None):
    """`--input` (repeatable) as options: a shape tuple for the plain `--input 1,28,28`,
    else [{name, shape, dtype}] (see wb.inputs), e.g. from `--input img=3,32,32 --input meta=10`."""
    from .inputs import cli_value

    return cli_value(s)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-f", "--file", default="model.py", help="model file (default: model.py)")
    common.add_argument("--class", dest="class_name", help="model class, if the file has several")
    common.add_argument("--input", action="append", metavar="[NAME=]SHAPE[:DTYPE]",
                        help="input shape without batch, e.g. 1,28,28 or x=16:long; repeat it (or "
                             "separate with spaces) for a forward() with several inputs: "
                             "--input img=3,32,32 --input meta=10")
    common.add_argument("--json", action="store_true", help="print JSON for front ends")
    common.add_argument("--stdin", action="store_true",
                        help="read the code from stdin (e.g. an unsaved editor buffer); never writes the file")
    edit = argparse.ArgumentParser(add_help=False)
    edit.add_argument("--dry-run", action="store_true", help="show the change, don't write it")

    ap = argparse.ArgumentParser(prog="wb", description="PyTorch workbench: your model.py, made visible.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect", parents=[common], help="list layers, shapes and line numbers")
    s = sub.add_parser("set", parents=[common, edit], help="set a layer argument, e.g. conv2.out_channels 64")
    s.add_argument("target", help="layer.parameter, e.g. conv2.out_channels")
    s.add_argument("value", help="new value as Python, e.g. 64 or (5, 5)")
    a = sub.add_parser("add", parents=[common, edit], help="add a torch.nn layer after another")
    a.add_argument("type", help="torch.nn class, e.g. BatchNorm2d")
    a.add_argument("--after", required=True, help="existing layer to put it after")
    a.add_argument("--name", help="attribute name (default: picked for you, e.g. bn1)")
    a.add_argument("--arg", action="append", default=[], metavar="NAME=VALUE",
                   help="constructor argument; repeatable")
    r = sub.add_parser("remove", parents=[common, edit], help="remove a layer")
    r.add_argument("layer")
    mv = sub.add_parser("move", parents=[common, edit], help="move a layer to run after another one")
    mv.add_argument("layer")
    mv.add_argument("--after", required=True, help="the layer it should come right after")
    n = sub.add_parser("rename", parents=[common, edit], help="rename a layer attribute")
    n.add_argument("layer")
    n.add_argument("new_name")
    probe_cli.register(sub, common)
    from .runs_cli import register as register_runs
    register_runs(sub, common)
    from .server_cli import register as register_server
    register_server(sub, common)
    return ap


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    if hasattr(args, "func"):  # commands registered by other modules (runs_cli, ...)
        return args.func(args)
    color = sys.stdout.isatty() and not args.json and not os.environ.get("NO_COLOR")
    try:
        if args.stdin:
            code, bom = sys.stdin.buffer.read().decode("utf-8-sig"), False
            if args.cmd != "inspect":
                args.dry_run = True
        else:
            if not os.path.exists(args.file):
                raise WorkbenchError(f"{args.file} not found (use -f to point at your model file)")
            code, bom = _read(args.file)
        from .describe import describe
        from .edits import insert_layer, move_layer, remove_layer, rename_layer, set_arg

        opts = {"class_name": args.class_name, "input_shape": _parse_input(args.input),
                "filename": args.file}
        if getattr(args, "handler", None):  # subcommands that live in their own module
            return args.handler(args, code, opts)
        if args.cmd == "inspect":
            d = describe(code, **opts)
            if args.json:
                print(json.dumps(d, indent=2))
            else:
                _print_describe(d, args.file, color)
            return 1 if d["error"] else 0

        if args.cmd == "set":
            layer, dot, param = args.target.rpartition(".")
            if not dot or not layer:
                raise WorkbenchError("target should look like conv2.out_channels")
            result = set_arg(code, layer, param, args.value, **opts)
        elif args.cmd == "add":
            kv = {}
            for item in args.arg:
                k, eq, v = item.partition("=")
                if not eq:
                    raise WorkbenchError(f"--arg should look like name=value (got {item!r})")
                kv[k.strip()] = v.strip()
            result = insert_layer(code, args.after, args.type, kv, args.name, **opts)
        elif args.cmd == "remove":
            result = remove_layer(code, args.layer, **opts)
        elif args.cmd == "move":
            result = move_layer(code, args.layer, args.after, **opts)
        else:
            result = rename_layer(code, args.layer, args.new_name, **opts)

        if result.changed and not args.dry_run:
            _write(args.file, result.new_code, bom)
        if args.json:
            print(json.dumps({**result.to_dict(), "written": result.changed and not args.dry_run}, indent=2))
        else:
            _print_edit(result, args.file, args.dry_run, color)
        return 0
    except (WorkbenchError, UnicodeDecodeError) as e:
        if args.json:
            print(json.dumps({"error": str(e)}))
        else:
            print(f"wb: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
