"""Models whose forward() takes several inputs: `def forward(self, x, mask):`."""
import json
from pathlib import Path

import pytest

from wb import describe
from wb.cli import _parse_input, main
from wb.edits import set_arg
from wb.errors import WorkbenchError
from wb.graph import build_graph
from wb.inputs import Entry, normalize, parse
from wb.probe import probe
from wb.runs_cli import _parse_input as train_input
from wb.source import Parsed
from wb.trace import resolve_inputs, trace

FIX = Path(__file__).parent / "fixtures"
CODE = (FIX / "masked_tokens.py").read_text(encoding="utf-8")
TWO = [{"name": "x", "shape": [16], "dtype": "int64"}, {"name": "mask", "shape": [16], "dtype": "bool"}]

IMAGE_META = '''import torch
import torch.nn as nn

INPUT_SHAPE = {"img": (3, 8, 8), "meta": (5,)}


class ImageMeta(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.meta = nn.Linear(5, 6)
        self.head = nn.Linear(4 * 8 * 8 + 6, 2)

    def forward(self, img, meta):
        a = torch.flatten(torch.relu(self.conv(img)), 1)
        b = torch.relu(self.meta(meta))
        return self.head(torch.cat([a, b], dim=1))
'''


def write(path: Path, text: str) -> Path:
    path.write_bytes(text.encode("utf-8"))
    return path


# --------------------------------------------------------------------------- parse


def test_forward_args_and_declared_inputs():
    p = Parsed(CODE)
    assert [(a.name, a.required) for a in p.forward_args()] == [("x", True), ("mask", True),
                                                                 ("temperature", False)]
    d = p.declared_inputs()
    assert d["x"] == Entry("x", (16,), "long") and d["mask"] == Entry("mask", (16,), "bool")
    assert "temperature" not in d
    assert p.input_shape() == (16,) and p.input_dtype() == "long"  # the first input, as before
    assert [(a.name, e.shape, e.dtype) for a, e in p.input_spec()] == [("x", (16,), "long"),
                                                                       ("mask", (16,), "bool")]


def test_input_shape_and_dtype_dicts_and_multiline_signature():
    p = Parsed(IMAGE_META)
    assert [(e.name, e.shape) for _, e in p.input_spec()] == [("img", (3, 8, 8)), ("meta", (5,))]
    code = IMAGE_META.replace("    def forward(self, img, meta):",
                              "    def forward(\n        self,\n        img,  # img: [3, 8, 8]\n"
                              "        meta,  # meta: [5] double\n    ):")
    code = code.replace('INPUT_SHAPE = {"img": (3, 8, 8), "meta": (5,)}', 'INPUT_DTYPE = {"img": "half"}')
    d = Parsed(code).declared_inputs()
    assert d["img"] == Entry("img", (3, 8, 8), "half") and d["meta"] == Entry("meta", (5,), "double")


def test_optional_argument_is_traced_only_with_a_shape():
    t = trace(Parsed(CODE))
    assert t.inputs == TWO and t.error is None
    assert t.line_shapes.get(26) is None  # `s = s / temperature` did not run
    inputs = resolve_inputs(Parsed(CODE), "temperature=1")
    assert [(i.name, i.keyword) for i in inputs] == [("x", False), ("mask", False), ("temperature", False)]
    t = trace(Parsed(CODE), "temperature=1")
    assert t.error is None and t.line_shapes[26] == [16]


def test_skipped_optional_argument_passes_the_rest_by_keyword():
    code = CODE.replace("def forward(self, x, mask, temperature=None):  # x: [16] long, mask: [16] bool",
                        "def forward(self, x, temperature=None, mask=None):  # x: [16] long, mask: [16] bool")
    code = code.replace("        if temperature is not None:\n", "        if mask is None:\n            raise ValueError\n"
                        "        if temperature is not None:\n")
    inputs = resolve_inputs(Parsed(code))
    assert [(i.name, i.keyword) for i in inputs] == [("x", False), ("mask", True)]
    assert trace(Parsed(code)).error is None


def test_old_single_input_conventions_still_work():
    model = (FIX / "model.py").read_text(encoding="utf-8")
    assert Parsed(model).input_shape() == (1, 28, 28)
    renamed = model.replace("def forward(self, x):", "def forward(self, inp):").replace("(x)", "(inp)")
    assert Parsed(renamed).input_shape() == (1, 28, 28)  # the comment's name need not match
    t = trace(Parsed(model), (1, 32, 32))
    assert t.input_shape == [1, 32, 32] and t.inputs == [{"name": "x", "shape": [1, 32, 32], "dtype": "float32"}]


def test_a_forward_argument_without_shape_is_a_clear_error():
    code = CODE.replace("  # x: [16] long, mask: [16] bool", "  # x: [16] long")
    with pytest.raises(WorkbenchError) as e:
        describe(code)
    msg = str(e.value)
    assert "unknown input shape for forward() argument 'mask'" in msg
    assert "--input mask=" in msg and "INPUT_SHAPE" in msg
    assert describe(code, input_shape="mask=16:bool")["inputs"] == TWO  # an override fills the gap


# --------------------------------------------------------------------------- describe, edits, graph


def test_describe_json_has_inputs_and_keeps_input_shape():
    d = describe(CODE)
    assert d["inputs"] == TWO
    assert d["input_shape"] == [16] and d["output_shape"] == [4] and d["error"] is None
    shapes = {f["line"]: f["shape"] for f in d["forward"]}
    assert shapes[23] == [16, 32] and shapes[27] == [16] and shapes[29] == [32]
    json.dumps(d)
    single = describe((FIX / "model.py").read_text(encoding="utf-8"))
    assert single["inputs"] == [{"name": "x", "shape": [1, 28, 28], "dtype": "float32"}]


def test_override_by_name_changes_one_input():
    d = describe(CODE, input_shape={"x": [8], "mask": "8"})
    assert d["inputs"] == [{"name": "x", "shape": [8], "dtype": "int64"},
                           {"name": "mask", "shape": [8], "dtype": "bool"}]
    assert d["input_shape"] == [8] and d["error"] is None


def test_set_arg_ripples_through_a_two_input_model():
    r = set_arg(CODE, "tok", "embedding_dim", "48")
    assert "self.norm = nn.LayerNorm(48)" in r.new_code
    assert "self.score = nn.Linear(48, 1)" in r.new_code
    assert "self.fc = nn.Linear(48, 64)" in r.new_code
    assert "h = self.norm(self.tok(x))  # [16, 48]" in r.new_code
    assert "h = (w.unsqueeze(-1) * h).sum(1)  # [48]" in r.new_code
    assert not [n for n in r.notes if n.kind == "warning"]
    assert r.trace.inputs == TWO and r.trace.output_shape == [4]
    # with an override the ripple runs on that input too
    r = set_arg(CODE, "fc", "out_features", "128", input_shape="x=8:long mask=8:bool")
    assert "self.head = nn.Linear(128, 4)" in r.new_code and r.trace.input_shape == [8]


def test_graph_has_one_input_node_per_input():
    g = build_graph(CODE)
    assert g["error"] is None and g["inputs"] == TWO
    assert g["input_shape"] == [16] and g["input_dtype"] == "int64"
    inputs = [n for n in g["nodes"] if n["kind"] == "input"]
    assert [(n["id"], n["name"], n["shape"], n["rank"]) for n in inputs] == [("n0", "x", [16], 0),
                                                                            ("n1", "mask", [16], 0)]
    by_id = {n["id"]: n for n in g["nodes"]}
    out_of = lambda nid: [by_id[e["dst"]]["name"] for e in g["edges"] if e["src"] == nid]  # noqa: E731
    assert out_of("n0") == ["tok"] and out_of("n1") == ["invert"]
    assert by_id[g["main"][0]]["name"] == "x" and by_id[g["main"][-1]]["kind"] == "output"
    assert "masked_fill" in [n["name"] for n in g["nodes"]]
    g2 = build_graph(IMAGE_META)
    assert [n["name"] for n in g2["nodes"] if n["kind"] == "input"] == ["img", "meta"]
    assert {n["name"]: n["rank"] for n in g2["nodes"]}["torch.cat"] > 0


# --------------------------------------------------------------------------- probe


def test_probe_builds_one_valid_tensor_per_input():
    r = probe(CODE)
    assert r["error"] is None and r["output_shape"] == [4] and r["prediction"] is not None
    assert [(i["name"], i["shape"], i["dtype"], i["source"]) for i in r["inputs"]] == [
        ("x", [16], "int64", "tokens"), ("mask", [16], "bool", "mask")]
    step = r["steps"][0]
    assert step["kind"] == "input" and list(step["values"]) == ["x", "mask"]
    x, mask = (r["tensors"][step["values"][k]] for k in ("x", "mask"))
    assert 0 <= x["stats"]["min"] and x["stats"]["max"] < 50  # token ids inside the Embedding
    assert mask["stats"]["mean"] == 0.75  # True for the first 12 of 16 positions
    assert r["input"]["tensor"] == step["values"]["x"]  # old clients: the main input
    # each line saw finite values: the mask never blanks out a whole row
    for s in r["steps"]:
        for tid in (s.get("values") or {}).values():
            if isinstance(tid, str):
                assert r["tensors"][tid]["stats"]["nan"] == 0


def test_probe_image_goes_to_the_float_input_and_samples_by_name():
    import torch

    r = probe(IMAGE_META)
    assert r["error"] is None and [i["source"] for i in r["inputs"]] == ["digit", "noise"]
    assert r["input"]["source"] == "digit"
    meta = torch.arange(5, dtype=torch.float32)
    r = probe(IMAGE_META, sample={"meta": meta})
    assert [i["source"] for i in r["inputs"]] == ["digit", "sample"]
    with pytest.raises(WorkbenchError, match="no forward\\(\\) input called nope"):
        probe(IMAGE_META, sample={"nope": meta})


# --------------------------------------------------------------------------- command line


def test_input_syntax():
    assert parse("1,28,28") == [Entry(None, (1, 28, 28))]
    assert parse("[1, 28, 28]") == [Entry(None, (1, 28, 28))]
    assert parse("x=16:long") == [Entry("x", (16,), "long")]
    assert parse(["img=3,32,32", "meta=10"]) == [Entry("img", (3, 32, 32)), Entry("meta", (10,))]
    assert parse("img=3,32,32 meta=10:double") == [Entry("img", (3, 32, 32)), Entry("meta", (10,), "double")]
    assert parse("16:long; 16:bool") == [Entry(None, (16,), "long"), Entry(None, (16,), "bool")]
    assert parse("mask=:bool") == [Entry("mask", None, "bool")]
    assert normalize({"x": [16], "mask": {"shape": [16], "dtype": "bool"}}) == [
        Entry("x", (16,)), Entry("mask", (16,), "bool")]
    assert normalize([{"name": "x", "shape": [16]}, [16]]) == [Entry("x", (16,)), Entry(None, (16,))]
    for bad in ("1,a", "x=", "1=2", "x=16:", "x=16:1"):
        with pytest.raises(WorkbenchError):
            parse(bad)


def test_cli_input_option():
    assert _parse_input(None) is None
    assert _parse_input(["1,28,28"]) == (1, 28, 28)  # what --input always gave
    assert _parse_input(["x=16:long", "mask=16:bool"]) == [
        {"name": "x", "shape": [16], "dtype": "long"}, {"name": "mask", "shape": [16], "dtype": "bool"}]


def test_cli_inspect_with_several_inputs(tmp_path, capsys):
    f = write(tmp_path / "model.py", CODE)
    assert main(["inspect", "-f", str(f), "--json", "--input", "x=8", "--input", "mask=8"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["inputs"] == [{"name": "x", "shape": [8], "dtype": "int64"},
                           {"name": "mask", "shape": [8], "dtype": "bool"}]
    assert main(["inspect", "-f", str(f)]) == 0
    assert "inputs x [16] int64, mask [16] bool → output [4]" in capsys.readouterr().out
    assert main(["inspect", "-f", str(f), "--input", "foo=8"]) == 2
    assert "--input names 'foo', but forward() takes x, mask, temperature" in capsys.readouterr().err
    assert main(["set", "tok.embedding_dim", "48", "-f", str(f), "--input", "x=8 mask=8"]) == 0
    assert "nn.Linear(48, 64)" in f.read_text(encoding="utf-8")


def test_cli_missing_shape_and_probe(tmp_path, capsys):
    f = write(tmp_path / "model.py", CODE.replace(", mask: [16] bool", ""))
    assert main(["inspect", "-f", str(f)]) == 2
    assert "forward() argument 'mask'" in capsys.readouterr().err
    assert main(["probe", "-f", str(f), "--input", "mask=16:bool"]) == 0
    out = capsys.readouterr().out
    assert "input x" in out and "input mask" in out


# --------------------------------------------------------------------------- training, server


def test_training_refuses_several_inputs_clearly(tmp_path):
    from wb.train import train

    with pytest.raises(WorkbenchError, match="one input.*takes x, mask"):
        train(CODE.encode(), {"dataset": "fake", "max_steps": 1}, runs_dir=tmp_path / "runs", verbose=False)
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())
    assert train_input(["x=1,28,28"]) == [1, 28, 28]
    with pytest.raises(WorkbenchError, match="one input"):
        train_input(["img=3,32,32", "meta=10"])


def test_server_input_overrides(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from starlette.testclient import TestClient

    from wb.server import ModelSession, create_app

    f = write(tmp_path / "model.py", CODE)
    with TestClient(create_app(f, no_token=True, input_shape=[{"name": "x", "shape": [8]},
                                                                  {"name": "mask", "shape": [8]}])) as client:
        m = client.get("/api/model").json()
        assert [i["shape"] for i in m["inputs"]] == [[8], [8]] and m["error"] is None
        d = client.post("/api/describe", json={"code": CODE, "input": "x=4 mask=4"}).json()
        assert [i["shape"] for i in d["inputs"]] == [[4], [4]]
        d = client.post("/api/describe", json={"code": CODE, "input": {"x": [6], "mask": [6]}}).json()
        assert d["input_shape"] == [6]
        assert client.post("/api/describe", json={"code": CODE, "input": "x=1,a"}).status_code == 422
        r = client.post("/api/edit", json={"op": "set", "path": "fc", "param": "out_features", "value": 128,
                                           "base_version": m["version"], "dry_run": True,
                                           "input": "x=5 mask=5"}).json()
        assert r["trace"]["input_shape"] == [5] and "nn.Linear(128, 4)" in r["code"]
        p = client.get("/api/probe", params={"input": "x=12 mask=12"}).json()
        assert [i["shape"] for i in p["inputs"]] == [[12], [12]] and p["error"] is None
    session = ModelSession(f, {"input_shape": [{"name": "x", "shape": [1, 28, 28]}]})
    assert "--input=1,28,28" in session.train_command({})
    session = ModelSession(f, {"input_shape": "x=16 mask=16"})
    with pytest.raises(WorkbenchError, match="one input"):
        session.train_command({})
