import json
import time
from pathlib import Path

import pytest

from wb import build_graph, describe
from wb.graph import graph_of
from wb.probe import probe
from wb.source import Parsed
from wb.trace import trace

FIX = Path(__file__).parent / "fixtures"


def graph(name, cls=None, **kw):
    path = FIX / name
    return build_graph(path.read_text(encoding="utf-8"), cls, filename=str(path), **kw)


def check(g):
    """Invariants every graph keeps: JSON-able, edges between shown nodes, forward in rank and
    in execution order, every group known, each group's nodes listed."""
    json.dumps(g)
    nodes = {n["id"]: n for n in g["nodes"]}
    groups = {gr["id"]: gr for gr in g["groups"]}
    for e in g["edges"]:
        s, d = nodes[e["src"]], nodes[e["dst"]]
        assert int(e["src"][1:]) < int(e["dst"][1:]), e
        assert d["rank"] > s["rank"], e
        assert e["kind"] in ("data", "skip")
    for n in g["nodes"]:
        assert n["group"] is None or n["id"] in groups[n["group"]]["nodes"]
        assert isinstance(n["rank"], int) and isinstance(n["lane"], int)
    for gr in g["groups"]:
        assert gr["parent"] is None or gr["parent"] in groups
    assert [nodes[i]["lane"] for i in g["main"]] == [0] * len(g["main"])
    assert g["counts"]["nodes"] == len(g["nodes"]) and g["counts"]["edges"] == len(g["edges"])
    return nodes


def by_name(g, name, group=...):
    found = [n for n in g["nodes"] if n["name"] == name and (group is ... or n["group"] == group)]
    assert found, name
    return found


def inputs(g, node):
    """[(source node, edge)] into `node`, in argument order."""
    nodes = {n["id"]: n for n in g["nodes"]}
    es = sorted((e for e in g["edges"] if e["dst"] == node["id"]), key=lambda e: e["dst_port"])
    return [(nodes[e["src"]], e) for e in es]


# --------------------------------------------------------------------------- the example CNN


def test_example_cnn_is_one_chain_with_shapes_and_lines():
    g = graph("model.py")
    nodes = check(g)
    assert g["error"] is None and g["capped"] is None
    chain = [nodes[i] for i in g["main"]]
    assert [n["name"] for n in chain] == [
        "x", "conv1", "F.relu", "F.max_pool2d", "conv2", "F.relu", "F.max_pool2d",
        "torch.flatten", "dropout", "fc1", "output"]
    assert len(g["nodes"]) == len(chain) and len(g["edges"]) == len(chain) - 1
    assert [n["kind"] for n in chain] == ["input", "module", "function", "function", "module", "function",
                                          "function", "function", "module", "module", "output"]
    assert [n["line"] for n in chain] == [14, 15, 15, 16, 17, 17, 18, 19, 20, 21, 22]
    assert [n["shape"] for n in chain] == [[1, 28, 28], [16, 28, 28], [16, 28, 28], [16, 14, 14],
                                           [32, 12, 12], [32, 12, 12], [32, 6, 6], [1152], [1152], [10], [10]]
    assert [n["rank"] for n in chain] == list(range(11))
    assert {n["lane"] for n in chain} == {0}
    assert all(e["kind"] == "data" for e in g["edges"])
    fc1 = by_name(g, "fc1")[0]
    assert fc1["module"] == "fc1" and fc1["type"] == "Linear" and fc1["params"] == 11530
    assert inputs(g, fc1)[0][1]["shape"] == [1152]
    assert g["groups"] == [] and g["counts"]["skip_edges"] == 0
    assert g["input_dtype"] == "float32"


def test_seqnet_children_are_nodes_and_the_sequential_a_group():
    g = graph("seqnet.py")
    check(g)
    mods = [n["name"] for n in g["nodes"] if n["kind"] == "module"]
    assert mods == [f"features.{i}" for i in range(6)] + ["classifier.0", "classifier.1"]
    assert "features" not in [n["name"] for n in g["nodes"]]
    groups = {gr["id"]: gr for gr in g["groups"]}
    assert groups["features"]["type"] == "Sequential" and groups["features"]["parent"] is None
    assert len(groups["features"]["nodes"]) == 6 and groups["features"]["line"] == 21
    assert by_name(g, "features.3")[0]["group"] == "features"
    assert by_name(g, "classifier.1")[0]["shape"] == [10]


# --------------------------------------------------------------------------- branches and skips


def test_resnet_skips_into_the_adds_blocks_as_groups_projection_on_its_own_lane():
    g = graph("resnet_tiny.py")
    check(g)
    groups = {gr["id"]: gr for gr in g["groups"]}
    assert {k: v["type"] for k, v in groups.items()} == {"block1": "ResidualBlock", "block2": "ResidualBlock"}
    assert groups["block1"]["repeat"] == 1 and groups["block1"]["expanded"] is True  # not identical: no collapse

    add1, add2 = by_name(g, "add")
    assert add1["group"] == "block1" and add2["group"] == "block2" and add1["line"] == 23

    # identity block: bn2 -> add is data, the block's input (stem relu) -> add is the skip
    (main1, e_main1), (short1, e_short1) = inputs(g, add1)
    assert main1["name"] == "block1.bn2" and e_main1["kind"] == "data"
    assert short1["name"] == "F.relu" and short1["group"] is None and e_short1["kind"] == "skip"
    assert e_short1["shape"] == [16, 32, 32]

    # projection block: the 1x1 conv is on its own lane; its edge into the add is the skip
    proj = by_name(g, "block2.shortcut")[0]
    assert proj["type"] == "Conv2d" and proj["shape"] == [32, 16, 16] and proj["line"] == 22
    assert proj["lane"] != 0
    (main2, e_main2), (short2, e_short2) = inputs(g, add2)
    assert main2["name"] == "block2.bn2" and e_main2["kind"] == "data"
    assert short2 is proj and e_short2["kind"] == "skip"
    assert [e["kind"] for _, e in inputs(g, proj)] == ["data"]
    assert all(n["lane"] == 0 for n in g["nodes"] if n is not proj)
    assert g["counts"]["skip_edges"] == 2
    # ranks: the shortcut sits right after the block's input, the add after bn2
    assert proj["rank"] == by_name(g, "block2.conv1")[0]["rank"]
    assert add2["rank"] == main2["rank"] + 1


def test_two_branches_merge_from_two_lanes_without_skips():
    g = graph("twobranch.py")
    check(g)
    cat = by_name(g, "torch.cat")[0]
    (a, ea), (b, eb) = inputs(g, cat)
    assert a["lane"] == 0 and b["lane"] == 1
    assert {n["lane"] for n in g["nodes"] if n["name"] in ("a1", "a2")} == {0}
    assert {n["lane"] for n in g["nodes"] if n["name"] in ("b1", "b2")} == {1}
    assert by_name(g, "a1")[0]["rank"] == by_name(g, "b1")[0]["rank"] == 1
    assert ea["kind"] == eb["kind"] == "data" and g["counts"]["skip_edges"] == 0
    assert cat["shape"] == [16, 28, 28] and eb["dst_port"] == 1


SKIP_CASES = {
    "x + self.fc(x)": ("self.fc = nn.Linear(8, 8)", "x = x + self.fc(x)", 1),
    "dense concat": ("self.fc = nn.Linear(8, 8)", "x = torch.cat([x, self.fc(x)], -1)", 1),
    "gate": ("self.fc = nn.Linear(8, 8)", "x = self.fc(x)\n        x = x * torch.sigmoid(x)", 0),
    "rmsnorm": ("self.fc = nn.Linear(8, 8)",
                "x = self.fc(x)\n        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)", 0),
    "add a parameter": ("self.b = nn.Parameter(torch.zeros(8))", "x = x + self.b", 0),
}


@pytest.mark.parametrize("case", SKIP_CASES)
def test_skip_rule(case):
    init, body, skips = SKIP_CASES[case]
    code = ("import torch\nimport torch.nn as nn\n\n\nclass M(nn.Module):\n"
            f"    def __init__(self):\n        super().__init__()\n        {init}\n\n"
            f"    def forward(self, x):  # x: [8]\n        {body}\n        return x\n")
    g = build_graph(code)
    check(g)
    assert g["error"] is None
    assert g["counts"]["skip_edges"] == skips, [(e["src"], e["dst"], e["kind"]) for e in g["edges"]]


def test_param_node_feeds_in_and_shapes_keep_their_own_dims():
    code = ("import torch\nimport torch.nn as nn\n\n\nclass M(nn.Module):\n"
            "    def __init__(self):\n        super().__init__()\n"
            "        self.pos = nn.Parameter(torch.zeros(1, 4, 8))\n        self.fc = nn.Linear(8, 8)\n\n"
            "    def forward(self, x):  # x: [4, 8]\n"
            "        x = x + self.pos\n        x = x.contiguous()\n        return self.fc(x)\n")
    g = build_graph(code)
    check(g)
    pos = by_name(g, "pos")[0]
    assert pos["kind"] == "param" and pos["shape"] == [1, 4, 8] and pos["lane"] == 1
    add = by_name(g, "add")[0]
    assert pos["rank"] == add["rank"] - 1 and add["shape"] == [4, 8]
    assert [n["name"] for n, _ in inputs(g, by_name(g, "fc")[0])] == ["add"]  # contiguous dropped
    assert g["counts"]["dropped_ops"] == 1


# --------------------------------------------------------------------------- transformers


def test_hand_written_transformer_residuals_are_skips_and_blocks_collapse():
    full = graph("tiny_transformer.py", "TinyTransformer", collapse=False)
    check(full)
    assert full["input_shape"] == [16] and full["input_dtype"] == "int64"
    adds = [n for n in full["nodes"] if n["name"] == "add" and n["group"]]
    assert len(adds) == 6
    for add in adds:
        kinds = sorted(e["kind"] for _, e in inputs(full, add))
        assert kinds == ["data", "skip"], add
    assert full["counts"]["skip_edges"] == 6
    assert sum(gr["type"] == "Block" for gr in full["groups"]) == 3

    # the embedding plus the positional parameter: a param node, not a skip
    first_add = by_name(full, "add", None)[0]
    (tok, e1), (pos, e2) = inputs(full, first_add)
    assert tok["name"] == "tok" and tok["shape"] == [16, 32]
    assert pos["kind"] == "param" and pos["name"] == "pos" and e2["kind"] == "data"

    # inside attention: q, k, v come from one split; the value path is plain data
    attn = [n for n in full["nodes"] if n["group"] == "blocks.0.attn"]
    split = next(n for n in attn if n["name"] == "split")
    assert split["shape"] == [[16, 32]] * 3
    assert [n["name"] for n in attn if n["kind"] == "module"] == ["blocks.0.attn.qkv", "blocks.0.attn.proj"]
    assert all(e["kind"] == "data" for e in full["edges"]
               if any(n["id"] == e["dst"] for n in attn))
    assert by_name(full, "F.softmax")[0]["shape"] == [4, 16, 16]
    assert by_name(full, "F.softmax")[0]["line"] == 31

    g = graph("tiny_transformer.py", "TinyTransformer")
    check(g)
    groups = {gr["id"]: gr for gr in g["groups"]}
    rep = groups["blocks.0"]
    assert rep["repeat"] == 3 and rep["expanded"] is False
    assert rep["members"] == ["blocks.0", "blocks.1", "blocks.2"]
    assert "blocks.1" not in groups and "blocks.1.attn" not in groups
    assert groups["blocks.0.attn"]["parent"] == "blocks.0"
    assert g["counts"]["skip_edges"] == 2
    assert g["counts"]["traced"] == full["counts"]["nodes"]
    assert g["counts"]["nodes"] + g["counts"]["hidden_by_repeat"] == full["counts"]["nodes"]
    # the representative's last add feeds the final norm directly
    ln = by_name(g, "ln")[0]
    (src, _), = inputs(g, ln)
    assert src["name"] == "add" and src["group"] == "blocks.0"
    # same ids in both views
    assert {n["id"] for n in g["nodes"]} <= {n["id"] for n in full["nodes"]}


def test_transformer_encoder_layers_collapse_to_one_group_of_six():
    g = graph("tiny_transformer.py", "TinyEncoder")
    check(g)
    assert g["input_dtype"] == "int64"
    layer = [gr for gr in g["groups"] if gr["type"] == "TransformerEncoderLayer"]
    assert len(layer) == 1
    layer = layer[0]
    assert layer["repeat"] == 6 and layer["expanded"] is False and layer["parent"] == "encoder"
    assert layer["members"] == [f"encoder.layers.{i}" for i in range(6)]
    adds = [n for n in g["nodes"] if n["name"] == "add" and n["group"] == layer["id"]]
    assert len(adds) == 2
    for add in adds:
        assert sorted(e["kind"] for _, e in inputs(g, add)) == ["data", "skip"]
    # nn.MultiheadAttention is one node; its internals are not
    attn = by_name(g, "encoder.layers.0.self_attn")[0]
    assert attn["type"] == "MultiheadAttention" and attn["shape"] == [16, 32]
    assert [e["dst_port"] for _, e in inputs(g, attn)] == [0, 1, 2]  # query, key, value
    assert by_name(g, "head")[0]["shape"] == [16, 100]

    full = graph("tiny_transformer.py", "TinyEncoder", collapse=False)
    check(full)
    assert full["counts"]["skip_edges"] == 12
    assert sum(gr["type"] == "TransformerEncoderLayer" for gr in full["groups"]) == 6


def test_cap_keeps_the_first_nodes_and_says_so():
    g = graph("tiny_transformer.py", "TinyEncoder", collapse=False, max_nodes=20)
    check(g)
    assert len(g["nodes"]) == 20
    assert g["capped"]["shown"] == 20 and g["capped"]["total"] == g["counts"]["traced"] > 20
    assert "20 of" in g["capped"]["note"]
    assert [n["id"] for n in g["nodes"]] == [f"n{i}" for i in range(20)]
    assert graph("tiny_transformer.py", "TinyEncoder")["capped"] is None


# --------------------------------------------------------------------------- errors and describe


def test_size_mismatch_still_gives_the_whole_graph():
    code = (FIX / "model.py").read_text().replace("nn.Linear(32 * 6 * 6, 10)", "nn.Linear(100, 10)")
    g = build_graph(code)
    check(g)
    assert g["error"] is None and g["nodes"][-1]["kind"] == "output"
    assert by_name(g, "fc1")[0]["mismatch"] == {"param": "in_features", "written": 100, "needed": 1152}


def test_forward_error_gives_a_partial_graph_with_the_line():
    code = (FIX / "model.py").read_text().replace("x = torch.flatten(x, 1)", "x = torch.flatten(x, 7)")
    g = build_graph(code)
    check(g)
    assert g["error"]["line"] == 19 and "IndexError" in g["error"]["message"]
    assert g["nodes"][-1]["name"] == "F.max_pool2d" and "output" not in [n["kind"] for n in g["nodes"]]


@pytest.mark.parametrize("name,cls", [("model.py", None), ("seqnet.py", None), ("rgbnet.py", None),
                                      ("resnet_tiny.py", None), ("twobranch.py", None),
                                      ("tiny_transformer.py", "TinyTransformer"),
                                      ("tiny_transformer.py", "TinyEncoder")])
def test_describe_includes_the_graph(name, cls):
    path = FIX / name
    d = describe(path.read_text(encoding="utf-8"), cls, filename=str(path))
    assert d["error"] is None and d["graph"]["error"] is None
    check(d["graph"])
    assert d["graph"]["nodes"][-1]["shape"] == d["output_shape"]


SHARED = '''
import torch
import torch.nn as nn
import torch.nn.functional as F


class Sub(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x):
        return F.relu(self.fc(x)) + x


class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = Sub()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):  # x: [4, 8]
        for _ in range(3):
            x = self.block(x)
        y = self.act(x)
        y += 1
        y[:, 0] = 0
        cls = torch.zeros(1, 1, 8)
        z = torch.cat([cls, y], dim=1)
        return z.mean(1), y
'''


def test_shared_block_in_place_ops_and_tuple_outputs():
    full = build_graph(SHARED, collapse=False)
    check(full)
    assert full["error"] is None
    assert [gr["id"] for gr in full["groups"]] == ["block", "block#2", "block#3"]  # one group per call
    assert [n["name"] for n in full["nodes"]].count("block.fc") == 3
    g = build_graph(SHARED)
    check(g)
    assert g["groups"][0]["repeat"] == 3 and g["groups"][0]["members"] == ["block", "block#2", "block#3"]
    # in place: act -> add_ -> setitem -> cat, each consuming the value before it
    chain = [by_name(g, n)[0] for n in ("act", "add_", "setitem")]
    assert [inputs(g, n)[0][0]["name"] for n in chain[1:]] == ["act", "add_"]
    zeros = by_name(g, "torch.zeros")[0]
    assert zeros["minor"] is True and zeros["shape"] == [1, 1, 8]  # made in forward, on meta
    out = g["nodes"][-1]
    assert out["kind"] == "output" and out["shape"] == [[8], [4, 8]]
    assert [(n["name"], e["kind"]) for n, e in inputs(g, out)] == [("mean", "data"), ("setitem", "data")]
    # trace handles `return a, b` too (it needs the device: it doesn't run under torch.device("meta"))
    code = SHARED.replace("torch.zeros(1, 1, 8)", "torch.zeros(1, 1, 8, device=x.device)")
    assert describe(code)["output_shape"] == [[8], [4, 8]]


def test_graph_is_fast_on_the_example():
    code = (FIX / "model.py").read_text()
    p = Parsed(code)
    graph_of(p)  # warm up
    t = time.perf_counter()
    for _ in range(5):
        graph_of(p)
    assert (time.perf_counter() - t) / 5 < 0.25  # ~15 ms here; generous for slow CI machines


# --------------------------------------------------------------------------- integer inputs


def test_integer_inputs_from_comment_or_constant():
    code = (FIX / "tiny_transformer.py").read_text()
    assert Parsed(code, "TinyEncoder").input_dtype() == "long"        # `# x: [16] long`
    assert Parsed(code, "TinyTransformer").input_dtype() == "long"    # INPUT_DTYPE = "long"
    assert Parsed((FIX / "model.py").read_text()).input_dtype() is None
    t = trace(Parsed(code, "TinyTransformer"), None, str(FIX / "tiny_transformer.py"))
    assert t.error is None and t.output_shape == [16, 100]


def test_probe_feeds_token_ids_below_the_vocabulary():
    pytest.importorskip("numpy")
    r = probe((FIX / "tiny_transformer.py").read_text(), class_name="TinyTransformer",
              filename=str(FIX / "tiny_transformer.py"))
    assert r["error"] is None and r["input"]["source"] == "tokens"
    x = r["tensors"][r["input"]["tensor"]]
    assert x["dtype"] == "int64" and 0 <= x["stats"]["min"] and x["stats"]["max"] < 100
    assert r["output_shape"] == [16, 100]
