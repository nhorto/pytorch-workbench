import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from wb.cli import main
from wb.probe import (decode, digit_image, encode_tensor, even_indices, make_input, probe, quantize,
                      stats)
from wb.probe_html import to_html

FIX = Path(__file__).parent / "fixtures"
MODEL = (FIX / "model.py").read_text(encoding="utf-8")
SEQ = (FIX / "seqnet.py").read_text(encoding="utf-8")
RGB = (FIX / "rgbnet.py").read_text(encoding="utf-8")


def run(code=MODEL, name="model.py", **kw):
    return probe(code, filename=str(FIX / name), **kw)


def by_label(r):
    """step label -> first output tensor dict."""
    out = {}
    for s in r["steps"]:
        if s["kind"] == "module":
            out.setdefault(s["path"], r["tensors"][s["outputs"][0]])
        elif s["kind"] == "line":
            v = next(iter(s["values"].values()))
            out.setdefault(s["line"], r["tensors"][v])
    return out


def strip_timings(r):
    return json.dumps({k: v for k, v in r.items() if k != "timings_ms"}, sort_keys=True)


def fixture_class(name, cls):
    spec = importlib.util.spec_from_file_location("fx_" + name.replace(".", "_"), FIX / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, cls)


# --------------------------------------------------------------------------- the probe


def test_example_model_steps_shapes_and_prediction():
    r = run()
    assert r["error"] is None and r["output_shape"] == [10] and r["input_shape"] == [1, 28, 28]
    kinds = [(s["kind"], s.get("path") or s.get("line")) for s in r["steps"]]
    assert kinds[:4] == [("input", None), ("module", "conv1"), ("line", 15), ("line", 16)]
    assert kinds[-1] == ("line", 22)
    t = by_label(r)
    assert t["conv1"]["shape"] == [16, 28, 28] and t["conv1"]["kind"] == "maps"
    assert t[19]["shape"] == [1152] and t[19]["kind"] == "vector"
    assert t[15]["stats"]["zero_frac"] > 0.2 and t[15]["stats"]["min"] == 0  # after ReLU
    conv1 = next(s for s in r["steps"] if s.get("path") == "conv1")
    assert conv1["inputs"] == [r["input"]["tensor"]]
    # flatten -> dropout (identity in eval) is one tensor, recorded once
    drop = next(s for s in r["steps"] if s.get("path") == "dropout")
    assert drop["inputs"] == drop["outputs"]
    assert r["steps"][2]["code"] == "x = F.relu(self.conv1(x))"  # shape comment dropped
    top = r["prediction"]["top"]
    assert len(top) == 5 and r["prediction"]["classes"] == 10
    assert abs(sum(p["prob"] for p in top) - 1) < 0.6 and top[0]["prob"] >= top[-1]["prob"]
    assert r["output"] == next(iter(r["steps"][-1]["values"].values()))
    for k in ("build", "forward", "encode", "total"):
        assert k in r["timings_ms"]


def test_same_seed_same_bytes_other_seed_differs():
    a, b, c = run(seed=0), run(seed=0), run(seed=1)
    assert strip_timings(a) == strip_timings(b)
    assert by_label(a)["conv1"]["data"]["b64"] != by_label(c)["conv1"]["data"]["b64"]


def test_probe_leaves_global_rng_alone():
    torch.manual_seed(5)
    want = torch.rand(3)
    torch.manual_seed(5)
    run(seed=0)
    assert torch.equal(torch.rand(3), want)


def test_32_channels_capped_to_16_evenly_spaced():
    r = run()
    t = by_label(r)["conv2"]
    assert t["channels_total"] == 32 and t["channels_shown"] == list(range(0, 32, 2))
    assert t["data"]["shape"] == [16, 12, 12] and len(t["data"]["min"]) == 16
    assert t["notes"] == ["showing 16 of 32 channels"]
    assert {"tensor": t["id"], "where": "conv2 (Conv2d)", "notes": ["showing 16 of 32 channels"]} in r["capped"]
    k = next(p for p in r["params"] if p["path"] == "conv2")["params"]["weight"]["kernels"]
    assert k["channels_shown"] == list(range(0, 32, 2)) and k["in_channels_total"] == 16
    assert k["data"]["shape"] == [16, 16, 3, 3]
    r4 = run(max_channels=4)
    assert by_label(r4)["conv2"]["channels_shown"] == [0, 8, 16, 24]


def test_even_indices():
    assert even_indices(10, 16) == list(range(10))
    assert even_indices(32, 16) == list(range(0, 32, 2))
    assert even_indices(100, 3) == [0, 33, 66]


def test_spatial_vector_and_row_caps():
    m = encode_tensor(torch.randn(3, 100, 200), max_hw=64)
    assert m["kind"] == "maps" and m["data"]["shape"] == [3, 32, 64]
    assert m["notes"] == ["maps average-pooled from 100×200 to 32×64"]
    small = encode_tensor(torch.randn(4, 64, 64), max_hw=64)
    assert small["data"]["shape"] == [4, 64, 64] and small["notes"] == []
    v = encode_tensor(torch.randn(5000))
    assert v["kind"] == "vector" and v["data"]["shape"] == [4096]
    assert v["notes"] == ["vector average-pooled from 5000 to 4096 values"]
    assert encode_tensor(torch.randn(4096))["notes"] == []
    rows = encode_tensor(torch.randn(40, 9000))
    assert rows["kind"] == "rows" and rows["data"]["shape"] == [16, 4096] and len(rows["notes"]) == 2
    assert encode_tensor(torch.tensor(2.5))["value"] == 2.5
    assert "data" not in encode_tensor(torch.randn(2, 3, 4, 5))


def test_quantize_round_trip_within_one_step():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(16, 12, 12, generator=g) * torch.logspace(-3, 3, 16)[:, None, None] + 7
    data = quantize(x)
    assert data["dtype"] == "uint8" and data["shape"] == [16, 12, 12]
    back = decode(data)
    for c in range(16):
        span = float(x[c].max() - x[c].min())
        err = np.abs(back[c] - x[c].numpy()).max()
        assert err <= span / 255 + 1e-6 * max(1.0, abs(float(x[c].max()))), (c, err, span)
    assert json.loads(json.dumps(data)) == data  # plain JSON
    flat = decode(quantize(torch.full((5,), 3.0)))
    assert np.allclose(flat, 3.0)  # constant map: min == max


def test_stats_health():
    s = stats(torch.tensor([0.0, 0.0, 1.0, 3.0, float("nan"), float("inf")]))
    assert s["nan"] == 1 and s["inf"] == 1 and s["count"] == 6
    assert s["zero_frac"] == pytest.approx(2 / 6, rel=1e-5)
    assert s["mean"] == 1.0 and s["min"] == 0.0 and s["max"] == 3.0
    data = quantize(torch.tensor([[1.0, float("nan"), 2.0]]))
    assert data["min"] == [1.0] and data["max"] == [2.0]
    json.dumps(stats(torch.full((3,), float("nan"))), allow_nan=False)  # no NaN in JSON


def test_example_probe_json_is_small():
    assert len(json.dumps(run())) < 1_000_000


# --------------------------------------------------------------------------- weights


def test_safetensors_weights_change_activations(tmp_path):
    from safetensors.torch import save_file

    Net = fixture_class("model.py", "Net")
    torch.manual_seed(123)
    sd = Net().state_dict()
    path = tmp_path / "w.safetensors"
    save_file(sd, str(path))
    loaded, rand0, rand123 = run(weights=str(path)), run(seed=0), run(seed=123)
    w = loaded["weights"]
    assert w["source"] == "file" and w["loaded"] == 6
    assert w["missing"] == [] and w["unexpected"] == [] and w["mismatched"] == []
    b64 = lambda r: by_label(r)["conv2"]["data"]["b64"]
    assert b64(loaded) != b64(rand0)
    assert b64(loaded) == b64(rand123)  # same weights, same activations
    k = next(p for p in loaded["params"] if p["path"] == "conv1")["params"]["weight"]
    assert k["stats"]["mean"] == pytest.approx(float(sd["conv1.weight"].double().mean()), rel=1e-4)


def test_missing_unexpected_and_mismatched_keys_reported(tmp_path):
    from safetensors.torch import save_file

    Net = fixture_class("model.py", "Net")
    sd = Net().state_dict()
    del sd["fc1.bias"]
    sd["conv1.bias"] = torch.zeros(99)
    sd["head.weight"] = torch.zeros(2)
    path = tmp_path / "partial.safetensors"
    save_file(sd, str(path))
    r = run(weights=str(path))
    w = r["weights"]
    assert r["error"] is None
    assert w["missing"] == ["fc1.bias"]
    assert w["unexpected"] == ["head.weight"]
    assert w["mismatched"] == [{"key": "conv1.bias", "expected": [16], "got": [99]}]
    assert w["loaded"] == 4
    # a state_dict in memory works too, and so does a torch.save checkpoint wrapper
    assert run(weights=Net().state_dict())["weights"]["loaded"] == 6
    pt = tmp_path / "ckpt.pt"
    torch.save({"state_dict": Net().state_dict(), "epoch": 3}, pt)
    w = run(weights=str(pt))["weights"]
    assert w["loaded"] == 6 and w["unwrapped"] == "state_dict"


# --------------------------------------------------------------------------- other models


def test_seqnet_modules_in_order():
    r = run(SEQ, "seqnet.py")
    assert r["error"] is None and r["output_shape"] == [10]
    mods = [s["path"] for s in r["steps"] if s["kind"] == "module"]
    assert mods == ["features.0", "features.1", "features.2", "features.3", "features.4", "features.5",
                    "features", "classifier.0", "classifier.1", "classifier"]
    steps = {s.get("path"): s for s in r["steps"]}
    assert steps["features"]["leaf"] is False and steps["features.0"]["leaf"] is True
    assert steps["features"]["outputs"] == steps["features.5"]["outputs"]
    assert r["tensors"][steps["classifier.0"]["outputs"][0]]["shape"] == [784]
    assert len(r["prediction"]["top"]) == 5
    assert [p["path"] for p in r["params"]] == ["features.0", "features.3", "classifier.1"]


def test_rgb_model_with_digit_and_image(tmp_path):
    r = run(RGB, "rgbnet.py")
    assert r["error"] is None and r["output_shape"] == [10]
    inp = r["input"]
    assert inp["source"] == "digit" and inp["normalize"] == "imagenet"
    assert inp["notes"] == ["synthetic digit drawn at 32×32", "digit repeated over 3 channels"]
    t = by_label(r)
    assert r["tensors"][inp["tensor"]]["shape"] == [3, 32, 32]
    assert t["conv2"]["channels_shown"] == list(range(0, 64, 4))
    assert t["bn1"]["channels_total"] == 32
    k = next(p for p in r["params"] if p["path"] == "conv1")["params"]["weight"]["kernels"]
    assert k["in_channels_shown"] == [0, 1, 2] and k["data"]["shape"] == [16, 3, 3, 3]
    assert "kernels" not in next(p for p in r["params"] if p["path"] == "fc")["params"]["weight"]

    from PIL import Image

    png = tmp_path / "photo.png"
    arr = np.zeros((40, 50, 3), np.uint8)
    arr[:, :25, 0] = 255  # left half red
    Image.fromarray(arr).save(png)
    r2 = run(RGB, "rgbnet.py", image=str(png))
    assert r2["input"]["source"] == "image"
    assert r2["input"]["notes"] == ["image resized from 50×40 to 32×32 (centre crop to fit)"]
    x = decode(r2["tensors"][r2["input"]["tensor"]]["data"])
    assert x.shape == (3, 32, 32) and x[0, :, 2].mean() > x[1, :, 2].mean()
    assert "data:image/png;base64," in to_html(r2)


def test_gray_image_is_fitted_and_inverted(tmp_path):
    from PIL import Image

    png = tmp_path / "seven.png"
    arr = np.full((56, 56), 255, np.uint8)
    arr[10:14, 10:46] = 0
    Image.fromarray(arr).save(png)
    r = run(image=str(png))
    assert r["error"] is None
    assert "inverted to light-on-dark, like MNIST" in r["input"]["notes"]
    assert r["tensors"][r["input"]["tensor"]]["shape"] == [1, 28, 28]


def test_npy_and_sample_inputs(tmp_path):
    x = np.random.default_rng(0).standard_normal((1, 28, 28)).astype(np.float32)
    np.save(tmp_path / "x.npy", x)
    r = run(image=str(tmp_path / "x.npy"))
    assert r["input"]["source"] == "npy"
    got = decode(r["tensors"][r["input"]["tensor"]]["data"])
    assert np.abs(got - x).max() <= (x.max() - x.min()) / 255
    # the hook for a real dataset sample: a model-ready tensor, with or without a batch dim
    sample = torch.from_numpy(x)[None]
    r2 = run(sample=sample, sample_note="MNIST test[0], label 7")
    assert r2["input"]["source"] == "sample" and r2["input"]["notes"] == ["MNIST test[0], label 7"]
    assert by_label(r2)["conv1"]["data"] == by_label(r)["conv1"]["data"]
    with pytest.raises(Exception, match="shape"):
        run(sample=torch.zeros(3, 28, 28))


def test_non_image_input_uses_seeded_noise():
    code = ("import torch.nn as nn\n\n\nclass MLP(nn.Module):\n    def __init__(self):\n"
            "        super().__init__()\n        self.fc = nn.Linear(20, 3)\n\n"
            "    def forward(self, x):  # x: [20]\n        return self.fc(x)\n")
    r = probe(code)
    assert r["error"] is None and r["input"]["source"] == "noise"
    assert r["output_shape"] == [3] and len(r["prediction"]["top"]) == 3
    assert probe(code)["tensors"]["t0"]["data"] == r["tensors"]["t0"]["data"]
    x, info = make_input((20,), digit=3)
    assert "not image-shaped" in info["notes"][0] and x.shape == (1, 20)


def test_broken_model_reports_line_and_keeps_partial_steps():
    broken = MODEL.replace("nn.Linear(32 * 6 * 6, 10)", "nn.Linear(100, 10)")
    r = run(broken)
    assert r["error"]["line"] == 21 and "RuntimeError" in r["error"]["message"]
    assert any(s.get("path") == "conv2" for s in r["steps"]) and r["prediction"] is None
    r2 = run(MODEL.replace("nn.Dropout(0.25)", "nn.Dropout(undefined_name)"))
    assert r2["error"]["line"] == 11 and r2["steps"] == []


# --------------------------------------------------------------------------- digits


def test_synthetic_digits():
    imgs = [digit_image(d) for d in range(10)]
    for d, a in enumerate(imgs):
        assert a.shape == (28, 28) and a.dtype == np.float32
        assert a.min() == 0 and a.max() == 1 and 0.05 < a.mean() < 0.25, d
        assert 0 < (a[(a > 0) & (a < 1)]).size  # anti-aliased edges
        assert a[:2].sum() == 0 or a[-2:].sum() == 0  # fits in the frame like MNIST
    for i in range(10):
        for j in range(i + 1, 10):
            assert np.abs(imgs[i] - imgs[j]).mean() > 0.05
    assert np.array_equal(digit_image(7), digit_image(7))
    assert not np.array_equal(digit_image(7, seed=1), digit_image(7))
    x, info = make_input((1, 28, 28))
    assert info == {"notes": [], "source": "digit", "digit": 7, "normalize": "mnist"}
    assert torch.allclose(x[0, 0], (torch.from_numpy(digit_image(7)) - 0.1307) / 0.3081)
    assert digit_image(3, 224).shape == (224, 224)


# --------------------------------------------------------------------------- CLI + HTML


def test_cli_json(tmp_path, capsys):
    f = tmp_path / "model.py"
    f.write_text(MODEL, encoding="utf-8")
    assert main(["probe", "-f", str(f), "--json", "--digit", "3", "--max-channels", "8"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["format"] == "wb.probe/1" and d["input"]["digit"] == 3
    assert d["caps"]["max_channels"] == 8 and d["output_shape"] == [10]


def test_cli_table_and_html(tmp_path, capsys):
    f = tmp_path / "model.py"
    f.write_text(MODEL, encoding="utf-8")
    out = tmp_path / "probe.html"
    assert main(["probe", "-f", str(f), "--html", str(out)]) == 0
    text = capsys.readouterr().out
    assert "conv2 (Conv2d)" in text and "16/32 ch" in text and "prediction" in text and "timings" in text
    page = out.read_text(encoding="utf-8")
    assert out.stat().st_size < 2_000_000
    assert page.count("data:image/png;base64,") >= 10
    assert "showing 16 of 32 channels" in page and "<script" not in page and "http" not in page


def test_cli_bad_weights_path(tmp_path, capsys):
    f = tmp_path / "model.py"
    f.write_text(MODEL, encoding="utf-8")
    assert main(["probe", "-f", str(f), "--weights", str(tmp_path / "nope.safetensors"), "--json"]) == 2
    assert "not found" in json.loads(capsys.readouterr().out)["error"]
