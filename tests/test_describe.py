from pathlib import Path

from wb import describe
from wb.cli import main

FIX = Path(__file__).parent / "fixtures"
MODEL = (FIX / "model.py").read_text(encoding="utf-8")


def test_layers_lines_shapes_params():
    d = describe(MODEL)
    assert d["class"] == "Net" and d["class_line"] == 6
    assert d["input_shape"] == [1, 28, 28] and d["output_shape"] == [10]
    assert d["total_params"] == 160 + 4640 + 11530
    rows = {l["path"]: l for l in d["layers"]}
    assert rows["conv1"]["line"] == 9 and rows["conv1"]["calls"] == [15]
    assert rows["conv2"]["in"] == [16, 14, 14] and rows["conv2"]["out"] == [32, 12, 12]
    assert rows["fc1"]["code"] == "nn.Linear(32 * 6 * 6, 10)"
    assert [a["name"] for a in rows["conv1"]["args"]] == ["in_channels", "out_channels", "kernel_size", "padding"]


def test_signature_lists_every_constructor_parameter():
    rows = {l["path"]: l for l in describe(MODEL)["layers"]}
    sig = {s["name"]: s["default"] for s in rows["fc1"]["signature"]}
    assert list(sig)[:3] == ["in_features", "out_features", "bias"]
    assert sig["in_features"] is None and sig["bias"] == "True"


def test_traced_shapes_match_the_hand_written_comments():
    d = describe(MODEL)
    lines = MODEL.splitlines()
    for f in d["forward"]:
        raw = lines[f["line"] - 1]
        if "# [" in raw:
            written = raw.split("# ")[1]
            assert written == "[" + ", ".join(map(str, f["shape"])) + "]", raw


def test_broken_model_reports_line():
    broken = MODEL.replace("nn.Linear(32 * 6 * 6, 10)", "nn.Linear(100, 10)")
    d = describe(broken)
    assert d["error"]["line"] == 21  # x = self.fc1(x)
    assert d["error"]["message"] == "fc1.in_features is 100 but its input has 1152"
    assert d["output_shape"] == [10]  # shapes still flow past the mismatch


def test_input_from_constant_and_override():
    code = MODEL.replace("    def forward(self, x):          # x: [1, 28, 28]",
                         "    def forward(self, x):").replace("class Net", "INPUT_SHAPE = (1, 28, 28)\n\n\nclass Net")
    assert describe(code)["output_shape"] == [10]
    assert describe(MODEL, input_shape=(1, 32, 32))["layers"][3]["in"] == [1568]


def test_cli_dry_run_does_not_write(tmp_path, capsys):
    f = tmp_path / "model.py"
    f.write_bytes(MODEL.encode())
    assert main(["set", "conv2.out_channels", "64", "-f", str(f), "--dry-run"]) == 0
    assert f.read_bytes() == MODEL.encode()
    assert "64 * 6 * 6" in capsys.readouterr().out


def test_cli_writes_and_keeps_bom_and_crlf(tmp_path):
    f = tmp_path / "model.py"
    original = b"\xef\xbb\xbf" + MODEL.replace("\n", "\r\n").encode()
    f.write_bytes(original)
    assert main(["set", "conv2.out_channels", "64", "-f", str(f)]) == 0
    new = f.read_bytes()
    assert new.startswith(b"\xef\xbb\xbf") and b"64 * 6 * 6" in new
    assert new.count(b"\r\n") == original.count(b"\r\n")
    assert main(["set", "conv2.out_channels", "32", "-f", str(f)]) == 0
    assert f.read_bytes() == original


def test_cli_error_exit_code(tmp_path, capsys):
    f = tmp_path / "model.py"
    f.write_text(MODEL)
    assert main(["set", "conv9.out_channels", "8", "-f", str(f)]) == 2
    assert "no layer 'conv9'" in capsys.readouterr().err
