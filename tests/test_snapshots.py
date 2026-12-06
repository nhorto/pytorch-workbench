"""Feature-map snapshots saved during training, and `wb probe --run`."""
import json
from pathlib import Path

import pytest

from wb.cli import main
from wb.probe import decode
from wb.report import build_report
from wb.runs import RunStore
from wb.train import train

FIX = Path(__file__).parent / "fixtures"
MODEL = (FIX / "model.py").read_text(encoding="utf-8")
FAST = {"dataset": "fake", "batch_size": 16, "log_every": 2, "eval_every": 4, "checkpoint_every": 4,
        "eval_size": 64, "threads": 2}


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("WB_CACHE", str(tmp_path / "cache"))
    p = tmp_path / "proj"
    p.mkdir()
    (p / "model.py").write_text(MODEL, encoding="utf-8", newline="\n")
    monkeypatch.chdir(p)
    return p


def test_snapshots_at_start_and_every_checkpoint(project):
    run = train(project / "model.py", {**FAST, "max_steps": 8, "lr": 0.1}, verbose=False)
    assert run.probes() == [0, 4, 8]
    first, last = run.probe_at(0), run.probe_at()
    assert first["step"] == 0 and last["step"] == 8
    assert first["input"]["source"] == "sample"
    assert first["input"]["notes"][0].startswith("fake val #") and first["input"]["notes"][0].endswith("(label 7)")
    # same input every time, different weights: conv1's maps change as it trains
    assert first["tensors"]["t0"]["data"]["b64"] == last["tensors"]["t0"]["data"]["b64"]
    conv1 = lambda r: next(s for s in r["steps"] if s.get("path") == "conv1")["outputs"][0]
    a, b = decode(first["tensors"][conv1(first)]["data"]), decode(last["tensors"][conv1(last)]["data"])
    assert a.shape == b.shape and a.shape[0] == 8  # probe_channels default 8 of 16
    assert abs(a - b).max() > 0


def test_no_probe_option(project):
    run = train(project / "model.py", {**FAST, "max_steps": 4, "probe": False}, verbose=False)
    assert run.probes() == []


def test_probe_command_uses_run_checkpoint_and_snapshot(project, capsys):
    run = train(project / "model.py", {**FAST, "max_steps": 4}, verbose=False)
    # change the current file; --run still probes the code the run was trained with
    (project / "model.py").write_text(MODEL.replace("nn.Conv2d(16, 32", "nn.Conv2d(16, 48")
                                      .replace("32 * 6 * 6", "48 * 6 * 6"), encoding="utf-8")
    assert main(["probe", "--run", f"{run.name}@4", "--json"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["weights"]["source"] == "file" and not r["weights"]["missing"]
    conv2 = next(s for s in r["steps"] if s.get("path") == "conv2")
    assert r["tensors"][conv2["outputs"][0]]["shape"][0] == 32
    assert main(["probe", "--run", run.name, "--current-code", "--json"]) == 0
    r2 = json.loads(capsys.readouterr().out)
    assert r2["weights"]["mismatched"]  # 48-channel code vs 32-channel checkpoint, reported not fatal


def test_snapshot_size_budget_and_report(project, capsys):
    assert main(["train", "--dataset", "fake", "--max-steps", "4", "--batch-size", "16", "--checkpoint-every", "4",
                 "--eval-every", "4", "--eval-size", "64", "--threads", "2", "--name", "tight",
                 "--probe-max-bytes", "20k", "--json"]) == 0
    capsys.readouterr()
    store = RunStore(project / "runs")
    run = store.get("tight")
    assert run.config["probe_max_bytes"] == 20_000
    snap = run.probe_at()
    assert len(json.dumps(snap, separators=(",", ":"))) <= 20_000
    b = snap["budget"]
    assert b["max_bytes"] == 20_000 and not b["over"] and b["dropped"]
    assert snap["input"]["dataset"] == "fake" and snap["input"]["split"] == "val"
    dropped = [td for td in snap["tensors"].values() if td.get("dropped")]
    assert dropped and all("data" not in td and td["stats"]["count"] for td in dropped)
    page = build_report(run, store)
    assert "Some maps were shrunk or hidden to keep each snapshot under 20,000 bytes" in page
    assert 'id="snapshot-slider"' in page
    # the default budget (1 MB per snapshot) leaves a small model alone
    plain = train(project / "model.py", {**FAST, "max_steps": 4}, verbose=False)
    assert "budget" not in plain.probe_at() and "Some maps were shrunk" not in build_report(plain, store)
