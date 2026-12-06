"""Run store, trainer and run commands. Offline and fast: fake data, a handful of steps."""
import codecs
import gzip
import json
import os
from pathlib import Path

import pytest
import torch

import wb
from wb import data as wbdata
from wb.cli import main
from wb.codediff import code_changes
from wb.runs import Run, RunStore, new_name, read_metrics
from wb.train import build_model, train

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


def run_train(project, steps=8, callbacks=None, **cfg):
    return train(project / "model.py", {**FAST, "max_steps": steps, **cfg}, callbacks=callbacks, verbose=False)


# --------------------------------------------------------------------------- folder + snapshot


def test_run_folder_contents_and_exact_code_snapshot(project):
    # BOM + CRLF: the snapshot must still be byte-exact
    raw = codecs.BOM_UTF8 + MODEL.replace("\n", "\r\n").encode("utf-8")
    (project / "model.py").write_bytes(raw)
    run = run_train(project, steps=8)
    assert run.status == "finished"
    assert run.dir == project / "runs" / run.name
    names = {p.name for p in run.dir.iterdir()}
    assert {"run.json", "model.py", "metrics.jsonl", "checkpoints", "stdout.log"} <= names
    assert (run.dir / "model.py").read_bytes() == raw
    meta = json.loads((run.dir / "run.json").read_text(encoding="utf-8"))
    assert meta["status"] == "finished" and meta["name"] == run.name
    assert meta["code_hash"] == wb.runs.code_hash(raw)
    assert meta["model_file"] == str((project / "model.py").resolve())
    assert meta["model_class"] == "Net" and meta["config"]["max_steps"] == 8
    assert meta["started_at"] and meta["ended_at"] and meta["duration_s"] >= 0
    assert meta["host"]["hostname"] and meta["parent"] is None
    assert [c["step"] for c in meta["checkpoints"]] == [4, 8]
    for c in meta["checkpoints"]:
        assert (run.dir / c["weights"]).is_file() and (run.dir / c["state"]).is_file()
    assert (run.dir / "checkpoints" / "step-000008.safetensors").is_file()
    assert meta["final_metrics"]["val/acc"] >= 0 and meta["best_metrics"]["val/loss"]["step"] in (4, 8)
    assert "finished" in (run.dir / "stdout.log").read_text(encoding="utf-8")


def test_metrics_jsonl_is_flushed_while_running(project):
    seen = {}

    def on_step(ev):
        if ev["step"] == 6:
            seen["rows"] = read_metrics(ev["run"].metrics_path)  # read from disk, mid-run

    run = run_train(project, steps=10, callbacks={"on_step": on_step})
    rows = seen["rows"]
    assert [r["step"] for r in rows if "train/loss" in r] == [2, 4, 6]
    assert all(isinstance(r["epoch"], float) and r["time"] >= 0 for r in rows)
    assert {"train/loss", "train/acc", "lr"} <= set(rows[0])
    assert any("val/acc" in r and "val/loss" in r for r in rows)
    # the whole file is valid JSON lines afterwards
    lines = run.metrics_path.read_text(encoding="utf-8").splitlines()
    assert all(json.loads(l) for l in lines) and json.loads(lines[-1])["step"] == 10


def test_callbacks_fire_and_can_stop(project):
    calls = {"on_step": 0, "on_eval": [], "on_checkpoint": []}

    class Hooks:
        def on_step(self, ev):
            calls["on_step"] += 1

        def on_eval(self, ev):
            calls["on_eval"].append(ev["step"])

        def on_checkpoint(self, ev):
            assert Path(ev["path"]).is_file() and isinstance(ev["model"], torch.nn.Module)
            calls["on_checkpoint"].append(ev["step"])
            return "stop" if ev["step"] == 4 else None

    run = run_train(project, steps=12, callbacks=[Hooks()])
    assert run.status == "stopped" and run.meta["stop_reason"] == "callback"
    assert calls == {"on_step": 4, "on_eval": [4], "on_checkpoint": [4]}


# --------------------------------------------------------------------------- index + names


def test_index_rebuilt_from_folders(project):
    store = RunStore(project / "runs")
    a = store.create(config={"lr": 1}, model_file=project / "model.py", name_seed=1)
    a.finish()
    b = store.create(config={"lr": 2}, model_file=project / "model.py", name_seed=2)
    b.log({"val/acc": 0.5}, step=3)
    b.finish("stopped")
    first = [(r["name"], r["status"]) for r in store.list()]
    assert first == [(a.name, "finished"), (b.name, "stopped")]
    assert store.index_path.is_file()

    store.index_path.unlink()
    assert [(r["name"], r["status"]) for r in store.list()] == first
    assert store.index_path.is_file()

    # stale index: a folder changed or vanished behind its back
    meta = json.loads(b.run_json.read_text(encoding="utf-8"))
    meta["status"] = "finished"
    b.run_json.write_text(json.dumps(meta), encoding="utf-8")
    import shutil
    shutil.rmtree(a.dir)
    assert [(r["name"], r["status"]) for r in store.list()] == [(b.name, "finished")]
    assert store.list(status="stopped") == []

    # a corrupt index is thrown away and rebuilt
    store.index_path.write_bytes(b"not a database")
    assert [r["name"] for r in store.list()] == [b.name]


def test_names_unique_readable_deterministic():
    assert new_name(seed=7) == new_name(seed=7)
    taken = set()
    for i in range(300):
        n = new_name(taken, seed=i % 5)  # same seeds again and again: must still be unique
        assert n not in taken and n.count("-") >= 1
        adj, animal = n.split("-")[:2]
        assert adj in wb.runs.ADJECTIVES and animal in wb.runs.ANIMALS
        taken.add(n)
    for w in ("calm", "brisk", "slow"):
        assert w in wb.runs.ADJECTIVES
    for w in ("otter", "heron", "newt"):
        assert w in wb.runs.ANIMALS


def test_explicit_name_must_be_new(project):
    store = RunStore(project / "runs")
    store.create(name="calm-otter").finish()
    with pytest.raises(wb.WorkbenchError):
        store.create(name="calm-otter")
    with pytest.raises(wb.WorkbenchError):
        store.create(name="../escape")


def test_dead_running_run_is_marked_failed(project):
    store = RunStore(project / "runs")
    run = store.create(name="slow-newt")
    run.meta["host"]["pid"] = 2 ** 22 + 12345  # no such process
    run.save()
    run.close()
    [meta] = store.list()
    assert meta["status"] == "failed" and "ended without closing" in meta["error"]


# --------------------------------------------------------------------------- trainer paths


def test_divergence_marks_run_diverged(project):
    run = run_train(project, steps=30, lr=1e4)
    assert run.status == "diverged"
    assert "loss" in run.meta["error"]
    assert run.meta["step"] < 30
    assert run.checkpoints == [] or run.checkpoints[-1]["step"] < run.meta["step"]
    last = read_metrics(run.metrics_path)[-1]
    assert last["step"] == run.meta["step"]
    assert isinstance(last["train/loss"], str) or last["train/loss"] > 10  # "NaN"/"Infinity" or huge
    assert [r["status"] for r in RunStore(project / "runs").list()] == ["diverged"]


def test_stop_file_ends_run_with_checkpoint(project):
    def on_step(ev):
        if ev["step"] == 3:
            ev["run"].stop_path.write_text("stop")  # what `wb stop` / the server does

    run = run_train(project, steps=20, callbacks={"on_step": on_step})
    assert run.status == "stopped" and run.meta["stop_reason"] == "stop-file"
    assert run.meta["step"] == 3
    assert run.checkpoints[-1]["step"] == 3
    assert (run.dir / "checkpoints" / "step-000003.safetensors").is_file()
    assert not run.stop_path.exists()


def test_ctrl_c_ends_run_stopped_with_checkpoint(project):
    def on_step(ev):
        if ev["step"] == 3:
            raise KeyboardInterrupt

    run = run_train(project, steps=20, callbacks={"on_step": on_step})
    assert run.status == "stopped" and run.meta["stop_reason"] == "ctrl-c"
    assert run.checkpoints[-1]["step"] == 3 and run.checkpoints[-1]["state"]


def test_stop_command_writes_stop_file(project):
    store = RunStore(project / "runs")
    run = store.create(name="brisk-heron")
    assert main(["stop", "brisk-heron"]) == 0
    assert run.stop_requested()
    run.finish("stopped")
    assert main(["stop", "brisk-heron"]) == 2  # not running any more


def test_resume_continues_step_count_and_matches_uninterrupted(project):
    full = run_train(project, steps=10, log_every=1)
    first = run_train(project, steps=6, log_every=1)
    resumed = train(project / "model.py", {"max_steps": 10}, resume=f"{first.name}@4", verbose=False)
    assert resumed.status == "finished" and resumed.name not in (first.name, full.name)
    assert resumed.meta["parent"] == {"run": first.name, "step": 4}
    assert resumed.config["batch_size"] == 16 and resumed.config["log_every"] == 1  # inherited
    steps = [r["step"] for r in read_metrics(resumed.metrics_path) if "train/loss" in r]
    assert steps == [5, 6, 7, 8, 9, 10]
    # same data order, optimizer state and RNG: the losses match the uninterrupted run
    want = {r["step"]: r["train/loss"] for r in read_metrics(full.metrics_path) if "train/loss" in r}
    got = {r["step"]: r["train/loss"] for r in read_metrics(resumed.metrics_path) if "train/loss" in r}
    for s in steps:
        assert got[s] == pytest.approx(want[s], rel=1e-4, abs=1e-6)
    with pytest.raises(wb.WorkbenchError):
        train(project / "model.py", {"max_steps": 10}, resume=f"{resumed.name}", verbose=False)  # nothing left


def test_resume_refuses_weights_that_do_not_fit(project):
    first = run_train(project, steps=4)
    (project / "model.py").write_text(MODEL.replace("nn.Conv2d(16, 32", "nn.Conv2d(16, 64")
                                      .replace("32 * 6 * 6", "64 * 6 * 6"), encoding="utf-8")
    with pytest.raises(wb.WorkbenchError, match="wb restore"):
        train(project / "model.py", {"max_steps": 8}, resume=first.name, verbose=False)


def test_auto_loss_picks_nll_for_log_softmax(project):
    code = MODEL.replace("return x", "return F.log_softmax(x, dim=1)")
    (project / "model.py").write_text(code, encoding="utf-8")
    run = run_train(project, steps=2)
    assert run.meta["trainer"]["loss"] == "nll"
    (project / "model.py").write_text(MODEL, encoding="utf-8")
    assert run_train(project, steps=2).meta["trainer"]["loss"] == "ce"


def test_failure_in_user_code_marks_run_failed(project):
    calls = {"n": 0}

    def on_step(ev):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        run_train(project, steps=6, callbacks={"on_step": on_step})
    [meta] = RunStore(project / "runs").list()
    assert meta["status"] == "failed" and "boom" in meta["error"]


# --------------------------------------------------------------------------- restore


def test_restore_code_backs_up_and_writes_exact_snapshot(project):
    raw = MODEL.replace("\n", "\r\n").encode("utf-8")
    (project / "model.py").write_bytes(raw)
    run = run_train(project, steps=4)
    edited = b"# my newer edit\n" + raw
    (project / "model.py").write_bytes(edited)

    assert main(["restore", run.name, "--code"]) == 0
    assert (project / "model.py").read_bytes() == raw
    [backup] = list((project / ".wb" / "backups").iterdir())
    assert backup.name.endswith("-model.py") and backup.read_bytes() == edited
    assert not (project / "model.safetensors").exists()  # --code only

    # restoring again changes nothing and makes no second backup
    assert main(["restore", run.name, "--code"]) == 0
    assert len(list((project / ".wb" / "backups").iterdir())) == 1

    # --to writes somewhere else, leaving model.py alone
    assert main(["restore", run.name, "--code", "--to", str(project / "old.py")]) == 0
    assert (project / "old.py").read_bytes() == raw


def test_restore_weights(project):
    run = run_train(project, steps=8)
    assert main(["restore", f"{run.name}@4", "--weights"]) == 0
    dest = project / "model.safetensors"
    assert dest.read_bytes() == (run.dir / "checkpoints" / "step-000004.safetensors").read_bytes()
    info = json.loads((project / ".wb" / "weights.json").read_text(encoding="utf-8"))
    assert info["run"] == run.name and info["step"] == 4 and info["code_hash"] == run.meta["code_hash"]
    from safetensors.torch import load_model
    model = build_model(MODEL, "Net", str(project / "model.py"))
    load_model(model, str(dest))
    ref = build_model(MODEL, "Net", str(project / "model.py"))
    run.load_weights(ref, 4)
    assert torch.equal(model.conv1.weight, ref.conv1.weight)

    # a second restore keeps the previous weights as a backup; default = both, last checkpoint
    assert main(["restore", run.name]) == 0
    assert dest.read_bytes() == (run.dir / "checkpoints" / "step-000008.safetensors").read_bytes()
    assert any(p.name.endswith("model.safetensors") for p in (project / ".wb" / "backups").iterdir())
    assert main(["restore", f"{run.name}@5"]) == 2  # no checkpoint at step 5


# --------------------------------------------------------------------------- W&B-shaped API


def test_init_log_checkpoint_finish(project, capsys):
    run = wb.init(config={"lr": 0.1, "note": "own loop"})
    assert run.dir.parent == project / "runs" and run.status == "running"
    print("hello from my loop")
    for step in range(5):
        wb.log({"train/loss": 1.0 / (step + 1), "val/acc": step / 10}, step=step)
    wb.log({"custom": float("nan")})  # auto step = 5; NaN is written as "NaN"
    model = build_model(MODEL, "Net", str(project / "model.py"))
    entry = run.checkpoint(model, 4)
    assert (run.dir / entry["weights"]).is_file() and entry["state"] is None
    wb.finish()

    meta = json.loads(run.run_json.read_text(encoding="utf-8"))
    assert meta["status"] == "finished" and meta["source"] == "wb.init"
    assert meta["config"] == {"lr": 0.1, "note": "own loop"}
    assert meta["best_metrics"]["train/loss"] == {"value": 0.2, "step": 4}
    assert meta["best_metrics"]["val/acc"] == {"value": 0.4, "step": 4}
    assert (run.dir / "model.py").read_bytes() == (project / "model.py").read_bytes()
    rows = read_metrics(run.metrics_path)
    assert [r["step"] for r in rows] == [0, 1, 2, 3, 4, 5] and rows[-1]["custom"] == "NaN"
    assert "hello from my loop" in (run.dir / "stdout.log").read_text(encoding="utf-8")
    assert "hello from my loop" in capsys.readouterr().out
    assert not isinstance(__import__("sys").stdout, wb.runs._Tee)
    with pytest.raises(wb.WorkbenchError):
        wb.log({"x": 1})


# --------------------------------------------------------------------------- compare + CLI


def test_compare_layer_level_summary():
    new = MODEL.replace("nn.Conv2d(16, 32", "nn.Conv2d(16, 64").replace("32 * 6 * 6", "64 * 6 * 6")
    ch = code_changes(MODEL, new)
    arg = [(c["path"], c["param"], c["old"], c["new"]) for c in ch["layers"] if c["kind"] == "arg"]
    assert arg == [("conv2", "out_channels", "32", "64"), ("fc1", "in_features", "32 * 6 * 6", "64 * 6 * 6")]
    assert ch["summary"] == "conv2.out_channels 32→64, fc1.in_features 32*6*6→64*6*6"
    assert ch["method"] == "describe" and "+        self.conv2 = nn.Conv2d(16, 64" in ch["diff"]

    added = MODEL.replace("        self.dropout = nn.Dropout(0.25)\n", "")
    added = added.replace("        x = self.dropout(x)\n", "")
    added = added.replace("self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)",
                          "self.conv1 = nn.Conv2d(1, 16, kernel_size=5, padding=2)")
    ch = code_changes(MODEL, added)
    texts = [c["text"] for c in ch["layers"]]
    assert "−dropout" in texts and "conv1.kernel_size 3→5" in texts and "conv1.padding 1→2" in texts
    assert any(c["kind"] == "forward" for c in ch["layers"])

    assert code_changes(MODEL, MODEL)["summary"] == "same code"
    assert code_changes(MODEL, MODEL + "# just a comment\n")["summary"] == "+1 −0 lines"
    assert code_changes("not python (", MODEL)["method"] == "lines"


def test_runs_show_compare_delete_cli(project, capsys):
    a = run_train(project, steps=4)
    assert main(["set", "conv2.out_channels", "64"]) == 0
    b = run_train(project, steps=4, lr=0.05)
    capsys.readouterr()

    assert main(["runs", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    rows = {r["name"]: r for r in out["runs"]}
    assert rows[a.name]["changes"] == "first run"
    assert rows[b.name]["changes"].startswith("conv2.out_channels 32→64") and rows[b.name]["compared_to"] == a.name
    assert rows[b.name]["status"] == "finished" and rows[b.name]["step"] == 4

    assert main(["runs"]) == 0
    table = capsys.readouterr().out
    assert "best val" in table and a.name in table and "conv2.out_channels 32→64" in table

    assert main(["show", b.name, "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["run"]["name"] == b.name and d["compared_to"] == a.name
    assert [c["step"] for c in d["checkpoints"]] == [4] and d["checkpoints"][0]["bytes"] > 0
    assert main(["show", b.name]) == 0
    assert "checkpoints" in capsys.readouterr().out

    assert main(["compare", a.name, b.name, "--json"]) == 0
    c = json.loads(capsys.readouterr().out)
    assert {"key": "lr", "a": 0.01, "b": 0.05} in c["config"]
    assert c["code"]["layers"][0]["text"] == "conv2.out_channels 32→64"
    assert c["code"]["diff"].startswith(f"--- {a.name}/model.py\n+++ {b.name}/model.py\n")
    assert "val/acc" in c["metrics"] and c["evals"][-1]["step"] == 4
    assert main(["compare", a.name, b.name]) == 0
    assert "validation over time" in capsys.readouterr().out

    assert main(["delete", a.name]) == 2  # needs --yes when not interactive
    assert main(["delete", a.name, "--yes"]) == 0
    assert not a.dir.exists()
    assert [r["name"] for r in RunStore(project / "runs").list()] == [b.name]
    assert main(["show", "nope"]) == 2


def test_train_cli_json_events(project, capsys):
    assert main(["train", "--dataset", "fake", "--max-steps", "4", "--batch-size", "16", "--eval-every", "2",
                 "--name", "calm-otter", "--json", "--threads", "2"]) == 0
    events = [json.loads(l) for l in capsys.readouterr().out.splitlines()]
    assert events[0]["event"] == "start" and events[0]["run"] == "calm-otter"
    assert events[-1]["event"] == "end" and events[-1]["status"] == "finished"
    assert any(e["event"] == "eval" for e in events) and any(e["event"] == "checkpoint" for e in events)
    assert main(["train", "--dataset", "fake", "--max-steps", "4", "--name", "calm-otter"]) == 2  # name taken


# --------------------------------------------------------------------------- data


def _idx(path, arr, ndim_code):
    import numpy as np
    arr = np.asarray(arr, dtype=np.uint8)
    header = bytes([0, 0, 0x08, arr.ndim]) + b"".join(int(d).to_bytes(4, "big") for d in arr.shape)
    with gzip.open(path, "wb") as f:
        f.write(header + arr.tobytes())


def test_mnist_parser_and_sample_offline(tmp_path, monkeypatch):
    import numpy as np
    monkeypatch.setenv("WB_CACHE", str(tmp_path))
    folder = tmp_path / "mnist"
    folder.mkdir()
    rng = np.random.default_rng(0)
    n_train, n_test = wbdata.VAL_SIZE + 20, 7
    for prefix, n in (("train", n_train), ("t10k", n_test)):
        _idx(folder / f"{prefix}-images-idx3-ubyte.gz", rng.integers(0, 256, (n, 28, 28)), 3)
        _idx(folder / f"{prefix}-labels-idx1-ubyte.gz", np.arange(n) % 10, 1)
    files = {f: (None, None) for f in wbdata._FILES["mnist"]}  # skip size/hash checks for the fakes
    monkeypatch.setitem(wbdata._FILES, "mnist", files)
    wbdata._load_idx_set.cache_clear()
    try:
        tr = wbdata.get_dataset("mnist", "train")
        va = wbdata.get_dataset("mnist", "val")
        te = wbdata.get_dataset("mnist", "test")
        assert (len(tr), len(va), len(te)) == (20, wbdata.VAL_SIZE, 7)
        assert tr.x.shape == (20, 1, 28, 28) and tr.x.dtype == torch.float32 and tr.y.dtype == torch.int64
        raw = tr.raw[0].float() / 255
        assert torch.allclose(tr.x[0, 0], (raw - 0.1307) / 0.3081)
        s = wbdata.sample("mnist", 3)
        assert s.label == 3 and s.x.shape == (1, 28, 28) and len(s.pixels) == 28
        assert json.dumps(s.to_dict())
    finally:
        wbdata._load_idx_set.cache_clear()


def test_fake_dataset_is_seeded_and_shaped():
    a = wbdata.get_dataset("fake", "train", input_shape=(3, 8, 8), num_classes=4)
    b = wbdata.get_dataset("fake", "train", input_shape=(3, 8, 8), num_classes=4)
    assert a.x.shape == (512, 3, 8, 8) and int(a.y.max()) < 4
    assert torch.equal(a.x, b.x) and torch.equal(a.y, b.y)
    v = wbdata.get_dataset("fake", "val", input_shape=(3, 8, 8), num_classes=4)
    assert not torch.equal(a.x[:128], v.x)
    s = wbdata.sample("fake", 0, input_shape=(1, 28, 28))
    assert s.x.shape == (1, 28, 28) and s.pixels is None
    with pytest.raises(wb.WorkbenchError):
        wbdata.get_dataset("cifar", "train")
