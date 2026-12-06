"""Offline HTML reports using small runs on seeded fake data."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from wb.cli import main
from wb.report import build_report
from wb.runs import RunStore
from wb.train import train

MODEL = (Path(__file__).parent / "fixtures" / "model.py").read_text(encoding="utf-8")
FAST = {"dataset": "fake", "batch_size": 16, "log_every": 2, "eval_every": 4, "checkpoint_every": 4,
        "eval_size": 64, "threads": 2, "max_steps": 8}


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("WB_CACHE", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    Path("model.py").write_text(MODEL, encoding="utf-8")
    return RunStore(tmp_path / "runs")


def test_html_report(project, capsys):
    run = train(Path("model.py"), FAST, name="report-test", verbose=False)
    assert main(["report", run.name]) == 0
    output = run.dir / "report.html"
    assert Path(capsys.readouterr().out.strip()).resolve() == output
    page = output.read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>")
    assert f"<h1>{run.name}</h1>" in page
    assert len(page.encode("utf-8")) < 3_000_000
    assert not re.search(r'<(?:script|link)\b[^>]*\b(?:src|href)\s*=\s*["\']https?://', page, re.I)
    raw = re.search(r'<script id="report-data" type="application/json">(.*?)</script>', page).group(1)
    payload = json.loads(raw)
    assert payload["probe"]["steps"] == run.probes() == [0, 4, 8]
    assert [k["step"] for k in payload["probe"]["kernels"]] == [0, 8]
    assert all(len(prediction) == 3 for prediction in payload["probe"]["predictions"])
    assert len(re.findall(r'<svg\b', page)) == 2
    assert "Checkpoint at step 8" in page
    assert '<span class="keyword">class</span>' in page


def test_no_probes_and_code_diff_without_torch(project, tmp_path):
    cfg = {**FAST, "probe": False, "max_steps": 2}
    train(Path("model.py"), cfg, name="before", verbose=False)
    Path("model.py").write_text(MODEL + "\n# </script><script>throw Error()</script>", encoding="utf-8")
    run = train(Path("model.py"), cfg, name="after", verbose=False)
    output = tmp_path / "custom.html"
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; from wb.cli import main; status = main(sys.argv[1:]); "
         "assert 'torch' not in sys.modules; sys.exit(status)",
         "report", run.name, "--runs", str(project.root), "--html", str(output)],
        check=True, capture_output=True, text=True,
    )
    assert Path(result.stdout.strip()) == output
    page = output.read_text(encoding="utf-8")
    assert "No feature-map snapshots were saved" in page
    assert 'id="snapshot-slider"' not in page
    assert "Code changed vs previous run · before" in page
    assert "Diff vs before" in page
    assert "&lt;/script&gt;" in page
    assert "<script>throw Error()" not in page


def test_diverged_run(project):
    run = train(Path("model.py"), {**FAST, "max_steps": 30, "lr": 1e4}, name="diverged-test", verbose=False)
    assert run.status == "diverged"
    page = build_report(run, project)
    step = run.meta["step"]
    assert '<span class="status diverged">diverged</span>' in page
    assert page.count(f'data-step="{step}"><title>Diverged at step {step}</title>') == 2
    assert "loss exploded" in page or "loss became" in page
