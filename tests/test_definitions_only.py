"""Only definitions run when the workbench builds a model; top-level cells are skipped."""
from pathlib import Path

from wb import describe, set_arg
from wb.source import Parsed
from wb.train import build_model

FIX = Path(__file__).parent / "fixtures"
NB = (FIX / "notebook.py").read_text(encoding="utf-8")
MODEL = (FIX / "model.py").read_text(encoding="utf-8")


def lines_of(code, text):
    return [i for i, ln in enumerate(code.splitlines(), 1) if text in ln]


def test_training_cells_are_skipped_and_reported():
    d = describe(NB, filename=str(FIX / "notebook.py"))
    assert d["error"] is None and d["output_shape"] == [10]
    skipped = {s["line"] for s in d["skipped"]}
    for text in ("UNUSED = ", "model = Net()", 'raise SystemExit("the training cell ran")',
                 "for epoch in range", "print(model)", 'if __name__ == "__main__":'):
        assert lines_of(NB, text)[0] in skipped, text
    for text in ("FLAT = flat_size", "try:", "def flat_size", "class Net", "import torch"):
        assert lines_of(NB, text)[0] not in skipped, text


def test_line_numbers_survive_blanking():
    p = Parsed(NB)
    run = p.runnable()
    assert len(run.splitlines()) == len(NB.splitlines())
    for a, b in zip(NB.splitlines(), run.splitlines()):
        assert b in ("", a)
    broken = NB.replace("self.fc1(x)", "self.fc1(x[:, :5])")  # error on its own line, after skipped cells
    d = describe(broken)
    assert d["error"]["line"] == lines_of(broken, "x[:, :5]")[0]


def test_crlf_and_edits_still_work():
    crlf = NB.replace("\n", "\r\n")
    assert Parsed(crlf).runnable().count("\r\n") == crlf.count("\r\n")
    r = set_arg(NB, "conv2", "out_channels", "64")
    assert "nn.Conv2d(16, 64, kernel_size=3)" in r.new_code
    assert r.new_code.count('raise SystemExit("the training cell ran")') == 1  # untouched, never run


def test_trainer_builds_from_notebook_too():
    model = build_model(NB, "Net", str(FIX / "notebook.py"))
    assert sum(p.numel() for p in model.parameters()) > 0


def test_plain_model_skips_nothing():
    assert Parsed(MODEL).skipped() == []
