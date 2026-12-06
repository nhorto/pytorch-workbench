"""Offline tests through the workbench's HTTP and WebSocket entry points."""
import codecs
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from starlette.testclient import TestClient, WebSocketDisconnect

from wb.edits import set_arg
from wb.runs import code_hash
from wb.server import create_app

MODEL = (Path(__file__).parent / "fixtures" / "model.py").read_text(encoding="utf-8")
SET = {"op": "set", "path": "conv2", "param": "out_channels", "value": 64}


@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "model.py"
    path.write_bytes(MODEL.encode())
    return path


@pytest.fixture
def client(model_file):
    with TestClient(create_app(model_file, no_token=True)) as client:
        yield client


def model(client):
    response = client.get("/api/model")
    assert response.is_success, response.text
    return response.json()


def edit(client, **extra):
    response = client.post("/api/edit", json={**SET, "base_version": model(client)["version"], **extra})
    assert response.is_success, response.text
    return response.json()


def receive_until(socket, predicate):
    for _ in range(100):
        event = socket.receive_json()
        if predicate(event):
            return event
    pytest.fail("expected WebSocket event did not arrive")


def test_model(client, model_file):
    response = model(client)
    assert response["code"] == MODEL
    assert response["file"] == str(model_file)
    assert response["version"] == code_hash(model_file.read_bytes())
    assert response["error"] is None
    assert response["layers"][1]["path"] == "conv2"
    assert response["layers"][1]["out"] == [32, 12, 12]


@pytest.mark.parametrize("bom_crlf", [False, True])
def test_edit_undo_redo_byte_exact(client, model_file, bom_crlf):
    before = model_file.read_bytes()
    if bom_crlf:
        before = codecs.BOM_UTF8 + before.replace(b"\n", b"\r\n")
        model_file.write_bytes(before)
    expected_code = set_arg(before.decode("utf-8-sig"), "conv2", "out_channels", "64").new_code
    expected = (codecs.BOM_UTF8 if bom_crlf else b"") + expected_code.encode()
    preview = edit(client, dry_run=True)
    assert preview["code"] == expected_code
    assert not preview["written"]
    assert preview["version"] == code_hash(before)
    assert model_file.read_bytes() == before

    saved = edit(client)
    assert saved["written"] and saved["changed_lines"]
    assert model_file.read_bytes() == expected
    assert saved["version"] == code_hash(expected)
    undo = client.post("/api/undo", json={"base_version": saved["version"]})
    assert undo.json()["version"] == code_hash(before)
    assert model_file.read_bytes() == before
    redo = client.post("/api/redo")
    assert redo.json()["version"] == saved["version"]
    assert model_file.read_bytes() == expected


def test_conflict_and_external_undo_barrier(client, model_file):
    saved = edit(client)
    external = model_file.read_bytes() + b"# editor saved here\n"
    model_file.write_bytes(external)
    for route, data in [("edit", SET), ("code", {"code": MODEL}), ("undo", {})]:
        response = client.post(f"/api/{route}", json={**data, "base_version": saved["version"]})
        assert response.status_code == 409
        assert response.json()["version"] == code_hash(external)
    assert client.post("/api/undo").status_code == 409
    assert model_file.read_bytes() == external


def test_watcher_and_websocket_edit(client, model_file):
    with client.websocket_connect("/api/live") as socket:
        hello = socket.receive_json()
        assert hello["type"] == "hello"
        code = MODEL + "# edit in another editor\n"
        model_file.write_bytes(code.encode())

        history = receive_until(socket, lambda e: e["type"] == "history")
        entry = history["entry"]
        assert entry["source"] == "external"
        assert entry["before"] == hello["version"]
        changed = receive_until(socket, lambda e: e["type"] == "model")
        assert changed["source"] == "external"
        assert changed["code"] == code
        assert changed["changed_lines"] == [len(code.splitlines())]
        assert client.get("/api/history").json() == [entry]

        socket.send_json({"type": "edit", **SET, "base_version": hello["version"]})
        conflict = receive_until(socket, lambda e: e["type"] == "error")
        assert conflict["status"] == 409
        assert conflict["version"] == changed["version"]
        socket.send_json({"type": "edit", **SET, "base_version": changed["version"]})
        saved = receive_until(socket, lambda e: e["type"] == "edit_result")
        assert saved["written"]
        gui = receive_until(socket, lambda e: e["type"] == "model")
        assert gui["version"] == saved["version"]
        assert gui["source"] == "gui"


def test_persistent_history_and_revert(model_file):
    with TestClient(create_app(model_file, no_token=True)) as client:
        saved = edit(client)
        saved_bytes = model_file.read_bytes()
        saved_entry, = client.get("/api/history").json()
        response = client.post("/api/code", json={"code": MODEL, "base_version": saved["version"]})
        assert response.json()["written"]
        code_version = response.json()["version"]
        assert client.post("/api/undo").json()["version"] == saved["version"]

    with TestClient(create_app(model_file, no_token=True)) as client:
        entries = client.get("/api/history").json()
        assert [entry["source"] for entry in entries] == ["gui", "code", "restore"]
        assert entries[0] == saved_entry
        assert model(client)["version"] == saved["version"]
        assert client.post("/api/redo").json()["version"] == code_version
        restored = client.post(f"/api/revert/{saved_entry['id']}", json={"base_version": code_version})
        assert restored.json()["version"] == saved["version"]
        assert restored.json()["entry"]["source"] == "restore"
        assert model_file.read_bytes() == saved_bytes
        assert len(client.get("/api/history").json()) == 5


def test_code_save_preserves_crlf_and_bom(client, model_file):
    original = codecs.BOM_UTF8 + MODEL.replace("\n", "\r\n").encode()
    model_file.write_bytes(original)
    version = model(client)["version"]
    result = client.post("/api/code", json={"code": MODEL + "# saved\n", "base_version": version})
    assert result.is_success
    assert model_file.read_bytes() == original + b"# saved\r\n"
    assert client.post("/api/undo").is_success
    assert model_file.read_bytes() == original


def test_other_edit_operations(client):
    edit(client, op="add", after="conv1", type="BatchNorm2d", name="norm")
    assert "norm" in [layer["path"] for layer in model(client)["layers"]]
    edit(client, op="rename", path="norm", new_name="norm1")
    assert "norm1" in [layer["path"] for layer in model(client)["layers"]]
    edit(client, op="remove", path="norm1")
    assert "norm1" not in [layer["path"] for layer in model(client)["layers"]]


def test_token_and_debug_page(model_file):
    app = create_app(model_file)
    token = app.state.token
    with TestClient(app) as client:
        assert token in client.get("/").text
        base = model(client)["version"]
        for path in ["edit", "code", "undo", "redo", "revert/x", "train", "runs/x/stop", "runs/x/restore"]:
            assert client.post(f"/api/{path}", json={}).status_code == 403
        response = client.post("/api/edit", json={**SET, "base_version": base},
                               headers={"X-WB-Token": token})
        assert response.is_success
        assert client.post(f"/api/undo?token={token}").is_success
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/api/live"):
                pytest.fail("unauthenticated WebSocket connected")
        with client.websocket_connect(f"/api/live?token={token}") as socket:
            assert socket.receive_json()["type"] == "hello"


def test_static_page(model_file, tmp_path):
    frontend = tmp_path / "client"
    frontend.mkdir()
    (frontend / "index.html").write_text("<h1>Custom frontend</h1>", encoding="utf-8")
    with TestClient(create_app(model_file, static=frontend)) as client:
        assert client.get("/").text == "<h1>Custom frontend</h1>"
        assert model(client)["code"] == MODEL


def test_runs_listing_and_probe(client):
    assert client.get("/api/runs").json()["runs"] == []
    response = client.get("/api/probe", params={"digit": 7, "max_channels": 2})
    assert response.is_success, response.text
    report = response.json()
    assert report["error"] is None
    first = next(step for step in report["steps"] if step["kind"] == "module")
    tensor = report["tensors"][first["outputs"][0]]
    assert tensor["kind"] == "maps"
    assert tensor["data"]["shape"] == [2, 28, 28]


def test_real_training_stream_and_restore(client, model_file):
    with client.websocket_connect("/api/live") as socket:
        assert socket.receive_json()["type"] == "hello"
        response = client.post("/api/train", json={"dataset": "fake", "name": "offline-test",
                                                   "max_steps": 20, "log_every": 1, "threads": 1})
        assert response.is_success, response.text
        name = response.json()["run"]
        metrics = receive_until(socket, lambda e: e["type"] == "metrics" and e["run"] == name)
        assert any("train/loss" in row for row in metrics["rows"])
        stop = client.post(f"/api/runs/{name}/stop")
        if not stop.is_success:
            assert "not running" in stop.json()["error"]
        finished = receive_until(socket, lambda e: e["type"] == "run" and e["status"] != "running")
        assert finished["run"] == name
        assert finished["status"] in ("stopped", "finished")

    row, = client.get("/api/runs").json()["runs"]
    assert row["name"] == name and row["status"] == finished["status"]
    details = client.get(f"/api/runs/{name}").json()
    assert details["metrics"]
    step = details["run"]["checkpoints"][-1]["step"]
    assert client.get(f"/api/runs/{name}/compare/{name}").json()["code"]["same"]
    weighted = client.get("/api/probe", params={"weights": f"{name}@{step}"})
    assert weighted.is_success and weighted.json()["weights"]["source"] != "random"

    edit(client)
    response = client.post(f"/api/runs/{name}/restore", json={"step": step, "code": True, "weights": True})
    assert response.is_success, response.text
    assert response.json()["version"] == code_hash(MODEL.encode())
    assert model_file.read_bytes() == MODEL.encode()
    assert model_file.with_suffix(".safetensors").is_file()
    assert client.get("/api/history").json()[-1]["source"] == "restore"


def test_move_edit(client, model_file):
    result = edit(client, op="move", path="dropout", after="fc1")
    assert result["written"] and any(n["text"].startswith("moved dropout") for n in result["notes"])
    code = model_file.read_text(encoding="utf-8")
    assert code.index("self.fc1 = ") < code.index("self.dropout = ")
