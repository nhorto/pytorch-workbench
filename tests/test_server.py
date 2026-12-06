"""Offline tests through the workbench's HTTP, WebSocket and SSE entry points."""
import codecs
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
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
        for path in ["describe", "edit", "code", "undo", "redo", "revert/x", "train", "runs/x/stop", "runs/x/restore"]:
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


def built_app(tmp_path):
    web = tmp_path / "web"
    (web / "assets").mkdir(parents=True)
    (web / "index.html").write_text('<meta name="wb-token" content="__WB_TOKEN__">'
                                    '<script type="module" src="/assets/app.js"></script>', encoding="utf-8")
    (web / "assets" / "app.js").write_text("console.log('wb')", encoding="utf-8")
    return web


def test_built_app_gets_token_and_debug_page_stays(model_file, tmp_path):
    web = built_app(tmp_path)
    app = create_app(model_file, web=web)
    token = app.state.token
    with TestClient(app) as client:
        for path in ("/", "/index.html"):
            page = client.get(path)
            assert page.is_success and f'content="{token}"' in page.text
            assert "__WB_TOKEN__" not in page.text and page.headers["cache-control"] == "no-store"
        assert client.get("/assets/app.js").text == "console.log('wb')"
        debug = client.get("/debug")
        assert debug.is_success and json.dumps(token) in debug.text and "<h2>Edit model</h2>" in debug.text
        assert model(client)["code"] == MODEL
    with TestClient(create_app(model_file, web=web, no_token=True)) as client:
        assert 'content=""' in client.get("/").text
    with TestClient(create_app(model_file, web=tmp_path / "not-built")) as client:
        assert "<h2>Edit model</h2>" in client.get("/").text  # no build: the debug page
        assert client.get("/").text == client.get("/debug").text


def test_static_dir_gets_token_too(model_file, tmp_path):
    app = create_app(model_file, static=built_app(tmp_path))
    with TestClient(app) as client:
        assert f'content="{app.state.token}"' in client.get("/").text
        assert "<h2>Edit model</h2>" in client.get("/debug").text


def test_real_build_index_has_token_slot(model_file):
    from wb.server import WEB

    if not (WEB / "index.html").is_file():
        pytest.skip("front end not built (npm run build in frontend/)")
    assert "__WB_TOKEN__" in (WEB / "index.html").read_text(encoding="utf-8")
    app = create_app(model_file)
    with TestClient(app) as client:
        page = client.get("/").text
        assert f'<meta name="wb-token" content="{app.state.token}">' in page
        assert "<h2>Edit model</h2>" in client.get("/debug").text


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
    assert "budget" not in report


def test_probe_dataset_sample_and_size_budget(client):
    response = client.get("/api/probe", params={"sample": "fake:val:3", "max_bytes": 20_000})
    assert response.is_success, response.text
    assert len(response.content) <= 20_000
    report = response.json()
    assert report["error"] is None
    inp = report["input"]
    assert (inp["source"], inp["dataset"], inp["split"], inp["index"]) == ("sample", "fake", "val", 3)
    assert report["budget"]["max_bytes"] == 20_000 and report["budget"]["dropped"]
    bad = client.get("/api/probe", params={"sample": "nope:1"})
    assert bad.status_code == 422 and "unknown dataset" in bad.json()["error"]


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


def test_run_probe_snapshots(client, model_file):
    from wb.train import train

    run = train(model_file, {"dataset": "fake", "max_steps": 4, "checkpoint_every": 2, "eval_every": 2,
                             "threads": 1}, name="snaps", verbose=False)
    listed = client.get("/api/runs/snaps/probes")
    assert listed.is_success, listed.text
    assert listed.json() == {"run": "snaps", "steps": [0, 2, 4]} == {"run": "snaps", "steps": run.probes()}
    snapshot = client.get("/api/runs/snaps/probes/2")
    assert snapshot.is_success, snapshot.text
    body = snapshot.json()
    assert body["format"] == "wb.probe/1" and body["step"] == 2 and body["class"] == "Net"
    assert body == run.probe_at(2)

    missing = client.get("/api/runs/snaps/probes/3")
    assert missing.status_code == 404 and "have: 0, 2, 4" in missing.json()["error"]
    assert client.get("/api/runs/nope/probes").status_code == 404
    assert client.get("/api/runs/snaps/probes/-1").status_code == 422
    assert client.get("/api/runs/snaps/probes/x").status_code == 422
    for bad in ("snaps@2", "a%20b", "..", "%2E%2E"):
        response = client.get(f"/api/runs/{bad}/probes")
        assert response.status_code in (404, 422), (bad, response.status_code)
        assert response.status_code == 404 or "run name" in response.json()["error"]


def test_move_edit(client, model_file):
    result = edit(client, op="move", path="dropout", after="fc1")
    assert result["written"] and any(n["text"].startswith("moved dropout") for n in result["notes"])
    code = model_file.read_text(encoding="utf-8")
    assert code.index("self.fc1 = ") < code.index("self.dropout = ")


def sse(response):
    """(event, data) pairs from a text/event-stream; comments come as ("comment", text)."""
    event, data = None, []
    for line in response.iter_lines():
        if line.startswith(":"):
            yield "comment", line[1:].strip()
        elif line == "":
            if data:
                yield event or "message", json.loads("\n".join(data))
            event, data = None, []
        else:
            name, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if name == "event":
                event = value
            elif name == "data":
                data.append(value)


def sse_until(events, predicate):
    for _ in range(200):
        item = next(events)
        if predicate(*item):
            return item
    pytest.fail("expected SSE event did not arrive")


def test_sse_stream(model_file):
    with TestClient(create_app(model_file, no_token=True, heartbeat=0.3)) as client:
        with client.stream("GET", "/api/events") as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            events = sse(response)
            kind, hello = next(events)
            assert kind == "hello" and hello["type"] == "hello"
            assert hello["model"]["code"] == MODEL and hello["version"] == model(client)["version"]

            code = MODEL + "# saved in an editor\n"
            model_file.write_bytes(code.encode())
            _, history = sse_until(events, lambda kind, _: kind == "history")
            assert history["entry"]["source"] == "external"
            _, changed = sse_until(events, lambda kind, _: kind == "model")
            assert changed["source"] == "external" and changed["code"] == code
            assert changed["model"]["layers"][1]["path"] == "conv2"

            edit(client)  # a GUI edit through the API reaches the stream as well
            _, gui = sse_until(events, lambda kind, _: kind == "model")
            assert gui["source"] == "gui" and "nn.Conv2d(16, 64" in gui["code"]
            assert sse_until(events, lambda kind, _: kind == "comment")[1] == "ping"


def test_sse_token(model_file):
    app = create_app(model_file)
    token = app.state.token
    with TestClient(app) as client:
        assert client.get("/api/events").status_code == 403
        assert client.get("/api/events?token=wrong").status_code == 403
        for kwargs in ({"params": {"token": token}}, {"headers": {"X-WB-Token": token}}):
            with client.stream("GET", "/api/events", **kwargs) as response:
                assert response.status_code == 200
                assert next(sse(response))[0] == "hello"


def test_describe_posted_code(client, model_file):
    before = model_file.read_bytes()
    code = set_arg(MODEL, "conv2", "out_channels", "64").new_code
    response = client.post("/api/describe", json={"code": code})
    assert response.is_success, response.text
    described = response.json()
    assert described["layers"][1]["out"] == [64, 12, 12]
    assert described["file"] == str(model_file) and described["error"] is None
    assert model_file.read_bytes() == before
    assert client.get("/api/history").json() == []

    same = client.post("/api/describe", json={"code": MODEL, "text": True}).json()
    assert same["layers"][1]["out"] == [32, 12, 12]
    assert "forward" in same["text"] and "11,530" in same["text"]

    broken = MODEL.replace("kernel_size=3)", "kernel_size=3", 1)
    response = client.post("/api/describe", json={"code": broken})
    assert response.status_code == 422 and "error" in response.json()


def test_dry_run_edit_of_posted_code(client, model_file):
    before = model_file.read_bytes()
    unsaved = "# typed in the editor, not saved\n" + MODEL
    result = edit(client, dry_run=True, code=unsaved, base_version=None)
    assert not result["written"] and result["changed"]
    assert result["code"] == set_arg(unsaved, "conv2", "out_channels", "64").new_code
    assert result["code"].startswith("# typed in the editor")
    assert result["version"] == code_hash(before)
    assert model_file.read_bytes() == before
    assert client.get("/api/history").json() == []

    response = client.post("/api/edit", json={**SET, "code": unsaved})
    assert response.status_code == 422 and "dry run" in response.json()["error"]
    stale = client.post("/api/edit", json={**SET, "code": unsaved, "dry_run": True, "base_version": "sha256:0"})
    assert stale.status_code == 409
    assert client.post("/api/edit", json=SET).status_code == 422  # neither code nor base_version
    assert model_file.read_bytes() == before


def test_describe_and_edit_override_model_options(model_file):
    code = MODEL + "\n\n" + MODEL[MODEL.index("class Net"):].replace("class Net", "class Other", 1)
    model_file.write_bytes(code.encode("utf-8"))
    app = create_app(model_file, no_token=True, class_name="Other", input_shape=(1, 28, 28))
    with TestClient(app) as client:
        cached = model(client)
        assert cached["class"] == "Other" and cached["input_shape"] == [1, 28, 28]
        options = {"class_name": "Net", "input": "[1, 32, 32]"}
        response = client.post("/api/describe", json={"code": code, "text": True, **options})
        assert response.is_success, response.text
        desc = response.json()
        assert desc["class"] == "Net" and desc["input_shape"] == [1, 32, 32]
        assert desc["layers"][1]["out"] == [32, 14, 14]
        assert desc["text"].startswith("Net ") and "input [1, 32, 32]" in desc["text"]

        result = edit(client, code=code, dry_run=True, base_version=None, **options)
        expected = set_arg(code, "conv2", "out_channels", "64", class_name="Net", input_shape=(1, 32, 32))
        assert "64 * 7 * 7" in result["code"]
        assert result["code"] == expected.new_code and not result["written"]
        assert model(client) == cached
        assert model_file.read_bytes() == code.encode("utf-8")


def test_discovery_file(model_file, tmp_path):
    from wb import discovery
    from wb.server import make_server

    app = create_app(model_file)
    server = make_server(app, model_file, port=0, log_level="warning")
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    path = model_file.parent / ".wb" / "server.json"
    try:
        deadline = time.monotonic() + 120
        while server.discovery is None and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.05)
        info = json.loads(path.read_text(encoding="utf-8"))
        assert set(info) == {"url", "pid", "token", "file", "started"}
        assert info["pid"] == os.getpid() and info["token"] == app.state.token
        assert info["file"] == str(model_file.resolve())
        assert info["url"].startswith("http://127.0.0.1:") and not info["url"].endswith(":0")
        if os.name == "posix":
            assert path.stat().st_mode & 0o077 == 0
        assert discovery.find(model_file) == info
        assert discovery.find(tmp_path / "elsewhere" / "model.py") is None  # no server.json there
        sibling = model_file.parent / "sibling.py"  # same folder, another model
        sibling.write_text(MODEL, encoding="utf-8")
        assert discovery.find(sibling) is None

        # An open event stream must not keep the server from shutting down.
        with httpx.stream("GET", info["url"] + "/api/events", params={"token": info["token"]},
                          timeout=60) as response:
            events = sse(response)
            assert next(events)[0] == "hello"
            server.should_exit = True
            assert all(kind == "comment" for kind, _ in events)  # the stream ends
    finally:
        server.should_exit = True
        thread.join(30)
    assert not thread.is_alive()
    assert not path.exists()  # removed on a clean shutdown

    # Stale files are ignored: a dead pid, or a live pid with nothing answering.
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    stale = discovery.write(model_file, info["url"], None, pid=dead.pid)
    assert not discovery.pid_alive(dead.pid) and discovery.pid_alive(os.getpid())
    assert discovery.find(model_file) is None
    discovery.write(model_file, info["url"], None)
    assert discovery.find(model_file, timeout=1) is None
    assert not discovery.remove(model_file, stale)  # only the writer of the current file removes it
    assert path.exists()
