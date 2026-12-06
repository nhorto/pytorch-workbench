"""The local workbench's HTTP, WebSocket and Server-Sent Events API."""
import asyncio
import difflib
import hmac
import html
import json
import logging
import secrets
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from libcst import ParserSyntaxError

from . import discovery
from .describe import describe
from .edits import insert_layer, move_layer, remove_layer, rename_layer, set_arg
from .history import History, Snapshot, VersionConflict
from .runs import RunStore, _valid_name, clean, parse_iso, restore
from .inputs import normalize
from .runs_cli import compare_data, train_input_shape
from .source import WorkbenchError
from .train import TrainConfig

log = logging.getLogger(__name__)
DEBOUNCE = 0.15
HEARTBEAT = 15.0  # seconds between SSE keep-alive comments
# The built front end (`npm run build` in frontend/ writes it; not in git). Served at / when present.
WEB = Path(__file__).resolve().parent / "web"
TOKEN_PLACEHOLDER = "__WB_TOKEN__"  # replaced in index.html (and the debug page) with the session token
EDITS = {"set": set_arg, "add": insert_layer, "remove": remove_layer, "rename": rename_layer,
         "move": move_layer}


class NotFound(Exception):
    pass


def _expression(value):
    return value if isinstance(value, str) else repr(value)


def _run_name(name: str) -> str:
    if not isinstance(name, str) or not _valid_name(name):
        raise WorkbenchError("expected a run name using only letters, numbers, '-', '_' or '.'")
    return name


class ModelSession:
    """Model and run-store operations. Called only under the app's worker lock."""

    def __init__(self, path: Path, options: dict):
        self.path = path
        self.options = {"filename": str(path), **options}
        self.store = RunStore.for_model(path)
        self.events = []
        self.pending_model = None
        self.description = None
        self.history = None
        self.file_signature = None

    def start(self):
        self.history = History(self.path, self.changed)
        self.model()

    def changed(self, entry: dict, before: Snapshot, after: Snapshot):
        self.events.append({"type": "history", "entry": entry})
        if before.version != after.version:
            first = self.pending_model[0] if self.pending_model else before
            self.pending_model = (first, after, entry["source"], time.monotonic() + DEBOUNCE)

    def observe(self, *, poll=False):
        try:
            stat = self.path.stat()
            signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino, stat.st_ctime_ns)
            if not poll or signature != self.file_signature:
                self.history.observe()
                self.file_signature = signature
        except (FileNotFoundError, PermissionError, UnicodeDecodeError):
            # An editor may temporarily remove, lock or partially write the file.
            self.file_signature = None

    def model_event(self):
        if self.pending_model is None or time.monotonic() < self.pending_model[3]:
            return
        before, after, source, _ = self.pending_model
        model = self.describe(after)
        changes = difflib.SequenceMatcher(None, before.code.splitlines(), after.code.splitlines(),
                                          autojunk=False)
        lines = [line for tag, _, _, start, end in changes.get_opcodes() if tag != "equal"
                 for line in range(start + 1, end + 1)]
        self.events.append({"type": "model", "version": after.version, "model": model,
                            "code": after.code, "changed_lines": lines, "source": source})
        self.pending_model = None

    def describe(self, snapshot):
        if self.description is None or self.description[0] != snapshot.version:
            try:
                description = describe(snapshot.code, **self.options)
            except Exception as exc:
                description = {"layers": [], "forward": [], "mismatches": [],
                               "error": {"line": None, "message": str(exc)}}
            self.description = (snapshot.version, clean({**description, "file": str(self.path)}))
        return self.description[1]

    def model(self):
        snapshot = self.history.observe()
        return {**self.describe(snapshot), "code": snapshot.code, "version": snapshot.version}

    def with_input(self, override, class_name=None) -> dict:
        """The options with a request's `input` (wb.inputs syntax) and `class_name` in place of
        the server's --input and --class."""
        options = self.options
        if override is not None:
            normalize(override, "input")  # a malformed override is the client's error (422)
            options = {**options, "input_shape": override}
        if class_name is not None:
            options = {**options, "class_name": class_name}
        return options

    def describe_code(self, code: str, text: bool = False, input=None, class_name=None):
        """describe() of arbitrary code (an unsaved editor buffer). Never touches the file."""
        from .cli import _format_describe

        code = code.removeprefix("﻿")
        options = self.with_input(input, class_name)
        current = self.history.observe()
        if code == current.code and options == self.options:
            result = self.describe(current)
        else:
            try:
                result = clean({**describe(code, **options), "file": str(self.path)})
            except (WorkbenchError, ParserSyntaxError):
                raise
            except Exception as exc:
                result = {"layers": [], "forward": [], "mismatches": [],
                          "error": {"line": None, "message": str(exc)}, "file": str(self.path)}
        if text:
            text = (_format_describe(result, str(self.path), False) if "class" in result
                    else f"error: {result['error']['message']}\n")
            result = {**result, "text": text}
        return result

    def edit(self, payload: dict):
        code = payload.pop("code", None)
        base_version = payload.pop("base_version")
        dry_run = payload.pop("dry_run")
        op = payload.pop("op")
        options = self.with_input(payload.pop("input", None), payload.pop("class_name", None))
        if op == "set":
            payload["value"] = _expression(payload["value"])
        elif op == "add":
            payload["args"] = {key: _expression(value) for key, value in payload["args"].items()}
        if code is not None:
            # An editor's buffer, maybe unsaved: preview the edit on that text. The editor applies
            # the result itself, and the server sees it through the watcher when the user saves.
            if not dry_run:
                raise WorkbenchError("an edit of posted code must be a dry run (dry_run: true)")
            current = self.history.check(base_version)
            result = EDITS[op](code.removeprefix("﻿"), **payload, **options)
            return {**result.to_dict(), "version": current.version, "written": False}
        if base_version is None:
            raise WorkbenchError("base_version is required (or code, for a dry run)")
        before = self.history.check(base_version)
        result = EDITS[op](before.code, **payload, **options)
        if dry_run:
            self.history.check(before.version)
            return {**result.to_dict(), "version": before.version, "written": False}
        after = Snapshot(result.new_code, before.bom)
        summary = next((note.text for note in result.notes if note.kind == "edit"), op)
        self.history.replace(before, after, "gui", summary)
        return {**result.to_dict(), "version": after.version, "written": result.changed}

    def save_code(self, code: str, base_version: str):
        before = self.history.check(base_version)
        if "\r\n" in before.code and "\n" not in before.code.replace("\r\n", ""):
            code = code.replace("\r\n", "\n").replace("\n", "\r\n")
        after = Snapshot(code.removeprefix("\ufeff"), before.bom)
        self.history.replace(before, after, "code", "Saved model code")
        return {"version": after.version, "written": before.version != after.version}

    def history_entries(self):
        self.observe()
        return list(self.history.entries)

    def revert(self, entry_id, base_version):
        before = self.history.check(base_version)
        entry = next((row for row in self.history.entries if row["id"] == entry_id), None)
        if entry is None:
            raise NotFound(f"no history entry {entry_id!r}")
        after = self.history.snapshot(entry["after"])
        self.history.replace(before, after, "restore", f"Reverted to {entry_id}", "revert")
        return {"version": after.version, "entry": self.history.entries[-1]}

    def find_run(self, ref):
        _run_name(ref.partition("@")[0])
        try:
            return self.store.resolve(ref)
        except WorkbenchError as exc:
            raise NotFound(str(exc)) from None

    def run_details(self, name):
        run, _ = self.find_run(name)
        return clean({"run": run.meta, "metrics": run.metrics()})

    def run_probes(self, name):
        """The steps of a run's saved feature-map snapshots (runs/<name>/probes/step-*.json)."""
        run, _ = self.find_run(_run_name(name))
        return {"run": run.name, "steps": run.probes()}

    def run_probe(self, name, step):
        """One saved snapshot, as the trainer wrote it (wb.probe/1 plus `step`)."""
        run, _ = self.find_run(_run_name(name))
        steps = run.probes()
        if step not in steps:
            raise NotFound(f"run {run.name} has no snapshot at step {step} "
                           f"(have: {', '.join(map(str, steps)) or 'none'})")
        return run.probe_at(step)

    def compare(self, a, b):
        first, _ = self.find_run(a)
        second, _ = self.find_run(b)
        return clean(compare_data(self.store, first, second))

    def stop(self, name):
        run, _ = self.find_run(name)
        self.store.stop(run.name)
        return {"run": run.name, "stop_requested": True}

    def restore(self, name, step, code, weights, base_version):
        if not (code or weights):
            raise WorkbenchError("select code and/or weights to restore")
        run, at = self.find_run(name)
        step = at if step is None else step
        if weights:
            checkpoint = run.dir / run.checkpoint_at(step)["weights"]
            if not checkpoint.is_file():
                raise WorkbenchError(f"missing checkpoint: {checkpoint}")
        before = self.history.check(base_version) if code else None
        target = Snapshot.read(run.code_path) if code else None
        if before:
            self.history.check(before.version)
        summary = f"Restored code from {run.name}"
        try:
            result = restore(run, step, code=code, weights=weights, target=self.path)
        except OSError:
            if target and before.version != target.version and Snapshot.read(self.path) == target:
                self.history.record(target, "restore", summary)
            raise
        if target:
            self.history.record(target, "restore", summary, "run_restore")
            self.history.observe()
        return {**result, "version": self.history.current.version if code else None}

    def probe(self, digit, weights, max_channels, input=None, sample=None, max_bytes=None):
        from .probe import probe

        options = self.with_input(input)
        path = None
        if weights:
            run, step = self.find_run(weights)
            path = run.dir / run.checkpoint_at(step)["weights"]
        snapshot = self.history.observe()
        budget = {} if max_bytes is None else {"max_bytes": max_bytes}
        return probe(snapshot.code, digit=digit, weights=path, max_channels=max_channels,
                     sample=sample or None, **budget, **options)

    def train_command(self, config):
        settings = {key: self.options[key] for key in ("class_name",) if self.options.get(key)}
        if self.options.get("input_shape") and "input_shape" not in config:
            # the server's --input, which may name several inputs: the trainer takes one shape
            settings["input_shape"] = train_input_shape(normalize(self.options["input_shape"]))
        settings.update(config)
        name = settings.pop("name", None)
        resume = settings.pop("resume", None)
        if name is not None:
            _run_name(name)
        if resume is not None:
            if not isinstance(resume, str):
                raise WorkbenchError("resume should be RUN or RUN@STEP")
            _run_name(resume.partition("@")[0])
        try:
            TrainConfig.from_dict(settings)
        except (TypeError, ValueError) as exc:
            raise WorkbenchError(f"invalid training config: {exc}") from None
        if settings.get("input_shape") is not None:
            if not isinstance(settings["input_shape"], (list, tuple)):
                raise WorkbenchError("input_shape should be an array of dimensions")
            settings["input_shape"] = ",".join(map(str, settings["input_shape"]))
        settings.update(name=name, resume=resume)
        flags = {"class_name": "class", "input_shape": "input"}
        args = [f"--{flags.get(key, key.replace('_', '-'))}={value}"
                for key, value in settings.items() if value is not None]
        return [sys.executable, "-u", "-m", "wb.cli", "train", "--json", "-f", str(self.path), *args]


class RunFeed:
    def __init__(self, store: RunStore):
        self.store = store
        self.statuses = {}
        self.offsets = {}

    def start(self):
        self.started_at = time.time()
        self.statuses = {meta["name"]: meta["status"] for meta in self.store.list()}

    def poll(self):
        messages = []
        statuses = {}
        for meta in self.store.list():
            name, status = meta["name"], meta["status"]
            statuses[name] = status
            previous = self.statuses.get(name)
            # A short run can finish between two polls. Its metrics still follow a start.
            new_run = previous is None and (parse_iso(meta.get("started_at")) or 0) >= self.started_at
            if previous != status and (status == "running" or new_run):
                messages.append({"type": "run", "run": name, "status": "running"})
            if status == "running" or previous != status:
                rows = self.tail(name)
                if rows:
                    messages.append({"type": "metrics", "run": name, "rows": rows})
            if status != "running" and status != previous:
                messages.append({"type": "run", "run": name, "status": status})
        self.statuses = statuses
        self.offsets = {name: offset for name, offset in self.offsets.items()
                        if statuses.get(name) == "running"}
        return messages

    def tail(self, name):
        path = self.store.root / name / "metrics.jsonl"
        rows = []
        try:
            with path.open("rb") as stream:
                offset = self.offsets.get(name, 0)
                stream.seek(offset if offset <= path.stat().st_size else 0)
                while (line := stream.readline()).endswith(b"\n"):
                    self.offsets[name] = stream.tell()
                    try:
                        rows.append(json.loads(line))
                    except (ValueError, UnicodeDecodeError):
                        continue
        except FileNotFoundError:
            pass
        return rows


class Training:
    def __init__(self, model: ModelSession):
        self.model = model
        self.jobs = {}

    async def launch(self, command):
        process = await asyncio.create_subprocess_exec(
            *command, cwd=self.model.path.parent, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT)
        started = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(self.drain(process, started))
        self.jobs[process] = (task, started)
        name, error = await asyncio.shield(started)
        if name is None:
            raise WorkbenchError(error)
        return {"run": name}

    async def drain(self, process, started):
        error = "trainer exited before emitting a start event"
        try:
            while line := await process.stdout.readline():
                if started.done():
                    continue
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    error = line.decode("utf-8", errors="replace").strip() or error
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("event") == "start":
                    started.set_result((event["run"], None))
                else:
                    error = event.get("error", error)
        finally:
            if not started.done():
                started.set_result((None, error))
            if process.returncode is None and not process.stdout.at_eof():
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
            await process.wait()
            self.jobs.pop(process, None)

    async def close(self):
        jobs = list(self.jobs.items())
        for process, (_, started) in jobs:
            name, _ = started.result() if started.done() else (None, None)
            if name:
                try:
                    self.model.store.stop(name)
                except (WorkbenchError, OSError):
                    pass
            elif process.returncode is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
        if jobs:
            _, pending = await asyncio.wait([task for _, (task, _) in jobs], timeout=5)
            for process, (task, _) in jobs:
                if task in pending and process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
            await asyncio.gather(*(task for _, (task, _) in jobs), return_exceptions=True)


def _sse(event: dict) -> str:
    return f"event: {event.get('type', 'message')}\ndata: {json.dumps(event)}\n\n"


def create_app(model_file="model.py", *, token=None, no_token=False, static=None,
               class_name=None, input_shape=None, open_url=None, heartbeat=HEARTBEAT, web=None):
    """Create an ASGI app for one model. Omitting the token generates a session token.

    `/` serves the front end in `static` (--static), else the built app in `web` (default
    src/wb/web/, written by `npm run build`), else the debug page, which is always at /debug.
    The front end's index.html gets the token in place of `__WB_TOKEN__` (HTML-escaped; empty
    with no_token)."""
    import anyio
    from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
    from fastapi import Path as PathParam
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import AliasChoices, BaseModel, Field, TypeAdapter, ValidationError

    from .server_page import DEBUG_PAGE

    token = None if no_token else token or secrets.token_urlsafe(24)
    path = Path(model_file).resolve()
    session = ModelSession(path, {"class_name": class_name, "input_shape": input_shape})
    feed = RunFeed(session.store)
    training = Training(session)
    peers = set()
    streams = set()  # the SSE subset of peers; uvicorn waits for open responses on shutdown
    closing = False
    lock = asyncio.Lock()

    def close_streams():
        """End every SSE response (call on the event loop before the server shuts down)."""
        nonlocal closing
        closing = True
        for queue in streams:
            queue.put_nowait(None)

    def broadcast(event):
        for queue in peers:
            queue.put_nowait(event)

    def flush():
        for event in session.events:
            broadcast(event)
        session.events.clear()

    async def work(fn, *args, **kwargs):
        async with lock:
            try:
                return await run_in_threadpool(fn, *args, **kwargs)
            finally:
                flush()

    async def watch_model():
        try:
            from watchfiles import awatch

            async for _ in awatch(path.parent, recursive=False, debounce=75, step=25,
                                  watch_filter=lambda _, changed: Path(changed) == path):
                await work(session.observe)
        except (ImportError, OSError, RuntimeError) as exc:
            log.info("Watching %s by polling: %s", path, exc)

    async def updates():
        while True:
            await asyncio.sleep(0.1)
            try:
                await work(session.observe, poll=True)
                await work(session.model_event)
                for event in await work(feed.poll):
                    broadcast(event)
            except (OSError, WorkbenchError):
                log.exception("Could not read live updates")

    @asynccontextmanager
    async def lifespan(_app):
        await work(session.start)
        await work(feed.start)
        tasks = [asyncio.create_task(watch_model()), asyncio.create_task(updates())]
        if open_url:
            import webbrowser

            asyncio.get_running_loop().call_later(0.5, lambda: asyncio.create_task(
                run_in_threadpool(webbrowser.open, open_url)))
        try:
            yield
        finally:
            close_streams()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await training.close()

    app = FastAPI(title="PyTorch Workbench", lifespan=lifespan)
    app.state.token = token
    app.state.close_streams = close_streams

    def authorized(connection):
        if token is None:
            return True
        return any(value and hmac.compare_digest(value.encode(), token.encode()) for value in
                   (connection.headers.get("x-wb-token"), connection.query_params.get("token")))

    def require_token(request: Request):
        if not authorized(request):
            raise HTTPException(403, "a valid X-WB-Token or token query parameter is required")

    protected = [Depends(require_token)]

    def problem(exc):
        if isinstance(exc, VersionConflict):
            return 409, {"error": str(exc), "version": exc.version}
        if isinstance(exc, (NotFound, FileNotFoundError)):
            return 404, {"error": str(exc)}
        if isinstance(exc, OSError):
            return 503, {"error": str(exc)}
        return 422, {"error": str(exc)}

    async def handle_problem(_request, exc):
        status, body = problem(exc)
        return JSONResponse(body, status_code=status)

    client_errors = (VersionConflict, WorkbenchError, ParserSyntaxError, NotFound,
                     FileNotFoundError, OSError, UnicodeError)
    ws_errors = (ValidationError, json.JSONDecodeError) + client_errors
    for error in client_errors:
        app.add_exception_handler(error, handle_problem)

    class VersionBody(BaseModel):
        base_version: str | None = None

    class SaveBody(BaseModel):
        code: str
        base_version: str

    # `input`: the model's input(s) for this request, in place of the server's --input:
    # "img=3,32,32 meta=10", [1, 28, 28], {"x": [16], "mask": "16:bool"} or [{name, shape, dtype}]
    InputOverride = str | list | dict | None

    class DescribeBody(BaseModel):
        code: str
        text: bool = False
        input: InputOverride = None
        class_name: str | None = None

    class EditBody(BaseModel):
        base_version: str | None = None
        dry_run: bool = False
        code: str | None = None
        input: InputOverride = None
        class_name: str | None = None

    class SetBody(EditBody):
        op: Literal["set"]
        path: str = Field(validation_alias=AliasChoices("path", "layer"))
        param: str
        value: str | int | float | bool

    class AddBody(EditBody):
        op: Literal["add"]
        after: str
        type_name: str = Field(validation_alias=AliasChoices("type_name", "type"))
        args: dict[str, str | int | float | bool] = Field(default_factory=dict)
        name: str | None = None

    class RemoveBody(EditBody):
        op: Literal["remove"]
        path: str = Field(validation_alias=AliasChoices("path", "layer"))

    class RenameBody(RemoveBody):
        op: Literal["rename"]
        new_name: str

    class MoveBody(RemoveBody):
        op: Literal["move"]
        after: str

    Edit = Annotated[SetBody | AddBody | RemoveBody | RenameBody | MoveBody, Field(discriminator="op")]
    edit_adapter = TypeAdapter(Edit)

    class RestoreBody(VersionBody):
        step: int | None = None
        code: bool
        weights: bool

    @app.get("/api/model")
    async def model():
        return await work(session.model)

    @app.post("/api/describe", dependencies=protected)
    async def describe_code(body: DescribeBody):
        return await work(session.describe_code, body.code, body.text, body.input, body.class_name)

    @app.post("/api/edit", dependencies=protected)
    async def edit(body: Edit):
        return clean(await work(session.edit, body.model_dump()))

    @app.post("/api/code", dependencies=protected)
    async def code(body: SaveBody):
        return await work(session.save_code, body.code, body.base_version)

    @app.get("/api/history")
    async def history():
        return await work(session.history_entries)

    @app.post("/api/undo", dependencies=protected)
    async def undo(body: VersionBody | None = None):
        return await work(session.history.move, "undo", body.base_version if body else None)

    @app.post("/api/redo", dependencies=protected)
    async def redo(body: VersionBody | None = None):
        return await work(session.history.move, "redo", body.base_version if body else None)

    @app.post("/api/revert/{entry_id}", dependencies=protected)
    async def revert(entry_id: str, body: VersionBody | None = None):
        return await work(session.revert, entry_id, body.base_version if body else None)

    @app.get("/api/runs")
    async def runs():
        return clean({"runs_dir": str(session.store.root), "runs": await work(session.store.table)})

    @app.get("/api/runs/{a}/compare/{b}")
    async def compare(a: str, b: str):
        return await work(session.compare, a, b)

    @app.get("/api/runs/{name}")
    async def run(name: str):
        return await work(session.run_details, name)

    @app.get("/api/runs/{name}/probes")
    async def run_probes(name: str):
        return await work(session.run_probes, name)

    @app.get("/api/runs/{name}/probes/{step}")
    async def run_probe(name: str, step: Annotated[int, PathParam(ge=0)]):
        return await work(session.run_probe, name, step)

    @app.post("/api/train", dependencies=protected)
    async def train(config: dict):
        return await training.launch(await work(session.train_command, config))

    @app.post("/api/runs/{name}/stop", dependencies=protected)
    async def stop(name: str):
        return await work(session.stop, name)

    @app.post("/api/runs/{name}/restore", dependencies=protected)
    async def restore_run(name: str, body: RestoreBody):
        return await work(session.restore, name, **body.model_dump())

    @app.get("/api/probe")
    async def probe(digit: Annotated[int, Query(ge=0, le=9)] = 7, weights: str | None = None,
                    max_channels: Annotated[int, Query(ge=1)] = 16, input: str | None = None,
                    sample: str | None = None, max_bytes: Annotated[int | None, Query(ge=0)] = None):
        return await work(session.probe, digit, weights, max_channels, input, sample, max_bytes)

    @asynccontextmanager
    async def subscription():
        """Register a live client: yields its event queue and the `hello` message."""
        queue = asyncio.Queue()
        async with lock:
            try:
                snapshot = await run_in_threadpool(session.model)
            except client_errors:
                # An editor may be replacing the file during the handshake.
                current = session.history.current
                snapshot = {**await run_in_threadpool(session.describe, current),
                            "code": current.code, "version": current.version}
            flush()
            peers.add(queue)
        try:
            yield queue, {"type": "hello", "version": snapshot["version"], "model": snapshot}
        finally:
            peers.discard(queue)

    @app.get("/api/events")
    async def events(request: Request):
        """The WebSocket's messages as Server-Sent Events, for clients without a WebSocket
        (`curl -N`). A comment line every `heartbeat` seconds keeps the connection alive and
        notices a client that has gone away."""
        require_token(request)

        async def stream():
            if closing:
                return
            async with subscription() as (queue, hello):
                streams.add(queue)
                try:
                    yield _sse(hello)
                    while True:
                        try:
                            event = await asyncio.wait_for(queue.get(), heartbeat)
                        except asyncio.TimeoutError:
                            yield ": ping\n\n"
                            continue
                        if event is None:  # the server is shutting down
                            return
                        yield _sse(event)
                finally:
                    streams.discard(queue)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.websocket("/api/live")
    async def live(socket: WebSocket):
        if not authorized(socket):
            await socket.close(code=1008)
            return
        await socket.accept()

        async def receive(group):
            while True:
                try:
                    incoming = await socket.receive_json()
                    if not isinstance(incoming, dict) or incoming.get("type") != "edit":
                        raise WorkbenchError("expected an edit message")
                    body = edit_adapter.validate_python(incoming)
                    result = await work(session.edit, body.model_dump())
                    queue.put_nowait({"type": "edit_result", **clean(result)})
                except WebSocketDisconnect:
                    group.cancel_scope.cancel()
                    return
                except ws_errors as exc:
                    status, body = problem(exc)
                    queue.put_nowait({"type": "error", "status": status, **body})

        async def send(group):
            try:
                while True:
                    await socket.send_json(await queue.get())
            except (WebSocketDisconnect, RuntimeError):
                group.cancel_scope.cancel()

        # An anyio task group (not bare asyncio tasks) so that a cancelled connection, e.g. the
        # server shutting down or a test client leaving mid-message, unwinds cleanly.
        async with subscription() as (queue, hello):
            try:
                await socket.send_json(hello)
            except (WebSocketDisconnect, RuntimeError):
                return
            async with anyio.create_task_group() as group:
                group.start_soon(receive, group)
                group.start_soon(send, group)

    page_headers = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}

    def debug_page():
        token_json = json.dumps(token).replace("<", "\\u003c")
        return HTMLResponse(DEBUG_PAGE.replace(TOKEN_PLACEHOLDER, token_json), headers=page_headers)

    @app.get("/debug", response_class=HTMLResponse, include_in_schema=False)
    async def debug():
        return debug_page()

    frontend = Path(static).resolve() if static is not None else Path(web or WEB).resolve()
    index_file = frontend / "index.html"
    if static is not None or index_file.is_file():
        async def app_index():
            # The built app learns the session token from index.html, as the debug page does.
            try:
                page = index_file.read_text(encoding="utf-8")
            except FileNotFoundError:
                return debug_page() if static is None else HTMLResponse("index.html not found", 404)
            return HTMLResponse(page.replace(TOKEN_PLACEHOLDER, html.escape(token or "")), headers=page_headers)

        app.add_api_route("/", app_index, methods=["GET"], include_in_schema=False)
        app.add_api_route("/index.html", app_index, methods=["GET"], include_in_schema=False)
        app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
    else:
        @app.get("/", response_class=HTMLResponse, include_in_schema=False)
        async def index():
            return debug_page()

    return app


from .server_cli import register  # noqa: E402,F401  (kept for importers of wb.server)


def make_server(app, model_file, host="127.0.0.1", port=8765, **config):
    """A uvicorn server that writes `.wb/server.json` (see discovery.py) once it is listening,
    with the port it actually got, and removes it again when it shuts down."""
    import uvicorn

    class Server(uvicorn.Server):
        discovery = None

        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if self.started and not self.should_exit:
                port = self.servers[0].sockets[0].getsockname()[1]
                address = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
                url = f"http://{f'[{address}]' if ':' in address else address}:{port}"
                try:
                    self.discovery = discovery.write(model_file, url, app.state.token)
                except OSError as exc:
                    log.warning("Could not write %s: %s", discovery.path_for(model_file), exc)

        async def shutdown(self, sockets=None):
            app.state.close_streams()  # else uvicorn waits forever for open event streams
            try:
                await super().shutdown(sockets=sockets)
            finally:
                self.forget()

        def forget(self):
            if self.discovery is not None:
                discovery.remove(model_file, self.discovery)
                self.discovery = None

    return Server(uvicorn.Config(app, host=host, port=port, **config))


def serve(args):
    from .cli import _parse_input

    try:
        import uvicorn

        if args.stdin:
            raise WorkbenchError("serve requires an on-disk model file")
        if not Path(args.file).is_file():
            raise WorkbenchError(f"{args.file} not found (use -f to point at your model file)")
        if args.static and not Path(args.static).is_dir():
            raise WorkbenchError(f"{args.static} is not a directory")
        host = args.host if args.host != "0.0.0.0" else "127.0.0.1"
        url = f"http://{f'[{host}]' if ':' in host else host}:{args.port}/"
        app = create_app(args.file, no_token=args.no_token, static=args.static,
                         class_name=args.class_name, input_shape=_parse_input(args.input),
                         open_url=url if args.open else None)
    except ImportError as exc:
        print(f"wb: install the server dependencies with pip install 'pytorch-workbench[server]' ({exc})",
              file=sys.stderr)
        return 2
    except WorkbenchError as exc:
        print(f"wb: {exc}", file=sys.stderr)
        return 2
    if args.host in ("0.0.0.0", "::"):
        print("Warning: wb is listening on all interfaces and executes the model file. Use trusted code and clients.",
              file=sys.stderr, flush=True)
    if app.state.token is not None:
        print(f"WB token: {app.state.token}", flush=True)
    server = make_server(app, args.file, host=args.host, port=args.port, access_log=False)
    try:
        server.run()
    finally:
        server.forget()
    return 0
