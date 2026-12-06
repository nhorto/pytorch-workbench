"""The local workbench's HTTP and WebSocket API."""
import asyncio
import difflib
import hmac
import json
import logging
import secrets
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from libcst import ParserSyntaxError

from .describe import describe
from .edits import insert_layer, remove_layer, rename_layer, set_arg
from .history import History, Snapshot, VersionConflict
from .runs import RunStore, _valid_name, clean, parse_iso, restore
from .runs_cli import compare_data
from .source import WorkbenchError
from .train import TrainConfig

log = logging.getLogger(__name__)
DEBOUNCE = 0.15
EDITS = {"set": set_arg, "add": insert_layer, "remove": remove_layer, "rename": rename_layer}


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

    def edit(self, payload: dict):
        before = self.history.check(payload.pop("base_version"))
        dry_run = payload.pop("dry_run")
        op = payload.pop("op")
        if op == "set":
            payload["value"] = _expression(payload["value"])
        elif op == "add":
            payload["args"] = {key: _expression(value) for key, value in payload["args"].items()}
        result = EDITS[op](before.code, **payload, **self.options)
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

    def probe(self, digit, weights, max_channels):
        from .probe import probe

        path = None
        if weights:
            run, step = self.find_run(weights)
            path = run.dir / run.checkpoint_at(step)["weights"]
        snapshot = self.history.observe()
        return probe(snapshot.code, digit=digit, weights=path, max_channels=max_channels,
                     **self.options)

    def train_command(self, config):
        settings = {key: self.options[key] for key in ("class_name", "input_shape") if self.options.get(key)}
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


def create_app(model_file="model.py", *, token=None, no_token=False, static=None,
               class_name=None, input_shape=None, open_url=None):
    """Create an ASGI app for one model. Omitting the token generates a session token."""
    from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import HTMLResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import AliasChoices, BaseModel, Field, TypeAdapter, ValidationError

    from .server_page import DEBUG_PAGE

    token = None if no_token else token or secrets.token_urlsafe(24)
    path = Path(model_file).resolve()
    session = ModelSession(path, {"class_name": class_name, "input_shape": input_shape})
    feed = RunFeed(session.store)
    training = Training(session)
    peers = set()
    lock = asyncio.Lock()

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
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await training.close()

    app = FastAPI(title="PyTorch Workbench", lifespan=lifespan)
    app.state.token = token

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

    class EditBody(BaseModel):
        base_version: str
        dry_run: bool = False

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

    Edit = Annotated[SetBody | AddBody | RemoveBody | RenameBody, Field(discriminator="op")]
    edit_adapter = TypeAdapter(Edit)

    class RestoreBody(VersionBody):
        step: int | None = None
        code: bool
        weights: bool

    @app.get("/api/model")
    async def model():
        return await work(session.model)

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
                    max_channels: Annotated[int, Query(ge=1)] = 16):
        return await work(session.probe, digit, weights, max_channels)

    @app.websocket("/api/live")
    async def live(socket: WebSocket):
        if not authorized(socket):
            await socket.close(code=1008)
            return
        await socket.accept()
        queue = asyncio.Queue()

        async def receive():
            while True:
                try:
                    incoming = await socket.receive_json()
                    if not isinstance(incoming, dict) or incoming.get("type") != "edit":
                        raise WorkbenchError("expected an edit message")
                    body = edit_adapter.validate_python(incoming)
                    result = await work(session.edit, body.model_dump())
                    queue.put_nowait({"type": "edit_result", **clean(result)})
                except ws_errors as exc:
                    status, body = problem(exc)
                    queue.put_nowait({"type": "error", "status": status, **body})

        async def send():
            while True:
                await socket.send_json(await queue.get())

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
        tasks = []
        try:
            await socket.send_json({"type": "hello", "version": snapshot["version"], "model": snapshot})
            tasks = [asyncio.create_task(receive()), asyncio.create_task(send())]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except WebSocketDisconnect:
            pass
        finally:
            peers.discard(queue)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    frontend = Path(static).resolve() if static is not None else Path(__file__).resolve().parents[2] / "frontend"
    if static is not None or frontend.is_dir():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
    else:
        @app.get("/", response_class=HTMLResponse, include_in_schema=False)
        async def index():
            token_json = json.dumps(token).replace("<", "\\u003c")
            return HTMLResponse(DEBUG_PAGE.replace("__WB_TOKEN__", token_json),
                                headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})

    return app


def register(subparsers, common_parent):
    parser = subparsers.add_parser("serve", parents=[common_parent], help="serve the workbench API")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--open", action="store_true", help="open the front end in a browser")
    parser.add_argument("--static", metavar="DIR", help="serve a front end from this folder")
    parser.add_argument("--no-token", action="store_true", help="allow writes and live access without a token")
    parser.set_defaults(func=serve)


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
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)
    return 0
