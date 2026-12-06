"""Local run history: every training run is a folder next to the model file.

    runs/
      index.sqlite                 fast listing; rebuilt from the folders when missing or stale
      calm-otter/
        run.json                   name, status, config, times, code hash, metrics summary, checkpoints
        model.py                   byte-exact snapshot of the model code at start
        metrics.jsonl              one JSON object per line, flushed on every write
        stdout.log                 what the run printed
        checkpoints/
          step-000500.safetensors  model weights
          step-000500.state.pt     optimizer + RNG state, for resuming
        STOP                       (appears only when someone asks the run to stop)

The folders are the truth; index.sqlite is only a cache. Any process may read a run
while it is being written: run.json is replaced atomically and metrics.jsonl is
append-only, one complete line per flush.

A W&B-shaped API lets your own training loop keep the same history:

    import wb
    run = wb.init(config={"lr": 0.01})
    for step in ...:
        wb.log({"train/loss": loss}, step=step)
    run.checkpoint(model, step)
    wb.finish()
"""
from __future__ import annotations

import atexit
import codecs
import datetime as _dt
import hashlib
import json
import math
import os
import platform
import random
import shutil
import socket
import sqlite3
import sys
import time
from pathlib import Path

from .errors import WorkbenchError

SCHEMA = 1
STATUSES = ("running", "finished", "failed", "stopped", "diverged")
INDEX_VERSION = 3

# --------------------------------------------------------------------------- names

ADJECTIVES = """
agile amber azure bold brave bright brisk busy calm candid clever cosmic crisp curious daring
deft eager early fair fast fierce gentle glad golden grand happy hardy humble jolly keen kind
lively lucky merry mellow mighty misty modest nimble noble patient plucky polite proud quick
quiet rapid ready rosy rustic sharp shy silent sleek slow snowy steady stout sunny swift tidy
vivid warm wise witty zesty
""".split()
ANIMALS = """
otter heron newt badger beaver bison crane falcon ferret finch fox gecko gull hare hawk ibis
jackal koala lemur lynx magpie marten mink moose moth narwhal ocelot orca osprey owl panda
parrot pelican penguin pika puffin quail rabbit raven robin salmon seal shrew skunk sloth
sparrow squid stoat swan tapir tern thrush toad trout turtle viper vole walrus weasel wombat
wren yak zebra
""".split()


def new_name(taken=(), seed=None) -> str:
    """An unused adjective-animal name. The same seed and the same taken set give the same name."""
    rng = random.Random(seed)
    taken = set(taken)
    for _ in range(200):
        name = f"{rng.choice(ADJECTIVES)}-{rng.choice(ANIMALS)}"
        if name not in taken:
            return name
    base = f"{rng.choice(ADJECTIVES)}-{rng.choice(ANIMALS)}"
    i = 2
    while f"{base}-{i}" in taken:
        i += 1
    return f"{base}-{i}"


# --------------------------------------------------------------------------- small helpers


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="milliseconds")


def parse_iso(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return _dt.datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def code_hash(code: bytes) -> str:
    return "sha256:" + hashlib.sha256(code).hexdigest()


def clean(v):
    """Make a value JSON-safe: tensors -> numbers, NaN/inf -> "NaN"/"Infinity"/"-Infinity"."""
    torch = sys.modules.get("torch")  # never import torch just to clean a value
    if torch is not None and isinstance(v, torch.Tensor):
        v = v.item() if v.numel() == 1 else v.tolist()
    elif hasattr(v, "item") and type(v).__module__ == "numpy":
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return "NaN" if math.isnan(v) else ("Infinity" if v > 0 else "-Infinity")
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, Path):
        return str(v)
    return v


def number(v) -> float | None:
    """A logged value as a float (strings "NaN"/"Infinity" too), or None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if v in ("NaN", "Infinity", "-Infinity"):
        return float(v.replace("Infinity", "inf"))
    return None


def _replace(src, dst) -> None:
    # On Windows a reader holding dst open makes os.replace fail for a moment; retry.
    for _ in range(100):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(0.02)
    os.replace(src, dst)


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(clean(obj), f, indent=2, allow_nan=False)
        f.write("\n")
    _replace(tmp, path)


def read_json(path: Path) -> dict:
    last = None
    for _ in range(50):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (PermissionError, json.JSONDecodeError) as e:
            last = e
            time.sleep(0.02)
    raise WorkbenchError(f"cannot read {path}: {last}")


def read_metrics(path: Path) -> list[dict]:
    """All complete rows of a metrics.jsonl (a half-written last line is skipped)."""
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.endswith("\n") and line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    except FileNotFoundError:
        pass
    return rows


def _torch_version() -> str:
    if "torch" in sys.modules:
        return sys.modules["torch"].__version__
    from importlib.metadata import version
    return version("torch")


def host_info() -> dict:
    return {"hostname": socket.gethostname(), "platform": platform.platform(),
            "python": platform.python_version(), "torch": _torch_version(), "pid": os.getpid()}


def pid_alive(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ctypes.get_last_error() == 5  # access denied: it exists
        try:
            code = wintypes.DWORD()
            ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
            return bool(ok) and code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lower_is_better(key: str) -> bool | None:
    k = key.lower()
    if "loss" in k or k.endswith("err") or "error" in k:
        return True
    if "acc" in k:
        return False
    return None


class _Tee:
    """Write to the terminal and to stdout.log at the same time."""

    def __init__(self, terminal, log):
        self.terminal = terminal
        self.log = log

    def write(self, s):
        n = self.terminal.write(s)
        try:
            self.log.write(s)
            self.log.flush()
        except ValueError:  # log already closed
            pass
        return n

    def flush(self):
        self.terminal.flush()

    def isatty(self):
        return getattr(self.terminal, "isatty", lambda: False)()

    def __getattr__(self, name):
        return getattr(self.terminal, name)


# --------------------------------------------------------------------------- Run


class Run:
    """One run folder. Create with RunStore.create() or wb.init(); open with RunStore.get()."""

    def __init__(self, folder: Path, meta: dict | None = None):
        self.dir = Path(folder)
        self.meta = meta if meta is not None else read_json(self.dir / "run.json")
        self._metrics_file = None
        self._log_file = None
        self._tee: list = []
        self._t0 = time.perf_counter()
        self._last_save = 0.0
        self._auto_step = -1

    # -- paths and fields

    @property
    def name(self) -> str:
        return self.meta["name"]

    @property
    def status(self) -> str:
        return self.meta["status"]

    @property
    def config(self) -> dict:
        return self.meta["config"]

    @property
    def run_json(self) -> Path:
        return self.dir / "run.json"

    @property
    def metrics_path(self) -> Path:
        return self.dir / "metrics.jsonl"

    @property
    def code_path(self) -> Path:
        return self.dir / "model.py"

    @property
    def checkpoint_dir(self) -> Path:
        return self.dir / "checkpoints"

    @property
    def stop_path(self) -> Path:
        return self.dir / "STOP"

    @property
    def log_path(self) -> Path:
        return self.dir / "stdout.log"

    @property
    def checkpoints(self) -> list[dict]:
        return self.meta.get("checkpoints", [])

    def __repr__(self) -> str:
        return f"Run({self.name!r}, status={self.status!r}, step={self.meta.get('step')})"

    # -- create

    @classmethod
    def create(cls, store: "RunStore", *, config: dict | None = None, name: str | None = None,
               model_file=None, code: bytes | None = None, model_class: str | None = None,
               parent: dict | None = None, source: str = "wb train", name_seed=None,
               extra_files: dict | None = None) -> "Run":
        store.root.mkdir(parents=True, exist_ok=True)
        taken = store.names()
        auto = not name
        if name:
            if name in taken or (store.root / name).exists():
                raise WorkbenchError(f"a run named {name!r} already exists in {store.root}")
            if not _valid_name(name):
                raise WorkbenchError(f"run names may use letters, digits, '-', '_' and '.' (got {name!r})")
        else:
            name = new_name(taken, name_seed)
        folder = store.root / name
        try:
            (folder / "checkpoints").mkdir(parents=True)
        except FileExistsError:  # another process took this name a moment ago
            if auto and name_seed is None:
                return cls.create(store, config=config, model_file=model_file, code=code,
                                  model_class=model_class, parent=parent, source=source,
                                  extra_files=extra_files)
            raise WorkbenchError(f"a run named {name!r} already exists in {store.root}") from None
        if code is None and model_file is not None and Path(model_file).is_file():
            code = Path(model_file).read_bytes()
        if code is not None:
            with open(folder / "model.py", "wb") as f:
                f.write(code)
        for fname, data in (extra_files or {}).items():
            with open(folder / fname, "wb") as f:
                f.write(data)
        meta = {
            "schema": SCHEMA,
            "name": name,
            "status": "running",
            "source": source,
            "config": dict(config or {}),
            "model_file": str(Path(model_file).resolve()) if model_file else None,
            "model_class": model_class,
            "code_file": "model.py" if code is not None else None,
            "code_hash": code_hash(code) if code is not None else None,
            "started_at": now_iso(),
            "ended_at": None,
            "duration_s": None,
            "step": None,
            "epoch": None,
            "final_metrics": {},
            "best_metrics": {},
            "checkpoints": [],
            "parent": parent,
            "host": host_info(),
            "stop_reason": None,
            "error": None,
            "trainer": None,
            "wb_version": _version(),
        }
        run = cls(folder, meta)
        run.metrics_path.touch()
        run.save()
        return run

    # -- write

    def save(self, force: bool = True) -> None:
        now = time.monotonic()
        if not force and now - self._last_save < 2.0:
            return
        self._last_save = now
        if self.meta["status"] == "running":
            self.meta["duration_s"] = round(self.elapsed(), 3)
        write_json(self.run_json, self.meta)

    def elapsed(self) -> float:
        return time.perf_counter() - self._t0

    def log(self, metrics: dict, step: int | None = None, epoch: float | None = None) -> dict:
        """Append one row to metrics.jsonl (flushed at once) and update final/best metrics."""
        if step is None:
            step = self._auto_step + 1
        step = int(step)
        self._auto_step = max(self._auto_step, step)
        row = {"step": step}
        if epoch is not None:
            row["epoch"] = round(float(epoch), 4)
        row["time"] = round(self.elapsed(), 3)
        for k, v in metrics.items():
            if k in ("step", "time"):
                continue
            row[k] = clean(v)
        if self._metrics_file is None:
            self._metrics_file = open(self.metrics_path, "a", encoding="utf-8", newline="\n")
        self._metrics_file.write(json.dumps(row, allow_nan=False) + "\n")
        self._metrics_file.flush()

        m = self.meta
        m["step"] = max(step, m["step"] or 0) if m["step"] is not None else step
        if "epoch" in row:
            m["epoch"] = row["epoch"]
        for k, v in row.items():
            if k in ("step", "epoch", "time"):
                continue
            m["final_metrics"][k] = v
            x = number(v)
            lower = lower_is_better(k)
            if x is None or lower is None or not math.isfinite(x):
                continue
            best = m["best_metrics"].get(k)
            if best is None or (x < best["value"] if lower else x > best["value"]):
                m["best_metrics"][k] = {"value": v, "step": step}
        self.save(force=False)
        return row

    def checkpoint(self, model: torch.nn.Module, step: int | None = None, optimizer=None,
                   state: dict | None = None, epoch: float | None = None) -> dict:
        """Save model weights (safetensors) and, if given, optimizer/extra state for resuming."""
        from safetensors.torch import save_model

        if step is None:
            step = self.meta["step"] if self.meta["step"] is not None else max(self._auto_step, 0)
        step = int(step)
        self.checkpoint_dir.mkdir(exist_ok=True)
        stem = f"step-{step:06d}"
        weights = self.checkpoint_dir / f"{stem}.safetensors"
        tmp = self.checkpoint_dir / f".{stem}.safetensors.tmp"
        save_model(model, str(tmp), metadata={"run": self.name, "step": str(step),
                                              "code_hash": self.meta.get("code_hash") or ""})
        _replace(tmp, weights)
        entry = {"step": step, "epoch": epoch if epoch is not None else self.meta.get("epoch"),
                 "time": round(self.elapsed(), 3), "weights": f"checkpoints/{stem}.safetensors",
                 "state": None, "metrics": {}}
        if optimizer is not None or state:
            blob = dict(state or {})
            if optimizer is not None:
                blob["optimizer"] = optimizer.state_dict()
                blob.setdefault("optimizer_type", type(optimizer).__name__)
            blob.setdefault("step", step)
            sp = self.checkpoint_dir / f"{stem}.state.pt"
            tmp = self.checkpoint_dir / f".{stem}.state.pt.tmp"
            import torch
            torch.save(blob, tmp)
            _replace(tmp, sp)
            entry["state"] = f"checkpoints/{stem}.state.pt"
        for k in ("val/acc", "val/loss", "train/loss", "train/acc"):
            if k in self.meta["final_metrics"]:
                entry["metrics"][k] = self.meta["final_metrics"][k]
        cps = [c for c in self.meta["checkpoints"] if c["step"] != step]
        cps.append(entry)
        cps.sort(key=lambda c: c["step"])
        self.meta["checkpoints"] = cps
        self.save()
        return entry

    def stop_requested(self) -> bool:
        return self.stop_path.exists()

    def capture_output(self) -> None:
        """Copy everything printed (stdout and stderr) into stdout.log until finish()."""
        if self._log_file is None:
            self._log_file = open(self.log_path, "a", encoding="utf-8", errors="replace")
        if not self._tee:
            self._tee = [sys.stdout, sys.stderr]
            sys.stdout = _Tee(sys.stdout, self._log_file)
            sys.stderr = _Tee(sys.stderr, self._log_file)

    def write_log(self, text: str) -> None:
        """Write to stdout.log only (not the terminal)."""
        if self._log_file is None:
            self._log_file = open(self.log_path, "a", encoding="utf-8", errors="replace")
        self._log_file.write(text)
        self._log_file.flush()

    def finish(self, status: str = "finished", error: str | None = None,
               stop_reason: str | None = None) -> None:
        if status not in STATUSES:
            raise ValueError(f"status should be one of {STATUSES}")
        m = self.meta
        m["status"] = status
        m["ended_at"] = now_iso()
        m["duration_s"] = round(self.elapsed(), 3)
        if error:
            m["error"] = error
        if stop_reason:
            m["stop_reason"] = stop_reason
        self.save()
        self.close()
        if self.stop_path.exists():
            try:
                self.stop_path.unlink()
            except OSError:
                pass

    def close(self) -> None:
        if self._tee:
            sys.stdout, sys.stderr = self._tee
            self._tee = []
        for attr in ("_metrics_file", "_log_file"):
            f = getattr(self, attr)
            if f is not None:
                f.close()
                setattr(self, attr, None)

    # -- read

    def metrics(self) -> list[dict]:
        return read_metrics(self.metrics_path)

    def code(self) -> bytes | None:
        return self.code_path.read_bytes() if self.code_path.is_file() else None

    def probes(self) -> list[int]:
        """Steps that have a feature-map snapshot in probes/ (training saves one per checkpoint)."""
        d = self.dir / "probes"
        return sorted(int(f.stem.split("-")[1]) for f in d.glob("step-*.json")) if d.is_dir() else []

    def probe_at(self, step: int | None = None) -> dict:
        steps = self.probes()
        if not steps:
            raise WorkbenchError(f"run {self.name} has no feature-map snapshots")
        if step is None:
            step = steps[-1]
        if step not in steps:
            raise WorkbenchError(f"run {self.name} has no snapshot at step {step} (have: "
                                 f"{', '.join(map(str, steps))})")
        return json.loads((self.dir / "probes" / f"step-{step:06d}.json").read_text(encoding="utf-8"))

    def checkpoint_at(self, step: int | None = None) -> dict:
        cps = self.checkpoints
        if not cps:
            raise WorkbenchError(f"run {self.name} has no checkpoints")
        if step is None:
            return cps[-1]
        for c in cps:
            if c["step"] == step:
                return c
        have = ", ".join(str(c["step"]) for c in cps)
        raise WorkbenchError(f"run {self.name} has no checkpoint at step {step} (have: {have})")

    def load_weights(self, model: torch.nn.Module, step: int | None = None, strict: bool = True):
        from safetensors.torch import load_model

        c = self.checkpoint_at(step)
        return load_model(model, str(self.dir / c["weights"]), strict=strict)

    def load_state(self, step: int | None = None) -> dict | None:
        c = self.checkpoint_at(step)
        if not c.get("state"):
            return None
        import torch
        return torch.load(self.dir / c["state"], map_location="cpu", weights_only=True)


def _valid_name(name: str) -> bool:
    return bool(name) and name not in (".", "..") and all(ch.isalnum() or ch in "-_." for ch in name)


def _version() -> str:
    try:
        from . import __version__
        return __version__
    except ImportError:
        return "0"


# --------------------------------------------------------------------------- store + index


_INDEX_COLUMNS = ("name", "status", "started_at", "started_ts", "ended_at", "duration_s", "step",
                  "best_val_acc", "final_loss", "code_hash", "parent", "source", "mtime_ns", "size", "meta")


class RunStore:
    """All runs in one folder (by default `runs/` next to the model file)."""

    def __init__(self, root):
        self.root = Path(root)

    @classmethod
    def for_model(cls, model_file) -> "RunStore":
        return cls(Path(model_file).resolve().parent / "runs")

    @property
    def index_path(self) -> Path:
        return self.root / "index.sqlite"

    def names(self) -> set[str]:
        if not self.root.is_dir():
            return set()
        return {d.name for d in self.root.iterdir() if d.is_dir()}

    def new_name(self, seed=None) -> str:
        return new_name(self.names(), seed)

    def create(self, **kw) -> Run:
        return Run.create(self, **kw)

    def get(self, name: str) -> Run:
        folder = self.root / name
        if not (folder / "run.json").is_file():
            raise WorkbenchError(f"no run named {name!r} in {self.root}")
        return Run(folder)

    def resolve(self, ref: str) -> tuple[Run, int | None]:
        """"calm-otter", "calm-otter@500", a unique prefix like "calm", or "latest"."""
        name, at, step_s = ref.partition("@")
        step = None
        if at:
            try:
                step = int(step_s)
            except ValueError:
                raise WorkbenchError(f"step should be a number: {ref!r}") from None
        if (self.root / name / "run.json").is_file():
            return self.get(name), step
        runs = self.list()
        if name in ("latest", "last") and runs:
            return self.get(runs[-1]["name"]), step
        hits = [r["name"] for r in runs if r["name"].startswith(name)]
        if len(hits) == 1:
            return self.get(hits[0]), step
        if hits:
            raise WorkbenchError(f"{name!r} matches several runs: {', '.join(hits)}")
        have = ", ".join(r["name"] for r in runs[-8:]) or "none yet"
        raise WorkbenchError(f"no run {name!r} in {self.root} (recent: {have})")

    # -- index

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.index_path, timeout=10)
        con.row_factory = sqlite3.Row
        try:
            version = con.execute("PRAGMA user_version").fetchone()[0]
        except sqlite3.DatabaseError:  # corrupt: start over
            con.close()
            self.index_path.unlink()
            con = sqlite3.connect(self.index_path, timeout=10)
            con.row_factory = sqlite3.Row
            version = 0
        if version != INDEX_VERSION:
            con.executescript("""
                DROP TABLE IF EXISTS runs;
                DROP TABLE IF EXISTS changes;
                CREATE TABLE runs (name TEXT PRIMARY KEY, status TEXT, started_at TEXT, started_ts REAL,
                    ended_at TEXT, duration_s REAL, step INTEGER, best_val_acc REAL, final_loss REAL,
                    code_hash TEXT, parent TEXT, source TEXT, mtime_ns INTEGER, size INTEGER, meta TEXT);
                CREATE INDEX runs_started ON runs(started_ts);
                CREATE INDEX runs_status ON runs(status);
                CREATE TABLE changes (a TEXT, b TEXT, json TEXT, PRIMARY KEY (a, b));
            """)
            con.execute(f"PRAGMA user_version = {INDEX_VERSION}")
            con.commit()
        return con

    def sync(self) -> sqlite3.Connection:
        """Bring index.sqlite up to date with the folders (only changed run.json files are read)."""
        if not self.root.is_dir():
            self.root.mkdir(parents=True, exist_ok=True)
        con = self._connect()
        known = {r["name"]: (r["mtime_ns"], r["size"]) for r in con.execute("SELECT name, mtime_ns, size FROM runs")}
        seen = set()
        here = socket.gethostname()
        for d in self.root.iterdir():
            rj = d / "run.json"
            try:
                st = rj.stat()
            except (FileNotFoundError, NotADirectoryError):
                continue
            seen.add(d.name)
            if known.get(d.name) == (st.st_mtime_ns, st.st_size):
                continue
            try:
                meta = read_json(rj)
            except WorkbenchError:
                continue
            host = meta.get("host") or {}
            if (meta.get("status") == "running" and host.get("hostname") == here
                    and not pid_alive(host.get("pid") or 0)):
                # its process is gone without closing the run (killed, crashed, power loss)
                meta["status"] = "failed"
                meta["error"] = meta.get("error") or "the training process ended without closing the run"
                meta["ended_at"] = meta.get("ended_at") or _dt.datetime.fromtimestamp(st.st_mtime).astimezone() \
                    .isoformat(timespec="seconds")
                write_json(rj, meta)
                st = rj.stat()
            con.execute(f"INSERT OR REPLACE INTO runs ({', '.join(_INDEX_COLUMNS)}) "
                        f"VALUES ({', '.join('?' * len(_INDEX_COLUMNS))})", _index_row(meta, st))
        for name in set(known) - seen:
            con.execute("DELETE FROM runs WHERE name = ?", (name,))
        con.commit()
        return con

    def rebuild_index(self) -> None:
        if self.index_path.exists():
            self.index_path.unlink()
        self.sync().close()

    def list(self, status: str | None = None) -> list[dict]:
        """run.json of every run, oldest first (from the index)."""
        con = self.sync()
        try:
            q, args = "SELECT meta FROM runs", ()
            if status:
                q, args = q + " WHERE status = ?", (status,)
            rows = con.execute(q + " ORDER BY started_ts, name", args).fetchall()
        finally:
            con.close()
        return [json.loads(r["meta"]) for r in rows]

    # -- history

    def previous(self, meta: dict, runs: list[dict] | None = None) -> dict | None:
        """The run this one is compared against: its parent if resumed, else the one started just before."""
        runs = runs if runs is not None else self.list()
        parent = (meta.get("parent") or {}).get("run")
        if parent:
            for r in runs:
                if r["name"] == parent:
                    return r
        prev = None
        for r in runs:
            if r["name"] == meta["name"]:
                return prev
            prev = r
        return None

    def changes(self, a: dict, b: dict, con: sqlite3.Connection | None = None, *,
                line_only: bool = False) -> dict:
        """Code changes from a to b. A line-only comparison reads code without executing it."""
        ha, hb = a.get("code_hash"), b.get("code_hash")
        if not ha or not hb:
            return {"same": None, "layers": [], "summary": "no code snapshot", "lines": None, "diff": ""}
        own = con is None and not line_only
        if own:
            con = self.sync()
        try:
            if line_only:
                return self._read_changes(a, b, line_only=True)
            row = con.execute("SELECT json FROM changes WHERE a = ? AND b = ?", (ha, hb)).fetchone()
            if row:
                ch = json.loads(row["json"])
            else:
                ch = self._read_changes(a, b)
                con.execute("INSERT OR REPLACE INTO changes VALUES (?, ?, ?)", (ha, hb, json.dumps(ch)))
                con.commit()
            # the cache is keyed by code hash, so label the diff with these two runs
            prefix = "--- a/model.py\n+++ b/model.py\n"
            if ch.get("diff", "").startswith(prefix):
                ch["diff"] = f"--- {a['name']}/model.py\n+++ {b['name']}/model.py\n" + ch["diff"][len(prefix):]
            return ch
        except FileNotFoundError:
            return {"same": None, "layers": [], "summary": "snapshot missing", "lines": None, "diff": ""}
        finally:
            if own:
                con.close()

    def _read_changes(self, a: dict, b: dict, *, line_only: bool = False) -> dict:
        from .codediff import code_changes

        ca = (self.root / a["name"] / "model.py").read_bytes()
        cb = (self.root / b["name"] / "model.py").read_bytes()
        labels = (a["name"], b["name"]) if line_only else ("a", "b")
        return code_changes(_decode(ca), _decode(cb), *labels, line_only=line_only)

    def table(self, status: str | None = None) -> list[dict]:
        """One summary row per run (what `wb runs` shows), oldest first."""
        runs = self.list(status=None)
        con = self.sync()
        out = []
        try:
            for meta in runs:
                if status and meta["status"] != status:
                    continue
                prev = self.previous(meta, runs)
                row = summarize(meta)
                if prev is None:
                    row["changes"], row["compared_to"] = "first run", None
                else:
                    ch = self.changes(prev, meta, con)
                    row["changes"], row["compared_to"] = ch["summary"], prev["name"]
                    row["layer_changes"] = ch["layers"]
                out.append(row)
        finally:
            con.close()
        return out

    # -- actions

    def stop(self, name: str) -> Run:
        run = self.get(name)
        if run.status != "running":
            raise WorkbenchError(f"run {name} is not running (status: {run.status})")
        run.stop_path.write_text(f"stop requested {now_iso()}\n", encoding="utf-8")
        return run

    def delete(self, name: str, force: bool = False) -> None:
        run = self.get(name)
        host = run.meta.get("host") or {}
        if (run.status == "running" and not force and host.get("hostname") == socket.gethostname()
                and pid_alive(host.get("pid") or 0)):
            raise WorkbenchError(f"run {name} is still running; stop it first (wb stop {name})")
        shutil.rmtree(run.dir)
        if self.index_path.exists():
            self.sync().close()


def _decode(b: bytes) -> str:
    return b.decode("utf-8-sig", errors="replace")


def _index_row(meta: dict, st) -> tuple:
    best = (meta.get("best_metrics") or {}).get("val/acc") or {}
    fm = meta.get("final_metrics") or {}
    final_loss = number(fm.get("train/loss", fm.get("val/loss")))
    return (meta["name"], meta.get("status"), meta.get("started_at"), parse_iso(meta.get("started_at")) or 0.0,
            meta.get("ended_at"), meta.get("duration_s"), meta.get("step"), number(best.get("value")),
            final_loss, meta.get("code_hash"), (meta.get("parent") or {}).get("run"), meta.get("source"),
            st.st_mtime_ns, st.st_size, json.dumps(meta))


def summarize(meta: dict) -> dict:
    best = (meta.get("best_metrics") or {}).get("val/acc") or {}
    fm = meta.get("final_metrics") or {}
    dur = meta.get("duration_s")
    if meta.get("status") == "running":
        t = parse_iso(meta.get("started_at"))
        dur = round(time.time() - t, 1) if t else dur
    return {
        "name": meta["name"], "status": meta.get("status"), "step": meta.get("step"), "epoch": meta.get("epoch"),
        "best_val_acc": number(best.get("value")), "best_val_acc_step": best.get("step"),
        "final_val_acc": number(fm.get("val/acc")),
        "final_loss": number(fm.get("train/loss", fm.get("val/loss"))),
        "started_at": meta.get("started_at"), "ended_at": meta.get("ended_at"), "duration_s": dur,
        "parent": meta.get("parent"), "code_hash": meta.get("code_hash"), "source": meta.get("source"),
        "config": meta.get("config"), "error": meta.get("error"), "stop_reason": meta.get("stop_reason"),
    }


# --------------------------------------------------------------------------- restore


def restore(run: Run, step: int | None = None, code: bool = True, weights: bool = True,
            target=None) -> dict:
    """Put a run's code snapshot and/or checkpoint weights back next to the model file.

    code:    the snapshot is written byte-exact over `target` (default: the run's model file).
             The file it replaces is first copied to .wb/backups/<timestamp>-<name>.
    weights: the checkpoint is copied to <target stem>.safetensors next to the code (any file
             already there is backed up too), and .wb/weights.json records where it came from.
    Returns what was done, as JSON-able data.
    """
    target = Path(target or run.meta.get("model_file") or "model.py").resolve()
    backups = target.parent / ".wb" / "backups"
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = {"run": run.name, "step": None, "code": None, "weights": None}

    def backup(path: Path) -> str:
        backups.mkdir(parents=True, exist_ok=True)
        dest = backups / f"{stamp}-{path.name}"
        i = 2
        while dest.exists():
            dest = backups / f"{stamp}-{i}-{path.name}"
            i += 1
        shutil.copy2(path, dest)
        return str(dest)

    if code:
        snap = run.code()
        if snap is None:
            raise WorkbenchError(f"run {run.name} has no code snapshot")
        info = {"path": str(target), "backup": None, "changed": True, "code_hash": run.meta.get("code_hash")}
        if target.is_file() and target.read_bytes() == snap:
            info["changed"] = False
        else:
            if target.is_file():
                info["backup"] = backup(target)
            tmp = target.with_name(target.name + ".wb-tmp")
            tmp.write_bytes(snap)
            _replace(tmp, target)
        out["code"] = info
    if weights:
        cp = run.checkpoint_at(step)
        out["step"] = cp["step"]
        dest = target.with_suffix(".safetensors")
        info = {"path": str(dest), "backup": None, "source": str(run.dir / cp["weights"]), "step": cp["step"]}
        if dest.is_file():
            info["backup"] = backup(dest)
        tmp = dest.with_name(dest.name + ".wb-tmp")
        shutil.copyfile(run.dir / cp["weights"], tmp)
        _replace(tmp, dest)
        (target.parent / ".wb").mkdir(exist_ok=True)
        write_json(target.parent / ".wb" / "weights.json", {
            "file": dest.name, "code_file": target.name, "run": run.name, "step": cp["step"],
            "code_hash": run.meta.get("code_hash"), "restored_at": now_iso()})
        out["weights"] = info
    elif step is not None:
        out["step"] = step
    return out


# --------------------------------------------------------------------------- W&B-shaped API

_current: Run | None = None
_hooks_installed = False


def init(config: dict | None = None, name: str | None = None, *, model_file=None, dir=None,
         capture_output: bool = True) -> Run:
    """Start a run from your own training script. Returns the Run (also used by wb.log/wb.finish).

    model_file: the code to snapshot (default ./model.py if it exists, else the running script).
    dir:        the runs folder (default: runs/ next to the model file).
    """
    global _current
    if _current is not None and _current.status == "running":
        finish()
    main = getattr(sys.modules.get("__main__"), "__file__", None)
    if model_file is None:
        if Path("model.py").is_file():
            model_file = Path("model.py")
        elif main and Path(main).is_file():
            model_file = Path(main)
    store = RunStore(dir) if dir else (RunStore.for_model(model_file) if model_file else RunStore("runs"))
    extra = {}
    if main and model_file and Path(main).is_file() and Path(main).resolve() != Path(model_file).resolve():
        extra["script.py"] = Path(main).read_bytes()
    model_class = None
    if model_file and Path(model_file).is_file():
        try:
            from .source import Parsed
            model_class = Parsed(_decode(Path(model_file).read_bytes())).class_name
        except Exception:
            pass
    run = Run.create(store, config=config, name=name, model_file=model_file, model_class=model_class,
                     source="wb.init", extra_files=extra)
    if capture_output:
        run.capture_output()
    _current = run
    _install_hooks()
    return run


def log(metrics: dict, step: int | None = None, epoch: float | None = None) -> dict:
    if _current is None:
        raise WorkbenchError("call wb.init() before wb.log()")
    return _current.log(metrics, step=step, epoch=epoch)


def finish(status: str = "finished", error: str | None = None, stop_reason: str | None = None) -> Run | None:
    global _current
    run, _current = _current, None
    if run is not None and run.status == "running":
        run.finish(status, error=error, stop_reason=stop_reason)
    return run


def current() -> Run | None:
    return _current


def _install_hooks() -> None:
    global _hooks_installed
    if _hooks_installed:
        return
    _hooks_installed = True
    prev = sys.excepthook

    def hook(tp, value, tb):
        if _current is not None and _current.status == "running":
            if issubclass(tp, KeyboardInterrupt):
                finish("stopped", stop_reason="ctrl-c")
            else:
                finish("failed", error=f"{tp.__name__}: {value}")
        prev(tp, value, tb)

    sys.excepthook = hook
    atexit.register(lambda: finish() if _current is not None else None)
