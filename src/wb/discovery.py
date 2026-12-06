"""How a client finds the `wb serve` that owns a model file.

On start, `wb serve` writes `.wb/server.json` next to the model:

    {"url": "http://127.0.0.1:8765", "pid": 1234, "token": "..." | null,
     "file": "/abs/path/model.py", "started": "2026-12-05T10:00:00+01:00"}

It is readable only by the user where the OS allows (mode 0600 on POSIX) and is removed on a
clean shutdown. A client looks for the file next to its model, checks that the pid is alive and
that `GET /api/model` answers for the same `file`; anything else is a stale file and is ignored.
Standard library only: no torch, no FastAPI.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

from .runs import now_iso

NAME = "server.json"


def path_for(model_file) -> Path:
    return Path(model_file).resolve().parent / ".wb" / NAME


def same_file(a, b) -> bool:
    a, b = os.path.normcase(os.path.abspath(a)), os.path.normcase(os.path.abspath(b))
    return a == b


def write(model_file, url: str, token: str | None, pid: int | None = None) -> dict:
    """Write the discovery file atomically, user-readable only. Returns what was written."""
    model_file = Path(model_file).resolve()
    info = {"url": url.rstrip("/"), "pid": os.getpid() if pid is None else pid, "token": token,
            "file": str(model_file), "started": now_iso()}
    target = path_for(model_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{NAME}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(info, stream, indent=2)
            stream.write("\n")
        if os.name == "posix":
            os.chmod(tmp, 0o600)  # in case the file already existed with wider permissions
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return info


def read(model_file) -> dict | None:
    """The discovery file's contents, or None if it is missing or unreadable."""
    try:
        info = json.loads(path_for(model_file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return info if isinstance(info, dict) else None


def remove(model_file, info: dict) -> bool:
    """Remove the discovery file if it is still the one `info` describes (another server for
    the same file may have replaced it)."""
    current = read(model_file)
    if not current or current.get("pid") != info.get("pid") or current.get("started") != info.get("started"):
        return False
    try:
        path_for(model_file).unlink()
    except FileNotFoundError:
        return False
    return True


def pid_alive(pid) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return kernel32.GetLastError() == 5  # ERROR_ACCESS_DENIED: it exists
        try:
            code = ctypes.c_ulong()
            return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)  # on POSIX, signal 0 only checks that the process exists
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def find(model_file, timeout: float = 2.0) -> dict | None:
    """The live server for `model_file`, or None (no file, dead pid, no answer, other file)."""
    info = read(model_file)
    if not info or not isinstance(info.get("url"), str) or not pid_alive(info.get("pid")):
        return None
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never via a proxy
        with opener.open(info["url"] + "/api/model", timeout=timeout) as response:
            model = json.load(response)
    except (OSError, ValueError, urllib.error.URLError):
        return None
    if not isinstance(model, dict) or not isinstance(model.get("file"), str):
        return None
    if not same_file(model["file"], model_file) or not same_file(info.get("file", ""), model_file):
        return None
    return info
