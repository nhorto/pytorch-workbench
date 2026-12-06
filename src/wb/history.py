"""Byte-exact model snapshots and a persistent, append-only edit history."""
from __future__ import annotations

import codecs
import json
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from .cli import _read, _write
from .runs import code_hash, now_iso


@dataclass(frozen=True)
class Snapshot:
    code: str
    bom: bool
    version: str = field(init=False)

    def __post_init__(self):
        raw = (codecs.BOM_UTF8 if self.bom else b"") + self.code.encode("utf-8")
        object.__setattr__(self, "version", code_hash(raw))

    @classmethod
    def read(cls, path: Path) -> Snapshot:
        return cls(*_read(str(path)))

    def write(self, path: Path) -> None:
        _write(str(path), self.code, self.bom)


class VersionConflict(Exception):
    def __init__(self, version: str, message: str = "the model changed on disk"):
        super().__init__(message)
        self.version = version


class History:
    """Only the server's serialized worker accesses this journal."""

    def __init__(self, model_file: Path, on_change):
        self.model_file = model_file
        self.root = model_file.parent / ".wb"
        self.journal = self.root / "history.jsonl"
        self.snapshots = self.root / "snapshots"
        self.snapshots.mkdir(parents=True, exist_ok=True)
        self.entries: list[dict] = []
        self.undo: list[str] = []
        self.redo: list[str] = []
        self.on_change = on_change
        self._load()
        self.current = (self.snapshot(self.entries[-1]["after"]) if self.entries
                        else Snapshot.read(model_file))
        self.observe()

    def _load(self) -> None:
        if not self.journal.exists():
            return
        with self.journal.open("r+b") as journal:
            while line := journal.readline():
                if not line.endswith(b"\n"):
                    # A crash can leave an incomplete final record.
                    journal.truncate(journal.tell() - len(line))
                    break
                entry = json.loads(line)
                if entry.pop("file") == self.model_file.name:
                    action = entry.pop("action")
                    self._apply(entry, action)

    def _snapshot_path(self, version: str) -> Path:
        return self.snapshots / (version.removeprefix("sha256:") + ".py")

    def snapshot(self, version: str) -> Snapshot:
        return Snapshot.read(self._snapshot_path(version))

    def _save_snapshot(self, snapshot: Snapshot) -> None:
        path = self._snapshot_path(snapshot.version)
        if not path.exists():
            snapshot.write(path)

    def _apply(self, entry: dict, action: str) -> None:
        self.entries.append(entry)
        if entry["source"] == "external":
            # An explicit revert can cross this boundary. Undo/redo cannot.
            self.undo.clear()
            self.redo.clear()
        elif action == "undo":
            self.undo.pop()
            self.redo.append(entry["before"])
        elif action == "redo":
            self.redo.pop()
            self.undo.append(entry["before"])
        elif entry["before"] != entry["after"]:
            self.undo.append(entry["before"])
            self.redo.clear()

    def record(self, after: Snapshot, source: str, summary: str, action: str = "change") -> None:
        before = self.current
        if before.version == after.version and action not in ("revert", "run_restore"):
            return
        self._save_snapshot(before)
        self._save_snapshot(after)
        entry = {"id": uuid4().hex, "time": now_iso(), "source": source, "summary": summary,
                 "before": before.version, "after": after.version}
        row = {**entry, "file": self.model_file.name, "action": action}
        with self.journal.open("ab") as journal:
            journal.write(json.dumps(row, ensure_ascii=False).encode("utf-8") + b"\n")
        self._apply(entry, action)
        self.current = after
        self.on_change(entry, before, after)

    def observe(self) -> Snapshot:
        disk = Snapshot.read(self.model_file)
        self.record(disk, "external", "Edited outside wb")
        return disk

    def check(self, base_version: str | None) -> Snapshot:
        current = self.observe()
        if base_version is not None and current.version != base_version:
            raise VersionConflict(current.version)
        return current

    def replace(self, before: Snapshot, after: Snapshot, source: str, summary: str,
                action: str = "change") -> None:
        if before.version != after.version:
            self._save_snapshot(before)
            self._save_snapshot(after)
        self.check(before.version)
        if before.version != after.version:
            after.write(self.model_file)
        self.record(after, source, summary, action)

    def move(self, action: str, base_version: str | None) -> dict:
        before = self.check(base_version)
        versions = self.undo if action == "undo" else self.redo
        if not versions:
            raise VersionConflict(before.version, f"nothing to {action} since the last external edit")
        after = self.snapshot(versions[-1])
        self.replace(before, after, "restore", action.capitalize(), action)
        return {"version": after.version, "entry": self.entries[-1]}
