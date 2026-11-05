from __future__ import annotations

from pathlib import Path

from miroir.config import Settings
from miroir.jobs.wake_server import StorageError
from miroir.records.build import iter_raw
from miroir.records.mappers import RawRecord
from miroir.records.model import Collection

FIXTURE_EXPORTS = Path(__file__).parent / "fixtures" / "exports"
FIXTURE_FULL = Path(__file__).parent / "fixtures" / "exports-full"


def raw_record(collection: Collection, ref: str) -> RawRecord:
    """One real export line from tests/fixtures/exports, by REF."""
    path = Settings(exports_dir=FIXTURE_EXPORTS).export_jsonl(collection)
    return next(raw for raw in iter_raw(path) if raw["REF"] == ref)


def full_raw_record(base: str, ref: str) -> RawRecord:
    """One real line of the full export from tests/fixtures/exports-full, by REF."""
    path = FIXTURE_FULL / base / f"{base}.jsonl"
    return next(raw for raw in iter_raw(path) if raw["REF"] == ref)


class MemoryStore:
    """Object Storage in memory (`miroir.jobs.wake_server.Store`)."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.down = False
        self.read_only = False

    def read(self, name: str) -> bytes | None:
        if self.down:
            raise StorageError("down")
        return self.files.get(name)

    def write(self, name: str, data: bytes) -> None:
        if self.down or self.read_only:
            raise StorageError("down")
        self.files[name] = data
