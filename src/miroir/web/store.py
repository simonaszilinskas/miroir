"""MegaLoc stored small enough for all of POP: a shortlist on the GPU, exact cosines from RAM.

At 3 million images MegaLoc's 8,448-d vectors weigh 51 GB in float16: more than any one
mid-range GPU holds. A bundle built with a shortlist (`IndexSpec.a3_shortlist_dims`) keeps:

| File | Sits in | Holds |
|---|---|---|
| `a3.npy`, `a3_projection.npz` | GPU | MegaLoc reduced by PCA (float16), as a PCA bundle |
| `a3_exact.npy`, `a3_exact_scale.npy` | host memory | every 8,448-d vector in int8, row scales |

A photo search takes the `SHORTLIST` images closest by EmbeddingGemma 2 and the `SHORTLIST`
closest by reduced MegaLoc (filters applied first), then reads their int8 rows and scores them
exactly. Every other image keeps its reduced cosine, capped at the lowest exact one: it ranks
below every shortlisted image on MegaLoc but stays in the ranking, so words can still bring
it up, and min-max scaling spans every entity for both models, as with whole vectors (a
-inf would drop it from any search MegaLoc takes part in, and scale MegaLoc over the
shortlist alone). On the full-f2 tune halves the shortlist kept every set within a point of
the float16 search (docs/results.md, "Storage for all of POP", measured with -inf).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from miroir.parallel import bounded_map

logger = logging.getLogger(__name__)

Floats = NDArray[np.float32]
Ints = NDArray[np.int64]

EXACT_FILE = "a3_exact.npy"
EXACT_SCALE_FILE = "a3_exact_scale.npy"
#: EmbeddingGemma 2 in int8 with one scale per row, scanned on a machine without a GPU.
A7_SCAN_FILE = "a7_int8.npy"
A7_SCAN_SCALE_FILE = "a7_int8_scale.npy"
#: Images each model puts on the shortlist (so at most twice this many are scored exactly).
SHORTLIST = 2000
#: Rows quantised at once.
BLOCK_ROWS = 8192
#: Rows of a scan turned to float32 at once, and scans of them side by side.
#: Rows a scan turns to float32 at once, per thread: 92 MB each at 768 numbers. 1 << 18 held
#: 6 GB at once on a machine with 6 GB free.
SCAN_ROWS = 1 << 15
SCAN_WORKERS = 8
#: Reads of whole vectors at once: a network disk serves many at a time.
DISK_READERS = 64


@dataclass(frozen=True, slots=True)
class ExactStore:
    """Unit vectors in int8 with one float32 scale per row: row * scale is the vector."""

    rows: NDArray[np.int8]
    scale: Floats

    def cosines(self, query: Floats, rows: Ints) -> Floats:
        """Cosine of a unit query with the given rows."""
        block = np.asarray(self.rows[rows], dtype=np.float32)
        return (block @ query) * self.scale[rows]

    def row(self, row: int) -> Floats:
        """One stored vector."""
        return np.asarray(self.rows[row], dtype=np.float32) * self.scale[row]


class ExactVectors(Protocol):
    """Whole MegaLoc vectors, in memory (`ExactStore`) or on disk (`DiskExact`)."""

    def cosines(self, query: Floats, rows: Ints) -> Floats: ...

    def row(self, row: int) -> Floats: ...


@dataclass(frozen=True, slots=True)
class DiskExact:
    """The int8 store left on disk: only the rows a search scores are read, `DISK_READERS`
    reads at once. 37 GB at 4.4M images stays out of memory, for about 2 s a search."""

    path: Path
    offset: int
    width: int
    scale: Floats

    def _read(self, rows: Ints) -> NDArray[np.int8]:
        out = np.empty((len(rows), self.width), dtype=np.int8)
        fd = os.open(self.path, os.O_RDONLY)

        def read(places: Ints) -> None:
            for at in places.tolist():
                data = os.pread(fd, self.width, self.offset + int(rows[at]) * self.width)
                out[at] = np.frombuffer(data, dtype=np.int8)

        shares = np.array_split(np.arange(len(rows)), DISK_READERS)
        try:
            list(bounded_map(read, shares, workers=DISK_READERS))
        finally:
            os.close(fd)
        return out

    def cosines(self, query: Floats, rows: Ints) -> Floats:
        block = self._read(rows).astype(np.float32)
        return (block @ query) * self.scale[rows]

    def row(self, row: int) -> Floats:
        one = np.asarray([row], dtype=np.int64)
        return self._read(one)[0].astype(np.float32) * self.scale[row]


@dataclass(frozen=True, slots=True)
class A7Scan:
    """EmbeddingGemma 2 in int8 in memory, every row met at each search, as the ranking needs:
    an index would give no cosine to an answer far down the list (results.md, "A site without
    a GPU"). Word searches read it too."""

    rows: NDArray[np.int8]
    scale: Floats

    def a7(self, query: Floats) -> Floats:
        out = np.empty(len(self.rows), dtype=np.float32)

        def scan(start: int) -> None:
            stop = min(start + SCAN_ROWS, len(self.rows))
            block = np.asarray(self.rows[start:stop], dtype=np.float32)
            out[start:stop] = (block @ query) * self.scale[start:stop]

        list(bounded_map(scan, range(0, len(self.rows), SCAN_ROWS), workers=SCAN_WORKERS))
        return out

    def a7_row(self, row: int) -> Floats:
        return np.asarray(self.rows[row], dtype=np.float32) * self.scale[row]

    def a3(self, query: Floats) -> Floats:
        msg = "a bundle of this form has MegaLoc's shortlist in an index, with no scan"
        raise NotImplementedError(msg)

    def a3_row(self, row: int) -> Floats:
        msg = "a bundle of this form has MegaLoc's shortlist in an index, with no rows"
        raise NotImplementedError(msg)


def write_a7_scan(directory: Path, matrix: NDArray[np.floating]) -> None:
    """The int8 rows, block by block into a file: `matrix` may be memory-mapped."""
    rows = np.lib.format.open_memmap(
        directory / A7_SCAN_FILE, mode="w+", dtype=np.int8, shape=matrix.shape
    )
    scale = np.empty(matrix.shape[0], dtype=np.float32)
    for start in range(0, matrix.shape[0], BLOCK_ROWS):
        block, steps = quantize_rows(matrix[start : start + BLOCK_ROWS])
        rows[start : start + len(block)] = block
        scale[start : start + len(block)] = steps
    rows.flush()
    np.save(directory / A7_SCAN_SCALE_FILE, scale, allow_pickle=False)


def read_a7_scan(directory: Path) -> A7Scan:
    return A7Scan(
        rows=np.load(directory / A7_SCAN_FILE, allow_pickle=False),
        scale=np.load(directory / A7_SCAN_SCALE_FILE, allow_pickle=False),
    )


def quantize_rows(
    matrix: NDArray[np.floating], rows: Ints | None = None
) -> tuple[NDArray[np.int8], Floats]:
    """Each row (of `rows`, in that order, or all) to int8, scaled so its largest entry is
    127. Read in blocks, so a memory-mapped matrix never sits in memory whole."""
    order: Ints = np.arange(matrix.shape[0], dtype=np.int64) if rows is None else rows
    count = len(order)
    out = np.empty((count, matrix.shape[1]), dtype=np.int8)
    scale = np.empty(count, dtype=np.float32)
    for start in range(0, count, BLOCK_ROWS):
        block = np.asarray(matrix[order[start : start + BLOCK_ROWS]], dtype=np.float32)
        step = np.abs(block).max(axis=1) / 127.0
        step[step == 0] = 1.0
        out[start : start + len(block)] = np.clip(np.rint(block / step[:, None]), -127, 127)
        scale[start : start + len(block)] = step
    return out, scale


def write_exact(directory: Path, matrix: NDArray[np.floating], rows: Ints | None = None) -> None:
    quantized, scale = quantize_rows(matrix, rows)
    np.save(directory / EXACT_FILE, quantized, allow_pickle=False)
    np.save(directory / EXACT_SCALE_FILE, scale, allow_pickle=False)


def read_exact(directory: Path, *, mmap: bool = False) -> ExactStore | None:
    """The bundle's int8 store, or None for a bundle that keeps MegaLoc whole on the GPU."""
    path = directory / EXACT_FILE
    if not path.exists():
        return None
    rows = np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)
    scale = np.load(directory / EXACT_SCALE_FILE, allow_pickle=False)
    if rows.dtype != np.int8 or scale.shape != (rows.shape[0],):
        msg = f"{path}: int8 rows with one scale each expected, got {rows.dtype} {rows.shape}"
        raise ValueError(msg)
    logger.info("exact MegaLoc store: %s int8 rows, %.1f GB", rows.shape, rows.nbytes / 1e9)
    return ExactStore(rows=rows, scale=np.asarray(scale, dtype=np.float32))


def read_disk_exact(directory: Path) -> DiskExact:
    """The bundle's int8 store, read row by row from disk."""
    path = directory / EXACT_FILE
    with path.open("rb") as head:
        version = np.lib.format.read_magic(head)
        read = (
            np.lib.format.read_array_header_1_0
            if version == (1, 0)
            else np.lib.format.read_array_header_2_0
        )
        shape, _, dtype = read(head)
        offset = head.tell()
    if dtype != np.int8:
        msg = f"{path}: int8 rows expected, got {dtype}"
        raise ValueError(msg)
    scale = np.load(directory / EXACT_SCALE_FILE, allow_pickle=False).astype(np.float32)
    return DiskExact(path, offset, int(shape[1]), scale)


def top_rows(scores: Floats, size: int) -> Ints:
    """The `size` best finite rows, in no order."""
    alive = np.flatnonzero(np.isfinite(scores))
    if alive.size <= size:
        return alive.astype(np.int64)
    best = np.argpartition(-scores[alive], size)[:size]
    return alive[best].astype(np.int64)


def shortlist(
    a7: Floats, reduced: Floats, size: int | None = None, extra: Ints | None = None
) -> Ints:
    """Rows on either model's shortlist of `size` (default `SHORTLIST`; filtered images
    score -inf and stay off), and the `extra` rows (those whose crops match best,
    `miroir.web.crops`)."""
    size = SHORTLIST if size is None else size
    rows = np.union1d(top_rows(a7, size), top_rows(reduced, size))
    if extra is not None:
        rows = np.union1d(rows, extra)
    return rows.astype(np.int64)


def shortlist_cosines(
    store: ExactVectors,
    query: Floats,
    a7: Floats,
    reduced: Floats,
    size: int | None = None,
    *,
    extra: Ints | None = None,
) -> Floats:
    """Exact MegaLoc cosines of the shortlisted images; every other image keeps its reduced
    cosine, at most the lowest exact one (module doc). Filtered images (-inf) stay -inf."""
    rows = shortlist(a7, reduced, size, extra)
    exact = store.cosines(query, rows)
    floor = float(exact.min()) if exact.size else -np.inf
    out = np.minimum(reduced, np.float32(floor)).astype(np.float32)
    out[rows] = exact
    return out
