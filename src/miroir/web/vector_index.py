# pyright: basic, reportMissingImports=false, reportMissingModuleSource=false, reportUnknownMemberType=false, reportAttributeAccessIssue=false, reportArgumentType=false, reportCallIssue=false
"""What a bundle holds to serve without a GPU: FAISS shortlists (docs/results.md, "A site
without a GPU").

Whole vectors still score; an index only says which rows to score. A bundle with `form.json`
keeps EmbeddingGemma 2 scanned in int8 (`miroir.web.store.A7Scan`), MegaLoc's shortlist in
`a3_index.faiss`, its whole vectors on disk (`store.DiskExact`), the crops' pick in
`crops_index.faiss` and their whole vectors in 4 bits (`miroir.web.crops.pack_rows`). A bundle
without it is served as before.

Both indexes are IVF-PQ over unit vectors, so L2 ranks as a cosine. A search reads an eighth
of the lists: at a 32nd T3 lost 4 points, at an eighth the crops equal the exact pick. The list
count keeps a list's length as measured (`lists_for`), so that eighth holds as POP grows.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

Floats = NDArray[np.float32]
Ints = NDArray[np.int64]

FORM_FILE = "form.json"
A3_INDEX_FILE = "a3_index.faiss"
CROPS_INDEX_FILE = "crops_index.faiss"
#: Rows per list, as measured: 8,192 lists over 19.4M crops, and 1,024 over 200,000 images.
CROPS_PER_LIST = 2400
IMAGES_PER_LIST = 250
#: Part of the lists a search reads.
LISTS_READ = 8
#: Training rows per list.
TRAIN_PER_LIST = 32
A3_CODE = "PQ128"
CROPS_CODE = "PQ32"
#: Images on each model's shortlist. Sizes of 4,000 and 10,000 tied; 10,000 kept T3 whole.
SHORTLIST = 10_000
KMEANS_ITERATIONS = 8


def lists_for(rows: int, per_list: int) -> int:
    """The power of two closest to `rows / per_list`."""
    return 2 ** round(math.log2(max(rows / per_list, 1)))


def factory(rows: int, per_list: int, code: str) -> str:
    return f"IVF{lists_for(rows, per_list)},{code}"


def training_rows(rows: int, lists: int) -> Ints:
    wanted = lists * TRAIN_PER_LIST
    if wanted >= rows:
        return np.arange(rows, dtype=np.int64)
    # Evenly apart: rows run by collection, so a first part would train on one of them.
    return np.linspace(0, rows - 1, wanted).astype(np.int64)


@dataclass(frozen=True, slots=True)
class BundleForm:
    images_nprobe: int
    """Lists an image shortlist reads."""
    crops_nprobe: int
    """Lists a crop pick reads; 0 for a bundle without crops."""
    shortlist: int
    """Images on each model's shortlist."""
    crops: int
    """Crops in the bundle."""


def write_form(directory: Path, form: BundleForm) -> None:
    (directory / FORM_FILE).write_text(json.dumps(asdict(form), indent=1) + "\n")


def read_form(directory: Path) -> BundleForm | None:
    """The bundle's form; None for a bundle to serve as it was before indexes."""
    path = directory / FORM_FILE
    return BundleForm(**json.loads(path.read_text())) if path.exists() else None


def build_ivf(
    spec: str,
    train: Floats,
    blocks: Iterable[tuple[Ints, Floats]],
    *,
    threads: int,
    niter: int = KMEANS_ITERATIONS,
) -> object:
    """An IVF index by its FAISS name, trained on `train` and filled block by block, so the
    vectors never sit in memory whole."""
    import faiss  # noqa: PLC0415 (the index extra)

    faiss.omp_set_num_threads(threads)
    index = faiss.index_factory(train.shape[1], spec, faiss.METRIC_L2)
    ivf = faiss.extract_index_ivf(index)
    ivf.cp.niter = niter
    ivf.cp.max_points_per_centroid = TRAIN_PER_LIST * 2
    start = time.monotonic()
    index.train(train)
    logger.info("%s trained on %d rows in %.0f s", spec, len(train), time.monotonic() - start)
    for ids, vectors in blocks:
        index.add_with_ids(vectors, ids)
    logger.info("%s: %d rows in %.0f s", spec, index.ntotal, time.monotonic() - start)
    return index


def write_index(index: object, path: Path) -> None:
    import faiss  # noqa: PLC0415

    faiss.write_index(index, str(path))


def read_index(path: Path, threads: int | None = None) -> object:
    import faiss  # noqa: PLC0415

    if threads is not None:
        faiss.omp_set_num_threads(threads)
    return faiss.read_index(str(path))


def search_rows(
    index: object, query: Floats, count: int, nprobe: int, mask: NDArray[np.bool_] | None = None
) -> Ints:
    """The `count` rows nearest by the index's short codes, best first, among `mask`."""
    import faiss  # noqa: PLC0415

    params = faiss.SearchParametersIVF(nprobe=nprobe)
    if mask is not None:
        packed = np.packbits(mask, bitorder="little")
        params.sel = faiss.IDSelectorBitmap(len(packed), faiss.swig_ptr(packed))
    _, found = index.search(np.asarray(query, np.float32)[None], count, params=params)
    return found[0][found[0] >= 0].astype(np.int64)


@dataclass(frozen=True, slots=True)
class ImageShortlist:
    """MegaLoc's shortlist from the index."""

    index: object
    nprobe: int
    size: int

    def rows(self, query: Floats, mask: NDArray[np.bool_]) -> Ints:
        """The shortlist among the images `mask` leaves. A filter goes into the search, not
        after it: a filter to one museum would otherwise leave next to nothing."""
        everything = bool(mask.all())
        return search_rows(self.index, query, self.size, self.nprobe, None if everything else mask)

    def listed(self, query: Floats, mask: NDArray[np.bool_]) -> Floats:
        """What `store.shortlist_cosines` reads in place of a scan: the shortlist in its order
        above any cosine, and +inf elsewhere, which `store.top_rows` skips and the cap on
        off-list rows turns into the lowest exact cosine."""
        found = self.rows(query, mask)
        out = np.full(len(mask), np.inf, dtype=np.float32)
        out[found] = 2.0 - np.arange(len(found), dtype=np.float32) / (2 * max(len(found), 1))
        return out


@dataclass(frozen=True, slots=True)
class IndexedCrops:
    """A `miroir.web.crops.CropStore` from the index."""

    index: object
    nprobe: int

    def top_crops(self, query: Floats, count: int) -> Ints:
        return np.sort(search_rows(self.index, query, count, self.nprobe))
