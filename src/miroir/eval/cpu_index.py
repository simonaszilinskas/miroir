# pyright: basic, reportMissingImports=false, reportMissingModuleSource=false, reportUnknownMemberType=false
"""Can the site run with no GPU and little memory? Search indexes measured on the Mac.

No model runs here and no paid machine starts: docs/results.md, "A site without a GPU". A
seeded sample of `pop-all` (every entity a test set needs, then others until `SAMPLE_IMAGES`
image rows) comes down from the index bucket by range reads, row by row, never whole files.
Each arm builds its shortlists a different way, then goes through the site's own steps:
`engine.final_a3`, `routing.route`, `ranking.rank_photo`, `scoring.first_rank`. "Exact" is
today's search on the sample.

A shortlist of `s` images of the whole of POP is `s / share` here, where `share` is the
sample's part of POP: the answer's rank among 2.26M images is about `1 / share` times its
rank in the sample, so what a shortlist of a given part of the gallery keeps carries over.

Filled by `miroir eval cpu-index-*`, in order: `sample`, `fetch`, `queries`, then the arms.
"""

from __future__ import annotations

import gzip
import io
import json
import logging
import random
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from miroir.config import SEED, Settings, eval_result_path
from miroir.eval.scoring import first_rank
from miroir.eval.sets import load_queries
from miroir.parallel import bounded_map, process_map
from miroir.web import ranking
from miroir.web.catalog import CATALOG_FILE, Catalog, read_catalog
from miroir.web.crops import (
    COORDS_FILE,
    PROJECTION_FILE,
    ROW_FILE,
    SCALE_FILE,
    WHOLE_INDEX_FILE,
    WHOLE_SCALE_FILE,
    CropIndex,
    CropRule,
    read_numpy_crops,
)
from miroir.web.engine import Projection, final_a3, read_projection
from miroir.web.routing import GUESS_FILE, ROUTING_FILE, Guess, Routing, read_guess, read_routing
from miroir.web.store import EXACT_SCALE_FILE, ExactStore

if TYPE_CHECKING:
    from types_boto3_s3 import S3Client

logger = logging.getLogger(__name__)

Floats = NDArray[np.float32]
Ints = NDArray[np.int64]

#: Image rows in the sample.
SAMPLE_IMAGES = 200_000
#: The sets measured, tune halves only. T8c has no right answer: its share of "sure" answers
#: is what moves.
SETS = ("PARTS", "T1", "T2", "T2b", "T3", "T5", "T8c", "VET")
#: Where the bundle's matrices lie in the index bucket.
BUNDLE = "pop-all-crops"
#: Reads at once.
READERS = 32
#: Processes reading whole crops, each with `READERS` threads.
FETCHERS = 6
READ_ATTEMPTS = 5
#: Neighbouring image rows drawn together (`pick_rows`).
RUN_ROWS = 400
#: Bytes of the gzip stream taken at a time.
STREAM_CHUNK = 1 << 25

CATALOG_HEAD = b'{"images":[{"image_id":'
CATALOG_MIDDLE = b'}],"records":[{"ref":'
CATALOG_END = b"}]}"
#: What opens an item, and what stands between two items, by kind.
ITEM_OPEN = {"image": b'{"image_id":', "record": b'{"ref":'}
ITEM_GAP = {"image": b'},{"image_id":', "record": b'},{"ref":'}


def trial_dir(settings: Settings) -> Path:
    path = settings.scaleway_dir / "cpu-index"
    path.mkdir(parents=True, exist_ok=True)
    return path


# --- the catalog, read as a stream ---------------------------------------------------------------


def catalog_items(chunks: Iterable[bytes]) -> Iterator[tuple[str, bytes]]:
    """("image" or "record", the item's JSON) from the catalog file's bytes, without loading
    it: 1.6 GB of JSON would take over 6 GB parsed whole. A string in the file cannot hold
    the marks, since JSON escapes its quotes."""
    kind = "image"
    rest = b""
    started = False

    def items(parts: list[bytes], of: str) -> Iterator[tuple[str, bytes]]:
        for part in parts:
            yield of, ITEM_OPEN[of] + part + b"}"

    for chunk in chunks:
        rest += chunk
        if not started:
            if len(rest) < len(CATALOG_HEAD):
                continue
            if not rest.startswith(CATALOG_HEAD):
                msg = "the catalog does not start with its images"
                raise ValueError(msg)
            rest = rest[len(CATALOG_HEAD) :]
            started = True
        if kind == "image" and CATALOG_MIDDLE in rest:
            images, rest = rest.split(CATALOG_MIDDLE, 1)
            yield from items(images.split(ITEM_GAP["image"]), "image")
            kind = "record"
        parts = rest.split(ITEM_GAP[kind])
        rest = parts.pop()
        yield from items(parts, kind)
    if kind != "record" or not rest.endswith(CATALOG_END):
        msg = "the catalog does not end with its records"
        raise ValueError(msg)
    yield from items([rest[: -len(CATALOG_END)]], "record")


def read_chunks(path: Path) -> Iterator[bytes]:
    with gzip.open(path, "rb") as stream:
        while chunk := stream.read(STREAM_CHUNK):
            yield chunk


# --- the sample ----------------------------------------------------------------------------------


def needed_entities(settings: Settings) -> tuple[set[str], set[str]]:
    """Every entity a tune query must find or hide, and the query images in the gallery."""
    entities: set[str] = set()
    images: set[str] = set()
    for set_id in SETS:
        for q in load_queries(settings, set_id, "tune"):
            entities.update(q.expected_entity_ids)
            entities.add(q.entity_id)
            images.add(q.query_image_id)
            images.update(q.exclude_image_ids)
    return entities, images


def pick_rows(
    image_entity: Sequence[str],
    must: set[str],
    must_rows: set[int],
    size: int,
    seed: int = SEED,
) -> Ints:
    """Sample rows, ascending: every row of the `must` entities and of the entities of
    `must_rows`, which a test scores whole, then runs of `RUN_ROWS` neighbouring rows drawn with
    `seed` until `size` rows at least. An entity of the rest may come in part, as any entity
    with fewer photos would. Runs keep the reads few (the bucket gives a few dozen reads a
    second, and rows drawn one by one take 190,000 reads per file), and keep the near twins
    that neighbouring rows often are, which make a search hard."""
    rows_of: dict[str, list[int]] = {}
    for row, entity in enumerate(image_entity):
        rows_of.setdefault(entity, []).append(row)
    needed = {e for e in must if e in rows_of} | {image_entity[r] for r in must_rows}
    chosen = {r for e in needed for r in rows_of[e]}
    starts = list(range(0, len(image_entity), RUN_ROWS))
    random.Random(seed).shuffle(starts)
    for start in starts:
        if len(chosen) >= size:
            break
        chosen.update(range(start, min(start + RUN_ROWS, len(image_entity))))
    return np.asarray(sorted(chosen), dtype=np.int64)


def build_sample(settings: Settings, size: int = SAMPLE_IMAGES) -> Path:
    """`rows.npy` (the sample's rows in `pop-all`) and `sample/catalog.json.gz` (its catalog,
    readable by `read_catalog`), from the bundle's catalog."""
    folder = trial_dir(settings)
    source = folder / "catalog.json.gz"
    image_ids: list[str] = []
    entities: list[str] = []
    for kind, item in catalog_items(read_chunks(source)):
        if kind != "image":
            break
        data = json.loads(item)
        image_ids.append(data["image_id"])
        entities.append(data["entity_id"])
    logger.info("%d image rows in the catalog", len(image_ids))
    must, images = needed_entities(settings)
    row_of = {i: n for n, i in enumerate(image_ids)}
    must_rows = {row_of[i] for i in images if i in row_of}
    rows = pick_rows(entities, must, must_rows, size)
    logger.info("%d rows picked; %d entities had to be in", len(rows), len(must))
    np.save(folder / "rows.npy", rows)
    wanted = set(rows.tolist())
    kept_entities = {entities[r] for r in wanted}
    out = folder / "sample"
    out.mkdir(exist_ok=True)
    pieces: list[bytes] = []
    records: list[bytes] = []
    row = 0
    sizes = {"image_bytes": 0, "record_bytes": 0, "records": 0}
    for kind, item in catalog_items(read_chunks(source)):
        if kind == "image":
            sizes["image_bytes"] += len(item)
            if row in wanted:
                pieces.append(item)
            row += 1
        else:
            sizes["record_bytes"] += len(item)
            sizes["records"] += 1
            if json.loads(item)["entity_id"] in kept_entities:
                records.append(item)
    body = b'{"images":[' + b",".join(pieces) + b'],"records":[' + b",".join(records) + b"]}"
    (out / "catalog.json.gz").write_bytes(gzip.compress(body, compresslevel=1))
    sizes |= {"kept_records": len(records), "kept_bytes": len(body)}
    (folder / "catalog-sizes.json").write_text(json.dumps(sizes, indent=1) + "\n")
    logger.info("sample catalog: %s", sizes)
    return folder / "rows.npy"


# --- rows from the bucket ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Matrix:
    """A `.npy` file in the bucket, read by rows."""

    key: str
    offset: int
    width: int
    """Bytes per row."""


def matrix_of(s3: S3Client, bucket: str, key: str) -> tuple[Matrix, np.dtype, tuple[int, ...]]:
    head = s3.get_object(Bucket=bucket, Key=key, Range="bytes=0-4095")["Body"].read()
    stream = io.BytesIO(head)
    version = np.lib.format.read_magic(stream)
    read = (
        np.lib.format.read_array_header_1_0
        if version == (1, 0)
        else np.lib.format.read_array_header_2_0
    )
    shape, _, dtype = read(stream)
    return Matrix(key, stream.tell(), int(np.prod(shape[1:])) * dtype.itemsize), dtype, shape


def runs_of(rows: Ints) -> tuple[Ints, Ints]:
    """(position of each run's first row, rows in the run), for ascending `rows`."""
    if not len(rows):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    firsts = np.concatenate([[0], np.flatnonzero(np.diff(rows) != 1) + 1]).astype(np.int64)
    return firsts, np.diff(np.concatenate([firsts, [len(rows)]])).astype(np.int64)


def fetch_matrix(s3: S3Client, bucket: str, key: str, rows: Ints, path: Path) -> None:
    """These ascending rows of the file to a local `.npy`, one ranged read per run."""
    if path.exists():
        return
    matrix, dtype, shape = matrix_of(s3, bucket, key)
    part = path.with_suffix(".part")
    out = np.lib.format.open_memmap(
        part, mode="w+", dtype=dtype, shape=(len(rows), *shape[1:]), version=(2, 0)
    )
    firsts, counts = runs_of(rows)
    start = time.monotonic()

    def read(run: tuple[int, int]) -> int:
        at, count = run
        begin = matrix.offset + int(rows[at]) * matrix.width
        span = f"bytes={begin}-{begin + count * matrix.width - 1}"
        body = s3.get_object(Bucket=bucket, Key=matrix.key, Range=span)["Body"].read()
        out[at : at + count] = np.frombuffer(body, dtype=dtype).reshape(count, *shape[1:])
        return count

    done = 0
    runs = list(zip(firsts.tolist(), counts.tolist(), strict=True))
    for n, count in enumerate(bounded_map(read, runs, workers=READERS)):
        done += count
        if n % 20_000 == 0:
            logger.info("%s: %d of %d rows", key, done, len(rows))
    out.flush()
    part.rename(path)
    logger.info(
        "%s: %d rows in %d reads, %.0f s", key, len(rows), len(runs), time.monotonic() - start
    )


def fetch_sample(settings: Settings, s3: S3Client, bucket: str) -> None:
    """The sample's rows of both gallery matrices and of the int8 store."""
    folder = trial_dir(settings)
    rows = np.load(folder / "rows.npy")
    for name in ("a7", "a3", "a3_exact"):
        fetch_matrix(s3, bucket, f"{BUNDLE}/{name}.npy", rows, folder / "sample" / f"{name}.npy")


def report_path(settings: Settings, name: str) -> Path:
    return trial_dir(settings) / f"{name}.json"


def write_report(settings: Settings, name: str, data: Mapping[str, object]) -> None:
    report_path(settings, name).write_text(json.dumps(data, indent=1) + "\n")


# --- indexes -------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Built:
    """One index and what building it took."""

    factory: str
    index: object
    train_s: float
    add_s: float
    bytes_on_disk: int


def unit_rows(rows: NDArray[np.generic]) -> Floats:
    """Rows as float32 unit vectors, as the search's cosines read them."""
    block = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(block, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return block / norms


def training_rows(count: int, wanted: int, seed: int = SEED) -> Ints:
    """`wanted` rows of `count` in ascending order, drawn with `seed`."""
    if wanted >= count:
        return np.arange(count, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(count, wanted, replace=False)).astype(np.int64)


def build_ivf(
    factory: str,
    train: Floats,
    blocks: Iterable[tuple[Ints, Floats]],
    *,
    threads: int,
    niter: int = 10,
) -> Built:
    """An IVF index by the factory string: trained on `train`, filled block by block, so the
    vectors never sit in memory whole."""
    import faiss  # noqa: PLC0415 (the index extra)

    faiss.omp_set_num_threads(threads)
    index = faiss.index_factory(train.shape[1], factory, faiss.METRIC_L2)
    ivf = faiss.extract_index_ivf(index)
    ivf.cp.niter = niter
    ivf.cp.max_points_per_centroid = 64
    start = time.monotonic()
    index.train(train)
    trained = time.monotonic()
    for ids, vectors in blocks:
        index.add_with_ids(vectors, ids)
        logger.info("%s: %d rows added", factory, index.ntotal)
    added = time.monotonic()
    written = faiss.serialize_index(index)
    return Built(factory, index, trained - start, added - trained, written.size)


def search_ivf(index: object, query: Floats, k: int, nprobe: int, threads: int) -> Ints:
    """Rows of the `k` nearest by the index's own short codes, best first."""
    import faiss  # noqa: PLC0415

    faiss.omp_set_num_threads(threads)
    faiss.extract_index_ivf(index).nprobe = nprobe  # pyright: ignore[reportArgumentType]
    _, found = index.search(np.atleast_2d(query), k)  # pyright: ignore[reportAttributeAccessIssue]
    return found


# --- the test queries ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Asked:
    """The tune queries with their stored vectors, in one order. a7 and a3 are whole unit rows,
    as the models give them; a query's images to hide and right entities are sample terms."""

    query_ids: tuple[str, ...]
    set_ids: tuple[str, ...]
    buckets: tuple[str, ...]
    a7: Floats
    a3: Floats
    hidden: tuple[tuple[int, ...], ...]
    right: tuple[tuple[int, ...], ...]


def build_queries(settings: Settings, data: SampleData) -> dict[str, int]:  # noqa: PLR0915
    """`queries.npz` and `queries.json`: each tune query of `SETS` that has stored vectors. POP
    photos read their row in the sample, Commons photos their query runs, VET the crop slice's
    vectors. The route is the one the site gave the query when crops were measured on all of
    POP; a T8c photo, which that measure left out, goes through `routing.route`."""
    from miroir.eval.router3 import query_chroma  # noqa: PLC0415 (fetches photos)
    from miroir.eval.vectors import read_vectors  # noqa: PLC0415
    from miroir.jobs.crop_slice import QUERY_RUNS  # noqa: PLC0415
    from miroir.web.routing import route  # noqa: PLC0415

    catalog = data.catalog
    runs = [read_vectors(settings.vectors_path(r)) for r in QUERY_RUNS]
    rows7, rows3 = runs[0].index(), runs[1].index()
    slice_a7 = np.load(settings.scaleway_dir / "crop-slice" / "queries.npz", allow_pickle=False)
    slice_a3 = np.load(
        settings.scaleway_dir / "crops" / "slice-3x3" / "queries.npz", allow_pickle=False
    )
    outside = {str(q): n for n, q in enumerate(slice_a7["query_ids"])}
    measured = json.loads(
        (settings.scaleway_dir / "crop-measure" / "pop-all-crops-ranks.json").read_text()
    )
    bucket_of = {r["query_id"]: r["bucket"] for r in measured["ranks"]}
    chroma = query_chroma(
        settings, [q.query_image_id for q in load_queries(settings, "T8c", "tune")]
    )
    ids: list[str] = []
    sets: list[str] = []
    buckets: list[str] = []
    a7: list[Floats] = []
    a3: list[Floats] = []
    hidden: list[list[int]] = []
    right: list[list[int]] = []
    skipped: dict[str, int] = {}
    for set_id in SETS:
        for q in load_queries(settings, set_id, "tune"):
            image = q.query_image_id
            row = catalog.image_row.get(image)
            if q.query_id in outside:
                n = outside[q.query_id]
                v7, v3 = slice_a7["a7"][n], slice_a3["a3"][n]
            elif image in rows7 and image in rows3:
                v7 = np.asarray(runs[0].vectors[rows7[image]], np.float32)
                v3 = np.asarray(runs[1].vectors[rows3[image]], np.float32)
            elif row is not None:
                v7 = np.asarray(data.a7[row], np.float32)
                v3 = np.asarray(data.exact.rows[row], np.float32) * data.exact.scale[row]
            else:
                skipped[set_id] = skipped.get(set_id, 0) + 1
                continue
            bucket = bucket_of.get(q.query_id)
            if bucket is None:
                if set_id != "T8c":
                    skipped[set_id] = skipped.get(set_id, 0) + 1
                    continue
                bucket = route(data.routing, data.guess, unit_rows(v7[None])[0], chroma[image])[
                    1
                ].name
            shown = [
                r
                for i in (image, *q.exclude_image_ids)
                if (r := catalog.image_row.get(i)) is not None
            ]
            entity = catalog.entity_row.get(q.entity_id)
            if not q.expected_entity_ids and entity is not None:
                shown += [int(r) for r in catalog.entity_image_rows(entity)]
            ids.append(q.query_id)
            sets.append(set_id)
            buckets.append(bucket)
            a7.append(unit_rows(np.asarray(v7)[None])[0])
            a3.append(unit_rows(np.asarray(v3)[None])[0])
            hidden.append(sorted(set(shown)))
            right.append([catalog.entity_row[e] for e in q.expected_entity_ids])
    folder = trial_dir(settings)
    np.savez(folder / "queries.npz", a7=np.stack(a7), a3=np.stack(a3))
    (folder / "queries.json").write_text(
        json.dumps({"ids": ids, "sets": sets, "buckets": buckets, "hidden": hidden, "right": right})
    )
    counts = {s: sets.count(s) for s in SETS}
    logger.info("queries: %s; skipped: %s", counts, skipped)
    return counts


def read_queries(settings: Settings) -> Asked:
    folder = trial_dir(settings)
    tables = json.loads((folder / "queries.json").read_text())
    vectors = np.load(folder / "queries.npz", allow_pickle=False)
    return Asked(
        query_ids=tuple(tables["ids"]),
        set_ids=tuple(tables["sets"]),
        buckets=tuple(tables["buckets"]),
        a7=vectors["a7"],
        a3=vectors["a3"],
        hidden=tuple(tuple(h) for h in tables["hidden"]),
        right=tuple(tuple(r) for r in tables["right"]),
    )


# --- the sample as a search reads it -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SampleData:
    catalog: Catalog
    a7: NDArray[np.float16]
    a3: NDArray[np.float16]
    """MegaLoc's first 1,024 PCA axes, as the site's shortlist holds them."""
    exact: ExactStore
    projection: Projection
    routing: Routing
    guess: Guess
    share: float
    """The sample's part of all of POP's image rows."""
    crop_file: NDArray[np.int32]
    """Each sample row's file among the sample's crop files, -1 for none."""
    crop_rows: Ints
    """Row in all of POP of each of the sample's crops, ascending."""
    crop_coords: NDArray[np.int8]
    crop_scale: Floats
    whole_scale: Floats
    bundle: Path
    """The folder of the bundle's small crop files."""


def load_sample(settings: Settings) -> SampleData:
    """The sample's vectors, memory-mapped, and its crops' short vectors in memory."""
    folder = trial_dir(settings)
    sample = folder / "sample"
    rows = np.load(folder / "rows.npy")
    catalog = read_catalog(sample / CATALOG_FILE)
    if len(catalog.images) != len(rows):
        msg = f"{len(catalog.images)} catalog images for {len(rows)} rows"
        raise ValueError(msg)
    bundle = settings.scaleway_dir / BUNDLE / BUNDLE
    row_file = np.load(bundle / ROW_FILE)
    files = row_file[rows]
    kept = np.unique(files[files >= 0]).astype(np.int64)
    crop_file = np.full(len(rows), -1, np.int32)
    crop_file[files >= 0] = np.searchsorted(kept, files[files >= 0])
    per_file = 9
    crop_rows = (kept[:, None] * per_file + np.arange(per_file)).reshape(-1)
    return SampleData(
        catalog=catalog,
        a7=np.load(sample / "a7.npy", mmap_mode="r"),
        a3=np.load(sample / "a3.npy", mmap_mode="r"),
        exact=ExactStore(
            rows=np.load(sample / "a3_exact.npy", mmap_mode="r"),
            scale=np.load(folder / EXACT_SCALE_FILE)[rows].astype(np.float32),
        ),
        projection=_projection(folder),
        routing=read_routing(folder / ROUTING_FILE),
        guess=read_guess(folder / GUESS_FILE),
        share=len(rows) / len(row_file),
        crop_file=crop_file,
        crop_rows=crop_rows,
        crop_coords=np.ascontiguousarray(np.load(bundle / COORDS_FILE, mmap_mode="r")[crop_rows]),
        crop_scale=np.load(bundle / SCALE_FILE, mmap_mode="r")[crop_rows].astype(np.float32),
        whole_scale=np.load(bundle / WHOLE_SCALE_FILE, mmap_mode="r")[crop_rows].astype(np.float32),
        bundle=bundle,
    )


def _projection(folder: Path) -> Projection:
    projection = read_projection(folder)
    if projection is None:
        msg = f"{folder} has no MegaLoc projection"
        raise FileNotFoundError(msg)
    return projection


# --- shortlists: what each channel's index keeps of the exact one --------------------------------

#: Biggest shortlist tried for whole photos, in rows of the sample (about 20,000 of POP's).
WIDEST = 1770
#: Biggest crop pick tried (about 10,000 of POP's crops).
WIDEST_CROPS = 885
#: Lists per index on the sample: 200 rows a list or so, as 8,192 lists are on all of POP.
SAMPLE_LISTS = 1024
SCAN_BLOCK = 8192
THREADS = 6
#: Queries scanned at once by an arm that keeps an exact scan.
BATCH = 128


@dataclass(frozen=True, slots=True)
class Channel:
    """One thing a shortlist comes from."""

    name: str
    query: Floats
    """Unit query rows, in the space of `rows`."""
    rows: NDArray[np.generic]
    """Gallery rows, memory-mapped; not unit for crops and int8."""
    wide: int


def channels(data: SampleData, asked: Asked) -> dict[str, Channel]:
    """A7, MegaLoc's 1,024 axes, its first 256, and the crops' 128 axes, each with its queries."""
    a3 = np.stack([data.projection.apply(q) for q in asked.a3])
    with np.load(data.bundle / PROJECTION_FILE, allow_pickle=False) as held:
        mean = np.asarray(held["mean"], np.float32)
        components = np.asarray(held["components"], np.float32)
    crops = unit_rows((asked.a3 - mean) @ components.T)
    return {
        "a7": Channel("a7", asked.a7, data.a7, WIDEST),
        "a3-1024": Channel("a3-1024", a3, data.a3, WIDEST),
        "a3-256": Channel("a3-256", unit_rows(a3[:, :256]), data.a3[:, :256], WIDEST),
        "crops": Channel("crops", crops, data.crop_coords, WIDEST_CROPS),
    }


def exact_top(channel: Channel, scale: Floats | None = None) -> Ints:
    """Each query's `channel.wide` best rows by exact cosine, best first. In the crops' case
    the rows are int8 with `scale`; the same order as `unit_rows` gives within rounding."""
    count = channel.rows.shape[0]
    wide = channel.wide
    best = np.empty((len(channel.query), wide), dtype=np.int64)
    sims = np.empty((len(channel.query), wide), dtype=np.float32)
    filled = False
    for at in range(0, count, SCAN_BLOCK * 16):
        block = np.asarray(channel.rows[at : at + SCAN_BLOCK * 16], dtype=np.float32)
        norms = (
            1 / scale[at : at + len(block)] if scale is not None else np.linalg.norm(block, axis=1)
        )
        here = (channel.query @ block.T) / norms
        ids = np.argpartition(-here, wide - 1, axis=1)[:, :wide]
        found = np.take_along_axis(here, ids, axis=1)
        ids = ids + at
        if not filled:
            best, sims, filled = ids, found, True
            continue
        joined = np.concatenate([sims, found], axis=1)
        order = np.argpartition(-joined, wide - 1, axis=1)[:, :wide]
        sims = np.take_along_axis(joined, order, axis=1)
        best = np.take_along_axis(np.concatenate([best, ids], axis=1), order, axis=1)
    order = np.argsort(-sims, axis=1)
    return np.take_along_axis(best, order, axis=1)


def recall(found: Ints, exact: Ints, k: int) -> float:
    """Share of the exact top `k` among `found`'s top `k`, over queries."""
    hits = [
        len(set(f[:k].tolist()) & set(e[:k].tolist())) for f, e in zip(found, exact, strict=True)
    ]
    return float(np.mean(hits)) / k


def channel_trial(
    channel: Channel,
    *,
    factories: Sequence[str],
    nprobes: Sequence[int],
    cuts: Sequence[int],
    exact: Ints,
    folder: Path,
) -> list[dict[str, object]]:
    """Each index on this channel: size, build time, and recall and time at each `nprobe`.
    Each search's shortlists are saved for the arms."""
    rows: list[dict[str, object]] = []
    count = channel.rows.shape[0]
    train = unit_rows(np.asarray(channel.rows[training_rows(count, 320_000)]))

    def blocks() -> Iterator[tuple[Ints, Floats]]:
        for at in range(0, count, 1 << 17):
            stop = min(at + (1 << 17), count)
            yield np.arange(at, stop, dtype=np.int64), unit_rows(np.asarray(channel.rows[at:stop]))

    for factory in factories:
        built = build_ivf(factory, train, blocks(), threads=THREADS)
        for nprobe in nprobes:
            start = time.monotonic()
            found = search_ivf(built.index, channel.query, channel.wide, nprobe, THREADS)
            took = time.monotonic() - start
            np.save(folder / shortlist_name(channel.name, factory, nprobe), found.astype(np.int32))
            row: dict[str, object] = {
                "channel": channel.name,
                "factory": factory,
                "nprobe": nprobe,
                "rows": count,
                "bytes": built.bytes_on_disk,
                "bytes_per_row": round(built.bytes_on_disk / count, 1),
                "train_s": round(built.train_s, 1),
                "add_s": round(built.add_s, 1),
                "ms_per_query": round(1000 * took / len(channel.query), 2),
                "threads": THREADS,
            }
            row |= {f"recall@{k}": round(recall(found, exact, k), 4) for k in cuts}
            rows.append(row)
            logger.info("%s", row)
    return rows


def shortlist_name(channel: str, factory: str, nprobe: int) -> str:
    return f"short-{channel}-{factory.replace(',', '_')}-{nprobe}.npy"


# --- crops' whole vectors, only those some arm rescores ------------------------------------------


@dataclass(frozen=True, slots=True)
class WholeJob:
    """One process's share of the reads of `fetch_whole`."""

    settings: Settings
    bucket: str
    path: Path
    width: int
    offset: int
    names: tuple[str, ...]
    runs: tuple[tuple[int, int, int, int], ...]
    """(position in the output, rows, piece, first row in the piece)."""


def read_whole_runs(job: WholeJob) -> int:
    """Run in its own process: one boto3 client and its threads top out at some dozens of
    reads a second, far under what the bucket gives."""
    from botocore.exceptions import BotoCoreError  # noqa: PLC0415

    from miroir.jobs.objects import s3_client  # noqa: PLC0415

    s3 = s3_client(job.settings, READERS + 4)
    out = np.load(job.path, mmap_mode="r+")

    def read(run: tuple[int, int, int, int]) -> None:
        at, count, piece, local = run
        key = f"{BUNDLE}/crops_whole/{job.names[piece]}.npy"
        begin = job.offset + local * job.width
        span = f"bytes={begin}-{begin + count * job.width - 1}"
        for attempt in range(READ_ATTEMPTS):
            try:
                body = s3.get_object(Bucket=job.bucket, Key=key, Range=span)["Body"].read()
                break
            except (BotoCoreError, OSError):
                if attempt == READ_ATTEMPTS - 1:
                    raise
        out[at : at + count] = np.frombuffer(body, dtype=np.int8).reshape(count, job.width)

    list(bounded_map(read, job.runs, workers=READERS))
    out.flush()
    return len(job.runs)


def fetch_whole(
    settings: Settings, s3: S3Client, bucket: str, data: SampleData, picked: Ints
) -> Path:
    """`whole.npy`: the whole vectors of these sample crop rows (ascending), read piece by
    piece from the bucket by `FETCHERS` processes. `whole-rows.npy` holds which rows."""
    folder = trial_dir(settings)
    path = folder / "whole.npy"
    known = folder / "whole-rows.npy"
    if known.exists() and np.array_equal(np.load(known), picked):
        return path
    pieces = json.loads((data.bundle / WHOLE_INDEX_FILE).read_text())
    starts = np.asarray([p["start"] for p in pieces], np.int64)
    names = tuple(p["piece"] for p in pieces)
    width = 8448
    part = path.with_suffix(".part.npy")
    if part.exists() and np.load(part, mmap_mode="r").shape[0] == len(picked):
        held = np.load(part, mmap_mode="r")
        missing = np.asarray(
            [not held[n].any() for n in range(len(picked))], dtype=np.bool_
        )  # a read that never landed left zeros: a crop's vector is never all zero
    else:
        np.lib.format.open_memmap(
            part, mode="w+", dtype=np.int8, shape=(len(picked), width)
        ).flush()
        missing = np.ones(len(picked), dtype=np.bool_)
    offset = matrix_of(s3, bucket, f"{BUNDLE}/crops_whole/{names[0]}.npy")[0].offset
    rows = data.crop_rows[picked]
    which = np.searchsorted(starts, rows, side="right") - 1
    breaks = (np.diff(rows) != 1) | (np.diff(which) != 0) | (np.diff(missing.astype(np.int8)) != 0)
    firsts = np.concatenate([[0], np.flatnonzero(breaks) + 1]).astype(np.int64)
    counts = np.diff(np.concatenate([firsts, [len(rows)]])).astype(np.int64)
    runs = [
        (int(at), int(count), int(which[at]), int(rows[at] - starts[which[at]]))
        for at, count in zip(firsts, counts, strict=True)
        if missing[at]
    ]
    logger.info("%d rows of %d missing, %d reads", int(missing.sum()), len(rows), len(runs))
    start = time.monotonic()
    jobs = [
        WholeJob(settings, bucket, part, width, offset, names, tuple(runs[n :: FETCHERS * 4]))
        for n in range(FETCHERS * 4)
    ]
    done = 0
    for count in process_map(read_whole_runs, jobs, workers=FETCHERS):
        done += count
        logger.info("whole crops: %d of %d reads", done, len(runs))
    part.rename(path)
    np.save(known, picked)
    logger.info(
        "%d whole crops in %d reads, %.0f s", len(rows), len(runs), time.monotonic() - start
    )
    return path


@dataclass(frozen=True, slots=True)
class HeldWhole:
    """The crops' whole vectors the arms rescore, as `CropIndex.whole` reads them."""

    rows: Ints
    """Sample crop rows held, ascending."""
    vectors: NDArray[np.int8]
    scale: Floats
    """Every sample crop's scale."""
    bits: int = 8
    """Bits a number keeps: fewer say what a smaller store of whole crops would score."""

    @property
    def total(self) -> int:
        return len(self.scale)

    def cosines(self, query: Floats, rows: Ints) -> Floats:
        at = np.searchsorted(self.rows, rows)
        if (self.rows[at] != rows).any():
            msg = "a crop to rescore was not fetched"
            raise KeyError(msg)
        block = np.asarray(self.vectors[at], dtype=np.float32)
        if self.bits == 8:
            return ((block @ query) * self.scale[rows]).astype(np.float32)
        return (unit_rows(coarser(block, self.bits)) @ query).astype(np.float32)


def coarser(block: Floats, bits: int) -> Floats:
    """int8 rows as `bits` bits would keep them: the sign alone at 1 bit, else equal steps up
    to each row's largest number."""
    if bits == 1:
        return np.sign(block) + (block == 0)
    levels = 2 ** (bits - 1) - 1
    step = np.abs(block).max(axis=1, keepdims=True) / levels
    step[step == 0] = 1.0
    return np.rint(block / step) * step


# --- arms: the site's ranking on each way of making its shortlists -------------------------------


class HeldPicks:
    """A `CropStore` whose picks were made beforehand: `current` is the query's."""

    def __init__(self) -> None:
        self.current: Ints = np.zeros(0, np.int64)

    def top_crops(self, query: Floats, count: int) -> Ints:  # noqa: ARG002
        return np.sort(self.current[:count])


@dataclass(frozen=True, slots=True)
class Arm:
    """How one search makes its shortlists. A `None` shortlist is today's exact scan."""

    name: str
    a7: NDArray[np.int32] | None = None
    a3: NDArray[np.int32] | None = None
    crops: NDArray[np.int32] | None = None
    """Crop picks, best first; `None` here means crops off."""
    size: int = 177
    """Images on each model's shortlist (`store.SHORTLIST`, in sample terms)."""
    rescore: int = 442
    """Crops rescored whole (`CropRule.rescore`)."""
    crop_size: int = 177
    """Rows that join the shortlist by their crops (`CropRule.shortlist`)."""
    probes: int = 1770
    """Rows of a fixed draw always scored, so min-max scaling spans what today's does."""
    a7_weight: float | None = None
    """Forced model weight, for what dropping a model costs. `None`: the route's."""
    bits: int = 8
    """Bits per number of the whole crops that score the picks (`HeldWhole.bits`)."""


def _top_shown(short: NDArray[np.int32], shown: NDArray[np.bool_], size: int) -> Ints:
    rows = short[shown[short]]
    return rows[:size].astype(np.int64)


def run_arm(
    data: SampleData, asked: Asked, arm: Arm, crops: CropIndex | None
) -> dict[str, list[float]]:
    """Each query through `engine.final_a3` and `ranking.rank_photo`: its right entity's rank
    (0: none in the index) and the routed cosine of the first card."""
    catalog = data.catalog
    count = data.a7.shape[0]
    bucket_of = {b.name: b for b in data.routing.buckets}
    probes = training_rows(count, arm.probes)
    a3_reduced = np.stack([data.projection.apply(q) for q in asked.a3])
    ranks: list[float] = []
    tops: list[float] = []
    picks = None if crops is None else crops.store
    for start in range(0, len(asked.query_ids), BATCH):
        stop = min(start + BATCH, len(asked.query_ids))
        s7 = None if arm.a7 is not None else _cosines(asked.a7[start:stop], data.a7)
        s3 = None if arm.a3 is not None else _cosines(a3_reduced[start:stop], data.a3)
        for j in range(stop - start):
            q = start + j
            shown = np.ones(count, dtype=np.bool_)
            shown[list(asked.hidden[q])] = False
            if arm.a7 is None:
                assert s7 is not None
                a7 = s7[j].copy()
            else:
                a7 = _floored(data.a7, asked.a7[q], _top_shown(arm.a7[q], shown, arm.size), probes)
            if arm.a3 is None:
                assert s3 is not None
                a3 = s3[j].copy()
            else:
                a3 = _listed(data.a3, a3_reduced[q], _top_shown(arm.a3[q], shown, arm.size), probes)
            a7[~shown] = -np.inf
            a3[~shown] = -np.inf
            if isinstance(picks, HeldPicks):
                assert arm.crops is not None
                picks.current = arm.crops[q].astype(np.int64)
            a3 = final_a3(
                data.exact, crops, asked.a3[q], a7, a3, mask=shown, timings={}, size=arm.size
            )
            bucket = bucket_of[asked.buckets[q]]
            weight = bucket.a7_weight if arm.a7_weight is None else arm.a7_weight
            ranked = ranking.rank_photo(
                ranking.entity_max(a7, catalog), ranking.entity_max(a3, catalog), weight
            )
            wanted = [r for r in asked.right[q] if np.isfinite(ranked.e7[r])]
            ranks.append(float(first_rank(ranked.fused, wanted)))
            first = ranking.top_entities(ranked.fused, 1)
            tops.append(ranked.confidence(int(first[0])) >= bucket.cutoff if len(first) else False)
    return {"ranks": ranks, "sure": [float(t) for t in tops]}


def _floored(rows: NDArray[np.float16], query: Floats, short: Ints, probes: Ints) -> Floats:
    """Exact cosines of the shortlisted rows and the probes; every other row at the lowest of
    the shortlist's, so it stays in the ranking below them."""
    exact = np.asarray(rows[short], dtype=np.float32) @ query
    out = np.full(rows.shape[0], float(exact.min()), dtype=np.float32)
    out[probes] = np.minimum(np.asarray(rows[probes], dtype=np.float32) @ query, exact.min())
    out[short] = exact
    return out


def _listed(rows: NDArray[np.float16], query: Floats, short: Ints, probes: Ints) -> Floats:
    """What `store.shortlist_cosines` expects from an index: the shortlist on top in its order,
    the probes with their short cosine, and +inf elsewhere, which `top_rows` skips and the
    cap on off-list rows turns into the lowest exact cosine."""
    out = np.full(rows.shape[0], np.inf, dtype=np.float32)
    out[probes] = np.asarray(rows[probes], dtype=np.float32) @ query
    out[short] = 2.0 - np.arange(len(short), dtype=np.float32) * 1e-5
    return out


def _cosines(queries: Floats, rows: NDArray[np.float16]) -> Floats:
    out = np.empty((len(queries), rows.shape[0]), dtype=np.float32)
    for at in range(0, rows.shape[0], SCAN_BLOCK):
        block = np.asarray(rows[at : at + SCAN_BLOCK], dtype=np.float32)
        out[:, at : at + len(block)] = queries @ block.T
    return out


def score(
    asked: Asked, base: Mapping[str, list[float]], arm: Mapping[str, list[float]]
) -> dict[str, dict[str, float]]:
    """Per set: hit@1, hit@10, what the arm loses against `base`; T8c, the sure share."""
    out: dict[str, dict[str, float]] = {}
    for set_id in SETS:
        at = [i for i, s in enumerate(asked.set_ids) if s == set_id]
        row: dict[str, float] = {"queries": float(len(at))}
        if set_id == "T8c":
            row["sure"] = round(100 * float(np.mean([arm["sure"][i] for i in at])), 1)
            row["sure base"] = round(100 * float(np.mean([base["sure"][i] for i in at])), 1)
            out[set_id] = row
            continue
        mine = [i for i in at if base["ranks"][i] > 0]
        for k in (1, 10):
            row[f"hit@{k}"] = round(100 * float(np.mean([arm["ranks"][i] <= k for i in mine])), 1)
            row[f"hit@{k} base"] = round(
                100 * float(np.mean([base["ranks"][i] <= k for i in mine])), 1
            )
        row["first lost"] = float(sum(base["ranks"][i] == 1 and arm["ranks"][i] != 1 for i in mine))
        row["first gained"] = float(
            sum(base["ranks"][i] != 1 and arm["ranks"][i] == 1 for i in mine)
        )
        row["top 10 lost"] = float(
            sum(base["ranks"][i] <= 10 and arm["ranks"][i] > 10 for i in mine)
        )
        row["top 10 gained"] = float(
            sum(base["ranks"][i] > 10 and arm["ranks"][i] <= 10 for i in mine)
        )
        out[set_id] = row
    return out


# --- the runs ------------------------------------------------------------------------------------

#: Indexes tried per channel, with `nprobe` in `NPROBES`. 1,024 lists on the sample scan the same
#: part of the gallery at a given `nprobe` as 8,192 lists on all of POP at eight times it.
FACTORIES = {
    "a7": ("IVF1024,PQ48", "IVF1024,PQ96"),
    "a3-1024": ("IVF1024,PQ64", "IVF1024,PQ128"),
    "a3-256": ("IVF1024,PQ32", "IVF1024,PQ64"),
    "crops": ("IVF1024,PQ16", "IVF1024,PQ32"),
}
NPROBES = (8, 32, 128)
IMAGE_CUTS = (177, 354, 885, 1770)
CROP_CUTS = (44, 88, 177, 442, 885)


def run_channels(settings: Settings, only: Sequence[str] = ()) -> list[dict[str, object]]:
    """Every index on every channel, against that channel's exact shortlist. Keeps both."""
    data = load_sample(settings)
    asked = read_queries(settings)
    folder = trial_dir(settings) / "shortlists"
    folder.mkdir(exist_ok=True)
    rows: list[dict[str, object]] = []
    for name, channel in channels(data, asked).items():
        if only and name not in only:
            continue
        scale = data.crop_scale if name == "crops" else None
        start = time.monotonic()
        exact = exact_top(channel, scale)
        logger.info("%s exact: %.0f s", name, time.monotonic() - start)
        np.save(folder / f"short-{name}-exact.npy", exact.astype(np.int32))
        cuts = CROP_CUTS if name == "crops" else IMAGE_CUTS
        rows += channel_trial(
            channel,
            factories=FACTORIES[name],
            nprobes=NPROBES,
            cuts=cuts,
            exact=exact,
            folder=folder,
        )
    return rows


def crop_rule(arm: Arm) -> CropRule:
    return CropRule(rescore=arm.rescore, shortlist=arm.crop_size)


def crop_search(data: SampleData, arm: Arm, whole: HeldWhole) -> CropIndex | None:
    """The arm's crops as the site's code reads them; `None` for crops off."""
    if arm.crops is None:
        return None
    with np.load(data.bundle / PROJECTION_FILE, allow_pickle=False) as held:
        mean = np.asarray(held["mean"], np.float32)
        components = np.asarray(held["components"], np.float32)
    return CropIndex(
        rule=crop_rule(arm),
        mean=mean,
        components=components,
        row_file=data.crop_file,
        store=HeldPicks(),
        whole=replace(whole, bits=arm.bits),  # pyright: ignore[reportArgumentType]
    )


def crops_to_fetch(arms: Sequence[Arm]) -> Ints:
    """Every sample crop some arm rescores, ascending."""
    every = [np.unique(a.crops[:, : a.rescore]) for a in arms if a.crops is not None]
    return np.unique(np.concatenate(every)).astype(np.int64)


def shortlist(settings: Settings, channel: str, factory: str, nprobe: int) -> NDArray[np.int32]:
    path = trial_dir(settings) / "shortlists" / shortlist_name(channel, factory, nprobe)
    return np.load(path, mmap_mode="r")


def final_arms(settings: Settings) -> list[Arm]:
    """The arms of the report. Sizes are in sample terms: 177, 354, 885 and 88 rows are 2,000,
    4,000, 10,000 and 1,000 of POP's."""
    exact = np.load(trial_dir(settings) / "shortlists" / "short-crops-exact.npy", mmap_mode="r")
    a7 = shortlist(settings, "a7", "IVF1024,PQ96", 32)
    a3 = shortlist(settings, "a3-256", "IVF1024,PQ64", 32)
    crops = shortlist(settings, "crops", "IVF1024,PQ32", 32)
    small = shortlist(settings, "crops", "IVF1024,PQ16", 32)
    wide7 = shortlist(settings, "a7", "IVF1024,PQ96", 128)
    wide3 = shortlist(settings, "a3-256", "IVF1024,PQ64", 128)
    wide1024 = shortlist(settings, "a3-1024", "IVF1024,PQ128", 128)
    wide_crops = shortlist(settings, "crops", "IVF1024,PQ32", 128)
    flat = np.load(trial_dir(settings) / "shortlists" / "short-a3-256-exact.npy", mmap_mode="r")
    return [
        Arm("exact", crops=exact),
        Arm("exact, crops off"),
        Arm("index, 2000", a7, a3, crops, size=177),
        Arm("index, 4000", a7, a3, crops, size=354),
        Arm("index, 10000", a7, a3, crops, size=885),
        Arm("index, 4000, no probes", a7, a3, crops, size=354, probes=10),
        Arm("index, 10000, crops PQ16", a7, a3, small, size=885),
        Arm("A7 scan, rest index, 4000", None, a3, crops, size=354),
        Arm("index, 10000, 1000 crops rescored", a7, a3, crops, size=885, rescore=88),
        Arm("index, 10000, 10000 crops rescored", a7, a3, crops, size=885, rescore=885),
        Arm("index, 10000, whole crops 4 bits", a7, a3, crops, size=885, bits=4),
        Arm("index, 10000, whole crops 2 bits", a7, a3, crops, size=885, bits=2),
        Arm("index, 10000, whole crops 1 bit", a7, a3, crops, size=885, bits=1),
        Arm("exact, A7 alone", a7_weight=1.0),
        Arm("exact, MegaLoc alone", crops=exact, a7_weight=0.0),
        Arm("only crops by index PQ32", crops=crops),
        Arm("only crops by index, 128 lists", crops=wide_crops),
        Arm("only A3 by index, 4000", None, a3, exact, size=354),
        Arm("only A7 by index, 4000", a7, None, exact, size=354),
        Arm("A7+A3 by index, 4000", a7, a3, exact, size=354),
        Arm("final, 256 axes, 4000", wide7, wide3, wide_crops, size=354),
        Arm("final, 256 axes, 10000", wide7, wide3, wide_crops, size=885),
        Arm("final, 1024 axes, 10000", wide7, wide1024, wide_crops, size=885),
        Arm("A7 scan, A3 256 scan, crops index, 4000", None, flat, wide_crops, size=354),
        Arm("A7 scan, A3 1024 index, crops index, 10000", None, wide1024, wide_crops, size=885),
        Arm("A7 scan, A3 256 index, crops index, 10000", None, wide3, wide_crops, size=885),
    ]


def run_arms(settings: Settings) -> dict[str, object]:
    """Every arm against the first, with whole crops fetched once."""
    from miroir.jobs.objects import Bucket, bucket_name, s3_client  # noqa: PLC0415

    data = load_sample(settings)
    asked = read_queries(settings)
    arms = final_arms(settings)
    wanted = crops_to_fetch(arms)
    known = trial_dir(settings) / "whole-rows.npy"
    if known.exists() and np.isin(wanted, np.load(known)).all():
        wanted = np.load(known)
    path = fetch_whole(
        settings,
        s3_client(settings, READERS + 4),
        bucket_name(settings, Bucket.INDEX),
        data,
        wanted,
    )
    whole = HeldWhole(wanted, np.load(path, mmap_mode="r"), data.whole_scale)
    base: dict[str, list[float]] = {}
    out: dict[str, object] = {}
    for arm in arms:
        start = time.monotonic()
        ranks = run_arm(data, asked, arm, crop_search(data, arm, whole))
        base = base or ranks
        out[arm.name] = score(asked, base, ranks)
        logger.info("%s: %.0f s, %s", arm.name, time.monotonic() - start, out[arm.name])
    return out


# --- crops at full scale: all 19.4M short vectors are on the Mac ---------------------------------

FULL_INDEXES = ("IVF8192,PQ32", "IVF8192,PQ16")
FULL_NPROBES = (32, 64, 128, 256, 512, 1024)
FULL_RESCORE = 5000
#: Queries of the sets too big to take whole.
FULL_SPOT_CHECK = 60


def full_crop_trial(settings: Settings) -> dict[str, object]:
    """Both crop indexes over every crop of POP against the exact 128-axis pick: size, build
    time, recall, and how often an answer's crop that the exact pick holds stays picked."""
    bundle = settings.scaleway_dir / BUNDLE / BUNDLE
    asked = read_queries(settings)
    coords = read_numpy_crops(bundle, mmap=True)
    count = coords.coords.shape[0]
    sets = np.asarray(asked.set_ids)
    rng = np.random.default_rng(SEED)
    picked = np.sort(
        np.concatenate(
            [np.flatnonzero(sets == s) for s in ("PARTS", "T3", "VET")]
            + [
                rng.choice(np.flatnonzero(sets == s), FULL_SPOT_CHECK, replace=False)
                for s in ("T2", "T2b", "T5")
            ]
        )
    )
    with np.load(bundle / PROJECTION_FILE, allow_pickle=False) as held:
        mean = np.asarray(held["mean"], np.float32)
        components = np.asarray(held["components"], np.float32)
    query = unit_rows((asked.a3[picked] - mean) @ components.T)
    exact = exact_top(Channel("crops", query, coords.coords, FULL_RESCORE), coords.scale)
    rows = np.load(trial_dir(settings) / "rows.npy")
    files = np.load(bundle / ROW_FILE)
    catalog = read_catalog(trial_dir(settings) / "sample" / CATALOG_FILE)
    answers = [
        {
            int(files[rows[int(r)]])
            for e in asked.right[q]
            for r in catalog.entity_image_rows(e)
            if files[rows[int(r)]] >= 0
        }
        for q in picked
    ]
    held_by_exact = [{int(r) // 9 for r in e} & a for e, a in zip(exact, answers, strict=True)]

    def blocks() -> Iterator[tuple[Ints, Floats]]:
        for at in range(0, count, 1 << 20):
            stop = min(at + (1 << 20), count)
            ids = np.arange(at, stop, dtype=np.int64)
            yield ids, unit_rows(np.ascontiguousarray(coords.coords[at:stop]))

    out: list[dict[str, object]] = []
    for factory in FULL_INDEXES:
        lists = int(factory.split(",")[0].removeprefix("IVF"))
        tried = training_rows(count, lists * 32)
        train = unit_rows(np.ascontiguousarray(coords.coords[tried]))
        built = build_ivf(factory, train, blocks(), threads=THREADS, niter=8)
        for nprobe in FULL_NPROBES:
            start = time.monotonic()
            found = search_ivf(built.index, query, FULL_RESCORE, nprobe, THREADS)
            took = time.monotonic() - start
            kept = [
                bool({int(r) // 9 for r in f} & a)
                for f, a, e in zip(found, answers, held_by_exact, strict=True)
                if e
            ]
            out.append(
                {
                    "factory": factory,
                    "nprobe": nprobe,
                    "bytes": built.bytes_on_disk,
                    "train_s": round(built.train_s),
                    "add_s": round(built.add_s),
                    "ms_per_query": round(1000 * took / len(query), 2),
                    "recall@50": round(recall(found, exact, 50), 4),
                    "recall@5000": round(recall(found, exact, FULL_RESCORE), 4),
                    "answers_held": len(kept),
                    "answers_kept": round(float(np.mean(kept)), 4),
                }
            )
            logger.info("%s", out[-1])
        del built
    return {"rows": count, "queries": len(picked), "indexes": out}


def run_trial(settings: Settings) -> Path:
    """Every step, each skipping what is on disk; returns the result file."""
    from miroir.jobs.objects import Bucket, bucket_name, s3_client  # noqa: PLC0415

    folder = trial_dir(settings)
    if not (folder / "rows.npy").exists():
        build_sample(settings)
    fetch_sample(settings, s3_client(settings, READERS + 4), bucket_name(settings, Bucket.INDEX))
    if not (folder / "queries.json").exists():
        build_queries(settings, load_sample(settings))
    channels_found = run_channels(settings)
    path = eval_result_path("R3", "SL", "cpu-index")
    path.write_text(
        json.dumps(
            {
                "channels": channels_found,
                "arms": run_arms(settings),
                "crops_at_full_scale": full_crop_trial(settings),
            },
            indent=1,
        )
        + "\n"
    )
    return path
