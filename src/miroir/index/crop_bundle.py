"""The `pop-all-crops` bundle: `pop-all` with the crop vectors of every stored file.

Built on the Mac, which only moves numbers (no model):

1. `copy_bundle` copies every object of `pop-all` to the new prefix inside the index bucket
   (a server-side copy: nothing comes down).
2. `write_crop_files` reads the coordinate pieces of the crop job (`miroir.jobs.crop_embed`,
   already downloaded), keeps the first `dims` PCA axes of each crop, renormalised, in int8
   with one scale per crop, and writes the files `miroir.web.crops` reads, image row by image
   row of `pop-all`; they go up beside the copied files.
3. `copy_whole` copies the job's whole-vector pieces into the bundle, bucket to bucket.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from miroir.config import Settings
from miroir.jobs.objects import Stored, listing, part_bytes
from miroir.parallel import bounded_map
from miroir.web.crops import (
    COORDS_FILE,
    PROJECTION_FILE,
    ROW_FILE,
    RULE_FILE,
    SCALE_FILE,
    WHOLE_DIR,
    WHOLE_INDEX_FILE,
    WHOLE_SCALE_FILE,
    CropRule,
    write_rule,
    write_whole_index,
)
from miroir.web.store import quantize_rows

if TYPE_CHECKING:
    from types_boto3_s3 import S3Client

logger = logging.getLogger(__name__)

SOURCE = "pop-all"
NAME = "pop-all-crops"
FULL_CROPS = "pop-full-crops"
#: PCA axes per crop to pick crops with, as `pop-all-crops` (`miroir scw crop-bundle`).
FULL_CROP_DIMS = 128


def copy_bundle(
    s3: S3Client, bucket: str, source: str, target: str, *, leave: Sequence[str] = ()
) -> int:
    """Copy `source/*` to `target/*` inside the bucket (those already there at the same size
    are kept), in parts sized so a 19 GB file stays within Scaleway's 1,000 (`part_bytes`).
    Names starting with one of `leave` stay behind. Returns how many were copied."""
    from boto3.s3.transfer import TransferConfig  # noqa: PLC0415 (the scaleway extra)

    there = {s.key: s.size for s in listing(s3, bucket, f"{target}/")}
    todo = [
        s
        for s in listing(s3, bucket, f"{source}/")
        if there.get(f"{target}/{s.key.removeprefix(f'{source}/')}") != s.size
        and not s.key.removeprefix(f"{source}/").startswith(tuple(leave))
    ]

    def copy(item: Stored) -> None:
        name = item.key.removeprefix(f"{source}/")
        config = TransferConfig(multipart_chunksize=part_bytes(item.size))
        s3.copy({"Bucket": bucket, "Key": item.key}, bucket, f"{target}/{name}", Config=config)

    list(bounded_map(copy, todo, workers=8))
    logger.info("copied %d of %s to %s", len(todo), source, target)
    return len(todo)


def piece_paths(folder: Path) -> list[Path]:
    return sorted((folder / "pieces").glob("*.npz"))


def write_crop_files(
    pieces: Sequence[Path],
    out: Path,
    *,
    index_ids: Sequence[str],
    file_of: Mapping[str, str],
    projection: Path,
    dims: int,
    rule: CropRule,
) -> dict[str, int]:
    """Write the crop files of `miroir.web.crops` into `out`, all but the whole vectors
    (`copy_whole` puts those in the bucket). Returns counts."""
    out.mkdir(parents=True, exist_ok=True)
    counts: list[int] = []
    for path in pieces:
        with np.load(path, allow_pickle=False) as data:
            counts.append(len(data["files"]) * rule.per_file)
            if len(data["files"]) and int(data["per_file"]) != rule.per_file:
                msg = (
                    f"{path}: {int(data['per_file'])} crops per file, the rule says {rule.per_file}"
                )
                raise ValueError(msg)
    total = sum(counts)
    coords = np.lib.format.open_memmap(
        out / COORDS_FILE, mode="w+", dtype=np.int8, shape=(total, dims)
    )
    scale = np.empty(total, dtype=np.float32)
    whole_scale = np.empty(total, dtype=np.float32)
    file_row: dict[str, int] = {}
    failed = 0
    at = 0
    for path, count in zip(pieces, counts, strict=True):
        with np.load(path, allow_pickle=False) as data:
            files = [str(f) for f in data["files"].tolist()]
            failed += len(data["failed"])
            if count:
                short = np.asarray(data["coords"][:, :dims], dtype=np.float32)
                short /= np.linalg.norm(short, axis=1, keepdims=True)
                q, s = quantize_rows(short)
                coords[at : at + count] = q
                scale[at : at + count] = s
                whole_scale[at : at + count] = data["whole_scale"]
        for k, f in enumerate(files):
            file_row[f] = at // rule.per_file + k
        at += count
    coords.flush()
    del coords
    np.save(out / SCALE_FILE, scale)
    np.save(out / WHOLE_SCALE_FILE, whole_scale)
    write_whole_index(out, [p.stem for p in pieces], counts)
    row_file = np.fromiter(
        (file_row.get(file_of.get(i, ""), -1) for i in index_ids), np.int32, len(index_ids)
    )
    np.save(out / ROW_FILE, row_file)
    with np.load(projection, allow_pickle=False) as data:
        np.savez(
            out / PROJECTION_FILE,
            mean=np.asarray(data["mean"], np.float32),
            components=np.asarray(data["components"], np.float32)[:dims],
        )
    write_rule(out, rule)
    facts = {
        "crop_files": len(file_row),
        "crops": total,
        "failed_files": failed,
        "rows": len(index_ids),
        "rows_with_crops": int((row_file >= 0).sum()),
    }
    (out / "crops-facts.json").write_text(json.dumps(facts, indent=1) + "\n")
    logger.info("crop files: %s", facts)
    return facts


def copy_whole(s3: S3Client, bucket: str, job: str, index_bucket: str, target: str) -> int:
    """Copy the crop job's whole-vector pieces into the bundle (`crops_whole/`), bucket to
    bucket: nothing comes down."""
    from miroir.jobs.crop_embed import PREFIX  # noqa: PLC0415

    source = f"{PREFIX}/{job}/whole/"
    there = {s.key: s.size for s in listing(s3, index_bucket, f"{target}/{WHOLE_DIR}/")}
    todo = [
        s
        for s in listing(s3, bucket, source)
        if there.get(f"{target}/{WHOLE_DIR}/{s.key.removeprefix(source)}") != s.size
    ]

    def copy(key: str) -> None:
        name = key.removeprefix(source)
        s3.copy({"Bucket": bucket, "Key": key}, index_bucket, f"{target}/{WHOLE_DIR}/{name}")

    list(bounded_map(copy, [s.key for s in todo], workers=16))
    logger.info("copied %d whole-vector pieces into %s", len(todo), target)
    return len(todo)


def crop_file_paths(folder: Path) -> list[Path]:
    names = (
        COORDS_FILE, SCALE_FILE, ROW_FILE, PROJECTION_FILE, WHOLE_INDEX_FILE, WHOLE_SCALE_FILE,
        RULE_FILE, "crops-facts.json",
    )  # fmt: skip
    return [folder / n for n in names]


def build_crop_bundle(settings: Settings, *, dims: int, rule: CropRule) -> dict[str, int]:
    """Build `NAME` in the index bucket: `SOURCE` copied there, plus the crop files made from
    the crop run's pieces (downloaded to the Scaleway folder first). Returns the crop files'
    facts. No model."""
    from miroir.jobs.crop_embed import FULL_NAME  # noqa: PLC0415
    from miroir.jobs.crop_slice import IMAGE_FILES, slice_dir  # noqa: PLC0415

    ids = (slice_dir(settings) / "ids.txt").read_text(encoding="utf-8").split()
    return _crop_bundle(
        settings,
        source=SOURCE,
        name=NAME,
        jobs=(FULL_NAME,),
        ids=ids,
        files=settings.scaleway_dir / IMAGE_FILES,
        dims=dims,
        rule=rule,
    )


def full_rule(settings: Settings) -> CropRule:
    """The rule `pop-all-crops` serves with: `pop-full-crops` keeps it."""
    import tempfile  # noqa: PLC0415

    from miroir.jobs.objects import Bucket, bucket_name, s3_client  # noqa: PLC0415
    from miroir.web.crops import read_rule  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as tmp:
        s3_client(settings).download_file(
            bucket_name(settings, Bucket.INDEX), f"{NAME}/{RULE_FILE}", f"{tmp}/{RULE_FILE}"
        )
        return read_rule(Path(tmp))


def build_full_crops(settings: Settings) -> dict[str, int]:
    """`pop-full-crops`, on the machine that built `pop-full`: the Mac has no room for the
    coordinates. Uses the two crop runs' pieces with the rule of `pop-all-crops`."""
    from miroir.index.pop_all import IMAGE_FILES, POP_FULL  # noqa: PLC0415
    from miroir.jobs.crop_embed import DUMP_NAME, FULL_NAME  # noqa: PLC0415
    from miroir.jobs.objects import Bucket, bucket_name, s3_client  # noqa: PLC0415

    s3 = s3_client(settings)
    index = bucket_name(settings, Bucket.INDEX)
    ids_body = s3.get_object(Bucket=index, Key=f"{POP_FULL.name}/ids.txt")["Body"].read()
    files = settings.data_root / IMAGE_FILES
    if not files.exists():  # a rerun that skipped the bundle read no inputs
        files.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(index, f"{POP_FULL.inputs}/{IMAGE_FILES}", str(files))
    return _crop_bundle(
        settings,
        source=POP_FULL.name,
        name=FULL_CROPS,
        jobs=(FULL_NAME, DUMP_NAME),
        ids=ids_body.decode().split(),
        files=files,
        dims=FULL_CROP_DIMS,
        rule=full_rule(settings),
    )


def _crop_bundle(
    settings: Settings,
    *,
    source: str,
    name: str,
    jobs: Sequence[str],
    ids: Sequence[str],
    files: Path,
    dims: int,
    rule: CropRule,
) -> dict[str, int]:
    import pyarrow.parquet as pq  # noqa: PLC0415

    from miroir.jobs.crop_embed import crops_dir, fetch_job  # noqa: PLC0415
    from miroir.jobs.objects import Bucket, bucket_name, s3_client, upload_files  # noqa: PLC0415

    s3 = s3_client(settings)
    index = bucket_name(settings, Bucket.INDEX)
    pieces: list[Path] = []
    for job in jobs:
        fetch_job(settings, s3, job)
        pieces += piece_paths(crops_dir(settings, job))
    table = pq.read_table(files, columns=["image_id", "file_id"])  # pyright: ignore[reportUnknownMemberType]
    columns = table.to_pydict()
    file_of = dict(zip(columns["image_id"], columns["file_id"], strict=True))
    out = settings.scaleway_dir / name / name
    facts = write_crop_files(
        pieces,
        out,
        index_ids=ids,
        file_of=file_of,
        projection=crops_dir(settings, jobs[0]) / "projection.npz",
        dims=dims,
        rule=rule,
    )
    copied = copy_bundle(s3, index, source, name)
    for job in jobs:
        copy_whole(s3, bucket_name(settings, Bucket.IMAGES), job, index, name)
    upload_files(s3, index, out.parent, crop_file_paths(out))
    logger.info("%s: %d file(s) of %s copied, crop files sent", name, copied, source)
    return facts
