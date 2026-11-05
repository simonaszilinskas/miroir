"""What the dump tables still need from the web: one list of files per kind of host.

`build_lists` gives every image row of the dump tables its file. A row keeps the file the
`pop-all` run gave it; a row with the same file (`file_key`) shares it; a `www2` link to a
photo the POP bucket holds under the same name shares that one. Files not in the bucket go
to `lists/<group>.parquet` in `Settings.dump_dir`, `image-files.parquet` holds every row.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportAttributeAccessIssue=false

from __future__ import annotations

import csv
import io
import json
import logging
import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast
from urllib.parse import unquote, urlsplit

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from miroir.config import POP_ASSET_HOST, Settings
from miroir.index.pop_all import A7_OPTION
from miroir.jobs.bulk import DUMP_VECTORS_ROOT, FULL_PREFIX, failures_key
from miroir.jobs.objects import Bucket, bucket_name, listing, s3_client
from miroir.parallel import bounded_map
from miroir.records.dump import file_key
from miroir.records.model import Record
from miroir.records.store import RecordsWriter, read_tables, records_from_tables

logger = logging.getLogger(__name__)

GROUPS = ("pop", "www2", "parismusees", "other")
#: Every file with a vector after the first run, for the second pass to skip.
SECOND_SKIP_KEY = "lists/embedded-2.txt"


def host_group(url: str) -> str:
    if url.startswith(f"{POP_ASSET_HOST}/"):
        return "pop"
    host = urlsplit(url).hostname or ""
    if host == "www2.culture.gouv.fr":
        return "www2"
    return "parismusees" if host.endswith("parismusees.paris.fr") else "other"


def _photo_name(url: str) -> str:
    """A Mémoire photo's file name, its size mark (`_p`, `_v`) left out."""
    stem = unquote(url).rsplit("/", 1)[-1].rsplit(".", 1)[0].casefold()
    return stem.removesuffix("_p").removesuffix("_v")


def list_key(group: str) -> str:
    return f"lists/dump-{group}.parquet"


def _strings(table: pa.Table, name: str) -> list[str]:
    return cast("list[str]", table.column(name).to_pylist())


def build_lists(  # noqa: PLR0915 (one pass over the rows)
    settings: Settings, held: Path, stored: frozenset[str] | set[str]
) -> dict[str, object]:
    """Write the lists and `image-files.parquet`; returns the counts by base and host."""
    table = pq.read_table(settings.dump_images_parquet, columns=["image_id", "url", "collection"])
    ids, urls, collections = (_strings(table, n) for n in ("image_id", "url", "collection"))
    del table
    old = pq.read_table(held, columns=["image_id", "file_id", "url"])
    file_of: dict[str, str] = dict(
        zip(_strings(old, "image_id"), _strings(old, "file_id"), strict=True)
    )
    by_key: dict[str, str] = {}
    for file_id, url in zip(_strings(old, "file_id"), _strings(old, "url"), strict=True):
        by_key.setdefault(file_key(url), file_id)
    del old
    by_name: dict[str, str] = {}
    pop_prefix = f"{POP_ASSET_HOST}/memoire/"
    groups = [host_group(u) for u in urls]
    files: list[str] = [""] * len(ids)
    www2_as_pop = 0
    # POP rows first, so that a web link meets the names of every POP file.
    for row in sorted(range(len(ids)), key=lambda r: groups[r] != "pop"):
        image_id, url = ids[row], urls[row]
        key = file_key(url)
        found = file_of.get(image_id) or by_key.get(key)
        if found is None and groups[row] == "www2":
            found = by_name.get(_photo_name(url))
            www2_as_pop += found is not None
        file_id = found or image_id
        files[row] = file_id
        by_key.setdefault(key, file_id)
        if url.startswith(pop_prefix):
            by_name.setdefault(_photo_name(url), file_id)
    del by_name, by_key, file_of
    settings.dump_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"image_id": ids, "file_id": files, "url": urls, "collection": collections}),
        settings.dump_dir / "image-files.parquet",
    )
    done: set[str] = set()
    todo: dict[str, dict[str, list[str]]] = {
        g: {"image_id": [], "url": [], "collection": []} for g in GROUPS
    }
    needed: Counter[tuple[str, str]] = Counter()
    have: Counter[tuple[str, str]] = Counter()
    # The row that names the file gives its URL and base.
    named = {f for i, f in zip(ids, files, strict=True) if i == f}
    for row, file_id in enumerate(files):
        if file_id in done or (file_id in named and ids[row] != file_id):
            continue
        done.add(file_id)
        where = (collections[row], groups[row])
        if file_id in stored:
            have[where] += 1
            continue
        needed[where] += 1
        group = todo[groups[row]]
        group["image_id"].append(file_id)
        group["url"].append(urls[row])
        group["collection"].append(collections[row])
    folder = settings.dump_dir / "lists"
    folder.mkdir(exist_ok=True)
    for name, rows in todo.items():
        path = folder / f"{name}.parquet"
        path.unlink(missing_ok=True)
        if rows["image_id"]:
            pq.write_table(pa.table(rows), path)
    report: dict[str, object] = {
        "files": len(done),
        "stored": sum(have.values()),
        "to_fetch": sum(needed.values()),
        "www2_links_to_a_pop_file": www2_as_pop,
        "to_fetch_by_base_and_host": {f"{b} {h}": n for (b, h), n in sorted(needed.items())},
        "stored_by_base_and_host": {f"{b} {h}": n for (b, h), n in sorted(have.items())},
    }
    (settings.dump_dir / "lists-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


#: Why a file is no photo for good: a rerun gets the same (POP refused every 403 twice, hours
#: apart). Anything else may be retried.
FINAL_FAILURES = frozenset({"not_an_image", "unreadable", "missing", "http_403"})
_REF_PREFIX = re.compile(r"[A-Za-z]*")


def read_failures(settings: Settings, jobs: Sequence[tuple[str, int]]) -> dict[str, str]:
    """File id to reason, from every shard of `(job, shards)`."""
    s3 = s3_client(settings)
    bucket = bucket_name(settings, Bucket.IMAGES)
    failed: dict[str, str] = {}
    for job, shards in jobs:
        for shard in range(shards):
            body = s3.get_object(Bucket=bucket, Key=failures_key(job, shard))["Body"].read()
            for line in body.decode().splitlines():
                row = json.loads(line)
                failed[str(row["image_id"])] = str(row["reason"])
    return failed


def remove_failed(settings: Settings, failed: Mapping[str, str]) -> dict[str, object]:
    """Take the rows of files that are no photo out of the tables, and list them in
    `failed-photos.csv`. Records keep their other photos; one with none left goes. Ids stay."""
    final = {f: why for f, why in failed.items() if why in FINAL_FAILURES}
    paths = settings.dump_records_parquet, settings.dump_images_parquet
    records, images = read_tables(*paths)
    files_path = settings.dump_dir / "image-files.parquet"
    files = pq.read_table(files_path)
    broken = pc.is_in(files.column("file_id"), value_set=pa.array(sorted(final), pa.string()))
    gone = images.filter(broken)
    refs = sorted(set(_strings(gone, "ref")))
    touched = pa.array(refs, pa.string())
    by_prefix: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    with (settings.dump_dir / "failed-photos.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["ref", "collection", "reason", "url"])
        file_of = dict(zip(_strings(files, "image_id"), _strings(files, "file_id"), strict=True))
        for row in gone.select(["image_id", "ref", "collection", "url"]).to_pylist():
            why = final[file_of[str(row["image_id"])]]
            writer.writerow([row["ref"], row["collection"], why, row["url"]])
            match = _REF_PREFIX.match(str(row["ref"]))
            by_prefix[match.group(0) if match else ""] += 1
            reasons[why] += 1
    in_touched = pc.is_in(records.column("ref"), value_set=touched)
    rows_touched = pc.is_in(images.column("ref"), value_set=touched)
    before = records_from_tables(records.filter(in_touched), images.filter(rows_touched))
    dropped = set(_strings(gone, "image_id"))
    kept: list[Record] = []
    for record in before:
        left = [i for i in record.images if i.image_id not in dropped]
        if not left:
            continue
        if not any(i.is_cover for i in left):
            left[0] = replace(left[0], is_cover=True)
        kept.append(replace(record, images=tuple(left)))
    with RecordsWriter(*paths) as out_tables:
        out_tables.write_tables(
            records.filter(pc.invert(in_touched)),
            images.filter(pc.invert(rows_touched)),
        )
        out_tables.write(kept)
    pq.write_table(files.filter(pc.invert(broken)), files_path)
    report: dict[str, object] = {
        "rows_removed": gone.num_rows,
        "records_removed": len(before) - len(kept),
        "by_reason": dict(reasons.most_common()),
        "by_prefix": dict(by_prefix.most_common()),
    }
    (settings.dump_dir / "failed-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def files_left(
    *, stored: Collection[str], embedded: Collection[str], in_pieces: Collection[str]
) -> list[str]:
    """Stored files with no vector yet: pieces are written once, so a file stored after its
    piece was written is in neither list."""
    done = set(embedded) | set(in_pieces)
    return sorted(f for f in stored if f not in done)


def piece_ids(settings: Settings, root: str, option_id: str) -> set[str]:
    """The file ids of every piece of one model under `root`."""
    s3 = s3_client(settings)
    bucket = bucket_name(settings, Bucket.IMAGES)

    def ids_of(key: str) -> list[str]:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        with np.load(io.BytesIO(body), allow_pickle=False) as data:
            return [str(i) for i in data["ids"].tolist()]

    keys = [item.key for item in listing(s3, bucket, f"{root}/{option_id}/")]
    return {i for ids in bounded_map(ids_of, keys, workers=16) for i in ids}


def stored_files(settings: Settings) -> set[str]:
    s3 = s3_client(settings)
    bucket = bucket_name(settings, Bucket.IMAGES)
    return {Path(item.key).stem for item in listing(s3, bucket, f"{FULL_PREFIX}/")}


def write_second_pass(settings: Settings, before: Path) -> int:
    """Send the list the second embedding pass skips (`SECOND_SKIP_KEY`): every file with a
    vector. Returns how many files are left to embed, and writes the first run's own files
    to `new-files.txt`, for the crop run."""
    embedded = set(before.read_text(encoding="utf-8").split())
    in_pieces = piece_ids(settings, DUMP_VECTORS_ROOT, A7_OPTION)
    left = files_left(stored=stored_files(settings), embedded=embedded, in_pieces=in_pieces)
    body = "".join(f"{i}\n" for i in sorted(embedded | in_pieces)).encode()
    s3_client(settings).put_object(
        Bucket=bucket_name(settings, Bucket.IMAGES), Key=SECOND_SKIP_KEY, Body=body
    )
    new = sorted(in_pieces | set(left))
    (settings.dump_dir / "new-files.txt").write_text("".join(f"{i}\n" for i in new), "utf-8")
    return len(left)


def upload_lists(settings: Settings) -> list[str]:
    """Send the lists to the images bucket; the tables stay on the Mac."""
    s3 = s3_client(settings)
    bucket = bucket_name(settings, Bucket.IMAGES)
    sent: list[str] = []
    for group in GROUPS:
        path = settings.dump_dir / "lists" / f"{group}.parquet"
        if path.exists():
            s3.upload_file(str(path), bucket, list_key(group))
            sent.append(list_key(group))
    return sent
