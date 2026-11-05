"""What the dump tables still need from the web: one list of files per kind of host.

`build_lists` gives every image row of the dump tables its file. A row keeps the file the
`pop-all` run gave it; a row with the same file (`file_key`) shares it; a `www2` link to a
photo the POP bucket holds under the same name shares that one. Files not in the bucket go
to `lists/<group>.parquet` in `Settings.dump_dir`, `image-files.parquet` holds every row.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import cast
from urllib.parse import unquote, urlsplit

import pyarrow as pa
import pyarrow.parquet as pq

from miroir.config import POP_ASSET_HOST, Settings
from miroir.jobs.objects import Bucket, bucket_name, s3_client
from miroir.records.dump import file_key

logger = logging.getLogger(__name__)

GROUPS = ("pop", "www2", "parismusees", "other")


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
    table = pq.read_table(  # pyright: ignore[reportUnknownMemberType]
        settings.dump_images_parquet, columns=["image_id", "url", "collection"]
    )
    ids, urls, collections = (_strings(table, n) for n in ("image_id", "url", "collection"))
    del table
    old = pq.read_table(held, columns=["image_id", "file_id", "url"])  # pyright: ignore[reportUnknownMemberType]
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
    pq.write_table(  # pyright: ignore[reportUnknownMemberType]
        pa.table({"image_id": ids, "file_id": files, "url": urls, "collection": collections}),  # pyright: ignore[reportUnknownMemberType]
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
            pq.write_table(pa.table(rows), path)  # pyright: ignore[reportUnknownMemberType]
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
