"""Tables from the ministry's POP dump: mongodump archives in a zip, never extracted.

`iter_base` streams one base and keeps only the fields the mappers read, so internal fields
(`CONTACT`, `POP_COMMENTAIRES`, `POP_INCIDENT`...) never leave the zip. `build_dump` writes
new tables that hold every `pop-all` record, kept as it is so that vectors stay valid: only
`publishable` changes, read from the dump, and files the dump adds come after its own.
Records of a base in the dump that the dump lacks stay, closed. New records go through the same
mappers. Mémoire goes first: Mérimée, Palissy and Autor rights hang on its records.

The zip stays read-only and private: the tables and the reports hold counts and mapped fields.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportAttributeAccessIssue=false

from __future__ import annotations

import gzip
import io
import json
import logging
import struct
import unicodedata
import zipfile
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import fields, replace
from enum import StrEnum
from pathlib import Path
from typing import cast
from urllib.parse import unquote

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from miroir.config import POP_ASSET_HOST, Settings
from miroir.records.images import copy_key, is_web_link
from miroir.records.mappers import FieldMap, RawRecord, dump_field_maps, map_record
from miroir.records.model import Collection, Image, Record
from miroir.records.store import RecordsWriter, read_tables, records_from_tables

logger = logging.getLogger(__name__)

ARCHIVE_MAGIC = bytes.fromhex("6de29981")
TERMINATOR = 0xFFFFFFFF
#: Dump file name of each base, in build order.
DUMP_ORDER = (
    (Collection.MEMOIRE, "memoire"),
    (Collection.JOCONDE, "joconde"),
    (Collection.MERIMEE, "merimee"),
    (Collection.PALISSY, "palissy"),
    (Collection.ROSE_VALLAND, "mnr"),
    (Collection.AUTOR, "autor"),
)
#: Bases whose records hang their photos on Mémoire through the `MEMOIRE` list.
MEMOIRE_LISTS = frozenset({"merimee", "palissy", "autor"})
BATCH_RECORDS = 20_000
#: Beyond the mappers' fields: the id, the rights, what entity ids read, the image mark.
_ALSO_KEPT = frozenset({"REF", "DIFF", "DIFFU", "LBASE", "CONTIENT_IMAGE", "IMG"})


def kept_fields() -> frozenset[str]:
    """Every field read from the dump: nothing else leaves the zip."""
    kept = set(_ALSO_KEPT)
    for fmap in dump_field_maps(frozenset()).values():
        for item in fields(fmap):
            value: object = getattr(fmap, item.name)
            if item.name == "images":
                kept.add(cast("str", value))
            elif isinstance(value, tuple) and item.name != "publishable":
                kept.update(cast("tuple[str, ...]", value))
    return frozenset(kept)


# --- reading the archives ------------------------------------------------------------------


def _walk(doc: bytes) -> Iterator[tuple[bytes, int, int, int]]:
    """The top level of a BSON document: (key, type, value start, value end)."""
    i, end = 4, len(doc) - 1
    while i < end:
        kind = doc[i]
        i += 1
        j = doc.index(0, i)
        key = doc[i:j]
        i = j + 1
        start = i
        if kind in {1, 9, 17, 18}:
            i += 8
        elif kind == 2:
            i += 4 + struct.unpack_from("<i", doc, i)[0]
        elif kind in {3, 4}:
            i += struct.unpack_from("<i", doc, i)[0]
        elif kind == 5:
            i += 5 + struct.unpack_from("<i", doc, i)[0]
        elif kind == 7:
            i += 12
        elif kind == 8:
            i += 1
        elif kind == 16:
            i += 4
        elif kind == 19:
            i += 16
        elif kind != 10:
            msg = f"BSON type {kind}"
            raise ValueError(msg)
        yield key, kind, start, i


def _text(doc: bytes, start: int) -> str:
    size = struct.unpack_from("<i", doc, start)[0]
    return doc[start + 4 : start + 3 + size].decode("utf-8", "replace")


def _strings(doc: bytes) -> list[str]:
    return [_text(doc, start) for _, kind, start, _ in _walk(doc) if kind == 2]


def _memoire_links(doc: bytes) -> list[str]:
    """The `url` of each entry of a `MEMOIRE` list, but those marked for deletion."""
    links: list[str] = []
    for _, kind, start, end in _walk(doc):
        if kind != 3:
            continue
        entry = doc[start:end]
        url, gone = "", False
        for key, inner, value, _ in _walk(entry):
            if key == b"url" and inner == 2:
                url = _text(entry, value)
            elif key == b"toBeDeleted" and inner == 8:
                gone = entry[value] == 1
        if url and not gone:
            links.append(url)
    return links


def _project(doc: bytes, base: str, keep: frozenset[bytes]) -> RawRecord:
    """A document with the kept fields only. Anything but text or a list of text is dropped,
    so a rights field of another type reads as missing and closes the record."""
    raw: dict[str, object] = {}
    linked: list[str] = []
    for key, kind, start, end in _walk(doc):
        if key == b"MEMOIRE" and kind == 4 and base in MEMOIRE_LISTS:
            linked = _memoire_links(doc[start:end])
        elif key in keep:
            if kind == 2:
                raw[key.decode()] = _text(doc, start)
            elif kind == 4:
                raw[key.decode()] = _strings(doc[start:end])
    if base in MEMOIRE_LISTS:
        own = raw.get("IMG", [])
        raw["IMG"] = [*(own if isinstance(own, list) else [own]), *linked]
    return raw


def _documents(stream: io.BufferedIOBase) -> Iterator[bytes]:
    """The data documents of one archive: after the first terminator, each block starts with
    a namespace header."""
    if stream.read(4) != ARCHIVE_MAGIC:
        msg = "not a mongodump archive"
        raise ValueError(msg)
    prelude, metadata, header = True, True, False
    while True:
        head = stream.read(4)
        if len(head) < 4:
            return
        size = struct.unpack("<I", head)[0]
        if size == TERMINATOR:
            metadata, header = False, True
            continue
        doc = head + stream.read(size - 4)
        if prelude:
            prelude = False
        elif header:
            header = False
        elif not metadata:
            yield doc


def iter_base(dump: Path, base: str) -> Iterator[RawRecord]:
    """Every record of one base, streamed from the zip with only `kept_fields`."""
    keep = frozenset(field.encode() for field in kept_fields())
    with (
        zipfile.ZipFile(dump) as archive,
        archive.open(f"{base}.archive.gz") as raw,
        gzip.open(raw) as unpacked,
    ):
        stream = io.BufferedReader(cast("io.RawIOBase", unpacked), 1 << 20)
        for doc in _documents(stream):
            yield _project(doc, base, keep)


# --- what is one file ----------------------------------------------------------------------


def file_key(url: str) -> str:
    """One name for a file, whatever the encoding, letter case or Unicode form. A file on the
    POP bucket has no host."""
    path = unicodedata.normalize("NFC", unquote(url.removeprefix(f"{POP_ASSET_HOST}/")))
    return path.casefold()


def asset_path(url: str) -> str:
    """The export path behind a stored URL."""
    return unquote(url.removeprefix(f"{POP_ASSET_HOST}/"))


# --- merging with the records we hold ------------------------------------------------------


class Held:
    """The `pop-all` tables, in memory, by ref."""

    def __init__(self, records_path: Path, images_path: Path) -> None:
        self.records, self.images = read_tables(records_path, images_path)
        refs = cast("list[str]", self.records.column("ref").to_pylist())
        self.record_row = {ref: row for row, ref in enumerate(refs)}
        self.image_rows: dict[str, list[int]] = {}
        image_refs = cast("list[str]", self.images.column("ref").to_pylist())
        for row, ref in enumerate(image_refs):
            self.image_rows.setdefault(ref, []).append(row)

    def pick(self, refs: list[str]) -> dict[str, Record]:
        found = [r for r in refs if r in self.record_row]
        records = self.records.take(pa.array([self.record_row[r] for r in found], pa.int64()))
        rows = [row for ref in found for row in self.image_rows.get(ref, [])]
        images = self.images.take(pa.array(rows, pa.int64()))
        return {r.ref: r for r in records_from_tables(records, images)}


def _with_held_paths(raw: RawRecord, fmap: FieldMap, held: Record) -> RawRecord:
    """The record's list with the files we hold first, so that rights see them too."""
    value = raw.get(fmap.images, [])
    listed = cast("list[str]", value) if isinstance(value, list) else [cast("str", value)]
    return {**raw, fmap.images: [*(asset_path(i.url) for i in held.images), *listed]}


def _same_file(image: Image, keys: set[str], names: set[str], *, copies: bool) -> bool:
    key = file_key(image.url)
    if key in keys:
        return True
    return (copies or is_web_link(image.url)) and copy_key(key) in names


def merge(held: Record, fresh: Record) -> Record:
    """`held` as it is, with `fresh`'s rights and the files it adds after its own."""
    copies = held.collection is Collection.JOCONDE
    images = list(held.images)
    keys = {file_key(i.url) for i in images}
    names = {copy_key(key) for key in keys}
    for image in fresh.images:
        if image.image_id in {i.image_id for i in images}:
            continue
        if _same_file(image, keys, names, copies=copies):
            continue
        key = file_key(image.url)
        keys.add(key)
        names.add(copy_key(key))
        position = len(images)
        images.append(replace(image, entity_id=held.entity_id, position=position, is_cover=False))
    return replace(held, publishable=fresh.publishable, images=tuple(images))


# --- why a record is closed ----------------------------------------------------------------


class Closed(StrEnum):
    """Why a record may not be shown beyond the login. The site reads it from the bundle."""

    FORBIDDEN = "forbidden"
    """Mémoire "reproduction interdite"."""
    RESERVED = "reserved"
    """Mémoire "tous droits réservés"."""
    PERMISSION = "permission"
    """Mémoire: reproduction needs the rights holder's permission."""
    NO_DIFFUSION = "no_diffusion"
    """Joconde `DIFFU` "non"."""
    UNKNOWN = "unknown"
    """No rights field, or another value; or Palissy, Mérimée, Autor with a closed photo."""


def closed_reason(raw: RawRecord) -> Closed:
    """Why a closed record is closed, from what the dump says of its rights."""
    diff = raw.get("DIFF")
    if isinstance(diff, str):
        text = diff.casefold()
        if "interdite" in text:
            return Closed.FORBIDDEN
        if "réservés" in text:
            return Closed.RESERVED
        if "autorisation" in text:
            return Closed.PERMISSION
    if raw.get("DIFFU") == "non":
        return Closed.NO_DIFFUSION
    return Closed.UNKNOWN


# --- the build -----------------------------------------------------------------------------


def _drop_web_copies(record: Record) -> Record:
    """A web link to a file the record also has on the POP bucket is the same photo."""
    names = {copy_key(file_key(i.url)) for i in record.images if not is_web_link(i.url)}
    kept = [
        i for i in record.images if not is_web_link(i.url) or copy_key(file_key(i.url)) not in names
    ]
    if len(kept) == len(record.images):
        return record
    images = [replace(i, position=n) for n, i in enumerate(kept)]
    if not any(i.is_cover for i in images):
        images[0] = replace(images[0], is_cover=True)
    return replace(record, images=tuple(images))


def _flush(  # noqa: PLR0917 (one call site)
    batch: list[RawRecord],
    collection: Collection,
    fmap: FieldMap,
    held: Held,
    seen: set[str],
    writer: RecordsWriter,
    counts: Counter[str],
    memoire_open: set[str],
    bucket_files: Mapping[str, list[str]],
    closed: list[tuple[str, str]],
) -> None:
    refs = [str(raw.get("REF", "")) for raw in batch]
    olds = held.pick(refs)
    out: list[Record] = []
    for line, ref in zip(batch, refs, strict=True):
        counts["read"] += 1
        if not ref:
            counts["no_ref"] += 1
            continue
        if ref in seen:
            counts["ref_seen_before"] += 1
            continue
        seen.add(ref)
        old = olds.get(ref)
        raw = line
        if ref in bucket_files:
            raw = {**line, "IMG": bucket_files[ref]}
            counts["found_in_the_bucket"] += 1
        result = map_record(collection, _with_held_paths(raw, fmap, old) if old else raw, fmap)
        for skip in result.image_skips:
            counts[f"skip_image:{skip}"] += 1
        if result.record is None:
            seen.discard(ref)  # a held record then stays, closed
            counts["no_usable_image"] += 1
            continue
        record = _drop_web_copies(result.record)
        if collection is Collection.MEMOIRE and record.publishable:
            memoire_open.add(ref)
        final = merge(old, record) if old else record
        counts["held" if old else "new"] += 1
        counts["images_added"] += len(final.images) - (len(old.images) if old else 0)
        counts["publishable"] += final.publishable
        if old is not None and old.publishable != final.publishable:
            counts["rights_opened" if final.publishable else "rights_closed"] += 1
        out.append(final)
        if not final.publishable:
            closed.append((ref, closed_reason(raw).value))
    writer.write(out)


def _keep_the_rest(
    held: Held, seen: set[str], writer: RecordsWriter, bases: set[str]
) -> dict[str, int]:
    """Held records the dump did not map: kept with their files, closed if their base is in it."""
    refs = held.records.column("ref")
    mask = pc.invert(pc.is_in(refs, value_set=pa.array(sorted(seen), pa.string())))
    records = held.records.filter(mask)
    image_mask = pc.is_in(
        held.images.column("ref"), value_set=records.column("ref").combine_chunks()
    )
    images = held.images.filter(image_mask)
    collections = records.column("collection")
    in_dump = pc.is_in(collections, value_set=pa.array(sorted(bases), pa.string()))
    closed = pc.and_(records.column("publishable"), pc.invert(in_dump))
    index = records.schema.get_field_index("publishable")
    field = records.schema.field(index)
    records = records.set_column(index, field, closed)
    writer.write_tables(records, images)
    names = cast("list[str]", collections.to_pylist())
    return dict(Counter(names))


def build_dump(
    settings: Settings,
    dump: Path,
    records_path: Path,
    images_path: Path,
    bucket_files: Mapping[str, list[str]] | None = None,
) -> dict[str, object]:
    """Write the dump tables from the zip and the `pop-all` tables; returns the counts.
    `bucket_files` gives, by ref, files found in POP's bucket for records with no address."""
    listed = bucket_files or {}
    closed: list[tuple[str, str]] = []
    held = Held(records_path, images_path)
    logger.info("held: %d records, %d image rows", held.records.num_rows, held.images.num_rows)
    with zipfile.ZipFile(dump) as archive:
        present = {name.split(".")[0] for name in archive.namelist()}
    seen: set[str] = set()
    memoire_open: set[str] = set()
    report: dict[str, object] = {}
    fmaps = dump_field_maps(frozenset())
    with RecordsWriter(settings.dump_records_parquet, settings.dump_images_parquet) as writer:
        for collection, base in DUMP_ORDER:
            if base not in present:
                logger.warning("%s is not in the zip", base)
                continue
            if collection is not Collection.MEMOIRE:
                fmaps = dump_field_maps(frozenset(memoire_open))
            counts: Counter[str] = Counter()
            batch: list[RawRecord] = []
            for raw in iter_base(dump, base):
                batch.append(raw)
                if len(batch) >= BATCH_RECORDS:
                    _flush(
                        batch,
                        collection,
                        fmaps[collection],
                        held,
                        seen,
                        writer,
                        counts,
                        memoire_open,
                        listed,
                        closed,
                    )
                    batch = []
                    logger.info("%s: %d read", base, counts["read"])
            _flush(
                batch,
                collection,
                fmaps[collection],
                held,
                seen,
                writer,
                counts,
                memoire_open,
                listed,
                closed,
            )
            report[base] = dict(sorted(counts.items()))
            logger.info("%s: %s", base, report[base])
        bases = {c.value for c, base in DUMP_ORDER if base in present}
        report["kept_without_the_dump"] = _keep_the_rest(held, seen, writer, bases)
    refs, reasons = zip(*closed, strict=True) if closed else ((), ())
    table = pa.table({"ref": pa.array(refs, pa.string()), "rights": pa.array(reasons, pa.string())})
    pq.write_table(table, settings.dump_rights_parquet)
    report["closed"] = dict(Counter(reasons))
    report["not_in_the_zip"] = ["enluminures", *(b for _, b in DUMP_ORDER if b not in present)]
    path = settings.dump_dir / "report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
