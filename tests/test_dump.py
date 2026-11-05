"""The ministry's POP dump: streamed from the zip, only mapper fields kept, rights fail closed."""

from __future__ import annotations

import gzip
import struct
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from miroir.config import POP_ASSET_HOST, Settings
from miroir.records.dump import build_dump, file_key, iter_base, kept_fields
from miroir.records.images import asset_url, make_image_id
from miroir.records.model import Collection, Image, ImageType, Record
from miroir.records.store import read_records, write_records
from tests.helpers import FIXTURE_EXPORTS

BaseDocs = dict[str, list[dict[str, object]]]


def bson(doc: dict[str, object]) -> bytes:
    body = b""
    for key, value in doc.items():
        name = key.encode() + b"\0"
        if isinstance(value, str):
            text = value.encode() + b"\0"
            body += b"\x02" + name + struct.pack("<i", len(text)) + text
        elif isinstance(value, bool):
            body += b"\x08" + name + (b"\x01" if value else b"\0")
        elif isinstance(value, int):
            body += b"\x10" + name + struct.pack("<i", value)
        elif isinstance(value, dict):
            body += b"\x03" + name + bson(value)
        elif isinstance(value, list):
            items = {str(k): v for k, v in enumerate(value)}
            body += b"\x04" + name + bson(items)
    return struct.pack("<i", len(body) + 5) + body + b"\0"


def archive(base: str, docs: list[dict[str, object]]) -> bytes:
    end = b"\xff\xff\xff\xff"
    head = bson({"db": "popcorn", "collection": base})
    parts = [bytes.fromhex("6de29981"), bson({"version": "0.1"}), bson({"metadata": "{}"}), end]
    parts += [head, *(bson(d) for d in docs), end]
    return gzip.compress(b"".join(parts))


def write_zip(path: Path, bases: BaseDocs) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for base, docs in bases.items():
            z.writestr(f"{base}.archive.gz", archive(base, docs))
    return path


def memoire(ref: str, **extra: object) -> dict[str, object]:
    return {
        "REF": ref,
        "CONTIENT_IMAGE": "oui",
        "IMG": f"memoire/{ref}/{ref.lower()}_p.jpg",
        "DIFF": "",
        "LEG": "une légende",
        "LBASE": [],
        "CONTACT": "someone@example.fr",
        "POP_COMMENTAIRES": ["internal"],
        "POP_INCIDENT": "internal",
        **extra,
    }


def joconde(ref: str, links: list[str], diffu: object = "") -> dict[str, object]:
    return {"REF": ref, "CONTIENT_IMAGE": "oui", "IMG": links, "DIFFU": diffu, "TITR": "Un titre"}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", exports_dir=FIXTURE_EXPORTS)


def old_tables(settings: Settings, records: list[Record]) -> tuple[Path, Path]:
    folder = settings.data_root / "old"
    paths = folder / "records.parquet", folder / "images.parquet"
    write_records(records, *paths)
    return paths


def old_record(ref: str, collection: Collection, key: str, *, open_: bool = True) -> Record:
    image = Image(
        image_id=make_image_id(ref, key),
        ref=ref,
        entity_id="E" + ref,
        collection=collection,
        url=asset_url(key),
        image_type=ImageType.MAIN,
        position=0,
        is_cover=True,
    )
    return Record(
        ref=ref,
        collection=collection,
        entity_id="E" + ref,
        title="ancien titre",
        description="",
        denomination=(),
        domain=(),
        authors=(),
        period=(),
        region=None,
        departement=None,
        commune=None,
        publishable=open_,
        pop_url=f"https://pop.culture.gouv.fr/notice/x/{ref}",
        linked_refs=(),
        images=(image,),
    )


def build(
    settings: Settings, tmp_path: Path, bases: BaseDocs, old: list[Record] | None = None
) -> dict[str, Record]:
    dump = write_zip(tmp_path / "dump.zip", bases)
    paths = old_tables(settings, old or [])
    build_dump(settings, dump, *paths)
    found = read_records(settings.dump_records_parquet, settings.dump_images_parquet)
    return {r.ref: r for r in found}


def test_the_stream_keeps_only_the_fields_mappers_read(tmp_path: Path) -> None:
    dump = write_zip(tmp_path / "dump.zip", {"memoire": [memoire("AP1")]})
    raw = next(iter_base(dump, "memoire"))
    assert raw["REF"] == "AP1"
    assert raw["LEG"] == "une légende"
    assert not {"CONTACT", "POP_COMMENTAIRES", "POP_INCIDENT"} & set(raw)
    assert not {"CONTACT", "POP_COMMENTAIRES", "POP_INCIDENT", "COPY", "ADRS"} & kept_fields()


def test_the_zip_stays_as_it_was(settings: Settings, tmp_path: Path) -> None:
    path = write_zip(tmp_path / "dump.zip", {"memoire": [memoire("AP1")]})
    before = path.read_bytes()
    build_dump(settings, path, *old_tables(settings, []))
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == ["dump.zip"]


def test_palissy_photos_come_from_the_memoire_list(settings: Settings, tmp_path: Path) -> None:
    linked = [{"ref": "AP1", "url": "memoire/AP1/ap1_p.jpg", "copy": "x", "name": "y"}]
    gone = {"ref": "AP2", "url": "memoire/AP2/ap2_p.jpg", "toBeDeleted": True}
    palissy = {
        "REF": "PM1",
        "CONTIENT_IMAGE": "oui",
        "IMG": [],
        "TITR": "Calice",
        "MEMOIRE": [*linked, gone, {"ref": "", "url": ""}],
    }
    found = build(settings, tmp_path, {"memoire": [memoire("AP1")], "palissy": [palissy]})
    assert [i.url for i in found["PM1"].images] == [asset_url("memoire/AP1/ap1_p.jpg")]
    assert found["PM1"].publishable


def test_palissy_closes_when_a_photo_is_closed_or_on_a_web_address(
    settings: Settings, tmp_path: Path
) -> None:
    closed = memoire("AP2", DIFF="reproduction soumise à autorisation")
    www2 = "http://www2.culture.gouv.fr/Wave/image/x/y.jpg"
    photo = {"ref": "AP1", "url": "memoire/AP1/ap1_p.jpg"}
    shut = {"ref": "AP2", "url": "memoire/AP2/ap2_p.jpg"}
    docs = [
        {"REF": "PM2", "CONTIENT_IMAGE": "oui", "IMG": [], "MEMOIRE": [photo, shut]},
        {"REF": "PM3", "CONTIENT_IMAGE": "oui", "IMG": [www2], "MEMOIRE": [photo]},
    ]
    found = build(settings, tmp_path, {"memoire": [memoire("AP1"), closed], "palissy": docs})
    assert not found["AP2"].publishable
    assert not found["PM2"].publishable
    assert not found["PM3"].publishable
    assert len(found["PM3"].images) == 2


def test_joconde_rights_come_from_diffu_and_fail_closed(settings: Settings, tmp_path: Path) -> None:
    link = "joconde/{}/a.jpg"
    docs = [
        joconde("J1", [link.format("J1")], ""),
        joconde("J2", [link.format("J2")], "oui"),
        joconde("J3", [link.format("J3")], "non"),
        {"REF": "J4", "CONTIENT_IMAGE": "oui", "IMG": [link.format("J4")]},
        joconde("J5", [link.format("J5")], 3),
    ]
    found = build(settings, tmp_path, {"joconde": docs})
    assert {r: found[r].publishable for r in found} == {
        "J1": True,
        "J2": True,
        "J3": False,
        "J4": False,
        "J5": False,
    }


def test_web_links_stay_whole(settings: Settings, tmp_path: Path) -> None:
    url = "https://apicollections.parismusees.paris.fr/sites/default/files/a b.jpg"
    found = build(settings, tmp_path, {"joconde": [joconde("J1", [url])]})
    assert found["J1"].images[0].url == url.replace(" ", "%20")


def test_a_record_marked_without_image_stays_when_it_lists_one(
    settings: Settings, tmp_path: Path
) -> None:
    # The mark is wrong for such records: POP's pages show their photos.
    marked = memoire("AP1", CONTIENT_IMAGE="non")
    empty: dict[str, object] = {"REF": "AP2", "CONTIENT_IMAGE": "non", "DIFF": ""}
    found = build(settings, tmp_path, {"memoire": [marked, empty]})
    assert set(found) == {"AP1"}


def test_files_listed_from_the_bucket_join_a_record_with_no_address(
    settings: Settings, tmp_path: Path
) -> None:
    doc = {"REF": "PM9", "CONTIENT_IMAGE": "oui", "TITR": "Croix", "IMG": [], "MEMOIRE": []}
    dump = write_zip(tmp_path / "dump.zip", {"palissy": [doc]})
    build_dump(
        settings, dump, *old_tables(settings, []), bucket_files={"PM9": ["palissy/PM9/a.jpg"]}
    )
    record = read_records(settings.dump_records_parquet, settings.dump_images_parquet)[0]
    assert [i.url for i in record.images] == [asset_url("palissy/PM9/a.jpg")]
    assert not record.publishable  # its own bucket file has no rights source


def test_existing_ids_and_text_stay_and_new_files_are_added(
    settings: Settings, tmp_path: Path
) -> None:
    key = "palissy/PM1/own.jpg"
    old = old_record("PM1", Collection.PALISSY, key)
    doc = {
        "REF": "PM1",
        "CONTIENT_IMAGE": "oui",
        "TITR": "nouveau titre",
        "IMG": ["http://www2.culture.gouv.fr/Wave/image/x/own.jpg"],
        "MEMOIRE": [{"ref": "AP1", "url": "memoire/AP1/ap1_p.jpg"}],
    }
    found = build(settings, tmp_path, {"memoire": [memoire("AP1")], "palissy": [doc]}, [old])
    record = found["PM1"]
    assert record.title == "ancien titre"
    assert record.images[0] == old.images[0]
    assert [i.url for i in record.images[1:]] == [asset_url("memoire/AP1/ap1_p.jpg")]
    assert record.images[1].position == 1
    assert not record.images[1].is_cover
    assert record.images[1].entity_id == old.entity_id
    assert not record.publishable  # its own bucket file has no rights source


def test_a_joconde_copy_of_a_stored_file_adds_nothing(settings: Settings, tmp_path: Path) -> None:
    old = old_record("J1", Collection.JOCONDE, "joconde/J1/0001074.jpg", open_=False)
    doc = joconde("J1", ["joconde/J1/M500145_0001074_P.JPG"])
    record = build(settings, tmp_path, {"joconde": [doc]}, [old])["J1"]
    assert [i.image_id for i in record.images] == [old.images[0].image_id]
    assert record.publishable  # DIFFU now known


def test_records_the_dump_lacks_stay_and_close_if_their_base_is_in_it(
    settings: Settings, tmp_path: Path
) -> None:
    old = [
        old_record("AP9", Collection.MEMOIRE, "memoire/AP9/a.jpg"),
        old_record("M1", Collection.MUSEO, "museo/M1/a.jpg"),
    ]
    found = build(settings, tmp_path, {"memoire": [memoire("AP1")]}, old)
    assert found["AP9"].images == old[0].images
    assert not found["AP9"].publishable  # unknown now, so closed
    assert found["M1"].publishable  # museo is not in the zip
    assert "AP1" in found


def test_autor_records_become_records(settings: Settings, tmp_path: Path) -> None:
    doc = {
        "REF": "AR1",
        "CONTIENT_IMAGE": "oui",
        "NOMPRENOM": "Viollet-le-Duc Eugène",
        "BIO": "architecte",
        "ADRS": "une adresse",
        "MEMOIRE": [{"ref": "AP1", "url": "memoire/AP1/ap1_p.jpg"}],
    }
    found = build(settings, tmp_path, {"memoire": [memoire("AP1")], "autor": [doc]})
    assert found["AR1"].collection is Collection.AUTOR
    assert found["AR1"].title == "Viollet-le-Duc Eugène"
    assert found["AR1"].pop_url.endswith("/autor/AR1")
    assert found["AR1"].publishable


def test_tables_hold_no_internal_text(settings: Settings, tmp_path: Path) -> None:
    build(settings, tmp_path, {"memoire": [memoire("AP1")]})
    text = str(pq.read_table(settings.dump_records_parquet).to_pylist())
    assert "someone@example.fr" not in text
    assert "internal" not in text


def test_file_key_ignores_host_encoding_case_and_form() -> None:
    one = f"{POP_ASSET_HOST}/memoire/AP1/caf%C3%A9_P.JPG"
    two = "memoire/AP1/café_p.jpg"
    assert file_key(one) == file_key(f"{POP_ASSET_HOST}/{two}")
    assert file_key("http://www2.culture.gouv.fr/a.jpg") != file_key(f"{POP_ASSET_HOST}/a.jpg")


def test_closed_rights_are_kept_apart_for_the_site(settings: Settings, tmp_path: Path) -> None:
    docs = [
        memoire("AP1"),
        memoire("AP2", DIFF="reproduction interdite"),
        memoire("AP3", DIFF="Tous droits réservés"),
        memoire("AP4", DIFF="reproduction soumise à autorisation du titulaire des droits"),
    ]
    jocondes = [joconde("J1", ["joconde/J1/a.jpg"], "non"), joconde("J2", ["joconde/J2/a.jpg"])]
    no_field = {"REF": "J3", "CONTIENT_IMAGE": "oui", "IMG": ["joconde/J3/a.jpg"]}
    build(settings, tmp_path, {"memoire": docs, "joconde": [*jocondes, no_field]})
    rows = pq.read_table(settings.dump_rights_parquet).to_pylist()
    assert {r["ref"]: r["rights"] for r in rows} == {
        "AP2": "forbidden",
        "AP3": "reserved",
        "AP4": "permission",
        "J1": "no_diffusion",
        "J3": "unknown",
    }
