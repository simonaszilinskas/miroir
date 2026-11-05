"""Why a closed record is closed, as the site says it."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from miroir.web.app import Fact, entity_page
from miroir.web.engine import SearchRequest
from miroir.web.publishable import Publishable, write_publishable
from miroir.web.rights import RIGHTS_FILE, RIGHTS_LABELS, Rights, read_rights
from tests import web_helpers as h


def _rights() -> Rights:
    return Rights({"R1": "forbidden", "R2": "made-up"}, Publishable(("open", "other")))


def test_each_reason_has_its_words() -> None:
    assert set(RIGHTS_LABELS) == {"forbidden", "reserved", "permission", "no_diffusion", "unknown"}


def test_a_listed_record_gives_its_reason_and_an_unknown_value_says_unknown() -> None:
    assert _rights().label("R1", ()) == RIGHTS_LABELS["forbidden"]
    assert _rights().label("R2", ()) == RIGHTS_LABELS["unknown"]


def test_a_closed_record_missing_from_the_file_counts_as_unknown() -> None:
    assert _rights().label("R3", ("shut",)) == RIGHTS_LABELS["unknown"]


def test_an_open_record_says_nothing() -> None:
    assert _rights().label("R4", ("open",)) is None
    assert _rights().label("R4", ()) is None


def test_a_bundle_without_the_file_has_no_rights(tmp_path: Path) -> None:
    assert read_rights(tmp_path) is None


def test_read_rights_takes_the_file_and_the_publishable_list(tmp_path: Path) -> None:
    table = pa.table({"ref": ["R1"], "rights": ["reserved"]})
    pq.write_table(table, tmp_path / RIGHTS_FILE)
    write_publishable(tmp_path / "publishable.txt.gz", ["open"])
    rights = read_rights(tmp_path)
    assert rights is not None
    assert rights.label("R1", ()) == RIGHTS_LABELS["reserved"]
    assert rights.label("R9", ("open",)) is None


def test_a_card_says_why_its_record_is_closed() -> None:
    engine, _ = h.engine()
    refs = {i.ref for i in engine.catalog.images if i.ref}
    engine.rights = Rights(dict.fromkeys(refs, "permission"), Publishable(()))
    card = engine.search(h_request()).cards[0]
    assert card.rights == RIGHTS_LABELS["permission"]


def test_without_rights_a_card_says_nothing() -> None:
    engine, _ = h.engine()
    assert engine.search(h_request()).cards[0].rights is None


def test_a_record_page_says_why_it_is_closed() -> None:
    engine, _ = h.engine()
    entity = engine.catalog.entity_ids[int(engine.catalog.image_entity[0])]
    ref = engine.catalog.entity_records(engine.catalog.entity_row[entity])[0].ref
    page = entity_page(engine.catalog, entity, Rights({ref: "reserved"}, Publishable(())))
    assert page is not None
    assert Fact("Droits", RIGHTS_LABELS["reserved"]) in page.facts


def test_an_open_record_page_shows_no_rights_line() -> None:
    engine, _ = h.engine()
    entity = engine.catalog.entity_ids[int(engine.catalog.image_entity[0])]
    ids = [i.image_id for i in engine.catalog.images]
    page = entity_page(engine.catalog, entity, Rights({}, Publishable(ids)))
    assert page is not None
    assert all(f.label != "Droits" for f in page.facts)


def h_request() -> SearchRequest:
    return SearchRequest(image=h.photo(10))
