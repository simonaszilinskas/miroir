"""A bundle served without a GPU: the site's search over a small one, old form beside it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from miroir.web import vector_index as vi
from miroir.web.bundle import add_form
from miroir.web.crops import COORDS_FILE, CropRule, write_rule
from miroir.web.engine import (
    A3_FILE,
    A7_FILE,
    Engine,
    Projection,
    SearchRequest,
    final_a3,
    load_indexed_parts,
    photo_vectors,
    prepare_photo,
)
from miroir.web.routing import PhotoType
from miroir.web.store import (
    read_a7_scan,
    read_disk_exact,
    read_exact,
    write_a7_scan,
    write_exact,
)
from miroir.web.toolsearch import SearchKind, ToolFilters, ToolQuery, ToolSearch
from tests import web_helpers as h


def _built(tmp_path: Path) -> tuple[Engine, Engine]:
    """(an engine over the new form, an engine over stored vectors in the old form), both on
    the helpers' catalog: `h.engine`'s six rows."""
    old, encoders = h.engine()
    matrix = encoders.matrix
    write_a7_scan(tmp_path, matrix)
    write_exact(tmp_path, matrix)
    ids = np.arange(len(matrix), dtype=np.int64)
    index = vi.build_ivf("IVF1,Flat", matrix, [(ids, matrix)], threads=1)
    vi.write_index(index, tmp_path / vi.A3_INDEX_FILE)
    vi.write_form(tmp_path, vi.BundleForm(1, 0, 3, 0))
    projection = Projection(np.zeros(8, np.float32), np.eye(8, dtype=np.float32))
    old.exact = read_exact(tmp_path)
    old.projection = projection
    form = vi.read_form(tmp_path)
    assert form is not None
    gallery, exact, shortlists = load_indexed_parts(tmp_path, form)
    new = Engine(
        catalog=old.catalog, routing=old.routing, guess=old.guess, encoders=encoders,
        gallery=gallery, projection=projection, exact=exact, shortlists=shortlists,
    )  # fmt: skip
    return new, old


def test_new_form_finds_what_the_old_form_finds(tmp_path: Path) -> None:
    new, old = _built(tmp_path)
    photo = h.photo(10)
    first = new.search(SearchRequest(image=photo)).cards[0].entity_id
    assert first == old.search(SearchRequest(image=photo)).cards[0].entity_id


def test_stored_cosines_need_no_megaloc_gallery(tmp_path: Path) -> None:
    new, old = _built(tmp_path)
    a7, a3 = new.stored_cosines(2)
    a7_old, a3_old = old.stored_cosines(2)
    assert a7 == pytest.approx(a7_old, abs=0.02)
    assert np.isfinite(a3).all()
    assert int(np.argmax(a3)) == int(np.argmax(a3_old)) == 2


def test_a_narrowed_search_scores_the_images_a_filter_leaves(tmp_path: Path) -> None:
    new, _ = _built(tmp_path)
    mask = np.zeros(6, dtype=bool)
    mask[[4, 5]] = True
    vectors = photo_vectors(new.encoders, h.photo(10))
    cosines = new.vector_cosines(*vectors, 0.0, np.ones(6, dtype=bool), {})
    narrowed = new.narrowed(cosines, mask)
    assert not np.isfinite(narrowed.a3[:4]).any()
    assert np.isfinite(narrowed.a3[4:]).all()
    assert new.exact is not None
    exact = new.exact.cosines(vectors[1] / np.linalg.norm(vectors[1]), np.array([4, 5]))
    assert narrowed.a3[4:] == pytest.approx(exact)


def test_narrowing_is_nothing_in_the_old_form(tmp_path: Path) -> None:
    _, old = _built(tmp_path)
    vectors = photo_vectors(old.encoders, h.photo(10))
    cosines = old.vector_cosines(*vectors, 0.0, np.ones(6, dtype=bool), {})
    assert old.narrowed(cosines, np.zeros(6, dtype=bool)) is cosines


def test_disk_store_goes_through_final_a3(tmp_path: Path) -> None:
    new, _ = _built(tmp_path)
    assert isinstance(new.exact, type(read_disk_exact(tmp_path)))
    query = new.gallery.a7_row(1)
    query = (query / np.linalg.norm(query)).astype(np.float32)
    assert new.shortlists is not None
    listed = new.shortlists.listed(query, np.ones(6, dtype=bool))
    out = final_a3(
        new.exact, None, query, np.zeros(6, np.float32), listed,
        mask=np.ones(6, dtype=bool), timings={}, size=3,
    )  # fmt: skip
    assert np.isfinite(out).all()
    assert int(np.argmax(out)) == 1


def test_tool_search_with_a_hard_filter_keeps_megaloc_scores(tmp_path: Path) -> None:
    new, _ = _built(tmp_path)
    tools = ToolSearch(new)
    near = new.catalog.entity_ids[int(new.catalog.image_entity[5])]
    wanted = tools.engine.catalog.entity_records(new.catalog.entity_row[near])[0].collection
    query = ToolQuery(
        SearchKind.IMAGE,
        image=h.photo(10),
        filters=ToolFilters(collections=(wanted,), hard=True),
    )
    scope = tools.scope(query)
    assert scope is not None
    assert not scope.all()
    hits = tools.run(query).hits
    assert hits
    assert all(
        wanted
        in {r.collection for r in new.catalog.entity_records(new.catalog.entity_row[e.entity_id])}
        for e in hits
    )


def test_tool_search_needs_no_scope_in_the_old_form(tmp_path: Path) -> None:
    _, old = _built(tmp_path)
    assert ToolSearch(old).scope(ToolQuery(SearchKind.IMAGE, image=h.photo(10))) is None


def _small_bundle(folder: Path) -> np.ndarray:
    matrix = h.unit_rows(60, 8, seed=2)
    np.save(folder / A7_FILE, matrix.astype(np.float16))
    np.save(folder / A3_FILE, matrix.astype(np.float16))
    return matrix


def test_add_form_needs_no_crops_and_answers_as_the_scan_does(tmp_path: Path) -> None:
    matrix = _small_bundle(tmp_path)
    form = add_form(tmp_path, threads=1, a3_code="Flat", shortlist=4)
    assert form == vi.BundleForm(images_nprobe=1, crops_nprobe=0, shortlist=4, crops=0)
    index = vi.read_index(tmp_path / vi.A3_INDEX_FILE)
    assert vi.search_rows(index, matrix[11], 1, 1)[0] == 11
    assert read_a7_scan(tmp_path).a7(matrix[11]).argmax() == 11


def test_add_form_indexes_the_short_crops(tmp_path: Path) -> None:
    _small_bundle(tmp_path)
    coords = (h.unit_rows(90, 8, seed=3) * 127).astype(np.int8)
    np.save(tmp_path / COORDS_FILE, coords)
    write_rule(tmp_path, CropRule())
    form = add_form(tmp_path, threads=1, a3_code="Flat", crops_code="Flat")
    assert form.crops == 90
    index = vi.read_index(tmp_path / vi.CROPS_INDEX_FILE)
    query = (coords[5] / np.linalg.norm(coords[5])).astype(np.float32)
    assert vi.search_rows(index, query, 1, 1)[0] == 5


def test_the_indexed_form_skips_megaloc_and_ranks_the_same(tmp_path: Path) -> None:
    new, _ = _built(tmp_path)
    assert new.routing.choose(PhotoType.BUILDING, 0.0).a7_weight == 1.0
    for shade in (10, 90):
        skipped = new.search(SearchRequest(image=h.photo(shade)))
        vectors = photo_vectors(new.encoders, prepare_photo(h.photo(shade)))
        both = new.search(SearchRequest(image=h.photo(shade), vectors=vectors))
        assert skipped.bucket == "building"
        assert skipped.cards == both.cards
        assert skipped.confidence == both.confidence
