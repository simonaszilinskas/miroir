"""MegaLoc for all of POP: int8 rows in memory, a shortlist, exact cosines on it."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from miroir.eval.scoring import first_rank
from miroir.eval.vectors import Route, RunInfo, write_vectors
from miroir.web import store as store_module
from miroir.web.bundle import IDS_FILE, MANIFEST_FILE, write_shortlist_store
from miroir.web.catalog import Catalog
from miroir.web.engine import A3_FILE, A7_FILE, SearchRequest, check_bundle, read_projection
from miroir.web.store import (
    ExactStore,
    quantize_rows,
    read_a7_scan,
    read_disk_exact,
    read_exact,
    shortlist,
    shortlist_cosines,
    write_a7_scan,
    write_exact,
)
from tests import web_helpers as h

INFO = RunInfo(
    option="A3",
    model="gmberton/MegaLoc",
    resolution=322,
    pooling="salad",
    gallery="g",
    created=date(2026, 10, 13),
    cost_usd=0.0,
    wall_time_s=0.0,
    route=Route.HOSTED,
)


def test_int8_rows_keep_cosines_within_a_hundredth() -> None:
    x = h.unit_rows(50, 300)
    rows, scale = quantize_rows(x)
    store = ExactStore(rows=rows, scale=scale)
    query = x[7]
    exact = store.cosines(query, np.arange(50, dtype=np.int64))
    assert np.abs(exact - x @ query).max() < 0.01
    assert int(np.argmax(exact)) == 7


def test_rows_are_quantized_in_the_order_asked() -> None:
    x = h.unit_rows(5, 16)
    order = np.asarray([4, 0, 2], dtype=np.int64)
    rows, scale = quantize_rows(x, order)
    assert np.allclose(rows * scale[:, None], x[order], atol=0.01)


def test_the_shortlist_joins_both_models_and_skips_filtered_images() -> None:
    a7 = np.asarray([0.9, 0.8, -np.inf, 0.1, 0.0], dtype=np.float32)
    reduced = np.asarray([0.0, 0.1, 0.99, 0.2, 0.7], dtype=np.float32)
    reduced[2] = -np.inf  # a filter removed image 2 from both
    assert shortlist(a7, reduced, 2).tolist() == [0, 1, 3, 4]


def test_only_shortlisted_images_get_an_exact_cosine() -> None:
    x = h.unit_rows(6, 8)
    rows, scale = quantize_rows(x)
    store = ExactStore(rows=rows, scale=scale)
    a7 = np.asarray([0.9, 0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    reduced = np.asarray([0.0, 0.0, 0.0, 0.0, -np.inf, 0.5], dtype=np.float32)
    got = shortlist_cosines(store, x[5], a7, reduced, size=1)
    exact = x @ x[5]
    assert got[[0, 5]] == pytest.approx(exact[[0, 5]], abs=0.01)
    assert got[5] == pytest.approx(1.0, abs=0.01)
    # The others keep their reduced cosine, never above the worst exact one; a filtered
    # image (-inf) stays out.
    floor = min(exact[0], exact[5])
    assert got[[1, 2, 3]] == pytest.approx(np.minimum(reduced[[1, 2, 3]], floor), abs=0.01)
    assert got[4] == -np.inf


def test_an_entity_off_the_shortlist_stays_in_a_photo_and_words_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(store_module, "SHORTLIST", 1)
    engine, _ = h.engine(building=False)  # objects: MegaLoc weighs 0.8
    rows, scale = quantize_rows(h.unit_rows(6, 8))
    engine.exact = ExactStore(rows=rows, scale=scale)
    for request in (
        SearchRequest(image=h.photo(130)),
        SearchRequest(image=h.photo(130), text="lièvre"),
    ):
        found = engine.search(request)
        assert {c.entity_id for c in found.cards} == {"PA1", "OBJ1", "OBJ2"}


def test_a_shortlist_engine_ranks_as_the_float_engine() -> None:
    for building in (True, False):
        plain, _ = h.engine(building=building)
        short, _ = h.engine(building=building)
        rows, scale = quantize_rows(h.unit_rows(6, 8))
        short.exact = ExactStore(rows=rows, scale=scale)
        for shade in (10, 50, 130, 210):
            want = plain.search(SearchRequest(image=h.photo(shade)))
            got = short.search(SearchRequest(image=h.photo(shade)))
            assert [c.entity_id for c in got.cards] == [c.entity_id for c in want.cards]
            assert [c.image_url for c in got.cards] == [c.image_url for c in want.cards]
            assert got.confidence == pytest.approx(want.confidence, abs=0.01)


def test_a_shortlist_bundle_stores_reduced_rows_and_int8_rows(tmp_path: Path) -> None:
    x = h.unit_rows(40, 24)
    run = write_vectors(tmp_path / "run", [f"i{n:02d}" for n in range(40)], x, INFO)
    folder = tmp_path / "bundle"
    folder.mkdir()
    ids = [f"i{n:02d}" for n in reversed(range(40))]
    write_shortlist_store(folder, run, ids, dims=8)
    reduced = np.load(folder / A3_FILE)
    assert reduced.shape == (40, 8)
    projection = read_projection(folder)
    assert projection is not None
    assert np.allclose(projection.apply(x[39]), reduced[0], atol=1e-2)
    store = read_exact(folder)
    assert store is not None
    assert store.cosines(x[39], np.asarray([0], dtype=np.int64))[0] == pytest.approx(1, abs=0.01)


def test_a_bundle_without_int8_rows_has_no_store(tmp_path: Path) -> None:
    assert read_exact(tmp_path) is None
    write_exact(tmp_path, h.unit_rows(3, 4))
    assert read_exact(tmp_path) is not None


def _bundle(folder: Path, rows: int) -> Catalog:
    """A bundle folder whose files match `h.catalog()` (6 images), with `rows` A7 rows."""
    catalog = h.catalog()
    count = len(catalog.images)
    np.save(folder / A7_FILE, h.unit_rows(rows, 4))
    np.save(folder / A3_FILE, h.unit_rows(count, 4))
    write_exact(folder, h.unit_rows(count, 4))
    ids = "".join(f"{i.image_id}\n" for i in catalog.images)
    (folder / IDS_FILE).write_text(ids, encoding="utf-8")
    (folder / MANIFEST_FILE).write_text(json.dumps({"images": count}), encoding="utf-8")
    return catalog


def test_a_bundle_in_step_with_its_catalog_loads(tmp_path: Path) -> None:
    catalog = _bundle(tmp_path, rows=6)
    check_bundle(tmp_path, catalog)


def test_a_vector_file_out_of_step_with_the_catalog_stops_the_load(tmp_path: Path) -> None:
    catalog = _bundle(tmp_path, rows=5)
    with pytest.raises(RuntimeError, match=f"6 images but {A7_FILE} has 5 rows"):
        check_bundle(tmp_path, catalog)


def test_ids_in_another_order_or_another_count_stop_the_load(tmp_path: Path) -> None:
    catalog = _bundle(tmp_path, rows=6)
    ids = [i.image_id for i in catalog.images]
    (tmp_path / IDS_FILE).write_text("\n".join(reversed(ids)), encoding="utf-8")
    (tmp_path / MANIFEST_FILE).write_text(json.dumps({"images": 7}), encoding="utf-8")
    with pytest.raises(RuntimeError, match=f"{IDS_FILE}.*{MANIFEST_FILE} says 7"):
        check_bundle(tmp_path, catalog)


def test_a_right_answer_off_the_shortlist_is_a_miss_not_a_skipped_query() -> None:
    fused = np.asarray([0.9, -np.inf, 0.2], dtype=np.float32)
    assert first_rank(fused, [2]) == 2
    assert first_rank(fused, [1]) == 4  # past every entity: counts against hit@k
    assert first_rank(fused, []) == 0


def _unit(rows: np.ndarray) -> np.ndarray:
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


def test_disk_exact_reads_what_the_memory_store_reads(tmp_path: Path) -> None:
    matrix = _unit(np.random.default_rng(3).normal(size=(50, 16)))
    write_exact(tmp_path, matrix)
    held = read_exact(tmp_path)
    disk = read_disk_exact(tmp_path)
    assert held is not None
    query = matrix[7]
    rows = np.array([40, 3, 7, 11], dtype=np.int64)
    assert disk.cosines(query, rows) == pytest.approx(held.cosines(query, rows))
    assert disk.row(7) == pytest.approx(held.row(7))


def test_a7_scan_gives_every_cosine_of_the_float_matrix(tmp_path: Path) -> None:
    matrix = _unit(np.random.default_rng(4).normal(size=(30, 8)))
    write_a7_scan(tmp_path, matrix)
    scan = read_a7_scan(tmp_path)
    query = matrix[2]
    assert scan.a7(query) == pytest.approx(matrix @ query, abs=0.01)
    assert scan.a7_row(5) == pytest.approx(matrix[5], abs=0.01)


def test_a7_scan_has_no_whole_megaloc_scan(tmp_path: Path) -> None:
    write_a7_scan(tmp_path, _unit(np.eye(4)))
    with pytest.raises(NotImplementedError, match="shortlist"):
        read_a7_scan(tmp_path).a3(np.zeros(4, np.float32))
