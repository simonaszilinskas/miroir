"""The index trial's own steps (`miroir.eval.cpu_index`): no data, no bucket."""

from __future__ import annotations

import json

import numpy as np
import pytest

from miroir.eval import cpu_index
from miroir.web.catalog import _DATA as CATALOG
from miroir.web.catalog import CatalogData, CatalogImage, CatalogRecord


def _catalog() -> bytes:
    images = tuple(
        CatalogImage(f"i{n}", f"e{n % 2}", f"r{n}", 'http://x/"a"', "main", is_cover=True)
        for n in range(5)
    )
    records = tuple(
        CatalogRecord(
            ref=f"r{n}",
            collection="joconde",
            entity_id=f"e{n % 2}",
            title='un "titre", {avec} des signes',
            description="",
            denomination=(),
            domain=(),
            authors=(),
            period=(),
            region=None,
            departement=None,
            commune=None,
            pop_url="",
        )
        for n in range(5)
    )
    return CATALOG.dump_json(CatalogData(images, records))


@pytest.mark.parametrize("size", [1, 7, 100, 10_000])
def test_catalog_items_read_every_item_whatever_the_chunks(size: int) -> None:
    body = _catalog()
    chunks = [body[n : n + size] for n in range(0, len(body), size)]
    items = list(cpu_index.catalog_items(chunks))
    assert [k for k, _ in items] == ["image"] * 5 + ["record"] * 5
    assert [json.loads(i)["image_id"] for _, i in items[:5]] == [f"i{n}" for n in range(5)]
    assert [json.loads(i)["ref"] for _, i in items[5:]] == [f"r{n}" for n in range(5)]


def test_catalog_items_refuse_a_cut_file() -> None:
    with pytest.raises(ValueError, match="end with its records"):
        list(cpu_index.catalog_items([_catalog()[:-40]]))


def test_pick_rows_keeps_needed_entities_whole_and_draws_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cpu_index, "RUN_ROWS", 2)
    entities = ["a", "b", "a", "c", "d", "d", "e", "b", "c"]
    rows = cpu_index.pick_rows(entities, {"e"}, {3}, size=5, seed=1).tolist()
    assert {3, 6, 8} <= set(rows)
    assert len(rows) >= 5
    assert rows == sorted(set(rows))


def test_runs_of_cuts_where_rows_stop_following_each_other() -> None:
    firsts, counts = cpu_index.runs_of(np.array([2, 3, 4, 9, 11, 12]))
    assert firsts.tolist() == [0, 3, 4]
    assert counts.tolist() == [3, 1, 2]


def test_coarser_keeps_signs_at_one_bit_and_steps_at_more() -> None:
    block = np.array([[100.0, -50.0, 0.0, 3.0]], dtype=np.float32)
    assert cpu_index.coarser(block, 1).tolist() == [[1.0, -1.0, 1.0, 1.0]]
    assert cpu_index.coarser(block, 2).tolist() == [[100.0, -0.0, 0.0, 0.0]]


def test_exact_top_finds_the_nearest_rows_across_blocks() -> None:
    rng = np.random.default_rng(1)
    rows = cpu_index.unit_rows(rng.normal(size=(200_000, 8)).astype(np.float32))
    query = rows[[12, 150_000]]
    channel = cpu_index.Channel("t", query, rows, 3)
    top = cpu_index.exact_top(channel)
    assert top[:, 0].tolist() == [12, 150_000]
    direct = np.argsort(-(rows @ query[0]))[:3]
    assert top[0].tolist() == direct.tolist()


def test_recall_counts_what_the_short_list_kept() -> None:
    found = np.array([[1, 2, 9, 8]])
    exact = np.array([[1, 2, 3, 4]])
    assert cpu_index.recall(found, exact, 2) == 1.0
    assert cpu_index.recall(found, exact, 4) == 0.5


def test_held_picks_gives_the_best_in_row_order() -> None:
    picks = cpu_index.HeldPicks()
    picks.current = np.array([7, 3, 5])
    assert picks.top_crops(np.zeros(2, np.float32), 2).tolist() == [3, 7]


def test_floored_ranks_every_other_row_below_the_shortlist() -> None:
    rows = np.eye(4, dtype=np.float16)
    query = np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32)
    out = cpu_index._floored(rows, query, np.array([0, 1]), np.array([3]))
    assert out.tolist() == pytest.approx([0.8, 0.6, 0.6, 0.0])


def test_listed_leaves_off_list_rows_for_the_cap() -> None:
    rows = np.eye(3, dtype=np.float16)
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    out = cpu_index._listed(rows, query, np.array([1]), np.array([0]))
    assert out[0] == pytest.approx(1.0)
    assert out[1] == pytest.approx(2.0)
    assert np.isposinf(out[2])
