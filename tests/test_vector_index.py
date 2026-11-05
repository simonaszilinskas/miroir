"""FAISS shortlists and the form of a bundle served without a GPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from miroir.web.vector_index import (
    CROPS_PER_LIST,
    IMAGES_PER_LIST,
    BundleForm,
    ImageShortlist,
    IndexedCrops,
    build_ivf,
    lists_for,
    read_form,
    write_form,
)


def _unit(rows: np.ndarray) -> np.ndarray:
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


def _blocks(rows: np.ndarray, size: int = 500):
    for at in range(0, len(rows), size):
        yield np.arange(at, at + len(rows[at : at + size]), dtype=np.int64), rows[at : at + size]


@pytest.fixture(scope="module")
def built() -> tuple[np.ndarray, object]:
    rows = _unit(np.random.default_rng(5).normal(size=(2000, 32)))
    return rows, build_ivf("IVF16,PQ8", rows, _blocks(rows), threads=2)


def test_lists_follow_the_size_of_what_is_indexed() -> None:
    assert lists_for(19_400_000, CROPS_PER_LIST) == 8192
    assert lists_for(35_000_000, CROPS_PER_LIST) == 16384
    assert lists_for(2_257_225, IMAGES_PER_LIST) == 8192
    assert lists_for(4_400_000, IMAGES_PER_LIST) == 16384


def test_form_is_read_back_and_a_bundle_without_one_has_none(tmp_path: Path) -> None:
    assert read_form(tmp_path) is None
    form = BundleForm(images_nprobe=2, crops_nprobe=3, shortlist=10, crops=18)
    write_form(tmp_path, form)
    assert read_form(tmp_path) == form


def test_shortlist_finds_a_stored_row_first(built: tuple[np.ndarray, object]) -> None:
    rows, index = built
    short = ImageShortlist(index, nprobe=16, size=5)
    found = short.rows(rows[7], np.ones(len(rows), dtype=bool))
    assert len(found) == 5
    assert found[0] == 7


def test_shortlist_keeps_to_the_images_a_filter_leaves(built: tuple[np.ndarray, object]) -> None:
    rows, index = built
    mask = np.zeros(len(rows), dtype=bool)
    mask[1000:1100] = True
    found = ImageShortlist(index, nprobe=16, size=20).rows(rows[1050], mask)
    assert found[0] == 1050
    assert mask[found].all()
    assert len(found) == 20


def test_listed_puts_the_shortlist_on_top_and_leaves_the_rest_to_the_cap(
    built: tuple[np.ndarray, object],
) -> None:
    rows, index = built
    out = ImageShortlist(index, nprobe=16, size=3).listed(rows[9], np.ones(len(rows), dtype=bool))
    assert int(np.argmax(np.where(np.isfinite(out), out, -1))) == 9
    assert np.isfinite(out).sum() == 3
    assert np.isposinf(out).sum() == len(rows) - 3


def test_indexed_crops_give_rows_in_order(built: tuple[np.ndarray, object]) -> None:
    rows, index = built
    found = IndexedCrops(index, nprobe=16).top_crops(rows[3], 4)
    assert 3 in found.tolist()
    assert found.tolist() == sorted(found.tolist())
