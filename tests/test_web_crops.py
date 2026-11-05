"""Whole crop vectors in 4 bits, read as the site reads them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from miroir.web.crops import WholeCrops, pack_rows, unpack_rows


def _rows() -> np.ndarray:
    rng = np.random.default_rng(6)
    return np.clip(rng.normal(0, 40, size=(9, 64)).round(), -127, 127).astype(np.int8)


def _save(folder: Path, name: str, rows: np.ndarray) -> None:
    folder.mkdir(exist_ok=True)
    np.save(folder / f"{name}.npy", rows, allow_pickle=False)


def test_pack_keeps_two_numbers_a_byte_and_the_direction() -> None:
    rows = _rows()
    packed = pack_rows(rows)
    assert packed.dtype == np.uint8
    assert packed.shape == (9, 32)
    back = unpack_rows(packed).astype(np.float32)
    a = rows.astype(np.float32)
    cos = (a * back).sum(axis=1) / np.linalg.norm(a, axis=1) / np.linalg.norm(back, axis=1)
    assert (cos > 0.95).all()
    assert back.max() <= 7
    assert back.min() >= -7


def test_pack_leaves_an_empty_row_empty() -> None:
    assert not unpack_rows(pack_rows(np.zeros((1, 4), np.int8))).any()


def test_packed_whole_crops_score_near_the_int8_ones(tmp_path: Path) -> None:
    rows = _rows()
    norms = np.linalg.norm(rows.astype(np.float32), axis=1)
    scale = (1 / norms).astype(np.float32)
    _save(tmp_path / "w8", "000", rows)
    _save(tmp_path / "w4", "000", pack_rows(rows))
    starts = np.zeros(1, dtype=np.int64)
    whole = WholeCrops(tmp_path / "w8", starts, ("000",), scale, total=9)
    packed = WholeCrops(tmp_path / "w4", starts, ("000",), np.zeros(0, np.float32), total=9, bits=4)
    query = (rows[2] * scale[2]).astype(np.float32)
    picked = np.array([2, 5, 0], dtype=np.int64)
    assert packed.cosines(query, picked) == pytest.approx(whole.cosines(query, picked), abs=0.05)
