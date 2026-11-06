"""`<bundle>-cpu`: what the machine does, with no bucket."""

from __future__ import annotations

import io

import numpy as np
import pytest
from botocore.exceptions import ReadTimeoutError

from miroir.index.cpu_forms import (
    LEFT_BEHIND,
    MADE,
    READ_TRIES,
    made_already,
    npy_rows,
    pack_piece,
    read_body,
)
from miroir.index.crop_bundle import copy_bundle
from miroir.jobs.crop_measure import container_flags
from miroir.jobs.demo import ASKED_ONLY, offer_of
from miroir.jobs.scaleway import SERVE_OFFER
from miroir.web.bundle import form_for
from miroir.web.crops import unpack_rows


def test_a_piece_packs_to_the_same_rows_at_half_the_width() -> None:
    rows = np.array([[127, -127, 0, 60]], dtype=np.int8)
    body = io.BytesIO()
    np.save(body, rows)
    packed = np.load(io.BytesIO(pack_piece(body.getvalue())))
    assert packed.shape == (1, 2)
    assert unpack_rows(packed).tolist() == [[7, -7, 0, 3]]


def test_a_piece_of_another_kind_is_refused() -> None:
    body = io.BytesIO()
    np.save(body, np.zeros((1, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="int8"):
        pack_piece(body.getvalue())


class _Bucket:
    def __init__(self, keys: list[str]) -> None:
        self.keys = keys
        self.copied: list[str] = []

    def get_paginator(self, _name: str) -> _Bucket:
        return self

    def paginate(self, Bucket: str, Prefix: str) -> list[dict[str, list[dict[str, object]]]]:  # noqa: N803
        del Bucket
        found = [{"Key": k, "Size": 1} for k in self.keys if k.startswith(Prefix)]
        return [{"Contents": found}]

    def copy(self, source: dict[str, str], _bucket: str, key: str, **_kw: object) -> None:
        del source
        self.copied.append(key)


def test_the_copy_leaves_what_the_form_does_not_read() -> None:
    names = ["catalog.json.gz", "a7.npy", "crops_whole/000.npy", "crops_row_file.npy"]
    bucket = _Bucket([f"b/{n}" for n in names])
    copy_bundle(bucket, "x", "b", "b-cpu", leave=LEFT_BEHIND)  # pyright: ignore[reportArgumentType]
    assert sorted(bucket.copied) == ["b-cpu/catalog.json.gz", "b-cpu/crops_row_file.npy"]


def test_the_measure_on_a_cpu_asks_for_no_gpu_and_one_machine() -> None:
    assert "--gpus" not in container_flags(cpu=True)
    assert "--gpus all" in container_flags(cpu=False)
    assert SERVE_OFFER.commercial_type == "POP2-HM-8C-64G"


def test_the_demo_knows_the_serving_machine_but_only_takes_it_when_asked() -> None:
    assert offer_of(SERVE_OFFER.commercial_type).eur_per_hour == SERVE_OFFER.eur_per_hour
    assert SERVE_OFFER.commercial_type in ASKED_ONLY


class _Body:
    def __init__(self, data: bytes | Exception) -> None:
        self.data = data

    def read(self) -> bytes:
        if isinstance(self.data, Exception):
            raise self.data
        return self.data


class _Reads:
    """A bucket whose first answers die in the middle of the body."""

    def __init__(self, *answers: bytes | Exception) -> None:
        self.answers = list(answers)

    def get_object(self, **_kw: str) -> dict[str, _Body]:
        return {"Body": _Body(self.answers.pop(0))}


def _timeout() -> ReadTimeoutError:
    return ReadTimeoutError(endpoint_url="None")


def test_a_read_that_dies_in_the_body_is_tried_again() -> None:
    bucket = _Reads(_timeout(), _timeout(), b"rows")
    assert read_body(bucket, "b", "k", pause_s=0.0) == b"rows"  # pyright: ignore[reportArgumentType]


def test_a_read_that_never_comes_says_so() -> None:
    bucket = _Reads(*[_timeout() for _ in range(READ_TRIES)])
    with pytest.raises(ReadTimeoutError):
        read_body(bucket, "b", "k", pause_s=0.0)  # pyright: ignore[reportArgumentType]


def test_a_bundles_sizes_come_from_the_start_of_its_files() -> None:
    body = io.BytesIO()
    np.save(body, np.zeros((5, 128), np.int8))
    assert npy_rows(body.getvalue()[:256]) == 5


def test_indexes_already_up_are_kept_only_when_all_are_there() -> None:
    target = "b-cpu"
    stored = {f"{target}/{name}": 10 for name in MADE}
    assert made_already(stored, target)
    del stored[f"{target}/{MADE[-1]}"]
    assert not made_already(stored, target)
    assert not made_already({f"{target}/{name}": 0 for name in MADE}, target)


def test_a_rerun_reads_the_same_form_as_the_first_build() -> None:
    assert form_for(4_785_530, 34_537_851) == form_for(4_785_530, 34_537_851, 10_000)
    assert form_for(4_785_530, 34_537_851).crops == 34_537_851
