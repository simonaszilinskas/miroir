"""Downloading the dump's files: a shared pace, no IIIF for other sites, one file per photo."""

from __future__ import annotations

import io
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from botocore.exceptions import ClientError

from miroir.config import POP_ASSET_HOST, Settings
from miroir.index import full_build, pop_all
from miroir.index.pop_all import build_offers, gather_pieces
from miroir.jobs.bulk import (
    DUMP_VECTORS_ROOT,
    JobState,
    JobStatus,
    embed_job,
    piece_key,
    status_key,
)
from miroir.jobs.crop_embed import DUMP_NAME, Precision, dump_spec, full_spec
from miroir.jobs.crop_measure import measure_logs, read_supplied, spaced
from miroir.jobs.dump_lists import (
    FINAL_FAILURES,
    build_lists,
    files_left,
    host_group,
    remove_failed,
)
from miroir.jobs.pop_download import Downloader, Item, Pacer, Throttle
from miroir.jobs.scaleway import MEMORY_OFFERS, InstanceApi
from miroir.jobs.scw_bulk import death_key, record_death
from miroir.records.model import Collection, Record
from miroir.records.store import read_records, write_records
from miroir.web.bundle import INDEXES
from miroir.web.store import SCAN_ROWS, SCAN_WORKERS, A7Scan
from tests.helpers import FIXTURE_EXPORTS
from tests.test_dump import old_record

WWW2 = "http://www2.culture.gouv.fr/Wave/image/memoire/0001/sap01_x_p.jpg"


def test_the_pace_is_shared_and_spaced() -> None:
    now = [0.0]
    naps: list[float] = []

    def nap(seconds: float) -> None:
        naps.append(seconds)
        now[0] += seconds

    throttle = Throttle(5.0, clock=lambda: now[0], sleep=nap)
    for _ in range(4):
        throttle.wait()
    assert naps == pytest.approx([0.2, 0.2, 0.2])


def _downloader(handler: httpx.MockTransport) -> Downloader:
    http = httpx.Client(transport=handler)
    return Downloader(http, None, "bucket", Pacer(sleep=lambda _s: None))  # pyright: ignore[reportArgumentType]


def test_a_404_on_another_site_asks_no_iiif() -> None:
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        return httpx.Response(404)

    outcome = _downloader(httpx.MockTransport(answer)).one(Item("a", WWW2, "palissy"))
    assert outcome.reason == "missing"
    assert asked == [WWW2]


def test_a_404_on_the_pop_bucket_still_tries_iiif() -> None:
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        return httpx.Response(404)

    url = f"{POP_ASSET_HOST}/memoire/AP1/a_p.jpg"
    _downloader(httpx.MockTransport(answer)).one(Item("a", url, "memoire"))
    assert len(asked) == 2


def test_host_groups() -> None:
    assert host_group(f"{POP_ASSET_HOST}/memoire/x/y.jpg") == "pop"
    assert host_group(WWW2) == "www2"
    assert host_group("https://apicollections.parismusees.paris.fr/a/b.jpg") == "parismusees"
    assert host_group("https://example.org/a/b.jpg") == "other"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", exports_dir=FIXTURE_EXPORTS)


def _with_url(record: Record, url: str) -> Record:
    return replace(record, images=(replace(record.images[0], url=url),))


def test_lists_hold_each_missing_photo_once(settings: Settings, tmp_path: Path) -> None:
    stored_file = old_record("AP1", Collection.MEMOIRE, "memoire/AP1/ap1_p.jpg")
    new_photo = old_record("AP2", Collection.MEMOIRE, "memoire/AP2/sap01_x_p.jpg")
    same_as_stored = old_record("PM1", Collection.PALISSY, "memoire/AP1/ap1_p.jpg")
    same_as_new = old_record("PM2", Collection.PALISSY, "memoire/AP2/sap01_x_p.jpg")
    www2_copy = _with_url(old_record("PM3", Collection.PALISSY, "x/y.jpg"), WWW2)
    musee = "https://apicollections.parismusees.paris.fr/a/b.jpg"
    paris = _with_url(old_record("J1", Collection.JOCONDE, "x/z.jpg"), musee)
    records = [stored_file, new_photo, same_as_stored, same_as_new, www2_copy, paris]
    write_records(records, settings.dump_records_parquet, settings.dump_images_parquet)
    held = tmp_path / "image-files.parquet"
    image = stored_file.images[0]
    table = {"image_id": [image.image_id], "file_id": [image.image_id], "url": [image.url]}
    pq.write_table(pa.table(table), held)

    report = build_lists(settings, held, {image.image_id})

    pop = pq.read_table(settings.dump_dir / "lists" / "pop.parquet").to_pylist()
    assert [row["image_id"] for row in pop] == [new_photo.images[0].image_id]
    other = pq.read_table(settings.dump_dir / "lists" / "parismusees.parquet").to_pylist()
    assert [row["url"] for row in other] == [musee]
    assert not (settings.dump_dir / "lists" / "www2.parquet").exists()  # same photo as AP2
    assert report["files"] == 3
    assert report["stored"] == 1
    files = pq.read_table(settings.dump_dir / "image-files.parquet").to_pydict()
    assert (
        files["file_id"][files["image_id"].index(same_as_stored.images[0].image_id)]
        == image.image_id
    )


def test_a_web_page_stored_as_a_photo_fails_and_is_not_kept() -> None:
    page = b'<!DOCTYPE HTML PUBLIC "-//W3C//DTD HTML 4.01">\n<title>Page inexistante</title>'

    def answer(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=page, headers={"content-type": "image/jpeg"})

    url = f"{POP_ASSET_HOST}/memoire/ARN1/arn1_p.jpg"
    # No bucket client: storing anything would fail with an attribute error, not "not_an_image".
    outcome = _downloader(httpx.MockTransport(answer)).one(Item("a", url, "memoire"))
    assert outcome.reason == "not_an_image"


def _two_photo_tables(settings: Settings, held: Path) -> tuple[Record, Record, Record]:
    broken = old_record("ARN1", Collection.MEMOIRE, "memoire/ARN1/arn1_p.jpg")
    kept = old_record("AP1", Collection.MEMOIRE, "memoire/AP1/ap1_p.jpg")
    both = replace(
        old_record("PM1", Collection.PALISSY, "memoire/ARN1/arn1_p.jpg"),
        images=(
            old_record("PM1", Collection.PALISSY, "memoire/ARN1/arn1_p.jpg").images[0],
            replace(
                old_record("PM1", Collection.PALISSY, "memoire/AP1/ap1_p.jpg").images[0],
                position=1,
                is_cover=False,
            ),
        ),
    )
    write_records([broken, kept, both], settings.dump_records_parquet, settings.dump_images_parquet)
    pq.write_table(pa.table({"image_id": [], "file_id": [], "url": []}, schema=_HELD), held)
    return broken, kept, both


_HELD = pa.schema([("image_id", pa.string()), ("file_id", pa.string()), ("url", pa.string())])


def test_files_that_cannot_be_photos_leave_the_tables_and_are_listed(
    settings: Settings, tmp_path: Path
) -> None:
    held = tmp_path / "image-files.parquet"
    broken, kept, both = _two_photo_tables(settings, held)
    build_lists(settings, held, set())
    file_id = broken.images[0].image_id

    report = remove_failed(settings, {file_id: "not_an_image", "other": "connection"})

    found = {
        r.ref: r for r in read_records(settings.dump_records_parquet, settings.dump_images_parquet)
    }
    assert set(found) == {"AP1", "PM1"}  # a record with no photo left goes
    assert found["AP1"] == kept
    assert [i.ref for i in found["PM1"].images] == ["PM1"]
    assert found["PM1"].images[0].image_id == both.images[1].image_id
    assert found["PM1"].cover.image_id == both.images[1].image_id
    listed = (settings.dump_dir / "failed-photos.csv").read_text(encoding="utf-8")
    assert "ARN1,memoire,not_an_image" in listed
    assert report["rows_removed"] == 2
    assert report["records_removed"] == 1
    assert report["by_prefix"] == {"ARN": 1, "PM": 1}


def test_dump_vectors_stay_apart_from_the_first_run() -> None:
    assert piece_key("A7", "abc") == "vectors/A7/abc.npz"
    assert piece_key("A7", "abc", DUMP_VECTORS_ROOT) == "vectors-dump/A7/abc.npz"
    assert embed_job(0, 9) == "embed-0-9"
    assert embed_job(0, 9, DUMP_VECTORS_ROOT) == "vectors-dump-embed-0-9"


def test_the_dump_crops_keep_the_first_runs_projection() -> None:
    first = full_spec(Precision.FP16, "crops/pop-3x3/projection.npz", 256)
    spec = dump_spec(first, ["a", "b"])
    assert spec.name == DUMP_NAME
    assert spec.files == ("a", "b")
    assert (spec.projection_key, spec.dims, spec.grid) == (
        first.projection_key,
        first.dims,
        first.grid,
    )
    assert spec.keep_whole
    assert spec.pieces() == ["0000"]


class _Pieces:
    """A bucket holding one model's pieces under two roots."""

    def __init__(self) -> None:
        self.bodies: dict[str, bytes] = {}

    def put(self, key: str, ids: list[str]) -> None:
        out = io.BytesIO()
        np.savez(out, ids=np.array(ids), vectors=np.ones((len(ids), 2), np.float16))
        self.bodies[key] = out.getvalue()

    def get_paginator(self, _name: str) -> _Pieces:
        return self

    def paginate(self, **kw: str) -> list[dict[str, list[dict[str, object]]]]:
        keys = [k for k in self.bodies if k.startswith(kw["Prefix"])]
        return [{"Contents": [{"Key": k, "Size": 1} for k in keys]}]

    def get_object(self, **kw: str) -> dict[str, io.BytesIO]:
        return {"Body": io.BytesIO(self.bodies[kw["Key"]])}


def test_vectors_gather_from_every_root_and_a_missing_piece_is_no_error(tmp_path: Path) -> None:
    bucket = _Pieces()
    bucket.put("vectors/A7/000.npz", ["a"])
    bucket.put("vectors-dump/A7/000.npz", ["b", "c"])
    rows = gather_pieces(
        bucket,  # pyright: ignore[reportArgumentType]
        "b",
        "A7",
        tmp_path / "m.npy",
        (3, 2),
        ("vectors", "vectors-dump", "vectors-dump-2"),
    )
    assert sorted(rows) == ["a", "b", "c"]
    assert sorted(rows.values()) == [0, 1, 2]


def test_a_refusal_seen_twice_is_final_and_a_dropped_connection_is_not() -> None:
    assert "http_403" in FINAL_FAILURES
    assert "connection" not in FINAL_FAILURES


def test_the_second_pass_takes_what_the_first_pieces_missed() -> None:
    late = files_left(stored={"old", "early", "late"}, embedded={"old"}, in_pieces={"early"})
    assert late == ["late"]


def test_pop_full_gets_the_larger_disk_and_pop_all_keeps_its_own() -> None:
    assert {o.root_gb for o in build_offers(pop_all.POP_FULL)} == {pop_all.FULL_DISK_GB}
    assert build_offers(pop_all.POP_ALL) == MEMORY_OFFERS


def test_only_pop_full_may_lose_a_query_whose_photo_fails() -> None:
    assert INDEXES["pop-full"].query_photos_may_fail
    assert not INDEXES["pop-all"].query_photos_may_fail


class _Status:
    """A bucket holding status files."""

    def __init__(self, stored: dict[str, str] | None = None) -> None:
        self.stored = stored or {}

    def get_object(self, **kw: str) -> dict[str, io.BytesIO]:
        if kw["Key"] not in self.stored:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return {"Body": io.BytesIO(self.stored[kw["Key"]].encode())}

    def put_object(self, **kw: Any) -> None:
        self.stored[kw["Key"]] = kw["Body"].decode()


def _full_build(
    monkeypatch: pytest.MonkeyPatch, bucket: _Status, *, crops_fail: bool = False
) -> list[str]:
    calls: list[str] = []

    def crops(_settings: Settings) -> None:
        calls.append(f"crops, status {sorted(bucket.stored)}")
        if crops_fail:
            msg = "no room"
            raise OSError(msg)

    def forms(_settings: Settings, source: str, work: Path) -> None:
        calls.append(f"forms {source} {work.name}")

    monkeypatch.setattr(full_build, "s3_client", lambda _s: bucket)
    monkeypatch.setattr(full_build, "bucket_name", lambda _s, _b: "images")
    monkeypatch.setattr(full_build, "build_on_machine", lambda *_a: calls.append("bundle"))
    monkeypatch.setattr(full_build, "build_full_crops", crops)
    monkeypatch.setattr(full_build, "build_forms", forms)
    return calls


def test_the_machine_lives_until_the_crops_and_the_form_are_done(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path
) -> None:
    bucket = _Status()
    calls = _full_build(monkeypatch, bucket)
    full_build.build_full(settings, tmp_path)
    assert calls == ["bundle", "crops, status []", "forms pop-full-crops forms"]
    final = JobStatus.from_json(bucket.stored[status_key(pop_all.POP_FULL.whole_job, 0)])
    assert final.state is JobState.DONE


def test_the_launch_waits_for_the_whole_job_not_the_bundle() -> None:
    assert pop_all.POP_FULL.whole_job != pop_all.POP_FULL.job
    assert pop_all.POP_ALL.whole_job == pop_all.POP_ALL.job


def test_a_rerun_skips_a_bundle_already_sent(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path
) -> None:
    done = JobStatus(pop_all.POP_FULL.job, 0, 1, state=JobState.DONE).to_json()
    bucket = _Status({status_key(pop_all.POP_FULL.job, 0): done})
    calls = _full_build(monkeypatch, bucket)
    full_build.build_full(settings, tmp_path)
    assert "bundle" not in calls
    assert len(calls) == 2


def test_a_failed_full_build_says_so_and_raises(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path
) -> None:
    bucket = _Status()
    _full_build(monkeypatch, bucket, crops_fail=True)
    with pytest.raises(OSError, match="no room"):
        full_build.build_full(settings, tmp_path)
    final = JobStatus.from_json(bucket.stored[status_key(pop_all.POP_FULL.whole_job, 0)])
    assert final.state is JobState.FAILED


def test_a_full_scan_of_pop_full_holds_little_memory() -> None:
    assert SCAN_ROWS * 768 * 4 * SCAN_WORKERS < 1 << 30


def test_the_scan_scores_every_row_across_its_blocks() -> None:
    rows = np.ones((SCAN_ROWS + 3, 4), dtype=np.int8)
    scan = A7Scan(rows=rows, scale=np.full(SCAN_ROWS + 3, 0.5, dtype=np.float32))
    scores = scan.a7(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert scores.shape == (SCAN_ROWS + 3,)
    assert (scores == 0.5).all()


class _Puts:
    def __init__(self) -> None:
        self.bodies: dict[str, str] = {}

    def put_object(self, **kw: Any) -> None:
        self.bodies[kw["Key"]] = kw["Body"].decode()


def test_a_job_that_vanishes_is_marked_failed_with_how_it_ended() -> None:
    s3 = _Puts()
    record_death(s3, "b", "crop-measure", (0,), "exit=137 oom=false\nOut of memory: Killed")  # pyright: ignore[reportArgumentType]
    status = JobStatus.from_json(s3.bodies[status_key("crop-measure", 0)])
    assert status.state is JobState.FAILED
    assert "exit=137" in status.note
    assert "Out of memory" in s3.bodies[death_key("crop-measure")]


def test_a_vanished_measure_leaves_its_exit_code_and_the_kernel_log() -> None:
    logs = measure_logs()
    for word in ("docker inspect", "OOMKilled", "ExitCode", "dmesg", "journalctl -k", "free -m"):
        assert word in logs
    assert logs.index("docker logs") < logs.index("dmesg")  # the end of the text is what is kept


def test_a_few_queries_spread_over_the_sets() -> None:
    queries = list(range(100))
    assert spaced(queries, 4) == [0, 25, 50, 75]
    assert spaced(queries, 0) == queries
    assert spaced(queries, 500) == queries


def _supplied_body(count: int, width: int) -> bytes:
    out = io.BytesIO()
    np.savez(
        out,
        ids=np.array([f"q{n}" for n in range(count)]),
        a7=np.ones((count, 4), np.float32),
        a3=np.ones((count, width), np.float32),
        chroma=np.arange(count, dtype=np.float32),
    )
    return out.getvalue()


def test_supplied_vectors_hold_one_row_each_not_a_copy_of_the_file() -> None:
    # 807 queries each held a view of its own copy of the array: 24 GB of a 30 MB file.
    found = read_supplied(_supplied_body(20, 1000))
    assert sorted(found) == sorted(f"q{n}" for n in range(20))
    a7, a3, chroma = found["q3"]
    assert (a7.base, a3.base) == (None, None)
    assert a3.nbytes == 4000
    assert chroma == 3.0


class _Pages:
    """An API that answers 100 types a page, as Scaleway does."""

    def __init__(self, count: int) -> None:
        self.types = {f"T{n}": {"availability": "scarce"} for n in range(count)}
        self.pages: list[int] = []

    def _call(self, _method: str, _path: str, *, params: dict[str, int]) -> dict[str, object]:
        page = params.get("page", 1)
        self.pages.append(page)
        names = list(self.types)[(page - 1) * 100 : page * 100]
        return {"servers": {n: self.types[n] for n in names}}


def test_stock_reads_every_page_of_the_type_list() -> None:
    api = _Pages(137)
    stock = InstanceApi.availability(api, "fr-par-2")  # pyright: ignore[reportArgumentType]
    assert len(stock) == 137
    assert api.pages == [1, 2]
