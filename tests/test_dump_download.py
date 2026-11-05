"""Downloading the dump's files: a shared pace, no IIIF for other sites, one file per photo."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from miroir.config import POP_ASSET_HOST, Settings
from miroir.jobs.dump_lists import build_lists, host_group
from miroir.jobs.pop_download import Downloader, Item, Pacer, Throttle
from miroir.records.model import Collection, Record
from miroir.records.store import write_records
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
