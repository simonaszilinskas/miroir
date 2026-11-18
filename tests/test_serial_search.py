"""A slow caption must not hold the one thread that embeds and ranks."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from miroir.config import Settings
from miroir.images.mount import Picture
from miroir.images.upload import UnreadablePhotoError
from miroir.jobs.openrouter import JSON, ChatAnswer
from miroir.web.app import site_notice
from miroir.web.chat_spend import MemorySpend
from miroir.web.engine import Engine, Floats, SearchRequest
from miroir.web.hosted_caption import HostedCaptions, hosted_captions
from miroir.web.serial_search import CAPTION_THREADS, SerialSearch
from tests import web_helpers as h

PICTURE = Picture(5, 5, 40, 30, 64, 48)
CAPTION = "BEAUNE (Côte-d'Or) Eglise Notre-Dame"


class _Slow:
    model = "mistral-large-4"

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.calls = 0

    async def complete(self, body: Mapping[str, JSON]) -> ChatAnswer:
        del body
        self.calls += 1
        await asyncio.sleep(self.seconds)
        return ChatAnswer(CAPTION, 0.001, 10, 10, "stop")


class _Watched:
    """Encoders that notice two embeddings at once."""

    def __init__(self, inner: h.RowEncoders) -> None:
        self.inner = inner
        self.running = 0
        self.most = 0
        self.lock = threading.Lock()

    def image_a7(self, jpeg: bytes) -> Floats:
        with self.lock:
            self.running += 1
            self.most = max(self.most, self.running)
        time.sleep(0.02)
        with self.lock:
            self.running -= 1
        return self.inner.image_a7(jpeg)

    def image_a3(self, jpeg: bytes) -> Floats:
        return self.inner.image_a3(jpeg)

    def text(self, text: str) -> Floats:
        return self.inner.text(text)


def _engine(seconds: float, monkeypatch: pytest.MonkeyPatch) -> tuple[Engine, _Slow]:
    engine, _ = h.engine()
    model = _Slow(seconds)
    engine.captions = HostedCaptions(model, MemorySpend(), day_usd=1.0, wait_s=5.0)
    monkeypatch.setattr("miroir.web.engine.picture_in", lambda _photo: PICTURE)
    return engine, model


def _searches(engine: Engine) -> tuple[SerialSearch, ThreadPoolExecutor]:
    one = ThreadPoolExecutor(max_workers=1)
    return SerialSearch(engine, one), one


def test_a_second_visitor_gets_answers_while_the_first_waits_for_a_caption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, model = _engine(0.6, monkeypatch)
    searches, one = _searches(engine)
    done: list[str] = []

    async def visit(name: str, request: SearchRequest) -> None:
        await searches.search(request)
        done.append(name)

    async def both() -> None:
        first = asyncio.create_task(visit("print", SearchRequest(image=h.photo(10))))
        await asyncio.sleep(0.05)
        start = time.monotonic()
        await visit("other", SearchRequest(image=h.photo(10), mount=False))
        assert time.monotonic() - start < 0.4
        await first

    asyncio.run(both())
    one.shutdown()
    assert done == ["other", "print"]
    assert model.calls == 1


def test_the_caption_read_beside_the_search_reaches_its_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, model = _engine(0.01, monkeypatch)
    searches, one = _searches(engine)
    response = asyncio.run(searches.search(SearchRequest(image=h.photo(10))))
    one.shutdown()
    assert response.caption == CAPTION
    assert response.caption_read
    assert response.caption_sent_to == "Mistral Large 4"
    assert model.calls == 1


def test_embedding_stays_one_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _ = _engine(0.01, monkeypatch)
    watched = _Watched(engine.encoders)  # pyright: ignore[reportArgumentType]
    engine.encoders = watched
    searches, one = _searches(engine)

    async def many() -> None:
        requests = [SearchRequest(image=h.photo(10)) for _ in range(4)]
        await asyncio.gather(*(searches.search(r) for r in requests))

    asyncio.run(many())
    one.shutdown()
    assert watched.most == 1


def test_prints_waiting_leave_room_for_other_visitors(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _ = _engine(0.4, monkeypatch)
    searches, one = _searches(engine)

    async def crowd() -> None:
        prints = [
            asyncio.create_task(searches.search(SearchRequest(image=h.photo(10))))
            for _ in range(CAPTION_THREADS + 2)
        ]
        await asyncio.sleep(0.05)
        start = time.monotonic()
        await searches.search(SearchRequest(image=h.photo(10), mount=False))
        assert time.monotonic() - start < 0.3
        await asyncio.gather(*prints)

    asyncio.run(crowd())
    one.shutdown()


def test_a_caption_already_given_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, model = _engine(0.01, monkeypatch)
    searches, one = _searches(engine)
    asyncio.run(searches.search(SearchRequest(image=h.photo(10), caption="Lyon")))
    one.shutdown()
    assert model.calls == 0


def test_an_unreadable_photo_fails_where_it_always_did(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, model = _engine(0.01, monkeypatch)
    searches, one = _searches(engine)
    with pytest.raises(UnreadablePhotoError):
        asyncio.run(searches.search(SearchRequest(image=b"not a photo")))
    one.shutdown()
    assert model.calls == 0


def test_a_cap_of_zero_turns_the_reader_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MIROIR_CAPTION_DAY_USD", "0")
    settings = Settings(_env_file=None, mistral_api_key="k")  # pyright: ignore[reportCallIssue]
    assert settings.caption_day_usd == 0
    assert hosted_captions(settings, tmp_path / "days.json") is None
    assert site_notice(gpu=False, form=True, captions=False) is not None


def test_a_cap_above_zero_makes_a_reader(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, mistral_api_key="k", caption_day_usd=0.1)  # pyright: ignore[reportCallIssue]
    assert isinstance(hosted_captions(settings, tmp_path / "days.json"), HostedCaptions)


def test_no_key_makes_no_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    settings = Settings(_env_file=None)  # pyright: ignore[reportCallIssue]
    assert hosted_captions(settings, tmp_path / "days.json") is None


def test_two_prints_can_wait_at_once() -> None:
    model = _Slow(0.2)
    reader = HostedCaptions(model, MemorySpend(), day_usd=1.0)
    photo = h.photo(10)
    start = time.monotonic()
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda _: reader.reading(photo), range(2)))
    assert time.monotonic() - start < 0.35
