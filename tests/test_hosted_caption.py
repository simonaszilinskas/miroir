"""Captions read by the hosted model on a machine without a GPU."""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Mapping

import pytest
from PIL import Image as PILImage
from pydantic import SecretStr

from miroir.config import Settings
from miroir.eval.hosted_caption import pick_prints
from miroir.images.mount import Picture
from miroir.jobs.openrouter import JSON, ChatAnswer
from miroir.web.app import site_notice
from miroir.web.archive import SITE_ARCHIVE
from miroir.web.chat_model import MistralModel, ModelError, caption_model
from miroir.web.chat_spend import MemorySpend
from miroir.web.engine import SearchRequest
from miroir.web.hosted_caption import HostedCaptions, data_url, without_picture
from tests import web_helpers as h


def _answer(text: str, usd: float = 0.002) -> ChatAnswer:
    return ChatAnswer(text, usd, 300, 50, "stop")


class _Model:
    model = "mistral-large-4"

    def __init__(self, answer: ChatAnswer | Exception | None = None, delay: float = 0) -> None:
        self.answer = answer or _answer("BEAUNE (Côte-d'Or) Eglise Notre-Dame")
        self.delay = delay
        self.bodies: list[Mapping[str, JSON]] = []

    async def complete(self, body: Mapping[str, JSON]) -> ChatAnswer:
        self.bodies.append(body)
        await asyncio.sleep(self.delay)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _reader(model: _Model, **kw: object) -> tuple[HostedCaptions, MemorySpend]:
    spend = MemorySpend()
    kw = {"day_usd": 0.5, "wait_s": 1.0, **kw}
    return HostedCaptions(model, spend, today=lambda: "d", **kw), spend  # pyright: ignore[reportArgumentType]


def test_a_print_is_read_and_says_who_saw_it() -> None:
    model = _Model()
    reader, _ = _reader(model)
    reading = reader.reading(h.photo(10))
    assert reading.text == "BEAUNE (Côte-d'Or) Eglise Notre-Dame"
    assert reading.sent_to == "Mistral Large 4"
    sent = json.dumps(model.bodies[0])
    assert "image_url" in sent
    assert "Recopie mot pour mot" in sent


def test_only_one_photo_goes_out() -> None:
    model = _Model()
    _reader(model)[0].reading(h.photo(10))
    assert json.dumps(model.bodies[0]).count('"type": "image_url"') == 1


def test_spending_is_counted_and_the_cap_stops_the_call() -> None:
    model = _Model(_answer("LYON", usd=0.03))
    reader, spend = _reader(model, day_usd=0.035)
    assert reader.reading(h.photo(10)).text == "LYON"
    assert asyncio.run(spend.spent("d")) == pytest.approx(0.03)
    over = reader.reading(h.photo(10))
    assert over.text == ""
    assert over.sent_to is None
    assert len(model.bodies) == 1


def test_a_refused_call_leaves_no_caption_but_says_the_photo_went() -> None:
    model = _Model(ModelError("busy"))
    reading = _reader(model)[0].reading(h.photo(10))
    assert reading.text == ""
    assert reading.sent_to == "Mistral Large 4"


def test_a_slow_model_does_not_hold_the_search() -> None:
    reading = _reader(_Model(delay=5), wait_s=0.05)[0].reading(h.photo(10))
    assert reading.text == ""


def test_no_caption_on_the_card_is_an_empty_line() -> None:
    assert _reader(_Model(_answer("AUCUNE")))[0].reading(h.photo(10)).text == ""


def test_the_photo_goes_small() -> None:
    assert data_url(h.photo(10)).startswith("data:image/jpeg;base64,")


def test_a_search_with_no_print_sends_nothing() -> None:
    engine, _ = h.engine()
    model = _Model()
    engine.captions = HostedCaptions(model, MemorySpend(), day_usd=1.0)
    response = engine.search(SearchRequest(image=h.photo(10)))
    assert model.bodies == []
    assert response.caption_sent_to is None


def test_a_print_says_where_it_went(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _ = h.engine()
    model = _Model()
    engine.captions = HostedCaptions(model, MemorySpend(), day_usd=1.0)
    engine.archive = SITE_ARCHIVE
    monkeypatch.setattr("miroir.web.engine.picture_in", lambda _photo: _PICTURE)
    response = engine.search(SearchRequest(image=h.photo(10)))
    assert response.caption_read
    assert response.caption == "BEAUNE (Côte-d'Or) Eglise Notre-Dame"
    assert response.caption_sent_to == "Mistral Large 4"


def test_the_print_stays_home_when_its_place_is_known() -> None:
    model = _Model()
    image = PILImage.new("RGB", (64, 48), (220, 220, 220))
    image.paste((10, 10, 10), (5, 5, 40, 30))
    data = io.BytesIO()
    image.save(data, format="JPEG", quality=95)
    photo = data.getvalue()
    reader, _ = _reader(model)
    reader.reading(photo)
    whole = json.dumps(model.bodies[0])
    reader.reading(photo, _PICTURE)
    assert json.dumps(model.bodies[1]) != whole


def test_a_caption_given_by_the_visitor_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _ = h.engine()
    model = _Model()
    engine.captions = HostedCaptions(model, MemorySpend(), day_usd=1.0)
    monkeypatch.setattr("miroir.web.engine.picture_in", lambda _photo: _PICTURE)
    response = engine.search(SearchRequest(image=h.photo(10), caption=""))
    assert model.bodies == []
    assert response.caption_sent_to is None


_PICTURE = Picture(5, 5, 40, 30, 64, 48)


def test_a_photo_without_its_picture_keeps_the_card_only() -> None:
    photo = PILImage.new("RGB", (40, 40), (200, 200, 200))
    photo.paste((10, 10, 10), (10, 10, 30, 30))
    data = io.BytesIO()
    photo.save(data, format="JPEG", quality=95)
    blanked = without_picture(data.getvalue(), Picture(10, 10, 30, 30, 40, 40))
    with PILImage.open(io.BytesIO(blanked)) as opened:
        assert min(opened.convert("L").tobytes()) > 150


def test_captions_go_to_mistral_itself_before_openrouter() -> None:
    both = Settings(mistral_api_key=SecretStr("m"), openrouter_api_key=SecretStr("o"))
    assert isinstance(caption_model(both), MistralModel)


def test_only_publishable_prints_are_picked_and_the_draw_is_seeded() -> None:
    ids = [f"i{n}" for n in range(30)]
    allowed = {f"i{n}" for n in range(0, 30, 2)}
    picked = pick_prints(ids, allowed, 5, seed=1)
    assert len(picked) == 5
    assert set(picked) <= allowed
    assert picked == pick_prints(ids, allowed, 5, seed=1)


def test_the_notice_says_only_what_is_really_missing() -> None:
    assert site_notice(gpu=True, form=False, captions=False) is None
    assert site_notice(gpu=False, form=True, captions=True) is None
    only_captions = site_notice(gpu=False, form=True, captions=False)
    assert only_captions is not None
    assert "Mode dégradé" not in only_captions
    assert "légende" in only_captions
    older = site_notice(gpu=False, form=False, captions=True)
    assert older is not None
    assert "Mode dégradé" in older
    assert "légende" not in older
    assert "légende" in (site_notice(gpu=False, form=False, captions=False) or "")
