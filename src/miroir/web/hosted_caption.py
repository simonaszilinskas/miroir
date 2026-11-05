"""An archive print's caption read by the hosted model, on a machine with no GPU for Qwen3-VL.

The Mistral model of the agentic search (`miroir.web.chat_model`), the prompt of the open
reader (`miroir.caption.CAPTION_QUESTION`). Only a photo `images.mount` took for a print on its
card comes here, one call a photo, under a small cap per day (`Settings.caption_day_usd`). The
print itself is painted over and stays at home: on 20 T1 prints the card alone found as many
right answers as the whole photo (results.md, "T1 prints read by the hosted model").
Over the cap, without an answer in `CAPTION_WAIT_S`, or on any refusal the search goes on
without the caption. `CaptionReading.sent_to` says when the photo left, so the page can say so.

A wait of 8 to 36 s must not hold the site's one search thread: `miroir.web.serial_search`
reads the caption before that thread starts the search. `reading` may run in several threads.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image as PILImage
from PIL import ImageOps

from miroir.caption import CAPTION_QUESTION, CAPTION_SIDE, clean_caption
from miroir.config import Settings
from miroir.images.fetch import JPEG_QUALITY
from miroir.images.mount import Picture
from miroir.jobs.openrouter import JSON
from miroir.web.chat_model import ChatModel, ModelError, caption_model
from miroir.web.chat_spend import Budget, FileSpend, Hold, Limits, SpendStore

logger = logging.getLogger(__name__)

MODEL_LABEL = "Mistral Large 4"
#: Seconds a search waits for the caption (the card alone: 12 s at the 90th percentile, 2026-11-05).
CAPTION_WAIT_S = 20.0
#: What a call is held as until its cost is known, and counted as if no answer tells.
GUESS_USD = 0.01


@dataclass(frozen=True, slots=True)
class CaptionReading:
    text: str
    """The caption line, "" when none came."""
    sent_to: str | None
    """The outside model the photo went to; None when it left the machine for nobody."""
    seconds: float = 0.0


def data_url(jpeg: bytes) -> str:
    """The photo, at most `CAPTION_SIDE` on its long side as the open reader sees it."""
    with PILImage.open(io.BytesIO(jpeg)) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    image.thumbnail((CAPTION_SIDE, CAPTION_SIDE), PILImage.Resampling.LANCZOS)
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=JPEG_QUALITY)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


def without_picture(jpeg: bytes, picture: Picture) -> bytes:
    """The card alone: the print painted over in the card's own tone, so the caption can be
    read with the print itself left at home."""
    with PILImage.open(io.BytesIO(jpeg)) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    box = picture.scaled(image.width, image.height)
    red, green, blue = image.resize((1, 1), box=(0, 0, 4, 4)).tobytes()
    image.paste((red, green, blue), (box.left, box.top, box.right, box.bottom))
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=JPEG_QUALITY)
    return out.getvalue()


def caption_body(jpeg: bytes) -> dict[str, JSON]:
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": CAPTION_QUESTION},
                    {"type": "image_url", "image_url": {"url": data_url(jpeg)}},
                ],
            }
        ]
    }


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


class HostedCaptions:
    """A `CaptionReader` that calls the model; `reading` also says where the photo went."""

    def __init__(
        self,
        model: ChatModel,
        store: SpendStore,
        *,
        day_usd: float,
        wait_s: float = CAPTION_WAIT_S,
        today: Callable[[], str] = _today,
    ) -> None:
        self._model = model
        self._budget = Budget(store, Limits(day_usd, day_usd), today)
        self._wait_s = wait_s
        self._lock = threading.Lock()

    def read(self, jpeg: bytes) -> str:
        return self.reading(jpeg).text

    def reading(self, jpeg: bytes, picture: Picture | None = None) -> CaptionReading:
        """The caption of a photo, with the `picture` on it left out."""
        start = time.monotonic()
        with self._lock:  # the holds are one count, whichever thread asks
            hold = asyncio.run(self._budget.hold(0.0, GUESS_USD))
        if not isinstance(hold, Hold):
            logger.info("captions: over the day's cap")
            return CaptionReading("", None)
        sent = jpeg if picture is None else without_picture(jpeg, picture)
        text, usd = asyncio.run(self._ask(caption_body(sent)))
        with self._lock:
            asyncio.run(self._budget.settle(hold, usd))
        return CaptionReading(text, MODEL_LABEL, round(time.monotonic() - start, 2))

    async def _ask(self, body: dict[str, JSON]) -> tuple[str, float]:
        """The line and what it cost, "" when no answer came."""
        try:
            answer = await asyncio.wait_for(self._model.complete(body), self._wait_s)
        except ModelError as err:
            logger.warning("caption not read: %s", err)
            return "", GUESS_USD if err.maybe_billed else 0.0
        except TimeoutError:
            logger.warning("caption not read in %.0f s", self._wait_s)
            return "", GUESS_USD  # the call runs on, and is paid for
        return clean_caption(answer.text), answer.cost_usd


def hosted_captions(settings: Settings, spend_file: Path) -> HostedCaptions | None:
    """The reader for a site with no GPU. None with no key, or with `caption_day_usd` at 0, the
    off switch: nothing is ever sent, and the page says captions are not read."""
    model = caption_model(settings)
    if model is None or settings.caption_day_usd <= 0:
        return None
    return HostedCaptions(model, FileSpend(spend_file), day_usd=settings.caption_day_usd)
