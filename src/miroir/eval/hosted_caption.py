"""T1 prints read by the hosted model, against the open reader: `miroir eval caption-hosted`.

The July index `full-f2`, where captions were last measured: 89.1 hit@10 on 138 prints. T1 tune
photos of publishable records only, as POP serves them, cached with their cosines by the
caption step of 2026-10-13, so no photo model runs. The model reads at most `PRINTS` prints,
the whole photo and the card with its print painted over. Each caption goes through the site's
`Engine.search`. No model here embeds words, so every arm ranks caption words by BM25 alone
(results.md: 88.4 hit@10 against 89.1 with the text vector): the arms compare with each other.
Answers are kept, so a rerun pays for nothing.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from miroir.caption import clean_caption
from miroir.config import SEED, Settings, eval_result_path
from miroir.eval.sets import load_queries
from miroir.images.mount import find_picture
from miroir.web.chat_model import caption_model
from miroir.web.engine import Engine, Floats, SearchRequest, load_engine, prepare_photo
from miroir.web.hosted_caption import caption_body, without_picture
from miroir.web.publishable import PUBLISHABLE_FILE, read_publishable

logger = logging.getLogger(__name__)

INDEX = "full-f2"
PRINTS = 20
FORMS = ("whole", "card")
HIT_AT = 10


class HeldCosines:
    """Stands for the gallery: the photo's cosines as cached, read by the row of the search."""

    def __init__(self, a7_rows: NDArray[np.float16], a3_rows: NDArray[np.float16]) -> None:
        self.a7_rows = a7_rows
        self.a3_rows = a3_rows
        self.row = 0

    def a7(self, query: Floats) -> Floats:
        del query
        return np.asarray(self.a7_rows[self.row], dtype=np.float32)

    def a3(self, query: Floats) -> Floats:
        del query
        return np.asarray(self.a3_rows[self.row], dtype=np.float32)

    def a7_row(self, row: int) -> Floats:
        return np.asarray(self.a7_rows[row], dtype=np.float32)

    def a3_row(self, row: int) -> Floats:
        return np.asarray(self.a3_rows[row], dtype=np.float32)


class _NoWords:
    """Caption words count by BM25 alone here: their text vector weighs nothing."""

    def image_a7(self, jpeg: bytes) -> Floats:
        raise NotImplementedError(str(len(jpeg)))

    def image_a3(self, jpeg: bytes) -> Floats:
        raise NotImplementedError(str(len(jpeg)))

    def text(self, text: str) -> Floats:
        del text
        return np.ones(768, dtype=np.float32)


def pick_prints(ids: Sequence[str], allowed: set[str], count: int, seed: int = SEED) -> list[str]:
    """`count` query ids in a seeded draw, publishable images only; `ids` are (query, image)."""
    kept = sorted(i for i in ids if i in allowed)
    random.Random(seed).shuffle(kept)
    return kept[:count]


def _answers(path: Path) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {f"{r['image_id']}|{r['form']}": r for r in rows}


def _read(
    settings: Settings, ids: Sequence[str], raw: Path, path: Path, max_usd: float
) -> dict[str, dict[str, object]]:
    """Each print read in each form; what is kept is not asked again; stops at `max_usd`."""
    model = caption_model(settings)
    done = _answers(path)
    spent = sum(float(str(r["usd"])) for r in done.values())
    for image_id in ids:
        jpeg = (raw / f"{image_id}.jpg").read_bytes()
        picture = find_picture(jpeg)
        for form in FORMS:
            key = f"{image_id}|{form}"
            if key in done or picture is None:
                continue
            if model is None:
                msg = "no model key in .env"
                raise RuntimeError(msg)
            if spent + 0.02 > max_usd:
                logger.warning("stopping at $%.3f", spent)
                return done
            photo = jpeg if form == "whole" else without_picture(jpeg, picture)
            start = time.monotonic()
            answer = asyncio.run(model.complete(caption_body(photo)))
            row: dict[str, object] = {
                "image_id": image_id,
                "form": form,
                "caption": clean_caption(answer.text),
                "seconds": round(time.monotonic() - start, 2),
                "usd": answer.cost_usd,
            }
            spent += answer.cost_usd
            done[key] = row
            with path.open("a", encoding="utf-8") as out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            logger.info("%s $%.3f: %s", key, spent, row["caption"])
    return done


def run_hosted(settings: Settings, *, max_usd: float) -> Path:
    folder = settings.web_index_dir(INDEX)
    archive = settings.data_root / "archive"
    queries = {q.query_image_id: q for q in load_queries(settings, "T1", "tune")}
    allowed = read_publishable(folder / PUBLISHABLE_FILE)
    photos = {i for i in queries if (archive / "raw" / f"{i}.jpg").exists()}
    ids = pick_prints(list(queries), {i for i in photos if allowed.allows(i)}, PRINTS)
    answers = _read(settings, ids, archive / "raw", archive / "captions-hosted.jsonl", max_usd)
    open_caption = {
        r["image_id"]: r["caption"]
        for r in map(
            json.loads,
            (archive / "captions-qwen3-vl-4b.jsonl").read_text(encoding="utf-8").splitlines(),
        )
    }
    held = np.load(archive / "photo-vectors.npz", allow_pickle=False)
    cosines = np.load(archive / "photo-cosines.npz", allow_pickle=False)
    row_of = {str(k): n for n, k in enumerate(held["keys"].tolist())}
    gallery = HeldCosines(cosines["a7"], cosines["a3"])
    engine: Engine = load_engine(folder, _NoWords(), gallery)
    text = replace(engine.routing.text, caption_a7=0.0, caption_bm25=1.0)
    engine.routing = replace(engine.routing, text=text)

    def hit(image_id: str, caption: str) -> bool:
        query = queries[image_id]
        jpeg = (archive / "raw" / f"{image_id}.jpg").read_bytes()
        row = row_of[photo_key(jpeg)]
        gallery.row = row
        response = engine.search(
            SearchRequest(
                image=jpeg,
                caption=caption,
                vectors=(held["a7"][row], held["a3"][row]),
                exclude_images=(image_id, *query.exclude_image_ids),
                limit=HIT_AT,
            )
        )
        return bool({c.entity_id for c in response.cards} & set(query.expected_entity_ids))

    scores: dict[str, dict[str, float]] = {}
    arms = {
        "no caption": dict.fromkeys(ids, ""),
        "qwen3-vl-4b": {i: str(open_caption.get(i, "")) for i in ids},
        **{
            f"mistral, {form}": {
                i: str(answers.get(f"{i}|{form}", {}).get("caption", "")) for i in ids
            }
            for form in FORMS
        },
    }
    for name, captions in arms.items():
        got = [hit(i, c) for i, c in captions.items()]
        scores[name] = {"prints": len(got), "hit@10": round(100 * float(np.mean(got)), 1)}
    stored = [i for i in queries if (archive / "raw" / f"{i}.jpg").exists()]
    every = {
        name: round(100 * float(np.mean([hit(i, c) for i, c in captions.items()])), 1)
        for name, captions in {
            "no caption": dict.fromkeys(stored, ""),
            "qwen3-vl-4b": {i: str(open_caption.get(i, "")) for i in stored},
        }.items()
    }
    seconds = sorted(float(str(r["seconds"])) for r in answers.values())
    out = {
        "index": INDEX,
        "tune_prints": scores,
        "all_tune_prints_hit@10": every,
        "seconds_p50": seconds[len(seconds) // 2] if seconds else None,
        "seconds_max": seconds[-1] if seconds else None,
        "usd": round(sum(float(str(r["usd"])) for r in answers.values()), 4),
        "captions": {
            i: {"qwen": open_caption.get(i, ""), **{f: arms[f"mistral, {f}"][i] for f in FORMS}}
            for i in ids
        },
    }
    path = eval_result_path("R3", "T1archive", "hosted-mistral-large-4")
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def photo_key(jpeg: bytes) -> str:
    """How the caption step of 2026-10-13 keyed a photo's cached vectors."""
    return hashlib.sha256(prepare_photo(jpeg)).hexdigest()
