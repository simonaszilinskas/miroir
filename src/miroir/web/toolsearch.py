"""The searches the conversation page's model calls (step H5), run where the engine runs.

They search the live index with a visitor's new photo, so they run beside the models: on
the GPU machine (`miroir.remote.search`), with fake models on the Mac. The offline
evaluation runs them over a bundle with each test photo's stored vectors
(`ToolQuery.vectors`, `ToolQuery.exclude_images`; `miroir.eval.offline`).

- image search: the photo's cosines from both models (`Engine.photo_cosines`), mixed per
  entity as the site mixes them (`ranking.fuse`), at G5's routed weight or the one asked for;
- text search: BM25 over record text, for words records write (a caption, a name, a
  commune); or, with `describe`, the site's own word search (EmbeddingGemma 2's text vector
  0.9, BM25 0.1, `Engine.words`), for what a thing looks like;
- view: each entity's images, closest to the photo first, so the page can show the model
  thumbnails (it checks which may go out, `miroir.web.publishable`);
- like: the records that look like one the model has already seen, by that record's own
  stored vectors (`Engine.stored_cosines`): no model runs, so it costs no embedding.

Filters favour by default: a matching entity gains `BOOST` on its 0-1 score, and a position
adds the soft prior of step H2. A hard cut happens only when the caller asks (H4's 10-photo
test: a hard filter on a wrong guess lost the answer).
"""

from __future__ import annotations

import difflib
import hashlib
import logging
import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from miroir.eval.bm25 import tokens
from miroir.images.colour import chroma_spread
from miroir.images.mount import crop_picture, find_picture
from miroir.records.bases import Base, base_of, place_key
from miroir.records.model import Collection
from miroir.web import facets, ranking
from miroir.web.catalog import CARD_SIDE, COLLECTION_LABELS, MATCHED_LABELS, display_url
from miroir.web.engine import Engine, PhotoCosines, prepare_photo, weighted
from miroir.web.nearby import Position

logger = logging.getLogger(__name__)

Floats = NDArray[np.float32]
Bools = NDArray[np.bool_]
Rows = NDArray[np.int64]

#: Added to an entity's 0-1 score when it matches a soft filter (H4's value).
BOOST = 0.25
#: Most entities one search lists, and the default.
MAX_TOP_K = 30
DEFAULT_TOP_K = 10
#: Images of one entity offered for the model to look at, closest first.
MODEL_IMAGES = 4
#: Side asked of the image service for a thumbnail the model sees.
THUMB_SIDE = 256
#: Photos whose cosines are kept, so a conversation's searches and looks embed each once.
#: Each holds two floats per image of the index (18 MB on all of POP).
PHOTOS_KEPT = 4
#: Words too common in period fields to tell records apart.
_PERIOD_NOISE = frozenset({"siecle", "quart", "moitie", "milieu", "debut", "fin", "annee"})


class SearchKind(StrEnum):
    IMAGE = "image"
    TEXT = "text"
    VIEW = "view"
    LIKE = "like"


@dataclass(frozen=True, slots=True)
class Near:
    latitude: float
    longitude: float
    km: float


@dataclass(frozen=True, slots=True)
class ToolFilters:
    """Every field given must match one of its values; an empty field matches all."""

    bases: tuple[Base, ...] = ()
    collections: tuple[str, ...] = ()
    """Keys of `catalog.COLLECTION_LABELS`: entities with a record there, as the page filters."""
    departements: tuple[str, ...] = ()
    communes: tuple[str, ...] = ()
    domains: tuple[str, ...] = ()
    periods: tuple[str, ...] = ()
    near: Near | None = None
    hard: bool = False
    """Keep only matching entities. False (the default): favour them."""

    @property
    def empty(self) -> bool:
        return self.near is None and not self.fields

    @property
    def fields(self) -> bool:
        """Some field other than `near` is given."""
        return bool(
            self.bases
            or self.collections
            or self.departements
            or self.communes
            or self.domains
            or self.periods
        )


@dataclass(frozen=True, slots=True)
class ToolQuery:
    kind: SearchKind
    image: bytes | None = None
    """The visitor's photo, or the part of it they framed. Image search and view."""
    text: str = ""
    describe: bool = False
    """Text search: the words describe the thing (the site's word search) rather than name
    it (BM25 alone). On T7's descriptions the site's search put the answer in the top 10
    17.6% of the time, BM25 alone 4.8% (results.md, step B)."""
    a7_weight: float | None = None
    """EmbeddingGemma 2's share, MegaLoc taking the rest; None: G5's routed weight."""
    filters: ToolFilters = field(default_factory=ToolFilters)
    top_k: int = DEFAULT_TOP_K
    entity_ids: tuple[str, ...] = ()
    """View: the entities to show. Like: the one entity to start from."""
    image_id: str | None = None
    """Like: the entity's image to start from (the one the model saw); None: its cover."""
    vectors: tuple[Floats, Floats] | None = None
    """Measurement only: the stored (EmbeddingGemma 2, MegaLoc) vectors of `image`, used
    instead of running the models on it (the offline agent, `miroir.eval.offline`)."""
    exclude_images: tuple[str, ...] = ()
    """Measurement only: images taken out of the index, such as a test query's own shoot.
    They never score and are never offered to the model."""


@dataclass(frozen=True, slots=True)
class ModelImage:
    image_id: str
    url: str


@dataclass(frozen=True, slots=True)
class Hit:
    """One entity a tool found, with what a result line and a result card need."""

    entity_id: str
    score: float
    base: str
    title: str
    place: str
    authors: str
    period: str
    collection: str
    collection_label: str
    pop_url: str
    image_url: str | None
    image_fallback_url: str | None
    matched: str | None
    photo_count: int
    images: tuple[ModelImage, ...]
    """Its images the model may be shown, closest to the photo first (the page checks which
    may leave)."""
    matches: bool = False
    """It matches the filters."""


@dataclass(frozen=True, slots=True)
class ToolHits:
    hits: tuple[Hit, ...]
    matching: int | None = None
    """Entities matching the filters, when there were any."""
    a7_weight: float | None = None
    bucket: str | None = None
    words_found: bool | None = None
    mount: bool = False
    """The photo is an archive print on its card: the print alone was searched."""
    near_ignored: bool = False
    """A position was given but the index knows no places."""
    unknown: tuple[str, ...] = ()
    """Filter values no record has, each said with the closest ones: nothing was searched."""


_BASES = tuple(Base)


@dataclass(frozen=True, slots=True)
class _Facts:
    """What filters read: each entity's base (its index in `_BASES`, -1 when unknown), and
    for each value a filter may name, the entities (catalog rows) that have it."""

    bases: NDArray[np.int8]
    collections: Mapping[str, Rows]
    communes: Mapping[str, Rows]
    departements: Mapping[str, Rows]
    domain_words: Mapping[str, Rows]
    period_words: Mapping[str, Rows]
    periods: Mapping[str, Rows]
    """Broad periods (`facets.PERIODS`)."""
    names: Mapping[str, str]
    """A commune's or département's name as records write it, by its key."""


class ToolSearch:
    """The tools' searches over one engine."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._facts: _Facts | None = None
        self._photos: OrderedDict[str, tuple[PhotoCosines, bool]] = OrderedDict()
        self._lock = threading.Lock()

    def warm(self) -> None:
        """Gather each entity's facts for the filters now (about 50 s on all of POP), so the
        first filtered search does not wait for it."""
        self._entity_facts()

    def run(self, query: ToolQuery) -> ToolHits:
        if query.kind is not SearchKind.VIEW and query.filters.fields:
            unknown = self.unknown(query.filters)
            if unknown:
                return ToolHits((), unknown=unknown)
        match query.kind:
            case SearchKind.IMAGE:
                return self._image(query)
            case SearchKind.TEXT:
                return self._text(query)
            case SearchKind.VIEW:
                return self._view(query)
            case SearchKind.LIKE:
                return self._like(query)

    # --- searches ------------------------------------------------------------------------------

    def _image(self, query: ToolQuery) -> ToolHits:
        if query.image is None:
            msg = "an image search needs a photo"
            raise ValueError(msg)
        cosines, mount = self._cosines(query.image, query.vectors)
        scope = self.scope(query)
        if scope is not None:
            cosines = self.engine.narrowed(cosines, scope)
        w = cosines.bucket.a7_weight if query.a7_weight is None else query.a7_weight
        w = min(max(w, 0.0), 1.0)
        catalog = self.engine.catalog
        a7, a3 = self._shown(cosines.a7, query), self._shown(cosines.a3, query)
        signals = [
            ranking.Signal(ranking.entity_max(a7, catalog), w),
            ranking.Signal(ranking.entity_max(a3, catalog), 1 - w),
        ]
        fused = ranking.fuse([s for s in signals if s.weight > 0])
        per_image = weighted(a7, a3, w)
        found = self._ranked(fused, per_image, query)
        return ToolHits(
            found.hits,
            found.matching,
            a7_weight=w,
            bucket=cosines.bucket.name,
            mount=mount,
            near_ignored=found.near_ignored,
        )

    def _text(self, query: ToolQuery) -> ToolHits:
        text = query.text.strip()
        if not text:
            msg = "a text search needs words"
            raise ValueError(msg)
        if query.describe:
            return self._described(text, query)
        catalog = self.engine.catalog
        per_record = self.engine.bm25.scores(text).astype(np.float32)
        if not bool((per_record > 0).any()):
            return ToolHits((), words_found=False)
        per_image = self._shown(catalog.image_words(per_record), query)
        # Only entities holding a word are listed.
        best = ranking.entity_max(per_image, catalog)
        fused = ranking.min_max(np.where(best > 0, best, -np.inf).astype(np.float32))
        found = self._ranked(fused, per_image, query)
        return ToolHits(
            found.hits, found.matching, words_found=True, near_ignored=found.near_ignored
        )

    def _described(self, text: str, query: ToolQuery) -> ToolHits:
        """The site's word search. When no record holds a word, the text vector alone ranks,
        as on the site, and `words_found` says so."""
        hidden = self._hidden(query)
        mask = np.ones(len(self.engine.catalog.images), dtype=bool) if hidden is None else ~hidden
        words = self.engine.words(text, mask)
        found = self._ranked(
            ranking.fuse(words.signals), self._shown(words.per_image, query), query
        )
        return ToolHits(
            found.hits, found.matching, words_found=words.found, near_ignored=found.near_ignored
        )

    def _like(self, query: ToolQuery) -> ToolHits:
        catalog = self.engine.catalog
        entity = catalog.entity_row.get(query.entity_ids[0]) if query.entity_ids else None
        if entity is None:
            msg = "a search by a record's image needs a known entity"
            raise ValueError(msg)
        row = self.start_row(entity, query.image_id)
        a7, a3 = self.engine.stored_cosines(row, self.scope(query))
        a7, a3 = self._shown(a7, query), self._shown(a3, query)
        w = 0.5 if query.a7_weight is None else min(max(query.a7_weight, 0.0), 1.0)
        signals = [
            ranking.Signal(ranking.entity_max(a7, catalog), w),
            ranking.Signal(ranking.entity_max(a3, catalog), 1 - w),
        ]
        fused = ranking.fuse([s for s in signals if s.weight > 0])
        fused[entity] = -np.inf  # the record itself is not news
        found = self._ranked(fused, weighted(a7, a3, w), query)
        return ToolHits(found.hits, found.matching, a7_weight=w, near_ignored=found.near_ignored)

    def start_row(self, entity: int, image_id: str | None) -> int:
        """The image a search by look starts from: the one the model saw when it belongs to
        the entity, else its cover (POP images before Commons photos)."""
        catalog = self.engine.catalog
        rows = [int(r) for r in catalog.entity_image_rows(entity)]
        if image_id is not None:
            row = catalog.image_row.get(image_id)
            if row is not None and row in rows:
                return row
        return min(
            rows,
            key=lambda r: (catalog.image_record[r] < 0, not catalog.images[r].is_cover, r),
        )

    def _view(self, query: ToolQuery) -> ToolHits:
        catalog = self.engine.catalog
        per_image: Floats | None = None
        if query.image is not None:
            cosines, _ = self._cosines(query.image, query.vectors)
            per_image = weighted(cosines.a7, cosines.a3, cosines.bucket.a7_weight)
        hidden = self._hidden(query)
        hits: list[Hit] = []
        for entity_id in dict.fromkeys(query.entity_ids):
            row = catalog.entity_row.get(entity_id)
            if row is None:
                continue
            hit = self._hit(row, per_image, 0.0, hidden=hidden)
            if hit is not None:
                hits.append(hit)
        return ToolHits(tuple(hits))

    def _cosines(
        self, image: bytes, vectors: tuple[Floats, Floats] | None = None
    ) -> tuple[PhotoCosines, bool]:
        """The photo's cosines with every image (its print alone when it shows an archive
        print on its card), and whether it did; kept for the last `PHOTOS_KEPT` photos.
        With `vectors`, the photo's stored ones stand in for the models."""
        key = hashlib.sha256(image).hexdigest()
        if vectors is not None:
            key += "+" + hashlib.sha256(vectors[0].tobytes() + vectors[1].tobytes()).hexdigest()
        with self._lock:
            if key in self._photos:
                self._photos.move_to_end(key)
                return self._photos[key]
        photo, mount = _print_alone(image) if self.engine.archive.crop else (image, False)
        if vectors is None:
            found = (self.engine.photo_cosines(photo), mount)
        else:
            engine = self.engine
            every = np.ones(len(engine.catalog.images), dtype=bool)
            chroma = chroma_spread(prepare_photo(photo))
            found = (engine.vector_cosines(*vectors, chroma, every, {}), mount)
        with self._lock:
            self._photos[key] = found
            while len(self._photos) > PHOTOS_KEPT:
                self._photos.popitem(last=False)
        return found

    def _hidden(self, query: ToolQuery) -> Bools | None:
        """The images `query` takes out of the index (None when it takes none)."""
        if not query.exclude_images:
            return None
        rows = self.engine.catalog.image_row
        out = np.zeros(len(self.engine.catalog.images), dtype=bool)
        out[[rows[i] for i in query.exclude_images if i in rows]] = True
        return out

    def scope(self, query: ToolQuery) -> Bools | None:
        """The images a search may answer with, when MegaLoc's shortlist comes from an index
        and something narrows them: hard filters and images taken out. Soft filters only
        favour, and a scan holds every cosine anyway: None then."""
        engine = self.engine
        filters = query.filters
        hidden = self._hidden(query)
        if engine.shortlists is None or (hidden is None and not filters.hard):
            return None
        keep = np.ones(len(engine.catalog.images), dtype=bool)
        if filters.hard:
            entities = self.mask(filters)
            if filters.near is not None and engine.places is not None:
                position = Position(filters.near.latitude, filters.near.longitude)
                entities = entities & engine.places.near(position, filters.near.km)
            keep &= entities[engine.catalog.image_entity]
        if hidden is not None:
            keep &= ~hidden
        return None if keep.all() else keep

    def _shown(self, per_image: Floats, query: ToolQuery) -> Floats:
        """`per_image` with the images `query` takes out at -inf."""
        hidden = self._hidden(query)
        if hidden is None:
            return per_image
        return np.where(hidden, -np.inf, per_image).astype(np.float32)

    # --- ranking and filters ---------------------------------------------------------------------

    def _ranked(self, fused: Floats, per_image: Floats, query: ToolQuery) -> _Ranked:
        filters = query.filters
        scores = fused.astype(np.float32, copy=True)
        mask = self.mask(filters)
        near_ignored = False
        prior: Floats | None = None
        if filters.near is not None:
            places = self.engine.places
            if places is None:
                near_ignored = True
            else:
                position = Position(filters.near.latitude, filters.near.longitude)
                if filters.hard:
                    mask &= places.near(position, filters.near.km)
                else:
                    # H2's soft prior: its 1 km scale for the default 2 km radius.
                    prior = places.prior(position, scale_km=max(filters.near.km / 2, 0.1))
        alive = np.isfinite(scores)
        if filters.hard:
            scores[~mask] = -np.inf
        else:
            if filters.fields:
                scores[mask & alive] += BOOST
            if prior is not None:
                scores = (scores + prior).astype(np.float32)
        top = ranking.top_entities(scores, min(max(query.top_k, 1), MAX_TOP_K))
        hidden = self._hidden(query)
        hits = [
            hit
            for row in top
            if (
                hit := self._hit(
                    int(row), per_image, float(scores[row]), matches=bool(mask[row]), hidden=hidden
                )
            )
        ]
        matching = None if filters.empty else int((mask & alive).sum())
        return _Ranked(tuple(hits), matching, near_ignored)

    def unknown(self, filters: ToolFilters) -> tuple[str, ...]:
        """Each filter value no record has, said with the closest values records have
        (a filter on it would favour nothing, or with hard, hide everything)."""
        facts = self._entity_facts()
        out: list[str] = []
        for field_name, values, index in (
            ("commune", filters.communes, facts.communes),
            ("departement", filters.departements, facts.departements),
        ):
            for value in values:
                if place_key(value) not in index:
                    close = _close(place_key(value), index)
                    out.append(_said(field_name, value, [facts.names.get(k, k) for k in close]))
        for value in filters.domains:
            words = tokens(value)
            if words and not any(w in facts.domain_words for w in words):
                out.append(_said("domain", value, _close(words[0], facts.domain_words)))
        for value in filters.periods:
            broad = facets.periods((value,))
            words = [w for w in tokens(value) if w not in _PERIOD_NOISE]
            known = any(p in facts.periods for p in broad)
            if not known and not any(w in facts.period_words for w in words):
                close = [*facts.periods][:4] if not words else _close(words[0], facts.period_words)
                out.append(_said("period", value, close))
        return tuple(out)

    def mask(self, filters: ToolFilters) -> Bools:
        """Entities that match every given field (`near` aside)."""
        n = self.engine.catalog.entity_count
        keep = np.ones(n, dtype=bool)
        if not filters.fields:
            return keep
        facts = self._entity_facts()
        if filters.bases:
            keep &= np.isin(facts.bases, [_BASES.index(b) for b in filters.bases])
        for index, wanted in (
            (facts.collections, set(filters.collections)),
            (facts.departements, {place_key(d) for d in filters.departements}),
            (facts.communes, {place_key(c) for c in filters.communes}),
            (facts.domain_words, set(tokens(" ".join(filters.domains)))),
        ):
            if wanted:
                keep &= _any(index, wanted, n)
        if filters.periods:
            broad = facets.periods(filters.periods)
            unbroad = [p for p in filters.periods if not facets.periods((p,))]
            words = set(tokens(" ".join(unbroad))) - _PERIOD_NOISE
            keep &= _any(facts.periods, broad, n) | _any(facts.period_words, words, n)
        return keep

    def _entity_facts(self) -> _Facts:
        if self._facts is not None:
            return self._facts
        catalog = self.engine.catalog
        bases = np.full(catalog.entity_count, -1, dtype=np.int8)
        collections: dict[str, list[int]] = {}
        communes: dict[str, list[int]] = {}
        depts: dict[str, list[int]] = {}
        domains: dict[str, list[int]] = {}
        period_words: dict[str, list[int]] = {}
        periods: dict[str, list[int]] = {}
        names: dict[str, str] = {}

        def add(index: dict[str, list[int]], keys: Iterable[str], row: int) -> None:
            for key in keys:
                rows = index.setdefault(key, [])
                if not rows or rows[-1] != row:
                    rows.append(row)

        for record, row in zip(catalog.records, map(int, catalog.record_entity), strict=True):
            if bases[row] < 0:
                bases[row] = _BASES.index(base_of(Collection(record.collection), record.entity_id))
            add(collections, (record.collection,), row)
            for place, index in ((record.commune, communes), (record.departement, depts)):
                if place:
                    key = place_key(place)
                    names.setdefault(key, place)
                    add(index, (key,), row)
            add(domains, tokens(" ".join((*record.domain, *record.denomination))), row)
            add(period_words, tokens(" ".join(record.period)), row)
            add(periods, facets.periods(record.period), row)
        self._facts = _Facts(
            bases=bases,
            collections=_rows(collections),
            communes=_rows(communes),
            departements=_rows(depts),
            domain_words=_rows(domains),
            period_words=_rows(period_words),
            periods=_rows(periods),
            names=names,
        )
        return self._facts

    # --- one entity ---------------------------------------------------------------------------

    def _hit(
        self,
        entity: int,
        per_image: Floats | None,
        score: float,
        *,
        matches: bool = False,
        hidden: Bools | None = None,
    ) -> Hit | None:
        catalog = self.engine.catalog
        rows = catalog.entity_image_rows(entity)
        if hidden is not None and len(rows):
            rows = rows[~hidden[rows]]
            if not len(rows):  # only hidden images: it cannot be found
                return None
        records = catalog.entity_records(entity)
        if not records:
            return None
        if per_image is None:
            ordered = sorted(
                (int(r) for r in rows), key=lambda r: (not catalog.images[r].is_cover, r)
            )
        else:
            ordered = sorted((int(r) for r in rows), key=lambda r: (-float(per_image[r]), r))
        pop = [r for r in ordered if catalog.image_record[r] >= 0]
        shown = catalog.images[pop[0]] if pop else None
        record = (catalog.record_of(pop[0]) if pop else None) or records[0]
        authors = list(dict.fromkeys(a for r in records for a in r.authors))
        periods = list(dict.fromkeys(p for r in records for p in r.period))
        matched = None
        if shown is not None and not shown.is_cover:
            matched = MATCHED_LABELS.get(shown.image_type, "Autre vue")
        return Hit(
            entity_id=catalog.entity_ids[entity],
            score=round(score, 4),
            base=base_of(Collection(record.collection), record.entity_id).value,
            title=record.display_title,
            place=record.place,
            authors=", ".join(authors[:2]),
            period=", ".join(periods[:2]),
            collection=record.collection,
            collection_label=COLLECTION_LABELS.get(record.collection, record.collection),
            pop_url=record.pop_url,
            image_url=None if shown is None else display_url(shown, CARD_SIDE),
            image_fallback_url=None if shown is None else shown.url,
            matched=matched,
            photo_count=len(pop),
            images=tuple(
                ModelImage(catalog.images[r].image_id, display_url(catalog.images[r], THUMB_SIDE))
                for r in ordered[:MODEL_IMAGES]
            ),
            matches=matches,
        )


@dataclass(frozen=True, slots=True)
class _Ranked:
    hits: tuple[Hit, ...]
    matching: int | None
    near_ignored: bool


def _close(key: str, known: Iterable[str]) -> list[str]:
    return difflib.get_close_matches(key, list(known), n=3, cutoff=0.7)


def _said(field_name: str, value: str, close: Iterable[str]) -> str:
    near = ", ".join(close)
    return f"unknown {field_name} {value!r}" + (f" (did you mean {near}?)" if near else "")


def _rows(index: Mapping[str, list[int]]) -> dict[str, Rows]:
    return {key: np.unique(np.asarray(rows, dtype=np.int64)) for key, rows in index.items()}


def _any(index: Mapping[str, Rows], keys: Iterable[str], n: int) -> Bools:
    """The entities that have one of `keys`."""
    out = np.zeros(n, dtype=bool)
    for key in keys:
        rows = index.get(key)
        if rows is not None:
            out[rows] = True
    return out


def _print_alone(data: bytes) -> tuple[bytes, bool]:
    """The print alone when the photo shows an archive print on its card."""
    try:
        picture = find_picture(data)
    except OSError as err:
        msg = f"cannot read the photo: {err}"
        raise ValueError(msg) from err
    if picture is None:
        return data, False
    return crop_picture(data, picture), True
