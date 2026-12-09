"""One search: a photo and/or words, plus filters, in; cards, each with its level, out.

`Engine` holds the catalog, the routing and the gallery vectors. The models sit behind two
small interfaces so the same engine runs on the GPU machine (`miroir.remote.search`)
and on the Mac with fake models (`miroir.web.fake`, tests, `miroir web dev`).
"""

from __future__ import annotations

import io
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from PIL import Image as PILImage

from miroir.caption import CaptionPlace, Gazetteer, clean_caption
from miroir.eval.bm25 import Bm25, record_text
from miroir.images.colour import chroma_spread
from miroir.images.fetch import JPEG_QUALITY, LONG_SIDE
from miroir.images.mount import Picture, cut_picture, picture_in
from miroir.images.upload import UnreadablePhotoError, open_photo, open_upload
from miroir.web import ranking
from miroir.web.archive import SITE_ARCHIVE, ArchiveRule, CaptionReader, gazetteer
from miroir.web.catalog import (
    CARD_SIDE,
    CATALOG_FILE,
    COLLECTION_LABELS,
    MATCHED_LABELS,
    Catalog,
    CatalogRecord,
    Filters,
    display_url,
    read_catalog,
)
from miroir.web.crops import CropIndex, CropStore, has_crops, read_crops
from miroir.web.hosted_caption import CaptionReading, HostedCaptions
from miroir.web.levels import (
    LEVEL_LABELS,
    LEVELS_FILE,
    WORDS_ROUTE,
    Level,
    Levels,
    gap_of,
    read_levels,
)
from miroir.web.nearby import NEAR_KM, PLACES_FILE, EntityPlaces, Position, read_places
from miroir.web.ranking import PhotoRanking, rank_photo, weighted
from miroir.web.rights import Rights, read_rights
from miroir.web.routing import (
    GUESS_FILE,
    ROUTING_FILE,
    Bucket,
    Guess,
    PhotoType,
    Routing,
    TextWeights,
    read_guess,
    read_routing,
    route,
)
from miroir.web.store import (
    A7_SCAN_FILE,
    EXACT_FILE,
    A7Scan,
    DiskExact,
    ExactVectors,
    read_a7_scan,
    read_disk_exact,
    read_exact,
    shortlist_cosines,
    top_rows,
)
from miroir.web.sure import SURE_FILE, SureRule, read_sure
from miroir.web.vector_index import (
    A3_INDEX_FILE,
    CROPS_INDEX_FILE,
    BundleForm,
    ImageShortlist,
    IndexedCrops,
    read_form,
    read_index,
)

logger = logging.getLogger(__name__)

Floats = NDArray[np.float32]

#: Cards per page of results.
RESULTS = 24
#: Longest text query kept, in characters.
MAX_TEXT = 300
#: Cards the first card's gap is measured over (`miroir.web.levels`).
GAP_OVER = 30
A7_FILE = "a7.npy"
A3_FILE = "a3.npy"
#: Optional: MegaLoc vectors stored reduced (PCA). Holds `mean` and `components`.
A3_PROJECTION_FILE = "a3_projection.npz"


class Encoders(Protocol):
    """The two models, as the gallery was embedded with them."""

    def image_a7(self, jpeg: bytes) -> Floats:
        """EmbeddingGemma 2 vector of a photo."""
        ...

    def image_a3(self, jpeg: bytes) -> Floats:
        """MegaLoc vector of a photo, before any projection. Kept apart from `image_a7` so a
        search whose routing gives MegaLoc no weight need not run it."""
        ...

    def text(self, text: str) -> Floats:
        """EmbeddingGemma 2 vector of a search query."""
        ...


class GalleryVectors(Protocol):
    def a7(self, query: Floats) -> Floats:
        """Cosine of the query with every image's EmbeddingGemma 2 vector, in catalog order."""
        ...

    def a3(self, query: Floats) -> Floats:
        """The same for MegaLoc (after the projection, when the index has one)."""
        ...

    def a7_row(self, row: int) -> Floats:
        """One image's stored EmbeddingGemma 2 vector (no model runs)."""
        ...

    def a3_row(self, row: int) -> Floats:
        """One image's stored MegaLoc vector, in the space `a3` searches."""
        ...


@dataclass(frozen=True, slots=True)
class Projection:
    """A linear map applied to MegaLoc query vectors, when the index stores them reduced."""

    mean: Floats
    components: Floats
    """Shape (reduced dim, 8448)."""

    def apply(self, vector: Floats) -> Floats:
        return unit(((vector - self.mean) @ self.components.T).astype(np.float32))


@dataclass(frozen=True, slots=True)
class SearchRequest:
    image: bytes | None = None
    """The photo (or the part of it the person boxed), any format Pillow reads."""
    text: str = ""
    filters: Filters = field(default_factory=Filters)
    limit: int = RESULTS
    position: Position | None = None
    """Where the person stands, when they chose to share it (step H2). Used, never kept."""
    mount: bool = True
    """Look for an archive mount around the photo and search the print alone."""
    caption: str | None = None
    """The mount's caption as the person corrected it ("" when they removed it). None: read
    it from the photo when it has a mount."""
    exclude_images: tuple[str, ...] = ()
    """Measurement only (not in the API): images taken out of the gallery, such as a test
    query's own shoot."""
    vectors: tuple[Floats, Floats] | None = None
    """Measurement only (not in the API): the photo's stored (EmbeddingGemma 2, MegaLoc)
    vectors, used instead of running the models on it (the offline agent,
    `miroir.eval.offline`)."""
    reading: CaptionReading | None = None
    """Not in the API: the caption already read, away from the search thread
    (`miroir.web.serial_search`)."""


@dataclass(frozen=True, slots=True)
class Card:
    """One building or object (functional spec §6)."""

    entity_id: str
    title: str
    place: str
    collection: str
    collection_label: str
    pop_url: str
    image_url: str | None
    """The entity's POP image that best matches the query. A Commons photo may have matched
    best: it helps the search but is never shown. None when the entity has no POP image."""
    image_fallback_url: str | None
    """The same file straight from the bucket, if the first URL fails."""
    matched: str | None
    """How the image shown differs from the cover ("Détail", "Revers"...), or None."""
    photo_count: int
    """Its POP images."""
    score: float
    level: Level
    level_label: str
    """How close it is, in the visitor's words ("Très proche", "Proche", "Ressemblance")."""
    rights: str | None = None
    """Why its record is closed, in the visitor's words; None for an open record."""


@dataclass(frozen=True, slots=True)
class SearchResponse:
    mode: str
    """"photo", "text" or "photo+text"."""
    confidence: float | None
    """Photo searches: the first card's routed mix of raw cosines. None for words only."""
    guessed_type: str | None
    bucket: str | None
    chroma: float | None
    """The photo's chroma spread (`images.colour`): near 0 for black and white."""
    cards: tuple[Card, ...]
    timings_ms: dict[str, float] = field(default_factory=dict[str, float])
    nearby: int | None = None
    """With a position: entities known within `near_km` of it (the near ones rank higher)."""
    near_km: float | None = None
    words_found: bool | None = None
    """Searches with words: whether any record holds one of them. When none does, the
    cards come from the text vector alone, and the page says so."""
    mount: bool = False
    """The photo shows an archive print on its card (`images.mount`): its caption was read."""
    picture: tuple[float, float, float, float] | None = None
    """The print found inside an archive mount (left, top, right, bottom, in shares of the
    photo), which was searched instead of the whole photo."""
    caption: str | None = None
    """The mount's caption the search used, read or as the person gave it."""
    caption_read: bool = False
    """The caption was read from the photo in this search (not given by the person)."""
    caption_place: str | None = None
    """The commune the caption names, as the index writes it; buildings near it rank higher."""
    caption_sent_to: str | None = None
    """The outside model the photo went to, to read its caption; the page says so."""


class Engine:
    def __init__(
        self,
        *,
        catalog: Catalog,
        routing: Routing,
        guess: Guess,
        encoders: Encoders,
        gallery: GalleryVectors,
        projection: Projection | None = None,
        exact: ExactVectors | None = None,
        shortlists: ImageShortlist | None = None,
        rights: Rights | None = None,
        places: EntityPlaces | None = None,
        sure: SureRule | None = None,
        levels: Levels | None = None,
        captions: CaptionReader | None = None,
        archive: ArchiveRule = SITE_ARCHIVE,
        crops: CropIndex | None = None,
    ) -> None:
        self.catalog = catalog
        self.places = places
        self.routing = routing
        self.guess = guess
        self.encoders = encoders
        self.gallery = gallery
        self.projection = projection
        self.exact = exact
        """MegaLoc whole in host memory or on disk (`miroir.web.store`): the GPU or an index
        then shortlists images, and the shortlisted ones are scored exactly from here."""
        self.rights = rights
        """Why closed records are closed; None for a bundle that does not say."""
        self.shortlists = shortlists
        """A bundle with a form: MegaLoc's shortlist comes from an index, with no scan."""
        self.crops = crops
        """Crop vectors (`miroir.web.crops`): a photo of a part finds its whole."""
        self.use_crops = True
        """Off: search as a bundle without crops (measurements compare both)."""
        self.sure = sure
        """The older rule a bundle without `levels.json` falls back on (objects)."""
        self.levels = levels
        self.captions = captions
        self.archive = archive
        self.gazetteer: Gazetteer | None = None if places is None else gazetteer(catalog, places)
        start = time.monotonic()
        self.bm25 = Bm25([record_text(r) for r in catalog.records])
        logger.info(
            "BM25 over %d records in %.1f s", len(catalog.records), time.monotonic() - start
        )

    def search(self, request: SearchRequest) -> SearchResponse:
        start = time.monotonic()
        text = request.text.strip()[:MAX_TEXT]
        if request.image is None and not text:
            msg = "a search needs a photo or words"
            raise ValueError(msg)
        timings: dict[str, float] = {}
        mask = self._mask(request)
        signals: list[ranking.Signal] = []
        per_image: Floats | None = None
        photo: _Photo | None = None
        words_found: bool | None = None
        archive = _Archive()
        if request.image is not None:
            archive, photo = self._photo_of_request(request, mask, timings)
            signals += photo.signals
            per_image = photo.per_image
        if archive.caption and self.archive.words > 0:
            weights = self.routing.text.for_caption()
            words = self._words(archive.caption, mask, timings, weights, key="caption")
            signals += [
                ranking.Signal(s.per_entity, s.weight * self.archive.words) for s in words.signals
            ]
        if text:
            words = self._words(text, mask, timings, self.routing.text)
            words_found = words.found
            scale = 1.0 if photo is None else self.routing.text.refine
            signals += [ranking.Signal(s.per_entity, s.weight * scale) for s in words.signals]
            if per_image is None:
                per_image = words.per_image
        assert per_image is not None
        tick = time.monotonic()
        unplaced = ranking.fuse(signals)
        place = archive.place if self.archive.place_bonus > 0 else None
        fused, nearby = self._near(unplaced, place, request.position)
        top = ranking.top_entities(fused, max(1, min(request.limit, 100)))
        levels = self._levels(photo, unplaced, fused, top)
        cards = tuple(
            card
            for row, level in zip(top, levels, strict=True)
            if (card := self._card(int(row), per_image, mask, float(fused[row]), level)) is not None
        )
        confidence = None
        if photo is not None and len(top):
            confidence = photo.confidence(int(top[0]))
        timings["rank"] = _ms(tick)
        timings["total"] = _ms(start)
        return SearchResponse(
            mode="photo+text" if photo and text else ("photo" if photo else "text"),
            confidence=confidence,
            guessed_type=None if photo is None else photo.photo_type.value,
            bucket=None if photo is None else photo.bucket,
            chroma=None if photo is None else photo.chroma,
            cards=cards,
            timings_ms=timings,
            nearby=nearby,
            near_km=None if nearby is None else NEAR_KM,
            words_found=words_found,
            mount=archive.mount,
            picture=archive.box,
            caption=archive.caption or None,
            caption_read=archive.read,
            caption_place=None if place is None else place.label,
            caption_sent_to=archive.sent_to,
        )

    def print_to_read(self, request: SearchRequest) -> Picture | None:
        """The print on a card whose caption an outside model should read before the search.
        Cheap: no model. An unreadable photo gives None, and `search` then says what is wrong."""
        unread = request.caption is None and request.mount and request.reading is None
        if request.image is None or not unread or not isinstance(self.captions, HostedCaptions):
            return None
        try:
            return picture_in(open_upload(request.image))
        except UnreadablePhotoError:
            return None

    def read_ahead(self, request: SearchRequest, picture: Picture) -> SearchRequest:
        """`request` with its caption read: slow, and touches nothing the search thread owns."""
        if request.image is None or not isinstance(self.captions, HostedCaptions):
            return request
        return replace(request, reading=self.captions.reading(request.image, picture))

    def photo_scores(self, request: SearchRequest) -> Floats:
        """Measurement: the photo's routed score per entity, as `search` ranks it before
        words, a caption or a position count (-inf for an entity filtered or hidden)."""
        _, photo = self._photo_of_request(request, self._mask(request), {})
        return photo.ranking.fused

    def _mask(self, request: SearchRequest) -> NDArray[np.bool_]:
        mask = self.catalog.image_mask(request.filters)
        if request.exclude_images:
            row = self.catalog.image_row
            mask = mask.copy()
            mask[[row[i] for i in request.exclude_images if i in row]] = False
        return mask

    def _photo_of_request(
        self, request: SearchRequest, mask: NDArray[np.bool_], timings: dict[str, float]
    ) -> tuple[_Archive, _Photo]:
        """The photo's mount and caption, and its two signals (from `request.vectors` when it
        brings stored ones)."""
        archive = self._archive(request, timings)
        if request.vectors is None:
            return archive, self._photo(archive.query, mask, timings)
        a7, a3 = request.vectors
        chroma = chroma_spread(archive.query)
        return archive, self.photo_of(self.vector_cosines(a7, a3, chroma, mask, timings))

    def _levels(
        self, photo: _Photo | None, unplaced: Floats, fused: Floats, top: ranking.Ints
    ) -> list[Level]:
        """Each card's level (`miroir.web.levels`). A photo search reads the first card's
        routed cosines against the photo's own top cards (the photo-only ranking the levels
        were set on, `miroir.eval.levels`), whatever words, a caption or a position change in
        the order; words alone read the fused score, before any position bonus."""
        if not len(top):
            return []
        if photo is not None:
            route = photo.bucket
            first = int(top[0])
            head = ranking.top_entities(photo.ranking.fused, GAP_OVER)
            others = [int(r) for r in head if int(r) != first][: GAP_OVER - 1]
            over = [photo.confidence(r) for r in (first, *others)]
        else:
            route = WORDS_ROUTE
            over = [float(unplaced[r]) for r in ranking.top_entities(fused, GAP_OVER)]
        rule = None if self.levels is None else self.levels.for_route(route)
        if rule is not None:
            return rule.card_levels(len(top), over)
        # No levels for this route in the bundle: the older "sure" rule, on the first card.
        sure = False
        if photo is not None:
            sure = over[0] >= photo.cutoff
            if self.sure is not None and photo.photo_type is self.sure.photo_type:
                sure = gap_of(over[: self.sure.over]) >= self.sure.margin
        first = Level.VERY_CLOSE if sure else Level.LIKENESS
        return [first, *[Level.LIKENESS] * (len(top) - 1)]

    def _near(
        self, fused: Floats, place: CaptionPlace | None, position: Position | None
    ) -> tuple[Floats, int | None]:
        """Step H2's soft prior around the caption's commune, else around the person's
        position; and how many entities lie near the person. -inf (filtered out) stays."""
        if self.places is None:
            return fused, None
        if place is not None:
            # A print's caption says where the building stands; the person's position does not.
            around = Position(place.latitude, place.longitude)
            rule = self.archive
            prior = self.places.prior(around, bonus=rule.place_bonus, scale_km=rule.place_scale_km)
            return fused + prior, None
        if position is not None:
            return fused + self.places.prior(position), int(self.places.near(position).sum())
        return fused, None

    # --- archive prints ----------------------------------------------------------------------

    def _archive(self, request: SearchRequest, timings: dict[str, float]) -> _Archive:
        """The print inside a mount, and its caption (read only when there is a mount and the
        person gave none)."""
        assert request.image is not None
        tick = time.monotonic()
        opened = open_upload(request.image)  # the one decode of the upload
        picture = picture_in(opened) if request.mount else None
        timings["mount"] = _ms(tick)
        cut = cut_picture(opened.upright, picture) if picture and self.archive.crop else None
        query = prepare_upright(opened.upright) if cut is None else prepare_photo(cut)
        read = False
        sent_to: str | None = None
        if request.caption is not None:
            caption = clean_caption(request.caption)
        elif request.reading is not None:
            caption, sent_to = request.reading.text, request.reading.sent_to
            timings["caption"] = round(1000 * request.reading.seconds, 1)
            read = True
        elif picture is not None and self.captions is not None:
            tick = time.monotonic()
            if isinstance(self.captions, HostedCaptions):
                reading = self.captions.reading(request.image, picture)
                caption, sent_to = reading.text, reading.sent_to
            else:
                caption = clean_caption(self.captions.read(request.image))
            timings["caption"] = _ms(tick)
            read = True
        else:
            caption = ""
        place = self.gazetteer.find(caption) if caption and self.gazetteer else None
        return _Archive(
            mount=picture is not None,
            query=query,
            box=None if cut is None or picture is None else _shares(picture),
            caption=caption,
            read=read,
            place=place,
            sent_to=sent_to,
        )

    # --- the two kinds of query ------------------------------------------------------------

    def photo_cosines(self, data: bytes) -> PhotoCosines:
        """A photo's cosines with every image, both models, and the bucket G5 routes it to.
        The conversation page's image search mixes them its own way (`miroir.web.toolsearch`)."""
        mask = np.ones(len(self.catalog.images), dtype=bool)
        return self._cosines(prepare_photo(data), mask, {})

    def stored_cosines(
        self, row: int, mask: NDArray[np.bool_] | None = None
    ) -> tuple[Floats, Floats]:
        """(EmbeddingGemma 2, MegaLoc) cosines of one gallery image's stored vectors with every
        image: a search by a record's own image, with no model run (the conversation page's
        `more_like`). With an index, `mask` (`ToolSearch.scope`) says which images the
        shortlist may hold."""
        a7 = self.gallery.a7(unit(self.gallery.a7_row(row)))
        if self.exact is not None and self.shortlists is not None:
            kept = np.ones(len(a7), dtype=np.bool_) if mask is None else mask
            full = unit(self.exact.row(row))
            a7 = np.where(kept, a7, -np.inf).astype(np.float32)
            a3 = np.where(kept, self.shortlists.listed(self.reduced(full), kept), -np.inf)
            size = self.shortlists.size
            return a7, shortlist_cosines(self.exact, full, a7, a3.astype(np.float32), size)
        a3 = self.gallery.a3(unit(self.gallery.a3_row(row)))
        if self.exact is not None:
            a3 = shortlist_cosines(self.exact, unit(self.exact.row(row)), a7, a3)
        return a7.astype(np.float32), a3.astype(np.float32)

    def narrowed(self, cosines: PhotoCosines, mask: NDArray[np.bool_]) -> PhotoCosines:
        """A photo's cosines kept for the images `mask` leaves. A scan held a cosine for each
        of them already; an index shortlisted the whole gallery, where few of them may stand,
        so MegaLoc is shortlisted again among them."""
        if self.shortlists is None or cosines.a3_query is None:
            return cosines
        a7 = np.where(mask, cosines.a7, -np.inf).astype(np.float32)
        a3 = self._a3_cosines(cosines.a3_query, a7, mask, {})
        return replace(cosines, a7=a7, a3=a3)

    def reduced(self, a3_full: Floats) -> Floats:
        return a3_full if self.projection is None else self.projection.apply(a3_full)

    def _a3_cosines(
        self,
        a3_full: Floats,
        a7: Floats,
        mask: NDArray[np.bool_],
        timings: dict[str, float],
    ) -> Floats:
        """MegaLoc's score per image: the shortlist's source, then `final_a3`."""
        reduced = self.reduced(a3_full)
        tick = time.monotonic()
        if self.shortlists is None:
            stored = self.gallery.a3(reduced)
            size = None
        else:
            stored = self.shortlists.listed(reduced, mask)
            size = self.shortlists.size
        a3 = np.where(mask, stored, -np.inf).astype(np.float32)
        timings["vectors_a3"] = _ms(tick)
        crops = self.crops if self.use_crops else None
        return final_a3(self.exact, crops, a3_full, a7, a3, mask=mask, timings=timings, size=size)

    def _cosines(
        self, jpeg: bytes, mask: NDArray[np.bool_], timings: dict[str, float]
    ) -> PhotoCosines:
        tick = time.monotonic()
        a7_query, a3_query = photo_vectors(self.encoders, jpeg)
        timings["embed_photo"] = _ms(tick)
        return self.vector_cosines(a7_query, a3_query, chroma_spread(jpeg), mask, timings)

    def vector_cosines(
        self,
        a7_query: Floats,
        a3_query: Floats,
        chroma: float,
        mask: NDArray[np.bool_],
        timings: dict[str, float],
    ) -> PhotoCosines:
        """`photo_cosines` from a photo's vectors (as the models give them) and its chroma
        spread: what a search does once the models have run. Measurements call it with stored
        vectors."""
        a7_query = unit(a7_query)
        a3_full = unit(a3_query)
        tick = time.monotonic()
        a7 = np.where(mask, self.gallery.a7(a7_query), -np.inf).astype(np.float32)
        timings["vectors_photo"] = _ms(tick)
        a3 = self._a3_cosines(a3_full, a7, mask, timings)
        photo_type, bucket = route(self.routing, self.guess, a7_query, chroma)
        return PhotoCosines(
            a7=a7,
            a3=a3,
            bucket=bucket,
            photo_type=photo_type,
            chroma=chroma,
            a3_query=a3_full,
        )

    def _photo(self, jpeg: bytes, mask: NDArray[np.bool_], timings: dict[str, float]) -> _Photo:
        """`jpeg` is already prepared (`prepare_photo`). Routed on EmbeddingGemma 2 first: a
        bucket that gives MegaLoc no weight (archive prints of buildings) never runs it, nor
        its crops and rescoring, whose score the ranking would drop. The tool searches keep
        both (`photo_cosines`): the model may ask for another mix of the same photo."""
        tick = time.monotonic()
        a7_query = self.encoders.image_a7(jpeg)
        timings["embed_photo"] = _ms(tick)
        chroma = chroma_spread(jpeg)
        photo_type, bucket = route(self.routing, self.guess, unit(a7_query), chroma)
        if bucket.a7_weight < 1:
            tick = time.monotonic()
            a3_query = self.encoders.image_a3(jpeg)
            timings["embed_photo"] += _ms(tick)
            return self.photo_of(self.vector_cosines(a7_query, a3_query, chroma, mask, timings))
        tick = time.monotonic()
        a7 = np.where(mask, self.gallery.a7(unit(a7_query)), -np.inf).astype(np.float32)
        timings["vectors_photo"] = _ms(tick)
        return _Photo(
            ranking=rank_photo(ranking.entity_max(a7, self.catalog), None, bucket.a7_weight),
            per_image=a7,
            cutoff=bucket.cutoff,
            bucket=bucket.name,
            photo_type=photo_type,
            chroma=chroma,
        )

    def photo_of(self, cosines: PhotoCosines) -> _Photo:
        """The photo's two signals, routed (what `search` fuses)."""
        a7, a3, bucket = cosines.a7, cosines.a3, cosines.bucket
        w = bucket.a7_weight
        ranked = rank_photo(
            ranking.entity_max(a7, self.catalog), ranking.entity_max(a3, self.catalog), w
        )
        return _Photo(
            ranking=ranked,
            per_image=weighted(a7, a3, w),
            cutoff=bucket.cutoff,
            bucket=bucket.name,
            photo_type=cosines.photo_type,
            chroma=cosines.chroma,
        )

    def words(self, text: str, mask: NDArray[np.bool_]) -> WordScores:
        """`text` searched as the site searches typed words (`routing.text`): EmbeddingGemma
        2's text vector and BM25, each per entity. The conversation page's description search
        (`miroir.web.toolsearch`) calls this, so it ranks as the site does."""
        return self._words(text, mask, {}, self.routing.text)

    def _words(
        self,
        text: str,
        mask: NDArray[np.bool_],
        timings: dict[str, float],
        weights: TextWeights,
        key: str = "text",
    ) -> WordScores:
        tick = time.monotonic()
        query = unit(self.encoders.text(text))
        timings[f"embed_{key}"] = _ms(tick)
        tick = time.monotonic()
        a7 = np.where(mask, self.gallery.a7(query), -np.inf).astype(np.float32)
        per_record = self.bm25.scores(text)
        signals = word_signals(self.catalog, a7, per_record, mask, weights)
        timings[f"vectors_{key}"] = _ms(tick)
        return WordScores(signals=signals, per_image=a7, found=bool((per_record > 0).any()))

    # --- cards -----------------------------------------------------------------------------

    def _card(
        self,
        entity: int,
        per_image: Floats,
        mask: NDArray[np.bool_],
        score: float,
        level: Level,
    ) -> Card | None:
        catalog = self.catalog
        rows = catalog.entity_image_rows(entity)
        if ranking.best_image(rows, per_image, mask) is None:
            return None
        pop = rows[catalog.image_record[rows] >= 0]
        shown = ranking.best_image(pop, per_image, mask)
        if shown is None and pop.size:  # the filters leave only a Commons photo
            shown = min((int(r) for r in pop), key=lambda r: (not catalog.images[r].is_cover, r))
        image = None if shown is None else catalog.images[shown]
        record = (None if shown is None else catalog.record_of(shown)) or _first(
            catalog.entity_records(entity)
        )
        if record is None:
            return None
        rights = None
        if self.rights is not None:
            rights = self.rights.label(record.ref, () if image is None else (image.image_id,))
        matched: str | None = None
        if image is not None and not image.is_cover:
            matched = MATCHED_LABELS.get(image.image_type, "Autre vue")
        return Card(
            entity_id=catalog.entity_ids[entity],
            title=record.display_title,
            place=record.place,
            collection=record.collection,
            collection_label=COLLECTION_LABELS.get(record.collection, record.collection),
            pop_url=record.pop_url,
            image_url=None if image is None else display_url(image, CARD_SIDE),
            image_fallback_url=None if image is None else image.url,
            matched=matched,
            photo_count=int(pop.size),
            score=round(score, 4),
            level=level,
            level_label=LEVEL_LABELS[level],
            rights=rights,
        )


@dataclass(frozen=True, slots=True)
class PhotoCosines:
    a7: Floats
    """EmbeddingGemma 2 cosine of the photo with every image, in catalog order."""
    a3: Floats
    """MegaLoc, the same."""
    bucket: Bucket
    photo_type: PhotoType
    chroma: float
    a3_query: Floats | None = None
    """The whole unit MegaLoc query, for `Engine.narrowed`."""


@dataclass(frozen=True, slots=True)
class _Photo:
    ranking: PhotoRanking
    per_image: Floats
    cutoff: float
    bucket: str
    photo_type: PhotoType
    chroma: float

    @property
    def signals(self) -> tuple[ranking.Signal, ...]:
        return self.ranking.signals

    def confidence(self, entity: int) -> float:
        """The routed mix of the entity's raw cosines, as T8 measured it (`notfound`)."""
        return self.ranking.confidence(entity)


@dataclass(frozen=True, slots=True)
class _Archive:
    mount: bool = False
    query: bytes = b""
    """What the photo search embeds (`prepare_photo`): the print alone when the photo has a
    mount, else the whole photo."""
    box: tuple[float, float, float, float] | None = None
    caption: str = ""
    read: bool = False
    place: CaptionPlace | None = None
    sent_to: str | None = None


def _shares(picture: Picture) -> tuple[float, float, float, float]:
    w, h = picture.width, picture.height
    return (
        round(picture.left / w, 4),
        round(picture.top / h, 4),
        round(picture.right / w, 4),
        round(picture.bottom / h, 4),
    )


@dataclass(frozen=True, slots=True)
class WordScores:
    signals: list[ranking.Signal]
    per_image: Floats
    found: bool
    """Some record holds one of the words (BM25 matched)."""


def final_a3(
    exact: ExactVectors | None,
    crops: CropIndex | None,
    a3_full: Floats,
    a7: Floats,
    a3: Floats,
    *,
    mask: NDArray[np.bool_],
    timings: dict[str, float],
    size: int | None = None,
) -> Floats:
    """Each image's MegaLoc score from its stored cosine `a3`: exact on the shortlist, lifted by
    its best crop. `a3_full` is the whole unit query; `mask` the images left; `size` the
    shortlist (`store.SHORTLIST` by default). The site's searches and `miroir.web.measure` both
    end here."""
    crop_rows: NDArray[np.int64] | None = None
    crop_scores: Floats | None = None
    if crops is not None:
        tick = time.monotonic()
        crop_scores = crops.row_scores(a3_full, mask)
        crop_rows = top_rows(crop_scores, crops.rule.shortlist)
        timings["crops"] = _ms(tick)
    tick = time.monotonic()
    if exact is not None:
        a3 = shortlist_cosines(exact, a3_full, a7, a3, size, extra=crop_rows)
    if crops is not None and crop_rows is not None and crop_scores is not None:
        weight = np.float32(crops.rule.weight)
        a3[crop_rows] = np.maximum(a3[crop_rows], weight * crop_scores[crop_rows])
    timings["exact"] = _ms(tick)
    return a3


def word_signals(
    catalog: Catalog,
    a7: Floats,
    bm25_per_record: Floats,
    mask: NDArray[np.bool_],
    weights: TextWeights,
) -> list[ranking.Signal]:
    """The two word signals per entity, weighted: the A7 text vector's cosine with every
    image (`a7`, in catalog order) and BM25 over the record text (`Catalog.image_words`).
    Images `mask` removes score -inf. T7 scoring (`miroir.eval.wordsearch`) calls this too, so
    the measured ranking is the site's."""
    bm25 = np.where(mask, catalog.image_words(bm25_per_record), -np.inf).astype(np.float32)
    signals = [
        ranking.Signal(ranking.entity_max(np.where(mask, a7, -np.inf), catalog), weights.a7),
        ranking.Signal(ranking.entity_max(bm25, catalog), weights.bm25),
    ]
    return [s for s in signals if s.weight > 0]


def photo_vectors(encoders: Encoders, jpeg: bytes) -> tuple[Floats, Floats]:
    """(EmbeddingGemma 2, MegaLoc) vectors of a photo."""
    return encoders.image_a7(jpeg), encoders.image_a3(jpeg)


def prepare_photo(data: bytes) -> bytes:
    """A query photo as the gallery images were (`images.fetch.to_jpeg`): at most 512 px,
    LANCZOS, RGB JPEG at the same quality. Turned upright first, as a phone camera means it.
    Raises `UnreadablePhotoError` on bytes Pillow cannot read."""
    return prepare_upright(open_photo(data).upright)


def prepare_upright(upright: PILImage.Image) -> bytes:
    """`prepare_photo` of a photo already decoded and turned upright (left unchanged)."""
    small = upright.copy()
    small.thumbnail((LONG_SIDE, LONG_SIDE), PILImage.Resampling.LANCZOS)
    rgb = small.convert("RGB")
    out = io.BytesIO()
    rgb.save(out, format="JPEG", quality=JPEG_QUALITY)
    return out.getvalue()


def unit(vector: Floats) -> Floats:
    v = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm == 0:
        msg = "query vector is zero or not finite"
        raise ValueError(msg)
    return v / norm


def read_projection(directory: Path) -> Projection | None:
    path = directory / A3_PROJECTION_FILE
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        return Projection(
            mean=np.asarray(data["mean"], dtype=np.float32),
            components=np.asarray(data["components"], dtype=np.float32),
        )


def load_indexed_parts(
    directory: Path, form: BundleForm
) -> tuple[A7Scan, DiskExact, ImageShortlist]:
    """What a bundle with a form holds in place of the gallery on the GPU."""
    index = read_index(directory / A3_INDEX_FILE)
    return (
        read_a7_scan(directory),
        read_disk_exact(directory),
        ImageShortlist(index, form.images_nprobe, form.shortlist),
    )


def load_engine(
    directory: Path,
    encoders: Encoders,
    gallery: GalleryVectors | None,
    captions: CaptionReader | None = None,
    crop_store: CropStore | None = None,
    *,
    on_stage: Callable[[str], None] | None = None,
) -> Engine:
    """An engine over one index bundle; the caller brings the models and, for a bundle
    without a form, the vectors."""
    start = time.monotonic()
    catalog = read_catalog(directory / CATALOG_FILE)
    check_bundle(directory, catalog)
    logger.info(
        "catalog: %d images, %d records, %d entities in %.1f s",
        len(catalog.images),
        len(catalog.records),
        catalog.entity_count,
        time.monotonic() - start,
    )
    if on_stage is not None:
        on_stage("catalog")
    form = read_form(directory)
    shortlists: ImageShortlist | None = None
    exact: ExactVectors | None
    packed: int | None = None
    if form is None:
        if gallery is None:
            msg = f"{directory} has no form: the caller must bring the gallery"
            raise ValueError(msg)
        exact = read_exact(directory)
    else:
        gallery, exact, shortlists = load_indexed_parts(directory, form)
        if has_crops(directory):
            crop_store = IndexedCrops(read_index(directory / CROPS_INDEX_FILE), form.crops_nprobe)
            packed = form.crops
        if on_stage is not None:
            on_stage("indexes")
    return Engine(
        catalog=catalog,
        routing=read_routing(directory / ROUTING_FILE),
        guess=read_guess(directory / GUESS_FILE),
        encoders=encoders,
        gallery=gallery,
        projection=read_projection(directory),
        exact=exact,
        shortlists=shortlists,
        rights=read_rights(directory),
        places=read_places(directory / PLACES_FILE, catalog.entity_ids),
        sure=read_sure(directory / SURE_FILE),
        levels=read_levels(directory / LEVELS_FILE),
        captions=captions,
        crops=read_crops(directory, crop_store, packed),
    )


def check_bundle(directory: Path, catalog: Catalog) -> None:
    """Raise unless the bundle's files are in step with its catalog: one vector row per
    catalog image in every matrix, the ids in the same order, the manifest's count.

    A file copied alone (`miroir web upload-file`) or a half-finished copy would otherwise
    serve every search with the wrong records, or fail on each one."""
    from miroir.web.bundle import IDS_FILE, MANIFEST_FILE  # noqa: PLC0415 (bundle imports this)

    count = len(catalog.images)
    problems: list[str] = []
    for name in (A7_FILE, A7_SCAN_FILE, A3_FILE, EXACT_FILE):
        path = directory / name
        if path.exists():
            rows = np.load(path, mmap_mode="r", allow_pickle=False).shape[0]
            if rows != count:
                problems.append(f"{name} has {rows} rows")
    ids = directory / IDS_FILE
    if ids.exists() and ids.read_text(encoding="utf-8").split() != [
        i.image_id for i in catalog.images
    ]:
        problems.append(f"{IDS_FILE} lists other images or another order")
    manifest = directory / MANIFEST_FILE
    if manifest.exists():
        said = json.loads(manifest.read_text(encoding="utf-8")).get("images")
        if said != count:
            problems.append(f"{MANIFEST_FILE} says {said} images")
    if problems:
        msg = f"{directory}: the catalog holds {count} images but " + "; ".join(problems)
        raise RuntimeError(msg)


def _first(records: list[CatalogRecord]) -> CatalogRecord | None:
    return records[0] if records else None


def _ms(since: float) -> float:
    return round(1000 * (time.monotonic() - since), 1)
