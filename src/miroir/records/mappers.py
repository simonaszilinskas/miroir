"""Turn one raw POP export line into a `Record` (technical spec §3.2).

Each base is a `FieldMap`: which POP field codes feed which record field. `FIELD_MAPS` reads
the July exports; `full_field_maps` reads the full export (spec §3.4), which adds Mérimée,
Palissy and Muséofile and lacks some fields the July exports carry.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import cast

from miroir.config import POP_NOTICE_URL
from miroir.records.images import (
    ImageSkip,
    asset_url,
    bucket_key,
    copy_key,
    image_type_from_path,
    is_copy_name,
    make_image_id,
    skip_reason,
)
from miroir.records.model import Collection, Image, ImageType, Record

RawRecord = Mapping[str, object]

DESCRIPTION_MAX_CHARS = 2000


class RecordSkip(StrEnum):
    NO_IMAGE = "no_image"
    """No usable image is left once image skips apply."""


@dataclass(frozen=True, slots=True)
class MapResult:
    record: Record | None
    record_skip: RecordSkip | None
    image_skips: tuple[ImageSkip, ...]


def _ref(raw: RawRecord) -> str:
    return _text(raw, "REF")


@dataclass(frozen=True, slots=True)
class FieldMap:
    """POP field codes for each record field. Fields are read in order; empty ones are ignored."""

    title: tuple[str, ...]
    """First non-empty value wins."""
    description: tuple[str, ...]
    """Non-empty values are joined, then cut to `DESCRIPTION_MAX_CHARS`."""
    denomination: tuple[str, ...]
    domain: tuple[str, ...]
    authors: tuple[str, ...]
    period: tuple[str, ...]
    region: tuple[str, ...]
    departement: tuple[str, ...]
    commune: tuple[str, ...]
    images: str
    """Field holding the image paths, relative to the POP asset host."""
    publishable: Callable[[RawRecord], bool]
    entity_id: Callable[[RawRecord], str] = field(default=_ref)
    decade_of: tuple[str, ...] = ()
    """Date fields whose decade is added to `period` ("années 1940")."""
    linked: tuple[str, ...] = ()
    """Fields listing refs of related records in the same base."""
    photographers: tuple[str, ...] = ()
    photo_date: tuple[str, ...] = ()
    """First non-empty value wins, kept as written."""
    drop_renamed_copies: bool = False
    """Skip bucket copies of an image the record holds (`ImageSkip.RENAMED_COPY`)."""
    web_links: bool = False
    """Keep web addresses as images (the ministry's dump lists files on other sites)."""


def _memoire_entity_id(raw: RawRecord) -> str:
    """First Palissy object id (PM) in `LBASE`, else first Mérimée building id (PA), else REF.

    A photo linked to both shows the object, so the object wins.
    """
    linked = _values(raw, "LBASE")
    for prefix in ("PM", "PA"):
        found = next((value for value in linked if value.startswith(prefix)), None)
        if found is not None:
            return found
    return _ref(raw)


def _rights(raw: RawRecord, code: str) -> str | None:
    """A rights field, lower case, list values joined with ";". None when missing or not text:
    the caller then fails closed (not publishable)."""
    value = raw.get(code)
    if isinstance(value, list):
        items = cast("list[object]", value)
        if not all(isinstance(item, str) for item in items):
            return None
        return ";".join(str(item) for item in items).strip().lower()
    return value.strip().lower() if isinstance(value, str) else None


#: Mémoire `DIFF` values that allow reproduction. Empty is how POP writes no restriction.
MEMOIRE_OPEN_RIGHTS = frozenset({"", "communication libre"})


def _joconde_publishable(raw: RawRecord) -> bool:
    diffu = _rights(raw, "DIFFU")
    return diffu is not None and "non" not in {part.strip() for part in diffu.split(";")}


def _memoire_publishable(raw: RawRecord) -> bool:
    # Any other value closes the record: the dump of 2026-11-05 also holds "reproduction
    # soumise à autorisation...", "tous droits réservés" and "reproduction interdite".
    return _rights(raw, "DIFF") in MEMOIRE_OPEN_RIGHTS


def memoire_rights_known(raw: RawRecord) -> bool:
    """True when a Mémoire line carries its rights field (`DIFF`), even empty."""
    return _rights(raw, "DIFF") is not None


FIELD_MAPS: dict[Collection, FieldMap] = {
    Collection.JOCONDE: FieldMap(
        title=("TITR",),
        description=("DESC", "HIST"),
        denomination=("DENO",),
        domain=("DOMN",),
        authors=("AUTR",),
        period=("EPOQ", "PERI", "MILL"),
        region=("REGION",),
        departement=("DPT",),
        commune=("VILLE_M",),
        images="IMG",
        publishable=_joconde_publishable,
    ),
    Collection.MEMOIRE: FieldMap(
        title=("EDIF", "LEG"),
        description=("LEG",),
        denomination=("DENO", "MCL"),
        domain=("DOM",),
        authors=("AUTR", "AUTP"),
        period=(),
        decade_of=("DATPV",),
        region=("REG",),
        departement=("DPT_LETTRE",),
        commune=("COM",),
        # IMG is the largest variant; VIDEO lists the same file in other sizes.
        images="IMG",
        publishable=_memoire_publishable,
        entity_id=_memoire_entity_id,
        photographers=("AUTP",),
        photo_date=("DATPV",),
    ),
    Collection.ROSE_VALLAND: FieldMap(
        title=("TITR",),
        description=("DESC", "HIST"),
        denomination=("DENO",),
        domain=("DOMN",),
        authors=("AUTR",),
        period=("MILL",),
        region=("REG",),
        departement=("DPT",),
        commune=("COM",),
        images="VIDEO",
        publishable=lambda _raw: True,
        # Jeu de Paume: a room photo lists the artworks it shows, and each artwork its room(s).
        linked=("RENV",),
    ),
}


# --- full export (technical spec §3.4) ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Rights:
    """What `publishable` needs from other files, for records of the full export.

    The open-data Joconde file has no `DIFFU`, so a Joconde record is publishable only when
    the July export holds it with `DIFFU` other than "non". Mérimée and Palissy carry no rights
    field; their photos are Mémoire photos, so such a record is publishable only when every
    Mémoire photo it lists belongs to a Mémoire record of the full export that allows
    reproduction. Unknown means not publishable (CLAUDE.md rule 8).
    """

    joconde_open: frozenset[str]
    """Joconde refs of the July export whose `DIFFU` is not "non"."""
    memoire_open: frozenset[str]
    """Mémoire refs of the full export whose `DIFF` allows reproduction."""


def joconde_open(raw: RawRecord) -> bool:
    """A July Joconde record that its producer lets POP show (`DIFFU` not "non")."""
    return _joconde_publishable(raw)


def record_ref(raw: RawRecord) -> str:
    return _ref(raw)


def full_field_maps(rights: Rights) -> dict[Collection, FieldMap]:
    """Field maps for the full export. Joconde, Mémoire and Rose Valland keep their July codes."""

    def joconde(raw: RawRecord) -> bool:
        return _ref(raw) in rights.joconde_open

    def photos_open(raw: RawRecord) -> bool:
        # Paths that are no image are skipped by `map_record` and ignored. A web link is an
        # image with no rights source, so it closes the record.
        paths = [path for path in _values(raw, "IMG") if skip_reason(path, web_links=True) is None]
        for path in paths:
            parts = path.split("/")
            if parts[0] != "memoire" or len(parts) < 3 or parts[1] not in rights.memoire_open:
                return False
        return bool(paths)

    return {
        Collection.JOCONDE: replace(
            FIELD_MAPS[Collection.JOCONDE], publishable=joconde, drop_renamed_copies=True
        ),
        Collection.MEMOIRE: FIELD_MAPS[Collection.MEMOIRE],
        Collection.ROSE_VALLAND: FIELD_MAPS[Collection.ROSE_VALLAND],
        Collection.MERIMEE: FieldMap(
            title=("TICO",),
            description=("DESC", "HIST"),
            denomination=("DENO",),
            domain=("DOMN",),
            authors=("AUTR",),
            period=("SCLE", "DATE"),
            region=("REG",),
            departement=("DPT_LETTRE",),
            commune=("COM",),
            # The building's own bucket files, then the Mémoire photos linked to it.
            images="IMG",
            publishable=photos_open,
        ),
        Collection.PALISSY: FieldMap(
            title=("TITR", "TICO"),
            description=("DESC", "HIST"),
            denomination=("DENO",),
            domain=("CATE",),
            authors=("AUTR",),
            period=("SCLE", "DATE"),
            region=("REG",),
            departement=("DPT_LETTRE",),
            commune=("COM",),
            images="IMG",
            publishable=photos_open,
        ),
        Collection.MUSEO: FieldMap(
            title=("NOMOFF",),
            description=("HIST", "ATOUT"),
            denomination=(),
            domain=("DOMPAL",),
            authors=(),
            period=(),
            region=("REGION",),
            departement=("DPT",),
            commune=("VILLE_M",),
            images="IMG",
            # No rights source for the museum's photos yet: unknown, so not publishable.
            publishable=lambda _raw: False,
        ),
    }


def dump_field_maps(memoire_open: frozenset[str]) -> dict[Collection, FieldMap]:
    """Field maps for the ministry's dump. It has what the full export lacked: Joconde's own
    `DIFFU`, and Autor. Rose Valland reads as before; Muséofile is not in it."""
    maps = full_field_maps(Rights(joconde_open=frozenset(), memoire_open=memoire_open))
    maps[Collection.JOCONDE] = replace(maps[Collection.JOCONDE], publishable=_joconde_publishable)
    maps[Collection.AUTOR] = FieldMap(
        title=("NOMPRENOM", "NOM"),
        description=("BIO",),
        denomination=("FONC",),
        domain=(),
        authors=(),
        period=(),
        region=(),
        departement=(),
        commune=(),
        images="IMG",
        publishable=maps[Collection.MERIMEE].publishable,
    )
    return {c: replace(m, web_links=True) for c, m in maps.items()}


def map_record(collection: Collection, raw: RawRecord, fmap: FieldMap | None = None) -> MapResult:
    """Map one export line with the base's July field map, or with `fmap` when given."""
    fmap = fmap or FIELD_MAPS[collection]
    ref = _ref(raw)
    if not ref:
        msg = f"{collection} record without REF"
        raise ValueError(msg)
    entity_id = fmap.entity_id(raw)

    paths = list(_values(raw, fmap.images))
    if not paths:
        # The export then puts a 1x1 GIF data URL in imageUrl: count it as a placeholder.
        paths = [_text(raw, "imageUrl")]
    kept, image_skips = _select_images(
        paths, drop_renamed_copies=fmap.drop_renamed_copies, web_links=fmap.web_links
    )
    if not kept:
        return MapResult(record=None, record_skip=RecordSkip.NO_IMAGE, image_skips=image_skips)

    images = _build_images(kept, ref=ref, entity_id=entity_id, collection=collection)
    period = (*_keywords(raw, fmap.period), *_decades(raw, fmap.decade_of))
    record = Record(
        ref=ref,
        collection=collection,
        entity_id=entity_id,
        title=next(iter(_texts(raw, fmap.title)), ""),
        description="\n\n".join(_texts(raw, fmap.description))[:DESCRIPTION_MAX_CHARS],
        denomination=_unique(_keywords(raw, fmap.denomination)),
        domain=_unique(_keywords(raw, fmap.domain)),
        authors=_unique(_keywords(raw, fmap.authors)),
        period=_unique(period),
        region=_first(raw, fmap.region),
        departement=_first(raw, fmap.departement),
        commune=_first(raw, fmap.commune),
        publishable=fmap.publishable(raw),
        pop_url=f"{POP_NOTICE_URL}/{collection.mongo_collection}/{ref}",
        linked_refs=_unique(_keywords(raw, fmap.linked)),
        images=images,
        photographers=_unique(_keywords(raw, fmap.photographers)),
        photo_date=next(iter(_texts(raw, fmap.photo_date)), ""),
    )
    return MapResult(record=record, record_skip=None, image_skips=image_skips)


def _select_images(
    paths: Iterable[str], *, drop_renamed_copies: bool = False, web_links: bool = False
) -> tuple[list[str], tuple[ImageSkip, ...]]:
    ordered = list(paths)
    if drop_renamed_copies:
        # Keep the plain name POP lists; its bucket copies come after it and are dropped.
        ordered.sort(key=is_copy_name)
    kept: list[str] = []
    files: set[str] = set()
    keys: set[str] = set()
    skips: list[ImageSkip] = []
    for path in ordered:
        reason = skip_reason(path, web_links=web_links)
        if reason is None and bucket_key(path) in files:
            reason = ImageSkip.DUPLICATE
        if reason is None and drop_renamed_copies and copy_key(path) in keys:
            reason = ImageSkip.RENAMED_COPY
        if reason is None:
            kept.append(path)
            files.add(bucket_key(path))
            keys.add(copy_key(path))
        else:
            skips.append(reason)
    return kept, tuple(skips)


def _build_images(
    paths: list[str], *, ref: str, entity_id: str, collection: Collection
) -> tuple[Image, ...]:
    types = [image_type_from_path(path) for path in paths]
    cover = types.index(ImageType.MAIN) if ImageType.MAIN in types else 0
    images: list[Image] = []
    for position, (path, image_type) in enumerate(zip(paths, types, strict=True)):
        url = asset_url(path)
        images.append(
            Image(
                image_id=make_image_id(ref, bucket_key(path)),
                ref=ref,
                entity_id=entity_id,
                collection=collection,
                url=url,
                image_type=image_type,
                position=position,
                is_cover=position == cover,
            )
        )
    return tuple(images)


# --- raw field access -------------------------------------------------------

_YEAR_RE = re.compile(r"\b(1\d{3}|20\d{2})\b")


def _values(raw: RawRecord, code: str) -> tuple[str, ...]:
    """A field as a tuple of non-empty strings. Strings holding "a ; b" are split."""
    value = raw.get(code)
    items: list[object]
    if isinstance(value, list):
        items = list(value)  # pyright: ignore[reportUnknownArgumentType]
    elif value is None:
        items = []
    else:
        items = [value]
    out: list[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        out.extend(part.strip() for part in item.split(";") if part.strip())
    return tuple(out)


def _text(raw: RawRecord, code: str) -> str:
    value = raw.get(code)
    return value.strip() if isinstance(value, str) else ""


def _keywords(raw: RawRecord, codes: Iterable[str]) -> tuple[str, ...]:
    """Every non-empty value of the codes, in order, split on ";"."""
    return tuple(value for code in codes for value in _values(raw, code))


def _texts(raw: RawRecord, codes: Iterable[str]) -> tuple[str, ...]:
    """Every non-empty free-text value of the codes, in order, kept whole."""
    return tuple(text for code in codes if (text := _text(raw, code)))


def _first(raw: RawRecord, codes: Iterable[str]) -> str | None:
    return next(iter(_keywords(raw, codes)), None)


def _decades(raw: RawRecord, codes: Iterable[str]) -> tuple[str, ...]:
    out: list[str] = []
    for value in _texts(raw, codes):
        match = _YEAR_RE.search(value)
        if match:
            out.append(f"années {int(match.group(1)) // 10 * 10}")
    return tuple(out)


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


# --- places (step H2) ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PlaceHint:
    """What a record says about where its building or object is, short of a position."""

    ref: str
    insee: str | None
    """The commune's INSEE code (Mémoire `INSEE`), first value."""
    museum: str | None
    """The Muséofile id of the museum holding the object (Joconde `MUSEO`)."""
    museum_name: str | None = None
    """That museum's name as Joconde gives it (`NOMOFF`), e.g. "musée des Amériques - Auch"."""


@dataclass(frozen=True, slots=True)
class PopPoint:
    """A position POP gives for a record of another base: a Mérimée building or a museum."""

    ref: str
    latitude: float
    longitude: float


def place_hint(raw: RawRecord) -> PlaceHint:
    """The commune and museum a July export record names (any base)."""
    insee = _first(raw, ("INSEE",))
    return PlaceHint(
        ref=_ref(raw),
        insee=insee if insee and _INSEE_RE.match(insee) else None,
        museum=_first(raw, ("MUSEO",)),
        museum_name=_first(raw, ("NOMOFF",)) if raw.get("MUSEO") else None,
    )


def merimee_point(raw: RawRecord) -> PopPoint | None:
    """A Mérimée record's position (`coordonnees_au_format_WGS84`, "lat,lon"), else None."""
    point = _lat_lon(_text(raw, "coordonnees_au_format_WGS84"))
    return None if point is None else PopPoint(_ref(raw), *point)


def museum_point(raw: RawRecord) -> PopPoint | None:
    """A Muséofile record's position (`Coordonnees`, "lat, lon"), else None."""
    point = _lat_lon(_text(raw, "Coordonnees"))
    return None if point is None else PopPoint(_ref(raw), *point)


_INSEE_RE = re.compile(r"^(?:\d{5}|2[AB]\d{3})$")


def _lat_lon(text: str) -> tuple[float, float] | None:
    """ "lat,lon" in decimal degrees, inside the valid range and not (0, 0); else None."""
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2:
        return None
    try:
        lat, lon = float(parts[0]), float(parts[1])
    except ValueError:
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
        return None
    return lat, lon
