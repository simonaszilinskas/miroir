"""The agentic search's searches (`miroir.web.toolsearch`) and tool arguments
(`miroir.web.chat_tools`) on the tiny index."""

from __future__ import annotations

import asyncio
import itertools
import json

import pytest
from PIL import Image as PILImage

from miroir.eval.bm25 import tokens
from miroir.records.bases import Base, base_of, place_key
from miroir.records.model import Collection
from miroir.web import chat_prompts, facets
from miroir.web.catalog import Catalog, CatalogData, Filters
from miroir.web.chat import ThumbSource
from miroir.web.chat_tools import BEST, BY_NAME, ArgumentError, parse_filters
from miroir.web.engine import Engine, PhotoCosines, SearchRequest
from miroir.web.publishable import Publishable
from miroir.web.toolsearch import SearchKind, ToolFilters, ToolQuery, ToolSearch
from tests import web_helpers as h
from tests.test_web_chat import EXACT, WHY, Rig, calls, shown, tool_messages


def brute_mask(engine: Engine, filters: ToolFilters) -> list[str]:
    """The entities matching every field, one record at a time (the mask's old loop)."""
    catalog = engine.catalog
    out: list[str] = []
    for row, entity in enumerate(catalog.entity_ids):
        records = catalog.entity_records(row)
        base = base_of(Collection(records[0].collection), records[0].entity_id)
        collections = {r.collection for r in records}
        communes = {place_key(r.commune) for r in records if r.commune}
        depts = {place_key(r.departement) for r in records if r.departement}
        domains = {w for r in records for w in facets_words((*r.domain, *r.denomination))}
        words = {w for r in records for w in facets_words(r.period)}
        broad = {p for r in records for p in facets.periods(r.period)}
        unbroad = tuple(p for p in filters.periods if not facets.periods((p,)))
        asked_words = set(facets_words(unbroad)) - {"siecle"}
        if (
            (not filters.bases or base in filters.bases)
            and (not filters.collections or set(filters.collections) & collections)
            and (not filters.communes or {place_key(c) for c in filters.communes} & communes)
            and (not filters.departements or {place_key(d) for d in filters.departements} & depts)
            and (not filters.domains or set(facets_words(filters.domains)) & domains)
            and (
                not filters.periods
                or set(facets.periods(filters.periods)) & broad
                or asked_words & words
            )
        ):
            out.append(entity)
    return out


def facets_words(values: tuple[str, ...]) -> list[str]:
    return tokens(" ".join(values))


FIELDS = [
    ToolFilters(bases=(Base.JOCONDE,)),
    ToolFilters(collections=("memoire",)),
    ToolFilters(bases=(Base.MEMOIRE, Base.ROSE_VALLAND)),
    ToolFilters(communes=("toulouse",)),
    ToolFilters(communes=("Rouen", "Toulouse")),
    ToolFilters(departements=("Seine Maritime",)),
    ToolFilters(domains=("architecture",)),
    ToolFilters(domains=("céramique", "vase")),
    ToolFilters(periods=("18e siècle",)),
    ToolFilters(periods=("années 1960",)),
]


@pytest.mark.parametrize(
    "filters",
    [
        *FIELDS,
        *(
            ToolFilters(
                bases=a.bases or b.bases,
                communes=a.communes or b.communes,
                departements=a.departements or b.departements,
                domains=a.domains or b.domains,
                periods=a.periods or b.periods,
            )
            for a, b in itertools.combinations(FIELDS, 2)
        ),
    ],
)
def test_the_filter_mask_matches_every_field_as_records_say(filters: ToolFilters) -> None:
    engine, _ = h.engine()
    mask = ToolSearch(engine).mask(filters)
    got = [engine.catalog.entity_ids[i] for i, keep in enumerate(mask) if keep]
    assert got == brute_mask(engine, filters)


def test_the_photos_cosines_are_worked_out_once_for_its_searches_and_looks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each image search and look re-embedded the same photo on the GPU."""
    engine, _ = h.engine()
    real = engine.photo_cosines
    embedded: list[bytes] = []

    def counted(data: bytes) -> PhotoCosines:
        embedded.append(data)
        return real(data)

    monkeypatch.setattr(engine, "photo_cosines", counted)
    search = ToolSearch(engine)
    photo, other = h.photo(90), h.photo(130)
    first = search.run(ToolQuery(SearchKind.IMAGE, image=photo, a7_weight=1.0))
    again = search.run(ToolQuery(SearchKind.IMAGE, image=photo, a7_weight=0.0))
    search.run(ToolQuery(SearchKind.VIEW, image=photo, entity_ids=("PA1",)))
    search.run(ToolQuery(SearchKind.IMAGE, image=other))
    assert len(embedded) == 2
    assert [x.entity_id for x in first.hits] == [x.entity_id for x in again.hits]


@pytest.mark.parametrize(
    ("filters", "said"),
    [
        (ToolFilters(communes=("Tolouse",)), "unknown commune 'Tolouse' (did you mean Toulouse?)"),
        (ToolFilters(departements=("Seine-Maritim",), hard=True), "did you mean Seine-Maritime?"),
        (ToolFilters(domains=("orfèvrerie",)), "unknown domain 'orfèvrerie'"),
        (ToolFilters(periods=("Renaissance tardive",)), "unknown period 'Renaissance tardive'"),
    ],
)
def test_a_filter_value_no_record_has_is_named_with_close_ones(
    filters: ToolFilters, said: str
) -> None:
    """A commune spelt wrong once favoured nothing, or with hard hid everything, unsaid."""
    engine, _ = h.engine()
    found = ToolSearch(engine).run(ToolQuery(SearchKind.TEXT, text="église", filters=filters))
    assert found.hits == ()
    assert any(said in u for u in found.unknown), found.unknown


def test_filter_values_records_have_are_not_unknown() -> None:
    engine, _ = h.engine()
    filters = ToolFilters(
        communes=("toulouse",),
        departements=("Haute Garonne",),
        domains=("architecture",),
        periods=("années 1960", "20e siècle"),
    )
    found = ToolSearch(engine).run(ToolQuery(SearchKind.TEXT, text="église", filters=filters))
    assert found.unknown == ()
    assert [x.entity_id for x in found.hits] == ["PA1"]


def test_the_best_so_far_holds_as_many_ids_as_the_schema_says() -> None:
    schema = json.dumps(BY_NAME["image_search"].schema())
    assert f"Up to {BEST} ids" in schema


def test_a_thumbnail_too_big_to_decode_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(PILImage, "MAX_IMAGE_PIXELS", 100)  # a 64 by 48 photo is now a bomb

    async def fetch(url: str) -> bytes:
        del url
        return h.photo(120)

    source = ThumbSource(Publishable(["j1"]), fetch)
    assert asyncio.run(source.jpeg("j1", "https://example.org/j1.jpg")) is None


def test_the_model_reads_which_filter_value_is_unknown_and_may_search_again() -> None:
    misspelt = {"query": "église", "why": WHY, "filters": {"commune": ["Tolouse"], "mode": "hard"}}
    script = [
        calls([("text_search", misspelt)]),
        calls([("text_search", {**misspelt, "filters": {"commune": ["Toulouse"]}})]),
        shown("PA1"),
    ]
    with Rig(script) as rig:
        cid = rig.start(photo=False, words="église")
        rig.send(cid, "goal", EXACT)
    refused, searched = tool_messages(rig.model.bodies[-1])
    assert refused.startswith("error: unknown commune 'Tolouse' (did you mean Toulouse?)")
    assert "Nothing was searched" in refused
    assert searched.startswith("text_search 'église'")


def test_a_word_only_in_a_record_without_a_photo_finds_its_entity() -> None:
    base, encoders = h.engine(building=False)
    linked = h.record("PM1", "OBJ2", "palissy", title="Zorglub")
    catalog = Catalog(CatalogData(base.catalog.images, (*base.catalog.records, linked)))
    engine = Engine(
        catalog=catalog,
        routing=base.routing,
        guess=base.guess,
        encoders=encoders,
        gallery=base.gallery,
    )
    found = ToolSearch(engine).run(ToolQuery(SearchKind.TEXT, text="zorglub"))
    assert found.words_found
    assert [hit.entity_id for hit in found.hits] == ["OBJ2"]


def test_the_agent_searches_a_card_whole_as_the_site_does() -> None:
    """The print alone found the right building 21% of the time, the whole card 46%."""
    from tests.test_archive import card  # noqa: PLC0415

    engine, _ = h.engine()
    seen: list[bytes] = []
    real = engine.photo_cosines

    def spy(photo: bytes) -> PhotoCosines:
        seen.append(photo)
        return real(photo)

    engine.photo_cosines = spy  # type: ignore[method-assign]
    upload = card()
    found = ToolSearch(engine).run(ToolQuery(SearchKind.IMAGE, image=upload))
    assert seen == [upload]
    assert not found.mount


def test_a_page_filter_on_memoire_keeps_records_tied_to_a_building() -> None:
    engine, _ = h.engine()
    catalog = engine.catalog
    rows = [i for i, e in enumerate(catalog.entity_ids) if e.startswith("PA")]
    tied = [i for i in rows if any(r.collection == "memoire" for r in catalog.entity_records(i))]
    assert tied
    mask = ToolSearch(engine).mask(ToolFilters(collections=("memoire",)))
    assert mask[tied].all()


def test_a_collection_the_page_offers_is_a_valid_filter() -> None:
    assert parse_filters({"collection": ["museo"]}, None).collections == ("museo",)
    with pytest.raises(ArgumentError, match="unknown collection"):
        parse_filters({"collection": ["louvre"]}, None)


def test_the_filter_note_names_the_collection_key_the_tools_read() -> None:
    note = chat_prompts.filters_note(Filters(collections=("memoire",)))
    assert "collection ['memoire']" in note


def test_a_broad_period_keeps_only_records_of_that_period() -> None:
    engine, _ = h.engine()
    search = ToolSearch(engine)
    catalog = engine.catalog
    broad = {
        e
        for i, e in enumerate(catalog.entity_ids)
        if any("Moyen Âge" in facets.periods(r.period) for r in catalog.entity_records(i))
    }
    mask = search.mask(ToolFilters(periods=("Moyen Âge",)))
    assert {e for i, e in enumerate(catalog.entity_ids) if mask[i]} == broad


def test_a_filter_on_memoire_tells_the_model_it_is_not_the_base_key() -> None:
    note = chat_prompts.filters_note(Filters(collections=("memoire",)))
    assert "not the base key" in note


def test_a_description_search_ranks_as_the_site_searches_words() -> None:
    """Deep search's text_search once had BM25 alone, which found nothing for a description
    no record words the same way; the site's word search ranks by meaning too."""
    engine, _ = h.engine()
    site = engine.search(SearchRequest(text="zzzz"))
    found = ToolSearch(engine).run(ToolQuery(SearchKind.TEXT, text="zzzz", describe=True))
    assert found.words_found is False
    assert found.hits
    assert found.hits[0].entity_id == site.cards[0].entity_id


def test_a_description_that_holds_no_record_word_still_lists_results() -> None:
    long = "grande statue de saint en bois polychrome tenant un livre ouvert dans la main gauche"
    script = [
        calls([("text_search", {"query": "zzzz", "why": WHY})]),
        calls([("text_search", {"query": "zzzz", "describe": True, "why": WHY})]),
        calls([("text_search", {"query": long, "describe": True, "why": WHY})]),
        shown("PA1"),
    ]
    with Rig(script) as rig:
        cid = rig.start(photo=False, words="statue")
        rig.send(cid, "goal", EXACT)
    words, described, longer = tool_messages(rig.model.bodies[-1])
    assert "no record holds these words" in words
    assert "not run" not in described
    assert described.startswith("text_search describe 'zzzz'; no record holds these words")
    assert "\n1. " in described
    assert longer.startswith("text_search describe")


def test_offline_a_description_search_is_refused_and_words_alone_still_run() -> None:
    from miroir.eval.offline import NoModels, OfflineError  # noqa: PLC0415

    base, _ = h.engine()
    engine = Engine(
        catalog=base.catalog,
        routing=base.routing,
        guess=base.guess,
        encoders=NoModels(),
        gallery=base.gallery,
    )
    search = ToolSearch(engine)
    assert search.run(ToolQuery(SearchKind.TEXT, text="église")).words_found
    with pytest.raises(OfflineError, match="Search words alone"):
        search.run(ToolQuery(SearchKind.TEXT, text="église", describe=True))
