"""Machines start as GPU stock comes in waves, one per range, and stop at the money limit."""

from __future__ import annotations

from dataclasses import dataclass

from miroir.jobs.bulk import piece_ranges
from miroir.jobs.crop_embed import crop_offers, only_offer
from miroir.jobs.stock_queue import Run, StockQueue

L40S = ("fr-par-2", "L40S-1-48G")
L4 = ("fr-par-2", "L4-1-24G")
L4_ONE = ("fr-par-1", "L4-1-24G")


@dataclass
class FakeRun:
    code: int | None = None

    def poll(self) -> int | None:
        return self.code


class World:
    def __init__(self, stock: dict[str, dict[str, str]], spent: float = 0.0) -> None:
        self.stock = stock
        self.spent = spent
        self.now = 0.0
        self.started: list[tuple[tuple[int, int], tuple[str, str]]] = []
        self.runs: list[FakeRun] = []

    def start(self, piece_range: tuple[int, int], offer: tuple[str, str]) -> Run:
        self.started.append((piece_range, offer))
        self.runs.append(FakeRun())
        return self.runs[-1]

    def queue(
        self, ranges: list[tuple[int, int]], limit: int = 4, stop: float = 165.0
    ) -> StockQueue:
        return StockQueue(
            ranges=ranges,
            offers=(L40S, L4, L4_ONE),
            max_machines=limit,
            stop_eur=stop,
            stock=lambda zone: self.stock.get(zone, {}),
            spent=lambda: self.spent,
            start=self.start,
            clock=lambda: self.now,
        )


RANGES = [(0, 9), (10, 19), (20, 29)]


def test_scarce_counts_as_stock_and_shortage_does_not() -> None:
    world = World({"fr-par-2": {"L40S-1-48G": "shortage", "L4-1-24G": "scarce"}})
    world.queue(RANGES[:1]).step()
    assert world.started == [((0, 9), L4)]


def test_the_cheapest_per_image_comes_first_and_every_zone_is_tried() -> None:
    world = World(
        {
            "fr-par-1": {"L4-1-24G": "available"},
            "fr-par-2": {"L40S-1-48G": "available", "L4-1-24G": "shortage"},
        }
    )
    queue = world.queue(RANGES)
    queue.step()
    assert world.started == [((0, 9), L40S), ((10, 19), L4_ONE)]


def test_never_more_machines_than_the_limit_and_one_per_range() -> None:
    world = World({"fr-par-2": {"L4-1-24G": "available"}})
    queue = world.queue(RANGES, limit=2)
    for _ in range(5):
        queue.step()
    assert [r for r, _ in world.started] == [(0, 9), (10, 19)]


def test_a_failed_start_rests_that_offer_and_requeues_the_range() -> None:
    world = World({"fr-par-2": {"L4-1-24G": "scarce"}})
    queue = world.queue(RANGES[:1])
    queue.step()
    world.runs[0].code = 1
    world.now = 60.0
    queue.step()
    assert len(world.started) == 1  # the offer rests
    world.now = 60.0 + queue.rest_s + 1
    queue.step()
    assert len(world.started) == 2


def test_a_long_run_that_ends_with_work_left_goes_again_at_once() -> None:
    world = World({"fr-par-2": {"L4-1-24G": "scarce"}})
    queue = world.queue(RANGES[:1])
    queue.step()
    world.runs[0].code = 1
    world.now = 8 * 3600.0
    queue.step()
    assert [r for r, _ in world.started] == [(0, 9), (0, 9)]


def test_the_money_limit_stops_new_machines_and_ends_the_queue() -> None:
    world = World({"fr-par-2": {"L4-1-24G": "available"}}, spent=165.0)
    queue = world.queue(RANGES)
    queue.step()
    assert not world.started
    assert queue.finished
    assert queue.stopped_for_money


def test_it_ends_when_every_range_is_done() -> None:
    world = World({"fr-par-2": {"L4-1-24G": "available"}})
    queue = world.queue(RANGES[:1])
    queue.step()
    world.runs[0].code = 0
    world.now = 3600.0
    queue.step()
    assert queue.finished
    assert not queue.stopped_for_money


def test_a_named_offer_narrows_what_a_crop_machine_may_take() -> None:
    offers = crop_offers()
    assert [o.zone for o in only_offer(offers, "fr-par-1:L4-1-24G")] == ["fr-par-1"]
    assert only_offer(offers, "") == offers


def test_ranges_left_out_by_a_later_watcher_match_the_first_ones() -> None:
    whole = piece_ranges(0, 3369, 12)
    assert piece_ranges(0, 3369, 12)[2:] == whole[2:]
    assert whole[0] == (0, 279)
    assert whole[-1][1] == 3369
