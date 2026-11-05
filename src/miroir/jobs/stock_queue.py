"""Start GPU jobs as stock comes in waves: one machine per range of pieces, up to a limit.

`StockQueue.step` looks at what has ended and what is in stock, and starts what it can. Both
`available` and `scarce` count as stock: a scarce offer often starts, and a refused start only
rests that offer for a while. A range that ends with an error goes back in the queue, and a
rerun skips the pieces already written. No machine starts at or past the money limit; those
running go on to their own deadlines.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

logger = logging.getLogger(__name__)

GpuOffer = tuple[str, str]
"""Zone and commercial type."""
PieceRange = tuple[int, int]
IN_STOCK = frozenset({"available", "scarce"})
#: A run that ends sooner than this never got its machine going.
FAILED_START_S = 600.0
REST_S = 900.0


class Run(Protocol):
    def poll(self) -> int | None: ...


@dataclass(frozen=True, slots=True)
class Running:
    run: Run
    offer: GpuOffer
    started: float


class StockQueue:
    def __init__(
        self,
        *,
        ranges: Sequence[PieceRange],
        offers: Sequence[GpuOffer],
        max_machines: int,
        stop_eur: float,
        stock: Callable[[str], Mapping[str, str]],
        spent: Callable[[], float],
        start: Callable[[PieceRange, GpuOffer], Run],
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._ranges = list(ranges)
        self._offers = offers
        self._max = max_machines
        self._stop = stop_eur
        self._stock = stock
        self._spent = spent
        self._start = start
        self._clock = clock
        self._running: dict[PieceRange, Running] = {}
        self._done: set[PieceRange] = set()
        self._rest_until: dict[GpuOffer, float] = {}
        self.rest_s = REST_S
        self.stopped_for_money = False

    @property
    def finished(self) -> bool:
        return self.stopped_for_money or len(self._done) == len(self._ranges)

    def _collect(self) -> None:
        now = self._clock()
        for piece_range, item in list(self._running.items()):
            code = item.run.poll()
            if code is None:
                continue
            del self._running[piece_range]
            logger.info("%s on %s ended with code %d", piece_range, item.offer, code)
            if code == 0:
                self._done.add(piece_range)
            elif now - item.started < FAILED_START_S:
                self._rest_until[item.offer] = now + self.rest_s

    def step(self) -> None:
        self._collect()
        if self._spent() >= self._stop:
            self.stopped_for_money = True
            logger.warning("money limit reached: no new machine")
            return
        free = [r for r in self._ranges if r not in self._done and r not in self._running]
        if not free or len(self._running) >= self._max:
            return
        now = self._clock()
        stock = {zone: self._stock(zone) for zone in {o[0] for o in self._offers}}
        for offer in self._offers:
            zone, kind = offer
            if stock[zone].get(kind) not in IN_STOCK or self._rest_until.get(offer, 0.0) > now:
                continue
            if not free or len(self._running) >= self._max:
                return
            piece_range = free.pop(0)
            logger.info("starting %s on %s (%s)", piece_range, offer, stock[zone][kind])
            self._running[piece_range] = Running(self._start(piece_range, offer), offer, now)
