"""A search on a site with one search thread, with a hosted caption read beside that thread.

Embedding and ranking run one at a time on `serial` (each thread that touches a GPU costs
memory of its own, and on a CPU the models take every core). A caption on the hosted model
takes 8 to 36 s and needs none of that: it is read first, on threads of its own, so a visitor
behind an archive print holds nobody up. Finding the print is cheap and stays out of those
threads too, so prints waiting for captions never make another photo queue.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import Executor, ThreadPoolExecutor

from miroir.web.engine import Engine, SearchRequest, SearchResponse

#: Captions being read at once; more prints wait their turn, with nobody else behind them.
CAPTION_THREADS = 4


class SerialSearch:
    def __init__(self, engine: Engine, serial: Executor) -> None:
        self._engine = engine
        self._serial = serial
        self._captions = ThreadPoolExecutor(CAPTION_THREADS, thread_name_prefix="caption")

    async def search(self, request: SearchRequest) -> SearchResponse:
        engine = self._engine
        loop = asyncio.get_running_loop()
        picture = await asyncio.to_thread(engine.print_to_read, request)
        if picture is not None:
            request = await loop.run_in_executor(
                self._captions, engine.read_ahead, request, picture
            )
        return await loop.run_in_executor(self._serial, engine.search, request)
