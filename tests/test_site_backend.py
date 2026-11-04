"""The site's in-process backend: every GPU call on one thread."""

from __future__ import annotations

import asyncio
import threading
from typing import TYPE_CHECKING, cast

from miroir.remote.site import InProcessBackend
from miroir.web.toolsearch import SearchKind, ToolQuery

if TYPE_CHECKING:
    from miroir.remote.search import SearchService


class _Service:
    def __init__(self) -> None:
        self.threads: set[int] = set()

    def detect(self, _jpeg: bytes) -> None:
        self.threads.add(threading.get_ident())

    def tool_search(self, _query: ToolQuery) -> None:
        self.threads.add(threading.get_ident())


def test_every_gpu_call_runs_on_one_thread() -> None:
    """Each thread costs CUBLAS memory, and with crops the L4 has none to spare."""
    service = _Service()
    backend = InProcessBackend(cast("SearchService", service))

    async def many() -> None:
        calls = [backend.detect(b"x") for _ in range(4)]
        calls += [backend.tool_search(ToolQuery(SearchKind.TEXT, text="x")) for _ in range(4)]
        await asyncio.gather(*calls)

    asyncio.run(many())
    assert len(service.threads) == 1
