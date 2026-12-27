"""Fire-and-forget work that must stay off the request path (accounting, traces)."""
import asyncio
import logging

log = logging.getLogger("tomato.tasks")
_pending: set[asyncio.Task] = set()


def _done(t: asyncio.Task) -> None:
    _pending.discard(t)
    if not t.cancelled() and t.exception():
        log.error("background task failed: %r", t.exception())


def spawn(coro) -> None:
    t = asyncio.create_task(coro)
    _pending.add(t)  # keep a reference so the task isn't garbage collected
    t.add_done_callback(_done)


async def drain() -> None:
    while _pending:
        await asyncio.gather(*list(_pending), return_exceptions=True)
