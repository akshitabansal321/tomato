"""Fire-and-forget work that must stay off the request path (accounting, traces)."""
import asyncio
import logging

log = logging.getLogger("tomato.tasks")
_pending: set[asyncio.Task] = set()


def _done(task: asyncio.Task) -> None:
    _pending.discard(task)
    if not task.cancelled() and task.exception():
        log.error("background task failed: %r", task.exception())


def spawn(coroutine) -> None:
    task = asyncio.create_task(coroutine)
    _pending.add(task)  # keep a reference so the task isn't garbage collected
    task.add_done_callback(_done)


async def drain() -> None:
    while _pending:
        await asyncio.gather(*list(_pending), return_exceptions=True)
