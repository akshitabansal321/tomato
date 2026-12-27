"""Moves traces from the queue to the trace store in batches.

Run standalone:  python -m app.trace_worker
Or in-process:   TRACE_WORKER_INPROCESS=true (default), started by the gateway lifespan.
"""
import asyncio
import logging
import os
import socket
from datetime import datetime

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from app.db import SessionLocal, engine
from app.models import Trace

log = logging.getLogger("tomato.trace_worker")
_COLUMNS = {column.name for column in Trace.__table__.columns}


def _row(trace_record: dict) -> dict:
    row = {field: value for field, value in trace_record.items() if field in _COLUMNS}
    if isinstance(row.get("ts"), str):
        row["ts"] = datetime.fromisoformat(row["ts"])
    return row


async def write_batch(trace_records: list[dict]) -> None:
    if not trace_records:
        return
    # Rows with the same columns go in one executemany. That compiles the statement once; a single
    # INSERT ... VALUES with 200 rows cost about 90 ms of event-loop time, executemany about 9 ms.
    rows_by_columns: dict[tuple, list[dict]] = {}
    for trace_record in trace_records:
        row = _row(trace_record)
        rows_by_columns.setdefault(tuple(sorted(row)), []).append(row)
    insert = pg_insert if engine.dialect.name == "postgresql" else sqlite_insert
    # Idempotent on trace id: a redelivered entry is ignored
    statement = insert(Trace).on_conflict_do_nothing(index_elements=["id"])
    async with SessionLocal() as session:
        for rows in rows_by_columns.values():
            await session.execute(statement, rows)
        await session.commit()


class TraceWorker:
    def __init__(self, queue, batch_size: int = 100, block_ms: int = 1000):
        self.queue = queue
        self.batch_size = batch_size
        self.block_ms = block_ms
        self.written = 0
        self._stop = asyncio.Event()

    async def run_once(self, block_ms: int = 0) -> int:
        entries = await self.queue.read(self.batch_size, block_ms)
        if not entries:
            return 0
        await write_batch([trace_record for _, trace_record in entries])
        await self.queue.ack([entry_id for entry_id, _ in entries])  # ack only after the write succeeded
        self.written += len(entries)
        return len(entries)

    async def run(self) -> None:
        log.info("trace worker started")
        backoff = 0.5
        while not self._stop.is_set():
            try:
                await self.run_once(self.block_ms)
                backoff = 0.5
            except asyncio.CancelledError:
                raise
            except Exception as error:  # DB or Redis down: entries stay pending, retry later
                log.warning("trace worker error, retrying in %.1fs: %s", backoff, error)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 10)

    def stop(self) -> None:
        self._stop.set()


async def _main() -> None:
    import redis.asyncio as aioredis

    from app.config import get_settings
    from app.db import init_db
    from app.tracing import RedisStreamQueue

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = get_settings()
    await init_db()
    redis = aioredis.from_url(settings.redis_url)  # no short socket timeout: XREADGROUP blocks
    consumer = f"{socket.gethostname()}-{os.getpid()}"
    await TraceWorker(RedisStreamQueue(redis, consumer=consumer)).run()


if __name__ == "__main__":
    asyncio.run(_main())
