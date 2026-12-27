"""Async trace pipeline: gateway -> queue -> worker -> trace store.

The gateway only ever calls `publish`, as a background task. A full, slow or dead queue
can drop traces but can never delay or fail a request.
"""
import asyncio
import json
import logging
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from redis.exceptions import RedisError

from app.guardrails import redact_text
from app.tasks import spawn

log = logging.getLogger("tomato.tracing")
PREVIEW_CHARS = 500


@dataclass
class TraceRecord:
    id: str
    ts: str
    team_id: str
    team_name: str
    key_prefix: str
    policy: str
    requested_model: str | None = None
    provider: str | None = None
    model: str | None = None
    status: int = 200
    error_code: str | None = None
    stream: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_inr: float = 0.0
    usage_source: str | None = None
    latency_ms: float = 0.0
    upstream_ms: float = 0.0
    overhead_ms: float = 0.0
    ttft_ms: float | None = None
    cache_hit: bool = False
    fallback: bool = False
    attempts: list = field(default_factory=list)
    pii: dict = field(default_factory=dict)
    schema_state: str | None = None
    agent_session: str | None = None
    request_preview: str | None = None
    response_preview: str | None = None


class TraceCtx:
    """Collects trace fields while a request runs. `emit` is idempotent."""

    def __init__(self, queue, request_id: str, principal, started: float):
        self.queue = queue
        self.started = started
        self._emitted = False
        self.deferred = False  # streaming responses emit when the stream ends
        self.rec = TraceRecord(
            id=request_id, ts=datetime.now(timezone.utc).isoformat(),
            team_id=principal.team_id, team_name=principal.team_name,
            key_prefix=principal.key_prefix, policy=principal.routing_policy)

    def set(self, **kw) -> None:
        for k, v in kw.items():
            setattr(self.rec, k, v)

    def preview_request(self, body: dict) -> None:
        for m in reversed(body.get("messages", [])):
            if m.get("role") in ("user", "tool"):
                c = m.get("content")
                self.rec.request_preview = redact_text(c if isinstance(c, str) else json.dumps(c))[:PREVIEW_CHARS]
                return

    def preview_response(self, text: str | None) -> None:
        if text:
            self.rec.response_preview = redact_text(text)[:PREVIEW_CHARS]  # models can echo PII

    def emit(self) -> None:
        if self._emitted or self.queue is None:
            return
        self._emitted = True
        r = self.rec
        r.latency_ms = round((time.perf_counter() - self.started) * 1000, 2)
        if not self.deferred:  # streams set overhead at first byte
            r.overhead_ms = round(max(0.0, r.latency_ms - r.upstream_ms), 2)
        spawn(self.queue.publish(asdict(r)))


# ---------- queues ----------

class MemoryQueue:
    """In-process queue for tests and single-process runs without Redis."""

    def __init__(self, maxlen: int = 100_000):
        self.items: deque = deque(maxlen=maxlen)

    async def publish(self, rec: dict) -> None:
        self.items.append(rec)

    async def read(self, count: int, block_ms: int) -> list[tuple[str, dict]]:
        if not self.items and block_ms:
            await asyncio.sleep(block_ms / 1000)
        out = []
        while self.items and len(out) < count:
            out.append(("mem", self.items.popleft()))
        return out

    async def ack(self, ids: list[str]) -> None:
        pass


class RedisStreamQueue:
    """Redis Streams with a consumer group. Entries are acked only after the DB write,
    so a worker crash leaves them pending, and another worker reclaims them."""

    def __init__(self, redis, stream: str = "tomato:traces", group: str = "trace-writers",
                 consumer: str = "worker-1", maxlen: int = 100_000, reclaim_idle_ms: int = 60_000):
        self.r = redis
        self.stream, self.group, self.consumer = stream, group, consumer
        self.maxlen = maxlen
        self.reclaim_idle_ms = reclaim_idle_ms
        self.dropped = 0
        self._group_ready = False
        self._last_reclaim = 0.0

    async def publish(self, rec: dict) -> None:
        try:
            # Approximate trim keeps the stream bounded at O(1) cost
            await self.r.xadd(self.stream, {"d": json.dumps(rec, default=str)},
                              maxlen=self.maxlen, approximate=True)
        except (RedisError, OSError, asyncio.TimeoutError) as e:
            self.dropped += 1
            if self.dropped == 1 or self.dropped % 100 == 0:
                log.warning("trace dropped (%d so far): %s", self.dropped, e)

    async def _ensure_group(self) -> None:
        if self._group_ready:
            return
        try:
            await self.r.xgroup_create(self.stream, self.group, id="0", mkstream=True)
        except RedisError as e:
            if "BUSYGROUP" not in str(e):
                raise
        self._group_ready = True

    async def read(self, count: int, block_ms: int) -> list[tuple[str, dict]]:
        await self._ensure_group()
        entries = []
        # Every 30s, take over entries another worker read but never acked
        if time.monotonic() - self._last_reclaim > 30:
            self._last_reclaim = time.monotonic()
            res = await self.r.xautoclaim(self.stream, self.group, self.consumer,
                                          min_idle_time=self.reclaim_idle_ms, start_id="0-0", count=count)
            entries = res[1] if res else []
        if not entries:
            # BLOCK 0 means "wait forever" in Redis, so a 0 here means don't block at all
            res = await self.r.xreadgroup(self.group, self.consumer, {self.stream: ">"},
                                          count=count, block=block_ms or None)
            entries = res[0][1] if res else []
        out = []
        for entry_id, fields in entries:
            raw = fields.get(b"d") or fields.get("d")
            try:
                out.append((entry_id, json.loads(raw)))
            except (TypeError, ValueError):
                log.error("bad trace entry %s, skipping", entry_id)
                await self.r.xack(self.stream, self.group, entry_id)
        return out

    async def ack(self, ids: list) -> None:
        if ids:
            await self.r.xack(self.stream, self.group, *ids)

    async def lag(self) -> int | None:
        try:
            groups = await self.r.xinfo_groups(self.stream)
            for g in groups:
                name = g.get("name") or g.get(b"name")
                if name in (self.group, self.group.encode()):
                    return int(g.get("lag") or 0) + int(g.get("pending") or 0)
        except (RedisError, OSError, asyncio.TimeoutError):
            return None
        return 0
