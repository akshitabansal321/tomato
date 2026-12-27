"""Per-provider circuit breaker.

closed     normal traffic. Each provider-level failure bumps a counter (decays after `window_s`).
open       after `threshold` consecutive failures. Provider is skipped for `cooldown_s`.
half_open  cooldown over. Exactly one request (the probe) is let through.
           Probe success -> closed. Probe failure -> open for another cooldown.

State lives in Redis so every gateway instance sees the same breaker. If Redis is unreachable
the breaker falls back to process memory, so a Redis outage never fails a request.
"""
import asyncio
import logging
import time
from dataclasses import dataclass

from redis.exceptions import RedisError

log = logging.getLogger("tomato.breaker")

CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"


@dataclass
class State:
    name: str
    fails: int = 0


class MemoryStore:
    def __init__(self):
        self._fails: dict[str, tuple[int, float]] = {}   # provider -> (count, expires_at)
        self._open: dict[str, float] = {}                # provider -> open_until
        self._probe: dict[str, float] = {}               # provider -> lock expires_at

    async def snapshot(self, providers: list[str], now: float) -> dict[str, tuple[float | None, int]]:
        out = {}
        for p in providers:
            count, exp = self._fails.get(p, (0, 0))
            out[p] = (self._open.get(p), count if exp > now else 0)
        return out

    async def incr_fail(self, p: str, window_s: float, now: float) -> int:
        count, exp = self._fails.get(p, (0, 0))
        count = (count if exp > now else 0) + 1
        self._fails[p] = (count, now + window_s)
        return count

    async def set_open(self, p: str, until: float) -> None:
        self._open[p] = until
        self._probe.pop(p, None)

    async def try_probe(self, p: str, ttl_s: float, now: float) -> bool:
        if self._probe.get(p, 0) > now:
            return False
        self._probe[p] = now + ttl_s
        return True

    async def reset(self, p: str) -> None:
        self._fails.pop(p, None)
        self._open.pop(p, None)
        self._probe.pop(p, None)


class RedisStore:
    def __init__(self, redis, prefix: str = "cb"):
        self.r = redis
        self.prefix = prefix

    def _k(self, p: str, kind: str) -> str:
        return f"{self.prefix}:{p}:{kind}"

    async def snapshot(self, providers, now):
        keys = [k for p in providers for k in (self._k(p, "open_until"), self._k(p, "fails"))]
        vals = await self.r.mget(keys)  # one round trip for all providers
        out = {}
        for i, p in enumerate(providers):
            ou, f = vals[2 * i], vals[2 * i + 1]
            out[p] = (float(ou) if ou is not None else None, int(f) if f is not None else 0)
        return out

    async def incr_fail(self, p, window_s, now):
        pipe = self.r.pipeline()
        pipe.incr(self._k(p, "fails"))
        pipe.expire(self._k(p, "fails"), int(max(1, window_s)))
        count, _ = await pipe.execute()
        return int(count)

    async def set_open(self, p, until):
        pipe = self.r.pipeline()
        pipe.set(self._k(p, "open_until"), str(until), ex=3600)
        pipe.delete(self._k(p, "probe"))
        await pipe.execute()

    async def try_probe(self, p, ttl_s, now):
        return bool(await self.r.set(self._k(p, "probe"), "1", nx=True, ex=int(max(1, ttl_s))))

    async def reset(self, p):
        await self.r.delete(self._k(p, "fails"), self._k(p, "open_until"), self._k(p, "probe"))


class FailoverStore:
    """Uses Redis, drops to memory on any Redis error."""

    def __init__(self, primary, backup: MemoryStore):
        self.primary = primary
        self.backup = backup
        self._warned = False

    def __getattr__(self, name):
        async def call(*args, **kwargs):
            try:
                return await getattr(self.primary, name)(*args, **kwargs)
            except (RedisError, OSError, asyncio.TimeoutError) as e:
                if not self._warned:
                    log.warning("breaker: redis unavailable (%s), using in-memory state", e)
                    self._warned = True
                return await getattr(self.backup, name)(*args, **kwargs)
        return call


class CircuitBreaker:
    def __init__(self, store, threshold: int = 3, cooldown_s: float = 30.0,
                 window_s: float = 60.0, probe_ttl_s: float = 10.0, clock=time.time):
        self.store = store
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self.window_s = window_s
        self.probe_ttl_s = probe_ttl_s
        self.clock = clock

    async def admit(self, providers: list[str]) -> dict[str, State]:
        """Decides per provider whether this request may use it. Read-only unless a
        provider is half-open, in which case one caller wins the probe lock."""
        now = self.clock()
        snap = await self.store.snapshot(providers, now)
        out = {}
        for p, (open_until, fails) in snap.items():
            if open_until is None:
                out[p] = State(CLOSED, fails)
            elif now < open_until:
                out[p] = State(OPEN, fails)
            elif await self.store.try_probe(p, self.probe_ttl_s, now):
                out[p] = State(HALF_OPEN, fails)
            else:
                out[p] = State(OPEN, fails)  # someone else is probing
        return out

    async def on_success(self, p: str, state: State) -> None:
        # Skip the write in the common case: closed with no recent failures
        if state.name != CLOSED or state.fails:
            await self.store.reset(p)
            if state.name != CLOSED:
                log.info("breaker: %s closed", p)

    async def on_failure(self, p: str, state: State) -> None:
        count = await self.store.incr_fail(p, self.window_s, self.clock())
        state.fails = count
        if state.name != CLOSED or count >= self.threshold:
            await self.store.set_open(p, self.clock() + self.cooldown_s)
            state.name = OPEN
            log.warning("breaker: %s opened after %d failures", p, count)

    async def status(self, providers: list[str]) -> dict[str, dict]:
        now = self.clock()
        snap = await self.store.snapshot(providers, now)
        out = {}
        for p, (open_until, fails) in snap.items():
            if open_until is None:
                name = CLOSED
            else:
                name = OPEN if now < open_until else HALF_OPEN
            out[p] = {"state": name, "recent_failures": fails,
                      "retry_in_s": round(max(0.0, open_until - now), 1) if open_until else 0}
        return out
