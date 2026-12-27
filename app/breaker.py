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
        result = {}
        for provider in providers:
            count, expires_at = self._fails.get(provider, (0, 0))
            result[provider] = (self._open.get(provider), count if expires_at > now else 0)
        return result

    async def incr_fail(self, provider: str, window_s: float, now: float) -> int:
        count, expires_at = self._fails.get(provider, (0, 0))
        count = (count if expires_at > now else 0) + 1
        self._fails[provider] = (count, now + window_s)
        return count

    async def set_open(self, provider: str, until: float) -> None:
        self._open[provider] = until
        self._probe.pop(provider, None)

    async def try_probe(self, provider: str, ttl_s: float, now: float) -> bool:
        if self._probe.get(provider, 0) > now:
            return False
        self._probe[provider] = now + ttl_s
        return True

    async def reset(self, provider: str) -> None:
        self._fails.pop(provider, None)
        self._open.pop(provider, None)
        self._probe.pop(provider, None)


class RedisStore:
    def __init__(self, redis, prefix: str = "cb"):
        self.redis = redis
        self.prefix = prefix

    def _key(self, provider: str, kind: str) -> str:
        return f"{self.prefix}:{provider}:{kind}"

    async def snapshot(self, providers, now):
        keys = [key for provider in providers
                for key in (self._key(provider, "open_until"), self._key(provider, "fails"))]
        values = await self.redis.mget(keys)  # one round trip for all providers
        result = {}
        for index, provider in enumerate(providers):
            open_until, failure_count = values[2 * index], values[2 * index + 1]
            result[provider] = (float(open_until) if open_until is not None else None,
                                int(failure_count) if failure_count is not None else 0)
        return result

    async def incr_fail(self, provider, window_s, now):
        pipeline = self.redis.pipeline()
        pipeline.incr(self._key(provider, "fails"))
        pipeline.expire(self._key(provider, "fails"), int(max(1, window_s)))
        count, _ = await pipeline.execute()
        return int(count)

    async def set_open(self, provider, until):
        pipeline = self.redis.pipeline()
        pipeline.set(self._key(provider, "open_until"), str(until), ex=3600)
        pipeline.delete(self._key(provider, "probe"))
        await pipeline.execute()

    async def try_probe(self, provider, ttl_s, now):
        return bool(await self.redis.set(self._key(provider, "probe"), "1", nx=True, ex=int(max(1, ttl_s))))

    async def reset(self, provider):
        await self.redis.delete(self._key(provider, "fails"), self._key(provider, "open_until"),
                                self._key(provider, "probe"))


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
            except (RedisError, OSError, asyncio.TimeoutError) as error:
                if not self._warned:
                    log.warning("breaker: redis unavailable (%s), using in-memory state", error)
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
        snapshot = await self.store.snapshot(providers, now)
        states = {}
        for provider, (open_until, fails) in snapshot.items():
            if open_until is None:
                states[provider] = State(CLOSED, fails)
            elif now < open_until:
                states[provider] = State(OPEN, fails)
            elif await self.store.try_probe(provider, self.probe_ttl_s, now):
                states[provider] = State(HALF_OPEN, fails)
            else:
                states[provider] = State(OPEN, fails)  # someone else is probing
        return states

    async def on_success(self, provider: str, state: State) -> None:
        # Skip the write in the common case: closed with no recent failures
        if state.name != CLOSED or state.fails:
            await self.store.reset(provider)
            if state.name != CLOSED:
                log.info("breaker: %s closed", provider)

    async def on_failure(self, provider: str, state: State) -> None:
        count = await self.store.incr_fail(provider, self.window_s, self.clock())
        state.fails = count
        if state.name != CLOSED or count >= self.threshold:
            await self.store.set_open(provider, self.clock() + self.cooldown_s)
            state.name = OPEN
            log.warning("breaker: %s opened after %d failures", provider, count)

    async def status(self, providers: list[str]) -> dict[str, dict]:
        now = self.clock()
        snapshot = await self.store.snapshot(providers, now)
        statuses = {}
        for provider, (open_until, fails) in snapshot.items():
            if open_until is None:
                name = CLOSED
            else:
                name = OPEN if now < open_until else HALF_OPEN
            statuses[provider] = {"state": name, "recent_failures": fails,
                                  "retry_in_s": round(max(0.0, open_until - now), 1) if open_until else 0}
        return statuses
