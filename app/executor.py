"""Tries candidates in order with retries, backoff, fallback and the circuit breaker.

Order of a request:
  1. Candidates whose breaker is closed or half-open (this request holds the probe), in policy order.
  2. Candidates whose breaker is open, as a last resort, so an all-open state is not a total outage.
Per candidate:
  - provider named in X-Tomato-Chaos: skipped, not counted toward the breaker
  - 5xx / timeout: retried up to `retries_per_candidate` times with jittered backoff, then fall back
  - 429 / 401 / 403 / 404: fall back right away
  - 400 / 422: returned to the caller, another provider would reject it too
"""
import asyncio
import random
import time
from dataclasses import asdict, dataclass
from typing import Awaitable, Callable

from app.breaker import CircuitBreaker, OPEN
from app.catalog import ModelInfo
from app.config import Settings
from app.errors import openai_error
from app.providers.base import Provider, ProviderError
from app.providers.registry import Registry


@dataclass
class Attempt:
    provider: str
    model: str
    ok: bool
    status: int | None = None
    error: str | None = None
    ms: int = 0
    note: str | None = None  # chaos | breaker_open | last_resort | probe

    def as_dict(self) -> dict:
        return asdict(self)


Call = Callable[[Provider, dict], Awaitable]


def backoff_s(attempt: int, base_ms: int, cap_ms: int) -> float:
    """Full jitter: uniform(0, min(cap, base * 2^attempt))."""
    return random.uniform(0, min(cap_ms, base_ms * (2 ** attempt))) / 1000


async def execute(reg: Registry, breaker: CircuitBreaker, s: Settings, cands: list[ModelInfo],
                  chaos: set[str], body: dict, call: Call):
    """Returns (result, model, attempts, breaker_state). Raises an OpenAI-style HTTPException
    when every candidate fails."""
    started = time.monotonic()
    states = await breaker.admit(sorted({c.provider for c in cands}))
    order = ([c for c in cands if states[c.provider].name != OPEN]
             + [c for c in cands if states[c.provider].name == OPEN])

    attempts: list[Attempt] = []
    down: set[str] = set()          # providers that failed provider-wide during this request
    tries = 0
    last: ProviderError | None = None

    for m in order:
        st = states[m.provider]
        if m.provider in chaos:
            attempts.append(Attempt(m.provider, m.model, False, 503, "forced failure", note="chaos"))
            continue
        if m.provider in down:
            continue
        note = "last_resort" if st.name == OPEN else ("probe" if st.name == "half_open" else None)
        err: ProviderError | None = None

        for i in range(s.retries_per_candidate + 1):
            if tries >= s.max_attempts or time.monotonic() - started > s.request_deadline_s:
                return _give_up(attempts, last)
            if i:
                await asyncio.sleep(backoff_s(i, s.backoff_base_ms, s.backoff_cap_ms))
            tries += 1
            t0 = time.perf_counter()
            try:
                result = await call(reg.providers[m.provider], {**body, "model": m.model})
            except ProviderError as e:
                err = e
            except Exception as e:  # adapter bug or bad upstream payload: treat as a 502
                err = ProviderError(502, f"{type(e).__name__}: {e}")
            else:
                attempts.append(Attempt(m.provider, m.model, True, 200,
                                        ms=int((time.perf_counter() - t0) * 1000), note=note))
                await breaker.on_success(m.provider, st)
                return result, m, attempts, st

            last = err
            attempts.append(Attempt(m.provider, m.model, False, err.status, err.message[:300],
                                    int((time.perf_counter() - t0) * 1000), note))
            if err.provider_down:
                await breaker.on_failure(m.provider, st)
            if not err.fallback:
                raise openai_error(err.status, f"{m.provider} rejected the request: {err.message}",
                                   "upstream_bad_request")
            if not err.retryable:
                break

        # 5xx/timeouts after retries, or bad credentials: skip this provider's other models too.
        # 429 and 404 are per model, so other models on the same provider still get a try.
        if err and (err.retryable or err.status in (401, 403)):
            down.add(m.provider)

    return _give_up(attempts, last)


def _give_up(attempts: list[Attempt], last: ProviderError | None):
    summary = "; ".join(f"{a.provider}/{a.model}: {a.status} {a.note or a.error or ''}".strip()
                        for a in attempts) or "no candidates"
    real = [a for a in attempts if a.note != "chaos"]
    if real and all(a.status == 429 for a in real):
        exc = openai_error(429, f"All providers are rate limited. Tried: {summary}",
                           "upstream_rate_limited", "rate_limit_error", headers={"Retry-After": "5"})
    else:
        exc = openai_error(503, f"All providers failed. Tried: {summary}", "all_providers_failed")
    exc.attempts = attempts  # recorded in the trace
    raise exc
