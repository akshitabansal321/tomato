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
import math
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


async def execute(registry: Registry, breaker: CircuitBreaker, settings: Settings, candidate_models: list[ModelInfo],
                  chaos: set[str], body: dict, call: Call):
    """Returns (result, model, attempts, breaker_state). Raises an OpenAI-style HTTPException
    when every candidate fails."""
    started = time.monotonic()
    states = await breaker.admit(sorted({candidate.provider for candidate in candidate_models}))
    order = ([candidate for candidate in candidate_models if states[candidate.provider].name != OPEN]
             + [candidate for candidate in candidate_models if states[candidate.provider].name == OPEN])

    attempts: list[Attempt] = []
    down: set[str] = set()          # providers that failed provider-wide during this request
    tries = 0
    last_error: ProviderError | None = None
    retry_after_hints: list[float | None] = []   # upstream Retry-After values from 429s

    for model in order:
        breaker_state = states[model.provider]
        if model.provider in chaos:
            attempts.append(Attempt(model.provider, model.model, False, 503, "forced failure", note="chaos"))
            continue
        if model.provider in down:
            continue
        note = "last_resort" if breaker_state.name == OPEN else ("probe" if breaker_state.name == "half_open" else None)
        failure: ProviderError | None = None

        for attempt_number in range(settings.retries_per_candidate + 1):
            if tries >= settings.max_attempts or time.monotonic() - started > settings.request_deadline_s:
                return _give_up(attempts, last_error, retry_after_hints)
            if attempt_number:
                await asyncio.sleep(backoff_s(attempt_number, settings.backoff_base_ms, settings.backoff_cap_ms))
            tries += 1
            attempt_started = time.perf_counter()
            try:
                result = await call(registry.providers[model.provider], {**body, "model": model.model})
            except ProviderError as error:
                failure = error
            except Exception as error:  # adapter bug or bad upstream payload: treat as a 502
                failure = ProviderError(502, f"{type(error).__name__}: {error}")
            else:
                attempts.append(Attempt(model.provider, model.model, True, 200,
                                        ms=int((time.perf_counter() - attempt_started) * 1000), note=note))
                await breaker.on_success(model.provider, breaker_state)
                return result, model, attempts, breaker_state

            last_error = failure
            if failure.status == 429:
                retry_after_hints.append(failure.retry_after_s)
            attempts.append(Attempt(model.provider, model.model, False, failure.status, failure.message[:300],
                                    int((time.perf_counter() - attempt_started) * 1000), note))
            if failure.provider_down:
                await breaker.on_failure(model.provider, breaker_state)
            if not failure.fallback:
                raise openai_error(failure.status, f"{model.provider} rejected the request: {failure.message}",
                                   "upstream_bad_request")
            if not failure.retryable:
                break

        # 5xx/timeouts after retries, or bad credentials: skip this provider's other models too.
        # 429 and 404 are per model, so other models on the same provider still get a try.
        if failure and (failure.retryable or failure.status in (401, 403)):
            down.add(model.provider)

    return _give_up(attempts, last_error, retry_after_hints)


def _give_up(attempts: list[Attempt], last_error: ProviderError | None, retry_after_hints: list | None = None):
    retry_after_hints = retry_after_hints or []
    summary = "; ".join(f"{attempt.provider}/{attempt.model}: {attempt.status} {attempt.note or attempt.error or ''}".strip()
                        for attempt in attempts) or "no candidates"
    real_attempts = [attempt for attempt in attempts if attempt.note != "chaos"]
    if real_attempts and all(attempt.status == 429 for attempt in real_attempts):
        upstream_waits = [wait for wait in retry_after_hints if wait is not None]
        retry_after_s = max(1, math.ceil(min(upstream_waits))) if upstream_waits else 5
        error = openai_error(429, f"All providers are rate limited. Tried: {summary}",
                             "upstream_rate_limited", "rate_limit_error",
                             headers={"Retry-After": str(retry_after_s)})
    else:
        error = openai_error(503, f"All providers failed. Tried: {summary}", "all_providers_failed")
    error.attempts = attempts  # recorded in the trace
    raise error
