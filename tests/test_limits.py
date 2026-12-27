import asyncio
import json
import uuid

import pytest

from app.limits import (INR_EXCEEDED, OK, RPM_EXCEEDED, TOKENS_EXCEEDED, Limits, MemoryLimits,
                        RedisLimits, _retry_after)
from app.main import app
from app.tasks import drain

MESSAGES = [{"role": "user", "content": "hello there"}]


async def team(client, **team_settings) -> str:
    return (await client.post("/api/eval/team", json=team_settings)).json()["api_key"]


async def chat(client, key, stream=False, **extra):
    response = await client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                                 json={"model": "auto", "messages": MESSAGES, "stream": stream, **extra})
    await drain()  # settle runs in the background
    return response


async def usage(client, key):
    return (await client.get("/v1/usage", headers={"Authorization": f"Bearer {key}"})).json()


def fixed_clock(fake_time):
    app.state.limits.clock = lambda: fake_time[0]


# ---- RPM ----

@pytest.mark.asyncio
async def test_rpm_limit_returns_clear_429(client):
    fixed_clock([600.0])  # start of a window
    key = await team(client, rpm=3)
    codes = [(await chat(client, key)).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    response = await chat(client, key)
    error = response.json()["error"]
    assert error["code"] == "rate_limit_exceeded" and error["type"] == "rate_limit_error"
    assert "3 requests per minute" in error["message"]
    assert int(response.headers["retry-after"]) >= 1
    assert response.headers["x-ratelimit-remaining-requests"] == "0"


@pytest.mark.asyncio
async def test_rpm_is_per_key(client):
    fixed_clock([600.0])
    first_key, second_key = await team(client, rpm=1), await team(client, rpm=1)
    assert (await chat(client, first_key)).status_code == 200
    assert (await chat(client, first_key)).status_code == 429
    assert (await chat(client, second_key)).status_code == 200


@pytest.mark.asyncio
async def test_rpm_sliding_window_recovers(client):
    fake_now = [600.0]
    fixed_clock(fake_now)
    key = await team(client, rpm=2)
    await chat(client, key)
    await chat(client, key)
    assert (await chat(client, key)).status_code == 429
    fake_now[0] = 600 + 60 + 45       # next window, 75% through: prev counts as 2 * 0.25 = 0.5
    assert (await chat(client, key)).status_code == 200


@pytest.mark.asyncio
async def test_rejected_requests_are_not_counted(client):
    fake_now = [600.0]
    fixed_clock(fake_now)
    key = await team(client, rpm=1)
    await chat(client, key)
    for _ in range(5):
        await chat(client, key)
    fake_now[0] = 600 + 120           # two windows later, everything decayed
    assert (await chat(client, key)).status_code == 200


def test_retry_after_math():
    assert _retry_after(10, 10, 0, 0.5) == 30          # current window full
    assert _retry_after(10, 5, 10, 0.0) == 36          # need prev weight <= 4/10 -> frac 0.6 -> 36s
    assert _retry_after(10, 0, 0, 0.99) >= 1


# ---- budgets and accounting ----

@pytest.mark.asyncio
async def test_accounting_matches_provider_usage(client):
    key = await team(client)
    response = await chat(client, key)
    reported_usage = response.json()["usage"]
    assert response.headers["x-tomato-usage-source"] == "provider"
    spent = await usage(client, key)
    assert spent["tokens"] == reported_usage["total_tokens"]
    # mock-fast: $0.05 in / $0.10 out per 1M, ₹88 per $
    expected = (reported_usage["prompt_tokens"] * 0.05 + reported_usage["completion_tokens"] * 0.10) / 1e6 * 88
    assert spent["spent_inr"] == pytest.approx(expected, rel=1e-4)
    assert float(response.headers["x-tomato-cost-inr"]) == pytest.approx(expected, rel=1e-3)


@pytest.mark.asyncio
async def test_stream_accounting_uses_final_usage_chunk(client):
    key = await team(client)
    response = await chat(client, key, stream=True, stream_options={"include_usage": True})
    chunks = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
    total = chunks[-1]["usage"]["total_tokens"]
    assert (await usage(client, key))["tokens"] == total


@pytest.mark.asyncio
async def test_stream_accounting_without_include_usage(client):
    # Gateway always asks upstream for usage, even when the client didn't
    key = await team(client)
    await chat(client, key, stream=True)
    assert (await usage(client, key))["tokens"] > 0


@pytest.mark.asyncio
async def test_fallback_charges_the_model_that_served(client):
    key = await team(client)
    response = await client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}",
                                                                  "X-Tomato-Chaos": "fail-provider=mock"},
                                 json={"model": "auto", "messages": MESSAGES})
    await drain()
    reported_usage = response.json()["usage"]
    expected = (reported_usage["prompt_tokens"] * 1.00 + reported_usage["completion_tokens"] * 4.00) / 1e6 * 88  # mock-smart
    assert (await usage(client, key))["spent_inr"] == pytest.approx(expected, rel=1e-4)


@pytest.mark.asyncio
async def test_inr_budget_enforced(client):
    key = await team(client, budget_inr=0.00001)
    assert (await chat(client, key)).status_code == 200      # headroom left, goes through
    response = await chat(client, key)
    assert response.status_code == 429
    error = response.json()["error"]
    assert error["code"] == "budget_exceeded" and error["type"] == "insufficient_quota"
    assert "₹" in error["message"]
    assert (await usage(client, key))["remaining_inr"] == 0


@pytest.mark.asyncio
async def test_zero_budget_blocks_immediately(client):
    key = await team(client, budget_inr=0)
    response = await chat(client, key)
    assert response.status_code == 429 and response.json()["error"]["code"] == "budget_exceeded"
    assert (await usage(client, key))["tokens"] == 0


@pytest.mark.asyncio
async def test_token_budget_enforced(client):
    key = await team(client, budget_tokens=10)
    assert (await chat(client, key)).status_code == 200
    response = await chat(client, key)
    assert response.status_code == 429 and "token budget" in response.json()["error"]["message"]


@pytest.mark.asyncio
async def test_failed_request_releases_reservation(client):
    key = await team(client, budget_inr=1)
    response = await client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}",
                                                                  "X-Tomato-Chaos": "fail-provider=mock,mock-b"},
                                 json={"model": "auto", "messages": MESSAGES})
    await drain()
    assert response.status_code == 503
    assert (await usage(client, key))["spent_inr"] == 0
    limits = app.state.limits.primary
    assert max(value for counter_key, value in limits.budget_counters.items()
               if counter_key.endswith("_res")) == pytest.approx(0, abs=1e-12)


@pytest.mark.asyncio
async def test_concurrent_requests_cannot_overshoot_much(client):
    # Reservations: with a tiny budget only a few of 20 parallel requests may start
    key = await team(client, budget_inr=0.0001, rpm=1000)
    responses = await asyncio.gather(*(chat(client, key, max_tokens=100) for _ in range(20)))
    successful_count = sum(response.status_code == 200 for response in responses)
    assert 1 <= successful_count < 20


# ---- Redis backend ----

async def _redis():
    import redis.asyncio as aioredis
    redis_client = aioredis.from_url("redis://localhost:6379/15")
    try:
        await redis_client.ping()
    except Exception:
        await redis_client.aclose()
        pytest.skip("redis not running")
    return redis_client


@pytest.mark.asyncio
async def test_redis_limits_match_memory():
    redis_client = await _redis()
    prefix = f"test-{uuid.uuid4().hex[:8]}:"
    try:
        for backend in (RedisLimits(redis_client, prefix), MemoryLimits()):
            limits = Limits(backend, clock=lambda: 600.0)
            decisions = [await limits.admit("k", 2, "t", 0.5, None, 0.1, 10) for _ in range(3)]
            assert [decision.code for decision in decisions] == [OK, OK, RPM_EXCEEDED]
            await limits.settle("t", 0.1, 10, 0.3, 25, 600.0)
            await limits.settle("t", 0.1, 10, 0.3, 25, 600.0)
            assert await limits.spent("t") == (pytest.approx(0.6), 50)
            decision = await limits.admit("k2", 10, "t", 0.5, None, 0.1, 10)
            assert decision.code == INR_EXCEEDED
            decision = await limits.admit("k3", 10, "t", None, 40, 0.1, 10)
            assert decision.code == TOKENS_EXCEEDED
    finally:
        keys = await redis_client.keys(prefix + "*")
        if keys:
            await redis_client.delete(*keys)
        await redis_client.aclose()


@pytest.mark.asyncio
async def test_redis_down_falls_back_to_memory():
    import redis.asyncio as aioredis
    dead = aioredis.from_url("redis://127.0.0.1:1/0", socket_connect_timeout=0.1)
    limits = Limits(RedisLimits(dead), MemoryLimits(), clock=lambda: 600.0)
    assert (await limits.admit("k", 1, "t", None, None, 0, 0)).code == OK
    assert (await limits.admit("k", 1, "t", None, None, 0, 0)).code == RPM_EXCEEDED
    await dead.aclose()
