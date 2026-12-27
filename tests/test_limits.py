import asyncio
import json
import uuid

import pytest

from app.limits import (INR_EXCEEDED, OK, RPM_EXCEEDED, TOKENS_EXCEEDED, Limits, MemoryLimits,
                        RedisLimits, _retry_after)
from app.main import app
from app.tasks import drain

MSG = [{"role": "user", "content": "hello there"}]


async def team(client, **kw) -> str:
    return (await client.post("/api/eval/team", json=kw)).json()["api_key"]


async def chat(client, key, stream=False, **extra):
    r = await client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                          json={"model": "auto", "messages": MSG, "stream": stream, **extra})
    await drain()  # settle runs in the background
    return r


async def usage(client, key):
    return (await client.get("/v1/usage", headers={"Authorization": f"Bearer {key}"})).json()


def fixed_clock(t):
    app.state.limits.clock = lambda: t[0]


# ---- RPM ----

@pytest.mark.asyncio
async def test_rpm_limit_returns_clear_429(client):
    fixed_clock([600.0])  # start of a window
    key = await team(client, rpm=3)
    codes = [(await chat(client, key)).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    r = await chat(client, key)
    err = r.json()["error"]
    assert err["code"] == "rate_limit_exceeded" and err["type"] == "rate_limit_error"
    assert "3 requests per minute" in err["message"]
    assert int(r.headers["retry-after"]) >= 1
    assert r.headers["x-ratelimit-remaining-requests"] == "0"


@pytest.mark.asyncio
async def test_rpm_is_per_key(client):
    fixed_clock([600.0])
    a, b = await team(client, rpm=1), await team(client, rpm=1)
    assert (await chat(client, a)).status_code == 200
    assert (await chat(client, a)).status_code == 429
    assert (await chat(client, b)).status_code == 200


@pytest.mark.asyncio
async def test_rpm_sliding_window_recovers(client):
    t = [600.0]
    fixed_clock(t)
    key = await team(client, rpm=2)
    await chat(client, key)
    await chat(client, key)
    assert (await chat(client, key)).status_code == 429
    t[0] = 600 + 60 + 45       # next window, 75% through: prev counts as 2 * 0.25 = 0.5
    assert (await chat(client, key)).status_code == 200


@pytest.mark.asyncio
async def test_rejected_requests_are_not_counted(client):
    t = [600.0]
    fixed_clock(t)
    key = await team(client, rpm=1)
    await chat(client, key)
    for _ in range(5):
        await chat(client, key)
    t[0] = 600 + 120           # two windows later, everything decayed
    assert (await chat(client, key)).status_code == 200


def test_retry_after_math():
    assert _retry_after(10, 10, 0, 0.5) == 30          # current window full
    assert _retry_after(10, 5, 10, 0.0) == 36          # need prev weight <= 4/10 -> frac 0.6 -> 36s
    assert _retry_after(10, 0, 0, 0.99) >= 1


# ---- budgets and accounting ----

@pytest.mark.asyncio
async def test_accounting_matches_provider_usage(client):
    key = await team(client)
    r = await chat(client, key)
    u = r.json()["usage"]
    assert r.headers["x-tomato-usage-source"] == "provider"
    spent = await usage(client, key)
    assert spent["tokens"] == u["total_tokens"]
    # mock-fast: $0.05 in / $0.10 out per 1M, ₹88 per $
    expected = (u["prompt_tokens"] * 0.05 + u["completion_tokens"] * 0.10) / 1e6 * 88
    assert spent["spent_inr"] == pytest.approx(expected, rel=1e-4)
    assert float(r.headers["x-tomato-cost-inr"]) == pytest.approx(expected, rel=1e-3)


@pytest.mark.asyncio
async def test_stream_accounting_uses_final_usage_chunk(client):
    key = await team(client)
    r = await chat(client, key, stream=True, stream_options={"include_usage": True})
    chunks = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: {")]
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
    r = await client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}",
                                                           "X-Tomato-Chaos": "fail-provider=mock"},
                          json={"model": "auto", "messages": MSG})
    await drain()
    u = r.json()["usage"]
    expected = (u["prompt_tokens"] * 1.00 + u["completion_tokens"] * 4.00) / 1e6 * 88  # mock-smart
    assert (await usage(client, key))["spent_inr"] == pytest.approx(expected, rel=1e-4)


@pytest.mark.asyncio
async def test_inr_budget_enforced(client):
    key = await team(client, budget_inr=0.00001)
    assert (await chat(client, key)).status_code == 200      # headroom left, goes through
    r = await chat(client, key)
    assert r.status_code == 429
    err = r.json()["error"]
    assert err["code"] == "budget_exceeded" and err["type"] == "insufficient_quota"
    assert "₹" in err["message"]
    assert (await usage(client, key))["remaining_inr"] == 0


@pytest.mark.asyncio
async def test_zero_budget_blocks_immediately(client):
    key = await team(client, budget_inr=0)
    r = await chat(client, key)
    assert r.status_code == 429 and r.json()["error"]["code"] == "budget_exceeded"
    assert (await usage(client, key))["tokens"] == 0


@pytest.mark.asyncio
async def test_token_budget_enforced(client):
    key = await team(client, budget_tokens=10)
    assert (await chat(client, key)).status_code == 200
    r = await chat(client, key)
    assert r.status_code == 429 and "token budget" in r.json()["error"]["message"]


@pytest.mark.asyncio
async def test_failed_request_releases_reservation(client):
    key = await team(client, budget_inr=1)
    r = await client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}",
                                                           "X-Tomato-Chaos": "fail-provider=mock,mock-b"},
                          json={"model": "auto", "messages": MSG})
    await drain()
    assert r.status_code == 503
    assert (await usage(client, key))["spent_inr"] == 0
    lim = app.state.limits.primary
    assert max(v for k, v in lim.v.items() if k.endswith("_res")) == pytest.approx(0, abs=1e-12)


@pytest.mark.asyncio
async def test_concurrent_requests_cannot_overshoot_much(client):
    # Reservations: with a tiny budget only a few of 20 parallel requests may start
    key = await team(client, budget_inr=0.0001, rpm=1000)
    rs = await asyncio.gather(*(chat(client, key, max_tokens=100) for _ in range(20)))
    ok = sum(r.status_code == 200 for r in rs)
    assert 1 <= ok < 20


# ---- Redis backend ----

async def _redis():
    import redis.asyncio as aioredis
    r = aioredis.from_url("redis://localhost:6379/15")
    try:
        await r.ping()
    except Exception:
        await r.aclose()
        pytest.skip("redis not running")
    return r


@pytest.mark.asyncio
async def test_redis_limits_match_memory():
    r = await _redis()
    prefix = f"test-{uuid.uuid4().hex[:8]}:"
    try:
        for backend in (RedisLimits(r, prefix), MemoryLimits()):
            lim = Limits(backend, clock=lambda: 600.0)
            d = [await lim.admit("k", 2, "t", 0.5, None, 0.1, 10) for _ in range(3)]
            assert [x.code for x in d] == [OK, OK, RPM_EXCEEDED]
            await lim.settle("t", 0.1, 10, 0.3, 25, 600.0)
            await lim.settle("t", 0.1, 10, 0.3, 25, 600.0)
            assert await lim.spent("t") == (pytest.approx(0.6), 50)
            d = await lim.admit("k2", 10, "t", 0.5, None, 0.1, 10)
            assert d.code == INR_EXCEEDED
            d = await lim.admit("k3", 10, "t", None, 40, 0.1, 10)
            assert d.code == TOKENS_EXCEEDED
    finally:
        keys = await r.keys(prefix + "*")
        if keys:
            await r.delete(*keys)
        await r.aclose()


@pytest.mark.asyncio
async def test_redis_down_falls_back_to_memory():
    import redis.asyncio as aioredis
    dead = aioredis.from_url("redis://127.0.0.1:1/0", socket_connect_timeout=0.1)
    lim = Limits(RedisLimits(dead), MemoryLimits(), clock=lambda: 600.0)
    assert (await lim.admit("k", 1, "t", None, None, 0, 0)).code == OK
    assert (await lim.admit("k", 1, "t", None, None, 0, 0)).code == RPM_EXCEEDED
    await dead.aclose()
