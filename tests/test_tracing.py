import asyncio
import json
import time
import uuid

import pytest

from app.main import app
from app.routers.observability import pct
from app.tasks import drain
from app.trace_worker import TraceWorker, write_batch
from app.tracing import RedisStreamQueue

MSG = [{"role": "user", "content": "hello, I'm ravi@gmail.com"}]


def auth(k):
    return {"Authorization": f"Bearer {k}"}


async def new_team(client, **kw):
    key = (await client.post("/api/eval/team", json=kw)).json()["api_key"]
    name = (await client.get("/v1/usage", headers=auth(key))).json()["team"]
    return key, name


async def flush():
    await drain()
    while await app.state.trace_worker.run_once():
        pass


async def traces(client, team, **params):
    await flush()
    r = await client.get("/api/traces", params={"team": team, **params})
    return r.json()["data"]


async def post(client, key, headers=None, **body):
    return await client.post("/v1/chat/completions", headers={**auth(key), **(headers or {})},
                             json={"model": "auto", "messages": MSG, **body})


@pytest.mark.asyncio
async def test_success_trace_fields(client):
    key, team = await new_team(client)
    r = await post(client, key)
    [t] = await traces(client, team)
    assert t["id"] == r.headers["x-request-id"]
    assert t["status"] == 200 and t["provider"] == "mock" and t["model"] == "mock-fast"
    assert t["requested_model"] == "auto" and t["policy"] == "cheapest"
    assert t["total_tokens"] == r.json()["usage"]["total_tokens"]
    assert t["cost_inr"] == pytest.approx(float(r.headers["x-tomato-cost-inr"]))
    assert t["latency_ms"] > 0 and t["overhead_ms"] >= 0
    assert t["cache_hit"] is False and t["fallback"] is False and t["usage_source"] == "provider"

    full = (await client.get(f"/api/traces/{t['id']}")).json()
    assert full["pii"] == {"EMAIL": 1}
    assert "ravi@gmail.com" not in json.dumps(full)          # previews are redacted too
    assert "[REDACTED_EMAIL]" in full["request_preview"]
    assert full["attempts"][0]["ok"] is True


@pytest.mark.asyncio
async def test_spend_in_traces_matches_accounting(client):
    key, team = await new_team(client)
    for _ in range(3):
        await post(client, key)
    await post(client, key, stream=True)
    rows = await traces(client, team)
    usage = (await client.get("/v1/usage", headers=auth(key))).json()
    assert sum(t["cost_inr"] for t in rows) == pytest.approx(usage["spent_inr"], rel=1e-6)
    assert sum(t["total_tokens"] for t in rows) == usage["tokens"]


@pytest.mark.asyncio
async def test_stream_trace_emitted_after_stream_ends(client):
    key, team = await new_team(client)
    r = await post(client, key, stream=True)
    assert r.text.rstrip().endswith("[DONE]")
    [t] = await traces(client, team)
    assert t["stream"] is True and t["status"] == 200
    assert t["ttft_ms"] is not None and t["total_tokens"] > 0
    full = (await client.get(f"/api/traces/{t['id']}")).json()
    assert full["response_preview"].startswith("Mock reply")


@pytest.mark.asyncio
async def test_fallback_trace(client):
    key, team = await new_team(client)
    await post(client, key, headers={"X-Tomato-Chaos": "fail-provider=mock"})
    [t] = await traces(client, team)
    assert t["fallback"] is True and t["provider"] == "mock-b"
    full = (await client.get(f"/api/traces/{t['id']}")).json()
    assert [a["note"] for a in full["attempts"]] == ["chaos", None]


@pytest.mark.asyncio
async def test_error_traces(client):
    key, team = await new_team(client, rpm=1, blocked_topics=["crypto"])
    await post(client, key, messages=[{"role": "user", "content": "crypto?"}])   # 400 blocked
    await post(client, key, headers={"X-Tomato-Chaos": "fail-provider=mock,mock-b"})  # 503
    await post(client, key)                                                       # 429 rpm
    rows = await traces(client, team)
    got = sorted((t["status"], t["error_code"]) for t in rows)
    assert got == [(400, "blocked_topic"), (429, "rate_limit_exceeded"), (503, "all_providers_failed")]
    t503 = next(t for t in rows if t["status"] == 503)
    full = (await client.get(f"/api/traces/{t503['id']}")).json()
    assert len(full["attempts"]) == 2


@pytest.mark.asyncio
async def test_agent_session_filter(client):
    key, team = await new_team(client)
    await post(client, key, headers={"X-Tomato-Session": "refund-42"})
    await post(client, key)
    rows = await traces(client, team, session="refund-42")
    assert len(rows) == 1 and rows[0]["agent_session"] == "refund-42"
    assert "attempts" in rows[0]  # session view returns full traces


@pytest.mark.asyncio
async def test_slow_or_broken_queue_never_blocks_requests(client, api_key):
    class Hanging:
        async def publish(self, rec):
            await asyncio.sleep(10)

    class Broken:
        async def publish(self, rec):
            raise RuntimeError("queue down")

    for q in (Hanging(), Broken()):
        app.state.trace_queue = q
        t0 = time.perf_counter()
        r = await post(client, api_key)
        assert r.status_code == 200
        assert time.perf_counter() - t0 < 1.0
    # don't wait 10s for the hanging publish
    from app import tasks
    for t in list(tasks._pending):
        t.cancel()


@pytest.mark.asyncio
async def test_worker_writes_are_idempotent(client):
    key, team = await new_team(client)
    await post(client, key)
    [t] = await traces(client, team)
    full = (await client.get(f"/api/traces/{t['id']}")).json()
    await write_batch([full, full])  # redelivery after a crash
    assert len(await traces(client, team)) == 1


@pytest.mark.asyncio
async def test_metrics(client):
    key, team = await new_team(client)
    for _ in range(4):
        await post(client, key)
    await post(client, key, headers={"X-Tomato-Chaos": "fail-provider=mock,mock-b"})
    await flush()
    m = (await client.get("/api/metrics", params={"window": "15m", "team": team})).json()
    assert m["requests"] == 5
    assert m["error_rate"] == 0.2
    assert m["latency"]["p50_ms"] is not None and m["latency"]["p95_ms"] >= m["latency"]["p50_ms"]
    [row] = m["by_team"]
    assert row["team"] == team and row["requests"] == 5 and row["spend_inr"] > 0
    assert {p["provider"] for p in m["by_provider"]} == {"mock"}
    assert sum(s["requests"] for s in m["series"]) == 5


@pytest.mark.asyncio
async def test_dashboard_and_admin_token(client, monkeypatch):
    r = await client.get("/dashboard")
    assert r.status_code == 200 and "Tomato AI Gateway" in r.text
    monkeypatch.setattr(app.state.settings, "admin_token", "s3cret")
    assert (await client.get("/api/metrics")).status_code == 401
    assert (await client.get("/dashboard")).status_code == 401
    assert (await client.get("/api/metrics", params={"token": "s3cret"})).status_code == 200
    assert (await client.get("/api/traces", headers={"Authorization": "Bearer s3cret"})).status_code == 200


def test_percentiles():
    vals = sorted(range(1, 101))
    assert pct(vals, 50) == 50 and pct(vals, 95) == 95 and pct([7], 95) == 7 and pct([], 50) is None


@pytest.mark.asyncio
async def test_redis_stream_pipeline(client):
    import redis.asyncio as aioredis
    r = aioredis.from_url("redis://localhost:6379/15")
    try:
        await r.ping()
    except Exception:
        await r.aclose()
        pytest.skip("redis not running")
    stream = "test-traces-" + uuid.uuid4().hex[:8]
    try:
        pub = RedisStreamQueue(r, stream=stream)
        a = RedisStreamQueue(r, stream=stream, consumer="a", reclaim_idle_ms=0)
        b = RedisStreamQueue(r, stream=stream, consumer="b", reclaim_idle_ms=0)
        key, team = await new_team(client)
        await post(client, key)
        [t] = await traces(client, team)
        rec = (await client.get(f"/api/traces/{t['id']}")).json()

        await a.read(1, 0)  # creates the group before publishing
        await pub.publish({**rec, "id": rec["id"] + "-x"})
        # consumer a reads but "crashes" before acking
        assert len(await a.read(10, 0)) == 1
        assert await pub.lag() == 1  # still pending
        # consumer b reclaims the pending entry and finishes the job
        b._last_reclaim = 0
        n = await TraceWorker(b).run_once()
        assert n == 1 and await pub.lag() == 0
        rows = (await client.get("/api/traces", params={"team": team})).json()["data"]
        assert {x["id"] for x in rows} == {rec["id"], rec["id"] + "-x"}
    finally:
        await r.delete(stream)
        await r.aclose()
