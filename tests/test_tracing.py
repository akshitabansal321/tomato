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

MESSAGES = [{"role": "user", "content": "hello, I'm ravi@gmail.com"}]


def auth(api_key):
    return {"Authorization": f"Bearer {api_key}"}


async def new_team(client, **team_settings):
    key = (await client.post("/api/eval/team", json=team_settings)).json()["api_key"]
    name = (await client.get("/v1/usage", headers=auth(key))).json()["team"]
    return key, name


async def flush():
    await drain()
    while await app.state.trace_worker.run_once():
        pass


async def traces(client, team, **params):
    await flush()
    response = await client.get("/api/traces", params={"team": team, **params})
    return response.json()["data"]


async def post(client, key, headers=None, **body):
    return await client.post("/v1/chat/completions", headers={**auth(key), **(headers or {})},
                             json={"model": "auto", "messages": MESSAGES, **body})


@pytest.mark.asyncio
async def test_success_trace_fields(client):
    key, team = await new_team(client)
    response = await post(client, key)
    [trace] = await traces(client, team)
    assert trace["id"] == response.headers["x-request-id"]
    assert trace["status"] == 200 and trace["provider"] == "mock" and trace["model"] == "mock-fast"
    assert trace["requested_model"] == "auto" and trace["policy"] == "cheapest"
    assert trace["total_tokens"] == response.json()["usage"]["total_tokens"]
    assert trace["cost_inr"] == pytest.approx(float(response.headers["x-tomato-cost-inr"]))
    assert trace["latency_ms"] > 0 and trace["overhead_ms"] >= 0
    assert trace["cache_hit"] is False and trace["fallback"] is False and trace["usage_source"] == "provider"

    full = (await client.get(f"/api/traces/{trace['id']}")).json()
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
    assert sum(row["cost_inr"] for row in rows) == pytest.approx(usage["spent_inr"], rel=1e-6)
    assert sum(row["total_tokens"] for row in rows) == usage["tokens"]


@pytest.mark.asyncio
async def test_stream_trace_emitted_after_stream_ends(client):
    key, team = await new_team(client)
    response = await post(client, key, stream=True)
    assert response.text.rstrip().endswith("[DONE]")
    [trace] = await traces(client, team)
    assert trace["stream"] is True and trace["status"] == 200
    assert trace["ttft_ms"] is not None and trace["total_tokens"] > 0
    full = (await client.get(f"/api/traces/{trace['id']}")).json()
    assert full["response_preview"].startswith("Mock reply")


@pytest.mark.asyncio
async def test_fallback_trace(client):
    key, team = await new_team(client)
    await post(client, key, headers={"X-Tomato-Chaos": "fail-provider=mock"})
    [trace] = await traces(client, team)
    assert trace["fallback"] is True and trace["provider"] == "mock-b"
    full = (await client.get(f"/api/traces/{trace['id']}")).json()
    assert [attempt["note"] for attempt in full["attempts"]] == ["chaos", None]


@pytest.mark.asyncio
async def test_error_traces(client):
    key, team = await new_team(client, rpm=1, blocked_topics=["crypto"])
    await post(client, key, messages=[{"role": "user", "content": "crypto?"}])   # 400 blocked
    await post(client, key, headers={"X-Tomato-Chaos": "fail-provider=mock,mock-b"})  # 503
    await post(client, key)                                                       # 429 rpm
    rows = await traces(client, team)
    statuses_and_codes = sorted((row["status"], row["error_code"]) for row in rows)
    assert statuses_and_codes == [(400, "blocked_topic"), (429, "rate_limit_exceeded"), (503, "all_providers_failed")]
    unavailable_trace = next(row for row in rows if row["status"] == 503)
    full = (await client.get(f"/api/traces/{unavailable_trace['id']}")).json()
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
        async def publish(self, trace_record):
            await asyncio.sleep(10)

    class Broken:
        async def publish(self, trace_record):
            raise RuntimeError("queue down")

    for queue in (Hanging(), Broken()):
        app.state.trace_queue = queue
        start_time = time.perf_counter()
        response = await post(client, api_key)
        assert response.status_code == 200
        assert time.perf_counter() - start_time < 1.0
    # don't wait 10s for the hanging publish
    from app import tasks
    for pending_task in list(tasks._pending):
        pending_task.cancel()


@pytest.mark.asyncio
async def test_worker_writes_are_idempotent(client):
    key, team = await new_team(client)
    await post(client, key)
    [trace] = await traces(client, team)
    full = (await client.get(f"/api/traces/{trace['id']}")).json()
    await write_batch([full, full])  # redelivery after a crash
    assert len(await traces(client, team)) == 1


@pytest.mark.asyncio
async def test_metrics(client):
    key, team = await new_team(client)
    for _ in range(4):
        await post(client, key)
    await post(client, key, headers={"X-Tomato-Chaos": "fail-provider=mock,mock-b"})
    await flush()
    metrics = (await client.get("/api/metrics", params={"window": "15m", "team": team})).json()
    assert metrics["requests"] == 5
    assert metrics["error_rate"] == 0.2
    assert metrics["latency"]["p50_ms"] is not None and metrics["latency"]["p95_ms"] >= metrics["latency"]["p50_ms"]
    [row] = metrics["by_team"]
    assert row["team"] == team and row["requests"] == 5 and row["spend_inr"] > 0
    assert {provider_row["provider"] for provider_row in metrics["by_provider"]} == {"mock"}
    assert sum(series_point["requests"] for series_point in metrics["series"]) == 5


@pytest.mark.asyncio
async def test_dashboard_and_admin_token(client, monkeypatch):
    response = await client.get("/dashboard")
    assert response.status_code == 200 and "Tomato AI Gateway" in response.text
    monkeypatch.setattr(app.state.settings, "admin_token", "s3cret")
    assert (await client.get("/api/metrics")).status_code == 401
    assert (await client.get("/dashboard")).status_code == 401
    assert (await client.get("/api/metrics", params={"token": "s3cret"})).status_code == 200
    assert (await client.get("/api/traces", headers={"Authorization": "Bearer s3cret"})).status_code == 200


def test_percentiles():
    values = sorted(range(1, 101))
    assert pct(values, 50) == 50 and pct(values, 95) == 95 and pct([7], 95) == 7 and pct([], 50) is None


@pytest.mark.asyncio
async def test_redis_stream_pipeline(client):
    import redis.asyncio as aioredis
    redis_client = aioredis.from_url("redis://localhost:6379/15")
    try:
        await redis_client.ping()
    except Exception:
        await redis_client.aclose()
        pytest.skip("redis not running")
    stream = "test-traces-" + uuid.uuid4().hex[:8]
    try:
        publisher = RedisStreamQueue(redis_client, stream=stream)
        consumer_a = RedisStreamQueue(redis_client, stream=stream, consumer="a", reclaim_idle_ms=0)
        consumer_b = RedisStreamQueue(redis_client, stream=stream, consumer="b", reclaim_idle_ms=0)
        key, team = await new_team(client)
        await post(client, key)
        [trace] = await traces(client, team)
        trace_record = (await client.get(f"/api/traces/{trace['id']}")).json()

        await consumer_a.read(1, 0)  # creates the group before publishing
        await publisher.publish({**trace_record, "id": trace_record["id"] + "-x"})
        # consumer a reads but "crashes" before acking
        assert len(await consumer_a.read(10, 0)) == 1
        assert await publisher.lag() == 1  # still pending
        # consumer b reclaims the pending entry and finishes the job
        consumer_b._last_reclaim = 0
        processed_count = await TraceWorker(consumer_b).run_once()
        assert processed_count == 1 and await publisher.lag() == 0
        rows = (await client.get("/api/traces", params={"team": team})).json()["data"]
        assert {row["id"] for row in rows} == {trace_record["id"], trace_record["id"] + "-x"}
    finally:
        await redis_client.delete(stream)
        await redis_client.aclose()


@pytest.mark.asyncio
async def test_loop_lag_monitor_sees_a_blocked_event_loop():
    from app.loopmonitor import LoopLagMonitor
    monitor = LoopLagMonitor(interval_s=0.01)
    task = asyncio.create_task(monitor.run())
    await asyncio.sleep(0.05)
    time.sleep(0.2)  # blocks the loop on purpose, like heavy synchronous work would
    await asyncio.sleep(0.05)
    task.cancel()
    snapshot = monitor.snapshot()
    assert snapshot["max_ms"] >= 150 and snapshot["p50_ms"] < 50 and snapshot["samples"] >= 3
    assert LoopLagMonitor().snapshot()["max_ms"] is None


@pytest.mark.asyncio
async def test_metrics_report_loop_lag(client):
    await asyncio.sleep(0.12)
    metrics = (await client.get("/api/metrics")).json()
    assert metrics["pipeline"]["event_loop_lag"]["samples"] >= 1
