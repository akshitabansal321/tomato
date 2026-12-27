import asyncio
import json
import uuid

import pytest

from app.breaker import CircuitBreaker, FailoverStore, MemoryStore, RedisStore
from app.main import app
from app.providers.base import ProviderError
from app.providers.mock import MockProvider

pytestmark = pytest.mark.asyncio
MSG = [{"role": "user", "content": "hi"}]


class Scripted(MockProvider):
    """Mock that follows a script: an int status raises ProviderError, 'hang' sleeps, 'ok' answers.
    After the script runs out it keeps doing `then`."""

    def __init__(self, name, models, script, then="ok"):
        super().__init__(name, models)
        self.script = list(script)
        self.then = then
        self.calls = 0

    async def complete(self, body):
        self.calls += 1
        action = self.script.pop(0) if self.script else self.then
        if action == "hang":
            await asyncio.sleep(5)
        elif action != "ok":
            raise ProviderError(action, f"scripted {action}")
        return await super().complete(body)


def install(name, script, then="ok") -> Scripted:
    reg = app.state.registry
    p = Scripted(name, reg.providers[name].models, script, then)
    reg.providers[name] = p
    return p


async def chat(client, key, chaos=None, stream=False, model="auto"):
    h = {"Authorization": f"Bearer {key}"}
    if chaos:
        h["X-Tomato-Chaos"] = chaos
    return await client.post("/v1/chat/completions", headers=h,
                             json={"model": model, "messages": MSG, "stream": stream})


async def breakers(client):
    return (await client.get("/healthz")).json()["breakers"]


# ---- chaos header ----

async def test_chaos_falls_back_to_other_provider(client, api_key):
    r = await chat(client, api_key, chaos="fail-provider=mock")
    assert r.status_code == 200
    assert r.headers["x-tomato-provider"] == "mock-b"
    assert r.headers["x-tomato-fallback"] == "true"


async def test_chaos_stream_falls_back(client, api_key):
    r = await chat(client, api_key, chaos="fail-provider=mock", stream=True)
    assert r.status_code == 200
    assert r.headers["x-tomato-provider"] == "mock-b"
    assert r.text.rstrip().endswith("data: [DONE]")


async def test_chaos_on_all_providers_returns_503(client, api_key):
    r = await chat(client, api_key, chaos="fail-provider=mock,mock-b")
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "all_providers_failed"
    assert "x-request-id" in r.headers


async def test_chaos_does_not_trip_breaker(client, api_key):
    for _ in range(5):
        await chat(client, api_key, chaos="fail-provider=mock")
    assert (await breakers(client))["mock"] == {"state": "closed", "recent_failures": 0, "retry_in_s": 0}


# ---- retries and fallback ----

async def test_5xx_retried_on_same_provider(client, api_key):
    p = install("mock", [500])
    r = await chat(client, api_key)
    assert r.status_code == 200
    assert r.headers["x-tomato-provider"] == "mock"
    assert p.calls == 2


async def test_5xx_twice_falls_back(client, api_key):
    p = install("mock", [502, 503])
    r = await chat(client, api_key)
    assert r.headers["x-tomato-provider"] == "mock-b"
    assert r.headers["x-tomato-attempts"] == "3"
    assert p.calls == 2


async def test_429_falls_back_without_retry(client, api_key):
    p = install("mock", [429])
    r = await chat(client, api_key)
    assert r.headers["x-tomato-provider"] == "mock-b"
    assert p.calls == 1


async def test_all_429_returns_429(client, api_key):
    install("mock", [], then=429)
    install("mock-b", [], then=429)
    r = await chat(client, api_key)
    assert r.status_code == 429
    assert r.headers["retry-after"]
    assert r.json()["error"]["type"] == "rate_limit_error"


async def test_400_is_not_retried_or_fallen_back(client, api_key):
    p = install("mock", [400])
    b = install("mock-b", [])
    r = await chat(client, api_key)
    assert r.status_code == 400
    assert p.calls == 1 and b.calls == 0


async def test_timeout_falls_back(client, api_key, monkeypatch):
    monkeypatch.setattr(app.state.settings, "upstream_timeout_s", 0.05)
    install("mock", [], then="hang")
    r = await chat(client, api_key)
    assert r.status_code == 200
    assert r.headers["x-tomato-provider"] == "mock-b"


async def test_stream_first_token_timeout_falls_back(client, api_key, monkeypatch):
    monkeypatch.setattr(app.state.settings, "first_token_timeout_s", 0.05)
    install("mock", [], then="hang")
    r = await chat(client, api_key, stream=True)
    assert r.status_code == 200
    assert r.headers["x-tomato-provider"] == "mock-b"
    chunks = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: {")]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)


async def test_pinned_model_falls_back(client, api_key):
    install("mock-b", [], then=503)
    r = await chat(client, api_key, model="mock-smart")
    assert r.status_code == 200
    assert r.headers["x-tomato-model"] == "mock-fast"


# ---- circuit breaker ----

async def test_breaker_opens_then_skips_provider(client, api_key):
    p = install("mock", [], then=500)
    await chat(client, api_key)          # 2 failures (attempt + retry)
    await chat(client, api_key)          # 3rd failure opens the breaker
    assert (await breakers(client))["mock"]["state"] == "open"
    calls = p.calls
    r = await chat(client, api_key)
    assert r.headers["x-tomato-provider"] == "mock-b"
    assert p.calls == calls              # open provider not called


async def test_breaker_half_open_probe_success_closes(client, api_key):
    now = [1000.0]
    app.state.breaker.clock = lambda: now[0]
    p = install("mock", [500, 500, 500, 500])
    await chat(client, api_key)
    await chat(client, api_key)
    assert (await breakers(client))["mock"]["state"] == "open"
    now[0] += app.state.settings.breaker_cooldown_s + 1
    assert (await breakers(client))["mock"]["state"] == "half_open"
    calls = p.calls
    r = await chat(client, api_key)      # this request is the probe, script is now 'ok'
    assert r.headers["x-tomato-provider"] == "mock"
    assert p.calls == calls + 1
    assert (await breakers(client))["mock"]["state"] == "closed"


async def test_breaker_half_open_probe_failure_reopens(client, api_key):
    now = [1000.0]
    app.state.breaker.clock = lambda: now[0]
    install("mock", [], then=500)
    await chat(client, api_key)
    await chat(client, api_key)
    now[0] += app.state.settings.breaker_cooldown_s + 1
    r = await chat(client, api_key)      # probe fails, request still served by mock-b
    assert r.headers["x-tomato-provider"] == "mock-b"
    b = await breakers(client)
    assert b["mock"]["state"] == "open" and b["mock"]["retry_in_s"] > 0


async def test_all_breakers_open_still_tries_last_resort(client, api_key):
    a = install("mock", [], then=500)
    b_ = install("mock-b", [], then=500)
    for _ in range(2):
        assert (await chat(client, api_key)).status_code == 503
    b = await breakers(client)
    assert b["mock"]["state"] == "open" and b["mock-b"]["state"] == "open"
    a.then = b_.then = "ok"              # providers recover while breakers are still open
    r = await chat(client, api_key)
    assert r.status_code == 200
    assert (await breakers(client))["mock"]["state"] == "closed"


# ---- breaker stores ----

async def _cycle(store):
    now = [0.0]
    cb = CircuitBreaker(store, threshold=2, cooldown_s=10, clock=lambda: now[0])
    st = (await cb.admit(["p"]))["p"]
    assert st.name == "closed"
    await cb.on_failure("p", st)
    await cb.on_failure("p", st)
    assert (await cb.admit(["p"]))["p"].name == "open"
    now[0] = 11
    probe = (await cb.admit(["p"]))["p"]
    assert probe.name == "half_open"
    assert (await cb.admit(["p"]))["p"].name == "open"  # only one probe at a time
    await cb.on_success("p", probe)
    assert (await cb.admit(["p"]))["p"].name == "closed"


async def test_memory_store_cycle():
    await _cycle(MemoryStore())


async def test_redis_store_cycle():
    import redis.asyncio as aioredis
    r = aioredis.from_url("redis://localhost:6379/15")
    try:
        await r.ping()
    except Exception:
        pytest.skip("redis not running")
    prefix = "test-cb-" + uuid.uuid4().hex[:8]
    try:
        await _cycle(RedisStore(r, prefix))
    finally:
        keys = await r.keys(prefix + ":*")
        if keys:
            await r.delete(*keys)
        await r.aclose()


async def test_redis_down_falls_back_to_memory():
    import redis.asyncio as aioredis
    dead = aioredis.from_url("redis://127.0.0.1:1/0", socket_connect_timeout=0.1)
    await _cycle(FailoverStore(RedisStore(dead), MemoryStore()))
    await dead.aclose()
