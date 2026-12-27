import asyncio
import json
import uuid

import pytest

from app.breaker import CircuitBreaker, FailoverStore, MemoryStore, RedisStore
from app.main import app
from app.providers.base import ProviderError
from app.providers.mock import MockProvider

pytestmark = pytest.mark.asyncio
MESSAGES = [{"role": "user", "content": "hi"}]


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
    registry = app.state.registry
    provider = Scripted(name, registry.providers[name].models, script, then)
    registry.providers[name] = provider
    return provider


async def chat(client, key, chaos=None, stream=False, model="auto"):
    headers = {"Authorization": f"Bearer {key}"}
    if chaos:
        headers["X-Tomato-Chaos"] = chaos
    return await client.post("/v1/chat/completions", headers=headers,
                             json={"model": model, "messages": MESSAGES, "stream": stream})


async def breakers(client):
    return (await client.get("/healthz")).json()["breakers"]


# ---- chaos header ----

async def test_chaos_falls_back_to_other_provider(client, api_key):
    response = await chat(client, api_key, chaos="fail-provider=mock")
    assert response.status_code == 200
    assert response.headers["x-tomato-provider"] == "mock-b"
    assert response.headers["x-tomato-fallback"] == "true"


async def test_chaos_stream_falls_back(client, api_key):
    response = await chat(client, api_key, chaos="fail-provider=mock", stream=True)
    assert response.status_code == 200
    assert response.headers["x-tomato-provider"] == "mock-b"
    assert response.text.rstrip().endswith("data: [DONE]")


async def test_chaos_on_all_providers_returns_503(client, api_key):
    response = await chat(client, api_key, chaos="fail-provider=mock,mock-b")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "all_providers_failed"
    assert "x-request-id" in response.headers


async def test_chaos_does_not_trip_breaker(client, api_key):
    for _ in range(5):
        await chat(client, api_key, chaos="fail-provider=mock")
    assert (await breakers(client))["mock"] == {"state": "closed", "recent_failures": 0, "retry_in_s": 0}


# ---- retries and fallback ----

async def test_5xx_retried_on_same_provider(client, api_key):
    provider = install("mock", [500])
    response = await chat(client, api_key)
    assert response.status_code == 200
    assert response.headers["x-tomato-provider"] == "mock"
    assert provider.calls == 2


async def test_5xx_twice_falls_back(client, api_key):
    provider = install("mock", [502, 503])
    response = await chat(client, api_key)
    assert response.headers["x-tomato-provider"] == "mock-b"
    assert response.headers["x-tomato-attempts"] == "3"
    assert provider.calls == 2


async def test_429_falls_back_without_retry(client, api_key):
    provider = install("mock", [429])
    response = await chat(client, api_key)
    assert response.headers["x-tomato-provider"] == "mock-b"
    assert provider.calls == 1


async def test_all_429_returns_429(client, api_key):
    install("mock", [], then=429)
    install("mock-b", [], then=429)
    response = await chat(client, api_key)
    assert response.status_code == 429
    assert response.headers["retry-after"]
    assert response.json()["error"]["type"] == "rate_limit_error"


async def test_429s_do_not_open_the_breaker(client, api_key):
    install("mock", [], then=429)
    for _ in range(5):
        assert (await chat(client, api_key)).headers["x-tomato-provider"] == "mock-b"
    assert (await breakers(client))["mock"]["state"] == "closed"


async def test_upstream_retry_after_is_passed_to_client(client, api_key):
    class RateLimited(MockProvider):
        async def complete(self, body):
            raise ProviderError(429, "slow down", retry_after_s=12.3)

    app.state.registry.providers["mock"] = RateLimited("mock", ["mock-fast"])
    app.state.registry.providers["mock-b"] = RateLimited("mock-b", ["mock-smart"])
    response = await chat(client, api_key)
    assert response.status_code == 429 and response.headers["retry-after"] == "13"


async def test_400_is_not_retried_or_fallen_back(client, api_key):
    primary_provider = install("mock", [400])
    secondary_provider = install("mock-b", [])
    response = await chat(client, api_key)
    assert response.status_code == 400
    assert primary_provider.calls == 1 and secondary_provider.calls == 0


async def test_timeout_falls_back(client, api_key, monkeypatch):
    monkeypatch.setattr(app.state.settings, "upstream_timeout_s", 0.05)
    install("mock", [], then="hang")
    response = await chat(client, api_key)
    assert response.status_code == 200
    assert response.headers["x-tomato-provider"] == "mock-b"


async def test_stream_first_token_timeout_falls_back(client, api_key, monkeypatch):
    monkeypatch.setattr(app.state.settings, "first_token_timeout_s", 0.05)
    install("mock", [], then="hang")
    response = await chat(client, api_key, stream=True)
    assert response.status_code == 200
    assert response.headers["x-tomato-provider"] == "mock-b"
    chunks = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
    assert "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks)


async def test_pinned_model_falls_back(client, api_key):
    install("mock-b", [], then=503)
    response = await chat(client, api_key, model="mock-smart")
    assert response.status_code == 200
    assert response.headers["x-tomato-model"] == "mock-fast"


# ---- circuit breaker ----

async def test_breaker_opens_then_skips_provider(client, api_key):
    provider = install("mock", [], then=500)
    await chat(client, api_key)          # 2 failures (attempt + retry)
    await chat(client, api_key)          # 3rd failure opens the breaker
    assert (await breakers(client))["mock"]["state"] == "open"
    calls_before = provider.calls
    response = await chat(client, api_key)
    assert response.headers["x-tomato-provider"] == "mock-b"
    assert provider.calls == calls_before  # open provider not called


async def test_breaker_half_open_probe_success_closes(client, api_key):
    now = [1000.0]
    app.state.breaker.clock = lambda: now[0]
    provider = install("mock", [500, 500, 500, 500])
    await chat(client, api_key)
    await chat(client, api_key)
    assert (await breakers(client))["mock"]["state"] == "open"
    now[0] += app.state.settings.breaker_cooldown_s + 1
    assert (await breakers(client))["mock"]["state"] == "half_open"
    calls_before = provider.calls
    response = await chat(client, api_key)      # this request is the probe, script is now 'ok'
    assert response.headers["x-tomato-provider"] == "mock"
    assert provider.calls == calls_before + 1
    assert (await breakers(client))["mock"]["state"] == "closed"


async def test_breaker_half_open_probe_failure_reopens(client, api_key):
    now = [1000.0]
    app.state.breaker.clock = lambda: now[0]
    install("mock", [], then=500)
    await chat(client, api_key)
    await chat(client, api_key)
    now[0] += app.state.settings.breaker_cooldown_s + 1
    response = await chat(client, api_key)      # probe fails, request still served by mock-b
    assert response.headers["x-tomato-provider"] == "mock-b"
    breaker_states = await breakers(client)
    assert breaker_states["mock"]["state"] == "open" and breaker_states["mock"]["retry_in_s"] > 0


async def test_all_breakers_open_still_tries_last_resort(client, api_key):
    primary_provider = install("mock", [], then=500)
    secondary_provider = install("mock-b", [], then=500)
    for _ in range(2):
        assert (await chat(client, api_key)).status_code == 503
    breaker_states = await breakers(client)
    assert breaker_states["mock"]["state"] == "open" and breaker_states["mock-b"]["state"] == "open"
    primary_provider.then = secondary_provider.then = "ok"  # providers recover while breakers are still open
    response = await chat(client, api_key)
    assert response.status_code == 200
    assert (await breakers(client))["mock"]["state"] == "closed"


# ---- breaker stores ----

async def _cycle(store):
    now = [0.0]
    breaker = CircuitBreaker(store, threshold=2, cooldown_s=10, clock=lambda: now[0])
    state = (await breaker.admit(["p"]))["p"]
    assert state.name == "closed"
    await breaker.on_failure("p", state)
    await breaker.on_failure("p", state)
    assert (await breaker.admit(["p"]))["p"].name == "open"
    now[0] = 11
    probe = (await breaker.admit(["p"]))["p"]
    assert probe.name == "half_open"
    assert (await breaker.admit(["p"]))["p"].name == "open"  # only one probe at a time
    await breaker.on_success("p", probe)
    assert (await breaker.admit(["p"]))["p"].name == "closed"


async def test_memory_store_cycle():
    await _cycle(MemoryStore())


async def test_redis_store_cycle():
    import redis.asyncio as aioredis
    redis_client = aioredis.from_url("redis://localhost:6379/15")
    try:
        await redis_client.ping()
    except Exception:
        pytest.skip("redis not running")
    prefix = "test-cb-" + uuid.uuid4().hex[:8]
    try:
        await _cycle(RedisStore(redis_client, prefix))
    finally:
        keys = await redis_client.keys(prefix + ":*")
        if keys:
            await redis_client.delete(*keys)
        await redis_client.aclose()


async def test_redis_down_falls_back_to_memory():
    import redis.asyncio as aioredis
    dead = aioredis.from_url("redis://127.0.0.1:1/0", socket_connect_timeout=0.1)
    await _cycle(FailoverStore(RedisStore(dead), MemoryStore()))
    await dead.aclose()
