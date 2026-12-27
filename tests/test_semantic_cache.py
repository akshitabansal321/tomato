import json
import uuid

import httpx
import numpy as np
import pytest

from app.main import app
from app.providers.mock import MockProvider
from app.semantic_cache import (HashingEmbedder, MemoryCacheStore, OpenAICompatEmbedder, RedisCacheStore,
                                SemanticCache, build_context_key, guard_signature, is_cache_eligible,
                                is_storable)
from app.tasks import drain

QUESTION = "What is the refund policy for cold food?"


@pytest.fixture(autouse=True)
def cache_on(client):
    """The suite runs with the cache off; this module installs an in-memory one."""
    app.state.semantic_cache = SemanticCache(MemoryCacheStore(), HashingEmbedder(), 0.92, 3600, 500)


class Counting(MockProvider):
    """Counts upstream calls and can return a custom finish_reason."""

    def __init__(self, name, models, finish_reason="stop"):
        super().__init__(name, models)
        self.calls = 0
        self.finish_reason = finish_reason

    async def complete(self, body):
        self.calls += 1
        response = await super().complete(body)
        response["choices"][0]["finish_reason"] = self.finish_reason
        return response


def install_counting(finish_reason="stop") -> Counting:
    registry = app.state.registry
    provider = Counting("mock", registry.providers["mock"].models, finish_reason)
    registry.providers["mock"] = provider
    return provider


def auth(api_key):
    return {"Authorization": f"Bearer {api_key}"}


async def new_key(client, **team_settings):
    return (await client.post("/api/eval/team", json=team_settings)).json()["api_key"]


async def ask(client, api_key, question=QUESTION, headers=None, **extra):
    response = await client.post("/v1/chat/completions", headers={**auth(api_key), **(headers or {})},
                                 json={"model": "auto", "messages": [{"role": "user", "content": question}], **extra})
    await drain()  # the answer is stored in the background
    return response


# ---------- through the gateway ----------

@pytest.mark.asyncio
async def test_second_identical_question_is_a_hit_and_costs_nothing(client):
    provider = install_counting()
    api_key = await new_key(client)
    first = await ask(client, api_key)
    assert first.headers["x-tomato-cache"] == "miss"
    second = await ask(client, api_key)
    assert second.headers["x-tomato-cache"] == "hit" and second.headers["x-tomato-cost-inr"] == "0"
    assert float(second.headers["x-tomato-cache-similarity"]) > 0.99
    assert second.json()["choices"] == first.json()["choices"]
    assert provider.calls == 1
    usage = (await client.get("/v1/usage", headers=auth(api_key))).json()
    assert usage["tokens"] == first.json()["usage"]["total_tokens"]  # the hit added nothing


@pytest.mark.asyncio
async def test_reworded_question_with_same_words_hits(client):
    provider = install_counting()
    api_key = await new_key(client)
    await ask(client, api_key, "What is the refund policy for cold food?")
    response = await ask(client, api_key, "what is the REFUND policy for cold food")
    assert response.headers["x-tomato-cache"] == "hit" and provider.calls == 1


@pytest.mark.asyncio
async def test_teams_never_share_cached_answers(client):
    provider = install_counting()
    team_a, team_b = await new_key(client), await new_key(client)
    await ask(client, team_a)
    assert (await ask(client, team_a)).headers["x-tomato-cache"] == "hit"
    response = await ask(client, team_b)
    assert response.headers["x-tomato-cache"] == "miss"
    assert provider.calls == 2


@pytest.mark.asyncio
async def test_different_numbers_or_names_do_not_hit(client):
    provider = install_counting()
    api_key = await new_key(client)
    await ask(client, api_key, "Where is my order ORD-1001 right now please?")
    response = await ask(client, api_key, "Where is my order ORD-1002 right now please?")
    assert response.headers["x-tomato-cache"] == "miss"
    assert provider.calls == 2


@pytest.mark.asyncio
async def test_different_context_never_hits(client):
    provider = install_counting()
    api_key = await new_key(client)
    await ask(client, api_key)
    schema = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}
    assert (await ask(client, api_key, response_format=schema)).headers["x-tomato-cache"] == "miss"
    assert (await ask(client, api_key, max_tokens=50)).headers["x-tomato-cache"] == "miss"
    earlier_turn = [{"role": "user", "content": "I ordered pizza"}, {"role": "assistant", "content": "ok"}]
    response = await client.post("/v1/chat/completions", headers=auth(api_key), json={
        "model": "auto", "messages": earlier_turn + [{"role": "user", "content": QUESTION}]})
    assert response.headers["x-tomato-cache"] == "miss"
    assert provider.calls == 4


@pytest.mark.asyncio
async def test_promoting_a_prompt_version_does_not_serve_old_answers(client):
    provider = install_counting()
    api_key = await new_key(client)
    for system_text in ("Be brief (v1).", "Be detailed (v2)."):
        await client.post("/api/prompts/helper/versions", headers=auth(api_key),
                          json={"messages": [{"role": "system", "content": system_text}]})
    reference = {"name": "helper"}
    await ask(client, api_key, prompt=reference)
    assert (await ask(client, api_key, prompt=reference)).headers["x-tomato-cache"] == "hit"
    await client.post("/api/prompts/helper/promote", headers=auth(api_key), json={"version": 2})
    response = await ask(client, api_key, prompt=reference)
    assert response.headers["x-tomato-cache"] == "miss" and response.headers["x-tomato-prompt"] == "helper@2"
    assert provider.calls == 2


@pytest.mark.asyncio
async def test_ineligible_requests_bypass_the_cache(client):
    provider = install_counting()
    api_key = await new_key(client)
    await ask(client, api_key, temperature=0.9)
    assert (await ask(client, api_key, temperature=0.9)).headers.get("x-tomato-cache") is None
    tool = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]
    await ask(client, api_key, tools=tool)
    assert (await ask(client, api_key, tools=tool)).headers.get("x-tomato-cache") is None
    await ask(client, api_key, headers={"X-Tomato-Cache": "off"})
    assert (await ask(client, api_key, headers={"X-Tomato-Cache": "off"})).headers.get("x-tomato-cache") is None
    await ask(client, api_key, headers={"X-Tomato-Chaos": "fail-provider=mock-b"})
    assert provider.calls == 7  # 2 hot + 2 tools + 2 cache-off + 1 chaos, none served from cache


@pytest.mark.asyncio
async def test_truncated_answers_are_not_cached(client):
    provider = install_counting(finish_reason="length")
    api_key = await new_key(client)
    await ask(client, api_key)
    assert (await ask(client, api_key)).headers["x-tomato-cache"] == "miss"
    assert provider.calls == 2


@pytest.mark.asyncio
async def test_cache_hits_still_count_toward_rpm_and_budget(client):
    install_counting()
    limited_key = await new_key(client, rpm=2)
    await ask(client, limited_key)
    assert (await ask(client, limited_key)).headers["x-tomato-cache"] == "hit"
    assert (await ask(client, limited_key)).status_code == 429  # identical prompts cannot dodge the limit
    broke_key = await new_key(client, budget_inr=0.00001)
    await ask(client, broke_key)
    await ask(client, broke_key)
    assert (await ask(client, broke_key)).json()["error"]["code"] == "budget_exceeded"


@pytest.mark.asyncio
async def test_stream_hit_is_replayed_as_sse(client):
    install_counting()
    api_key = await new_key(client)
    await ask(client, api_key)
    response = await ask(client, api_key, stream=True)
    assert response.headers["x-tomato-cache"] == "hit"
    assert response.headers["content-type"].startswith("text/event-stream")
    chunks = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
    assert "".join(chunk["choices"][0]["delta"].get("content") or "" for chunk in chunks if chunk["choices"])
    assert response.text.rstrip().endswith("[DONE]")


@pytest.mark.asyncio
async def test_ttl_expiry(client):
    provider = install_counting()
    api_key = await new_key(client)
    fake_now = [1000.0]
    app.state.semantic_cache.clock = lambda: fake_now[0]
    await ask(client, api_key)
    assert (await ask(client, api_key)).headers["x-tomato-cache"] == "hit"
    fake_now[0] += app.state.semantic_cache.ttl_seconds + 1
    assert (await ask(client, api_key)).headers["x-tomato-cache"] == "miss"
    assert provider.calls == 2


@pytest.mark.asyncio
async def test_embedding_failure_is_a_miss_not_an_error(client):
    provider = install_counting()
    api_key = await new_key(client)

    class Broken:
        name = "broken"

        async def embed(self, text):
            return None

    app.state.semantic_cache.embedder = Broken()
    for _ in range(2):
        response = await ask(client, api_key)
        assert response.status_code == 200
    assert provider.calls == 2


@pytest.mark.asyncio
async def test_hit_rate_in_metrics_and_traces(client):
    install_counting()
    api_key = await new_key(client)
    team = (await client.get("/v1/usage", headers=auth(api_key))).json()["team"]
    for _ in range(4):
        await ask(client, api_key)  # 1 miss then 3 hits
    while await app.state.trace_worker.run_once():
        pass
    metrics = (await client.get("/api/metrics", params={"window": "15m", "team": team})).json()
    assert metrics["cache_hit_rate"] == 0.75
    traces = (await client.get("/api/traces", params={"team": team})).json()["data"]
    assert sorted(trace["cache_hit"] for trace in traces) == [False, True, True, True]
    assert {trace["cost_inr"] for trace in traces if trace["cache_hit"]} == {0.0}


# ---------- units ----------

def test_guard_signature():
    assert guard_signature("Where is ORD-1001?") != guard_signature("Where is ORD-1002?")
    assert guard_signature("Can I cancel my order") != guard_signature("I cannot cancel my order")
    assert guard_signature("weather in Delhi today") != guard_signature("weather in Mumbai today")
    assert guard_signature("What is the policy") == guard_signature("what is the POLICY")


def test_eligibility_and_storability():
    plain = {"messages": [{"role": "user", "content": "hi"}]}
    assert is_cache_eligible(plain) and is_cache_eligible({**plain, "temperature": 0})
    assert not is_cache_eligible({**plain, "temperature": 0.8})
    assert not is_cache_eligible({**plain, "n": 2})
    assert not is_cache_eligible({"messages": [{"role": "assistant", "content": "hi"}]})
    assert not is_cache_eligible({"messages": [{"role": "tool", "content": "x"}, {"role": "user", "content": "hi"}]})
    good = {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}
    assert is_storable(good)
    assert not is_storable({"choices": [{"finish_reason": "length", "message": {"content": "ok"}}]})
    assert not is_storable({"choices": [{"finish_reason": "stop", "message": {"content": "", "tool_calls": [{}]}}]})


def test_context_key_changes_with_anything_that_changes_the_answer():
    base = {"model": "auto", "messages": [{"role": "user", "content": "q"}]}
    key = build_context_key("team", base, None)
    assert key == build_context_key("team", {**base, "stream": True}, None)  # streaming does not change the answer
    assert key != build_context_key("other", base, None)
    assert key != build_context_key("team", {**base, "temperature": 0}, None)
    assert key != build_context_key("team", base, "p@2")
    assert key != build_context_key("team", {**base, "messages": [{"role": "system", "content": "s"}] + base["messages"]}, None)


class SameVectorEmbedder:
    """Everything is 'identical', so only the guard and the store decide."""
    name = "same"

    async def embed(self, text):
        return np.ones(4, dtype=np.float32) / 2


@pytest.mark.asyncio
async def test_guard_blocks_high_similarity_wrong_answers():
    cache = SemanticCache(MemoryCacheStore(), SameVectorEmbedder(), 0.9, 60, 10)
    embedding = await cache.embed("x")
    await cache.store_answer("team", "ctx", "Where is ORD-1001?", embedding, {"answer": "for 1001"})
    assert await cache.lookup("team", "ctx", "Where is ORD-1001?", embedding) is not None
    assert await cache.lookup("team", "ctx", "Where is ORD-1002?", embedding) is None
    assert await cache.lookup("other-team", "ctx", "Where is ORD-1001?", embedding) is None
    assert await cache.lookup("team", "other-ctx", "Where is ORD-1001?", embedding) is None


@pytest.mark.asyncio
async def test_max_entries_evicts_the_oldest():
    fake_now = [100.0]
    cache = SemanticCache(MemoryCacheStore(), HashingEmbedder(), 0.99, 600, 2, clock=lambda: fake_now[0])
    for text in ("alpha beta gamma", "delta epsilon zeta", "eta theta iota"):
        fake_now[0] += 1
        await cache.store_answer("team", "ctx", text, await cache.embed(text), {"answer": text})
    assert await cache.lookup("team", "ctx", "alpha beta gamma", await cache.embed("alpha beta gamma")) is None
    assert await cache.lookup("team", "ctx", "eta theta iota", await cache.embed("eta theta iota")) is not None


@pytest.mark.asyncio
async def test_hashing_embedder_orders_similarity_sensibly():
    embedder = HashingEmbedder()
    base = await embedder.embed("what is the refund policy for cold food")
    close = await embedder.embed("what is the refund policy for cold food please")
    far = await embedder.embed("how do i reset my password")
    assert float(base @ close) > 0.8 > float(base @ far)
    assert await embedder.embed("") is None


@pytest.mark.asyncio
async def test_remote_embedder_sends_auth_and_pauses_after_a_failure():
    requests_seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request)
        if request.headers.get("authorization") != "Bearer good-key":
            return httpx.Response(401, json={"error": "bad key"})
        return httpx.Response(200, json={"data": [{"embedding": [3.0, 4.0]}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        working = OpenAICompatEmbedder(http_client, "https://example.test/v1", "good-key", "m", 2)
        vector = await working.embed("hello")
        assert vector.tolist() == pytest.approx([0.6, 0.8])  # normalized
        assert requests_seen[0].url.path == "/v1/embeddings"
        assert json.loads(requests_seen[0].content) == {"model": "m", "input": "hello", "dimensions": 2}

        broken = OpenAICompatEmbedder(http_client, "https://example.test/v1", "wrong-key", "m", 2)
        assert await broken.embed("hello") is None
        calls_before = len(requests_seen)
        assert await broken.embed("hello") is None
        assert len(requests_seen) == calls_before  # cooling down: no extra request, no extra latency


@pytest.mark.asyncio
async def test_redis_store_matches_memory_store():
    import redis.asyncio as aioredis
    redis_client = aioredis.from_url("redis://localhost:6379/15")
    try:
        await redis_client.ping()
    except Exception:
        await redis_client.aclose()
        pytest.skip("redis not running")
    prefix = f"test-scache-{uuid.uuid4().hex[:8]}"
    try:
        for store in (RedisCacheStore(redis_client, prefix), MemoryCacheStore()):
            cache = SemanticCache(store, HashingEmbedder(), 0.95, 600, 5)
            text = "what is the refund policy for cold food"
            embedding = await cache.embed(text)
            await cache.store_answer("team-a", "ctx", text, embedding, {"answer": "a"})
            hit = await cache.lookup("team-a", "ctx", text, embedding)
            assert hit is not None and hit.completion == {"answer": "a"}
            assert await cache.lookup("team-b", "ctx", text, embedding) is None
            assert await cache.lookup("team-a", "ctx2", text, embedding) is None
    finally:
        keys = await redis_client.keys(prefix + "*")
        if keys:
            await redis_client.delete(*keys)
        await redis_client.aclose()
