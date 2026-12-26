import json

import pytest

pytestmark = pytest.mark.asyncio

TOOLS = [{"type": "function", "function": {
    "name": "get_order", "description": "Look up an order",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                   "required": ["order_id"]}}}]


def auth(key):
    return {"Authorization": f"Bearer {key}"}


def sse_events(text: str) -> list:
    return [line[6:] for line in text.splitlines() if line.startswith("data: ")]


async def test_eval_team_and_providers(client):
    r = await client.post("/api/eval/team", json={"rpm": 5, "budget_inr": 10, "blocked_topics": ["crypto"]})
    assert r.status_code == 200
    assert r.json()["api_key"].startswith("tk-")
    r = await client.post("/api/eval/team")  # body is optional
    assert r.status_code == 200
    r = await client.get("/api/eval/providers")
    assert r.json() == {"providers": ["mock", "mock-b"]}


async def test_auth_required(client):
    r = await client.post("/v1/chat/completions", json={"model": "auto", "messages": []})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"
    r = await client.post("/v1/chat/completions", headers=auth("tk-wrong"),
                          json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 401


async def test_non_stream_auto_routes_by_policy(client, api_key):
    r = await client.post("/v1/chat/completions", headers=auth(api_key),
                          json={"model": "auto", "messages": [{"role": "user", "content": "hello"}]})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"].startswith("Mock reply")
    assert body["usage"]["total_tokens"] > 0
    assert r.headers["x-tomato-model"] == "mock-fast"  # cheapest policy


async def test_pinned_model(client, api_key):
    r = await client.post("/v1/chat/completions", headers=auth(api_key),
                          json={"model": "mock-smart", "messages": [{"role": "user", "content": "hi"}]})
    assert r.headers["x-tomato-provider"] == "mock-b"


async def test_stream(client, api_key):
    r = await client.post("/v1/chat/completions", headers=auth(api_key), json={
        "model": "auto", "stream": True, "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": "stream please"}]})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = sse_events(r.text)
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert "stream please" in text
    assert chunks[-1]["usage"]["total_tokens"] > 0


async def test_stream_hides_usage_chunk_unless_requested(client, api_key):
    r = await client.post("/v1/chat/completions", headers=auth(api_key), json={
        "model": "auto", "stream": True, "messages": [{"role": "user", "content": "x"}]})
    chunks = [json.loads(e) for e in sse_events(r.text)[:-1]]
    assert all(c["choices"] for c in chunks)


async def test_tool_calls_non_stream(client, api_key):
    r = await client.post("/v1/chat/completions", headers=auth(api_key), json={
        "model": "auto", "tools": TOOLS, "messages": [{"role": "user", "content": "where is my order"}]})
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    call = choice["message"]["tool_calls"][0]
    assert call["function"]["name"] == "get_order"
    assert "order_id" in json.loads(call["function"]["arguments"])


async def test_tool_calls_stream(client, api_key):
    r = await client.post("/v1/chat/completions", headers=auth(api_key), json={
        "model": "auto", "stream": True, "tools": TOOLS,
        "messages": [{"role": "user", "content": "where is my order"}]})
    chunks = [json.loads(e) for e in sse_events(r.text)[:-1]]
    deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
    args = "".join(tc["function"].get("arguments", "") for d in deltas for tc in d.get("tool_calls", []))
    assert json.loads(args)["order_id"]
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


async def test_bad_request(client, api_key):
    r = await client.post("/v1/chat/completions", headers=auth(api_key), json={"model": "auto"})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"


async def test_chaos_header_fails_provider(client, api_key):
    # M1 has no fallback yet, so a forced failure surfaces as 502. M2 turns this into a success.
    r = await client.post("/v1/chat/completions", headers={**auth(api_key), "X-Tomato-Chaos": "fail-provider=mock"},
                          json={"model": "mock-fast", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 502
