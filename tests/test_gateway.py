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
    response = await client.post("/api/eval/team", json={"rpm": 5, "budget_inr": 10, "blocked_topics": ["crypto"]})
    assert response.status_code == 200
    assert response.json()["api_key"].startswith("tk-")
    response = await client.post("/api/eval/team")  # body is optional
    assert response.status_code == 200
    response = await client.get("/api/eval/providers")
    assert response.json() == {"providers": ["mock", "mock-b"]}


async def test_auth_required(client):
    response = await client.post("/v1/chat/completions", json={"model": "auto", "messages": []})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"
    response = await client.post("/v1/chat/completions", headers=auth("tk-wrong"),
                                 json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == 401


async def test_non_stream_auto_routes_by_policy(client, api_key):
    response = await client.post("/v1/chat/completions", headers=auth(api_key),
                                 json={"model": "auto", "messages": [{"role": "user", "content": "hello"}]})
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"].startswith("Mock reply")
    assert body["usage"]["total_tokens"] > 0
    assert response.headers["x-tomato-model"] == "mock-fast"  # cheapest policy


async def test_pinned_model(client, api_key):
    response = await client.post("/v1/chat/completions", headers=auth(api_key),
                                 json={"model": "mock-smart", "messages": [{"role": "user", "content": "hi"}]})
    assert response.headers["x-tomato-provider"] == "mock-b"


async def test_stream(client, api_key):
    response = await client.post("/v1/chat/completions", headers=auth(api_key), json={
        "model": "auto", "stream": True, "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": "stream please"}]})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = sse_events(response.text)
    assert events[-1] == "[DONE]"
    chunks = [json.loads(event) for event in events[:-1]]
    text = "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks if chunk["choices"])
    assert "stream please" in text
    assert chunks[-1]["usage"]["total_tokens"] > 0


async def test_stream_hides_usage_chunk_unless_requested(client, api_key):
    response = await client.post("/v1/chat/completions", headers=auth(api_key), json={
        "model": "auto", "stream": True, "messages": [{"role": "user", "content": "x"}]})
    chunks = [json.loads(event) for event in sse_events(response.text)[:-1]]
    assert all(chunk["choices"] for chunk in chunks)


async def test_tool_calls_non_stream(client, api_key):
    response = await client.post("/v1/chat/completions", headers=auth(api_key), json={
        "model": "auto", "tools": TOOLS, "messages": [{"role": "user", "content": "where is my order"}]})
    choice = response.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    call = choice["message"]["tool_calls"][0]
    assert call["function"]["name"] == "get_order"
    assert "order_id" in json.loads(call["function"]["arguments"])


async def test_tool_calls_stream(client, api_key):
    response = await client.post("/v1/chat/completions", headers=auth(api_key), json={
        "model": "auto", "stream": True, "tools": TOOLS,
        "messages": [{"role": "user", "content": "where is my order"}]})
    chunks = [json.loads(event) for event in sse_events(response.text)[:-1]]
    deltas = [chunk["choices"][0]["delta"] for chunk in chunks if chunk["choices"]]
    arguments_text = "".join(tool_call["function"].get("arguments", "")
                             for delta in deltas for tool_call in delta.get("tool_calls", []))
    assert json.loads(arguments_text)["order_id"]
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


async def test_bad_request(client, api_key):
    response = await client.post("/v1/chat/completions", headers=auth(api_key), json={"model": "auto"})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


async def test_chaos_header_falls_back(client, api_key):
    response = await client.post("/v1/chat/completions", headers={**auth(api_key), "X-Tomato-Chaos": "fail-provider=mock"},
                                 json={"model": "mock-fast", "messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == 200
    assert response.headers["x-tomato-provider"] == "mock-b"
