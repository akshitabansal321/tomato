"""Deterministic offline provider. Supports streaming and tool calls so tests cost nothing."""
import asyncio
import json
import time
import uuid
from typing import AsyncIterator

from app.providers.base import Provider


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _prompt_tokens(body: dict) -> int:
    total = 0
    for m in body.get("messages", []):
        c = m.get("content")
        total += 4 + _tokens(c if isinstance(c, str) else json.dumps(c or ""))
    if body.get("tools"):
        total += _tokens(json.dumps(body["tools"]))
    return total


def _sample_args(schema: dict) -> dict:
    props = (schema or {}).get("properties", {})
    out = {}
    for name in (schema or {}).get("required", list(props)):
        t = props.get(name, {}).get("type", "string")
        out[name] = {"integer": 1, "number": 1.0, "boolean": True, "array": [], "object": {}}.get(t, "ORD-1001")
    return out


class MockProvider(Provider):
    def __init__(self, name: str, models: list[str], latency_ms: int = 0):
        self.name = name
        self.models = models
        self._latency = latency_ms / 1000

    def _decide(self, body: dict) -> tuple[str | None, list[dict] | None]:
        msgs = body.get("messages", [])
        tools = body.get("tools") or []
        last = msgs[-1] if msgs else {}
        # Call the first tool once, then answer after the tool result comes back
        if tools and last.get("role") != "tool" and body.get("tool_choice") != "none":
            fn = tools[0].get("function", {})
            call = {"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                    "function": {"name": fn.get("name", "tool"),
                                 "arguments": json.dumps(_sample_args(fn.get("parameters", {})))}}
            return None, [call]
        if last.get("role") == "tool":
            return f"Mock answer using tool result: {str(last.get('content'))[:200]}", None
        rf = body.get("response_format") or {}
        if rf.get("type") == "json_schema":
            schema = (rf.get("json_schema") or {}).get("schema") or {}
            return json.dumps(_sample_args(schema)), None
        if rf.get("type") == "json_object":
            return json.dumps({"reply": "mock"}), None
        content = last.get("content")
        text = content if isinstance(content, str) else json.dumps(content)
        return f"Mock reply to: {text[:200]}", None

    async def complete(self, body: dict) -> dict:
        if self._latency:
            await asyncio.sleep(self._latency)
        content, calls = self._decide(body)
        pt = _prompt_tokens(body)
        ct = _tokens(content or json.dumps(calls))
        msg = {"role": "assistant", "content": content}
        if calls:
            msg["tool_calls"] = calls
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body["model"],
            "choices": [{"index": 0, "message": msg,
                         "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
        }

    async def stream(self, body: dict) -> AsyncIterator[dict]:
        full = await self.complete(body)
        base = {"id": full["id"], "object": "chat.completion.chunk",
                "created": full["created"], "model": full["model"]}
        msg = full["choices"][0]["message"]

        def chunk(delta: dict, finish: str | None = None) -> dict:
            return {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        yield chunk({"role": "assistant", "content": ""})
        if msg.get("tool_calls"):
            for i, c in enumerate(msg["tool_calls"]):
                yield chunk({"tool_calls": [{"index": i, "id": c["id"], "type": "function",
                                             "function": {"name": c["function"]["name"], "arguments": ""}}]})
                yield chunk({"tool_calls": [{"index": i, "function": {"arguments": c["function"]["arguments"]}}]})
        else:
            for word in msg["content"].split(" "):
                yield chunk({"content": word + " "})
                await asyncio.sleep(0)
        yield chunk({}, full["choices"][0]["finish_reason"])
        yield {**base, "choices": [], "usage": full["usage"]}
