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
    for message in body.get("messages", []):
        content = message.get("content")
        total += 4 + _tokens(content if isinstance(content, str) else json.dumps(content or ""))
    if body.get("tools"):
        total += _tokens(json.dumps(body["tools"]))
    return total


def _sample_args(schema: dict) -> dict:
    properties = (schema or {}).get("properties", {})
    sample_arguments = {}
    for name in (schema or {}).get("required", list(properties)):
        value_type = properties.get(name, {}).get("type", "string")
        sample_arguments[name] = {"integer": 1, "number": 1.0, "boolean": True, "array": [],
                                  "object": {}}.get(value_type, "ORD-1001")
    return sample_arguments


class MockProvider(Provider):
    def __init__(self, name: str, models: list[str], latency_ms: int = 0, chunk_delay_ms: int = 0):
        self.name = name
        self.models = models
        self._latency = latency_ms / 1000
        self._chunk_delay = chunk_delay_ms / 1000

    def _decide(self, body: dict) -> tuple[str | None, list[dict] | None]:
        messages = body.get("messages", [])
        tools = body.get("tools") or []
        last_message = messages[-1] if messages else {}
        # Call the first tool once, then answer after the tool result comes back
        if tools and last_message.get("role") != "tool" and body.get("tool_choice") != "none":
            function = tools[0].get("function", {})
            call = {"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                    "function": {"name": function.get("name", "tool"),
                                 "arguments": json.dumps(_sample_args(function.get("parameters", {})))}}
            return None, [call]
        if last_message.get("role") == "tool":
            return f"Mock answer using tool result: {str(last_message.get('content'))[:200]}", None
        response_format = body.get("response_format") or {}
        if response_format.get("type") == "json_schema":
            schema = (response_format.get("json_schema") or {}).get("schema") or {}
            return json.dumps(_sample_args(schema)), None
        if response_format.get("type") == "json_object":
            return json.dumps({"reply": "mock"}), None
        content = last_message.get("content")
        text = content if isinstance(content, str) else json.dumps(content)
        return f"Mock reply to: {text[:200]}", None

    async def complete(self, body: dict) -> dict:
        if self._latency:
            await asyncio.sleep(self._latency)
        content, calls = self._decide(body)
        prompt_tokens = _prompt_tokens(body)
        completion_tokens = _tokens(content or json.dumps(calls))
        message = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = calls
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body["model"],
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens},
        }

    async def stream(self, body: dict) -> AsyncIterator[dict]:
        full_response = await self.complete(body)
        base_chunk = {"id": full_response["id"], "object": "chat.completion.chunk",
                      "created": full_response["created"], "model": full_response["model"]}
        message = full_response["choices"][0]["message"]

        def chunk(delta: dict, finish_reason: str | None = None) -> dict:
            return {**base_chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}

        yield chunk({"role": "assistant", "content": ""})
        if message.get("tool_calls"):
            for index, tool_call in enumerate(message["tool_calls"]):
                yield chunk({"tool_calls": [{"index": index, "id": tool_call["id"], "type": "function",
                                             "function": {"name": tool_call["function"]["name"], "arguments": ""}}]})
                yield chunk({"tool_calls": [{"index": index,
                                             "function": {"arguments": tool_call["function"]["arguments"]}}]})
        else:
            for word in message["content"].split(" "):
                yield chunk({"content": word + " "})
                await asyncio.sleep(self._chunk_delay)
        yield chunk({}, full_response["choices"][0]["finish_reason"])
        yield {**base_chunk, "choices": [], "usage": full_response["usage"]}
