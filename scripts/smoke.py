"""End-to-end check using the official OpenAI SDK against a running gateway.

Usage: python -m scripts.smoke [base_url]
"""
import sys

import httpx
from openai import OpenAI

base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
key = httpx.post(f"{base}/api/eval/team", json={}).json()["api_key"]
print("providers:", httpx.get(f"{base}/api/eval/providers").json())

client = OpenAI(base_url=f"{base}/v1", api_key=key)

r = client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "Say hi in 5 words"}])
print("non-stream:", r.model, "|", r.choices[0].message.content, "|", r.usage)

print("stream: ", end="")
for chunk in client.chat.completions.create(model="auto", stream=True,
                                            stream_options={"include_usage": True},
                                            messages=[{"role": "user", "content": "Count 1 to 5"}]):
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
    if chunk.usage:
        print("\n  usage:", chunk.usage)

tools = [{"type": "function", "function": {
    "name": "get_order", "description": "Get an order by id",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}}]
r = client.chat.completions.create(model="auto", tools=tools,
                                   messages=[{"role": "user", "content": "What is the status of order ORD-42?"}])
print("tool call:", r.choices[0].finish_reason, r.choices[0].message.tool_calls)
