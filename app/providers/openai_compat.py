"""Adapter for providers that speak the OpenAI chat API (Groq, Gemini, OpenRouter)."""
import json
from typing import AsyncIterator

import httpx

from app.providers.base import Provider, ProviderError

# Fields some providers reject. Dropped before sending.
_DROP = {
    "gemini": {"user", "logit_bias", "presence_penalty", "frequency_penalty", "service_tier"},
    "groq": {"logit_bias", "service_tier"},
}


class OpenAICompatProvider(Provider):
    def __init__(self, name: str, base_url: str, api_key: str, models: list[str],
                 client: httpx.AsyncClient, extra_headers: dict | None = None):
        self.name = name
        self.models = models
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}", **(extra_headers or {})}
        self._client = client

    def _prepare(self, body: dict) -> dict:
        dropped_fields = _DROP.get(self.name, set())
        return {field: value for field, value in body.items() if field not in dropped_fields}

    @staticmethod
    def _error(status_code: int, text: str, headers=None) -> ProviderError:
        try:
            message = json.loads(text).get("error", {}).get("message") or text
        except (ValueError, AttributeError):
            message = text
        retry_after_s = None
        try:
            retry_after_s = float((headers or {}).get("retry-after"))
        except (TypeError, ValueError):
            pass
        return ProviderError(status_code, str(message)[:500], retry_after_s)

    async def complete(self, body: dict) -> dict:
        try:
            response = await self._client.post(self._url, json=self._prepare(body), headers=self._headers)
        except httpx.TimeoutException as error:
            raise ProviderError(504, f"{self.name} timed out") from error
        except httpx.HTTPError as error:
            raise ProviderError(502, f"{self.name} connection error: {error}") from error
        if response.status_code >= 400:
            raise self._error(response.status_code, response.text, response.headers)
        return response.json()

    async def stream(self, body: dict) -> AsyncIterator[dict]:
        payload = self._prepare({**body, "stream": True,
                                 "stream_options": {"include_usage": True}})
        try:
            async with self._client.stream("POST", self._url, json=payload, headers=self._headers) as response:
                if response.status_code >= 400:
                    raise self._error(response.status_code, (await response.aread()).decode(errors="replace"),
                                      response.headers)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    chunk = json.loads(data)
                    # Groq puts final usage under x_groq
                    if not chunk.get("usage") and (chunk.get("x_groq") or {}).get("usage"):
                        chunk["usage"] = chunk["x_groq"]["usage"]
                    yield chunk
        except httpx.TimeoutException as error:
            raise ProviderError(504, f"{self.name} timed out") from error
        except httpx.HTTPError as error:
            raise ProviderError(502, f"{self.name} connection error: {error}") from error
