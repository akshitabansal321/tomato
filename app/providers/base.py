from abc import ABC, abstractmethod
from typing import AsyncIterator


class ProviderError(Exception):
    def __init__(self, status: int, message: str, retry_after_s: float | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.retry_after_s = retry_after_s  # from the upstream Retry-After header, on 429s

    @property
    def retryable(self) -> bool:
        """Worth retrying on the same provider: timeouts and 5xx are often transient.
        429 is not, a rate limit will not clear in a few hundred ms."""
        return self.status == 408 or self.status >= 500

    @property
    def fallback(self) -> bool:
        """Worth trying another candidate. 400/422 are the caller's fault, so they are returned as is."""
        return self.retryable or self.status in (401, 403, 404, 429)

    @property
    def provider_down(self) -> bool:
        """Signals the whole provider is unhealthy, not just one model. Counts toward the
        circuit breaker. 404 (unknown model) and 429 do not: providers rate-limit per model
        and say when to retry, so one busy model must not take its siblings offline."""
        return self.retryable or self.status in (401, 403)


class Provider(ABC):
    name: str
    models: list[str]

    @abstractmethod
    async def complete(self, body: dict) -> dict:
        """Non-streaming chat completion. Returns an OpenAI-shaped response."""

    @abstractmethod
    def stream(self, body: dict) -> AsyncIterator[dict]:
        """Yields OpenAI-shaped chunks. Errors before the first chunk raise ProviderError,
        so callers can fall back before any byte reaches the client."""
