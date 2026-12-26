from abc import ABC, abstractmethod
from typing import AsyncIterator


class ProviderError(Exception):
    def __init__(self, status: int, message: str, retryable: bool | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        # 429, 5xx and timeouts are worth retrying on another provider
        self.retryable = retryable if retryable is not None else (status in (408, 429) or status >= 500)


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
