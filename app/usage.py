"""Token estimates (for reservations) and usage extraction (for real accounting)."""
import json
from dataclasses import dataclass


def _chars(value) -> int:
    return len(value) if isinstance(value, str) else len(json.dumps(value or ""))


def estimate_prompt_tokens(body: dict) -> int:
    """~4 chars per token plus per-message overhead. Only used to size reservations."""
    total = sum(4 + _chars(message.get("content")) // 4 for message in body.get("messages", []))
    if body.get("tools"):
        total += _chars(body["tools"]) // 4
    return max(1, total)


def requested_completion_tokens(body: dict, default: int) -> int:
    for field in ("max_completion_tokens", "max_tokens"):
        value = body.get(field)
        if isinstance(value, int) and value > 0:
            return value
    return default


@dataclass
class Usage:
    prompt_tokens: int
    completion_tokens: int
    source: str  # provider | estimated

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def from_provider(usage: dict | None) -> Usage | None:
    """Uses the provider's own counts so accounting matches their bill."""
    if not usage:
        return None
    prompt_tokens, completion_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if prompt_tokens is None and completion_tokens is None:
        return None
    return Usage(int(prompt_tokens or 0), int(completion_tokens or 0), "provider")
