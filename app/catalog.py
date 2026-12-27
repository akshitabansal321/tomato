"""Model metadata used for routing and cost. Prices are list prices in USD per 1M tokens.

Free-tier calls are still charged at list price so team spend shows what traffic would cost.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelInfo:
    provider: str
    model: str
    usd_in: float     # per 1M prompt tokens
    usd_out: float    # per 1M completion tokens
    quality: int      # 1-10, higher is better
    speed: int        # 1-10, higher is faster

    def cost_inr(self, prompt_tokens: int, completion_tokens: int, usd_to_inr: float) -> float:
        cost_usd = (prompt_tokens * self.usd_in + completion_tokens * self.usd_out) / 1_000_000
        return cost_usd * usd_to_inr


# Keyed by model id. Unknown ids configured via env get DEFAULT_META.
KNOWN: dict[str, tuple[float, float, int, int]] = {
    "openai/gpt-oss-20b": (0.075, 0.30, 6, 10),
    "openai/gpt-oss-120b": (0.15, 0.60, 8, 8),
    "qwen/qwen3-32b": (0.29, 0.59, 7, 8),
    "gemini-2.5-flash-lite": (0.10, 0.40, 6, 8),
    "gemini-2.5-flash": (0.30, 2.50, 8, 6),
    "gemini-3.5-flash-lite": (0.10, 0.40, 6, 8),
    "gemini-3.5-flash": (0.30, 2.50, 8, 6),
    "mock-fast": (0.05, 0.10, 3, 10),
    "mock-smart": (1.00, 4.00, 9, 4),
}
DEFAULT_META = (0.50, 1.50, 5, 5)


def build_model_info(provider: str, model: str) -> ModelInfo:
    usd_in, usd_out, quality, speed = KNOWN.get(model, DEFAULT_META)
    return ModelInfo(provider, model, usd_in, usd_out, quality, speed)


POLICIES = ("cheapest", "fastest", "best_quality")


def rank(models: list[ModelInfo], policy: str) -> list[ModelInfo]:
    """Orders candidates by policy. Ties keep config order."""
    if policy == "fastest":
        sort_key = lambda model: -model.speed
    elif policy == "best_quality":
        sort_key = lambda model: -model.quality
    else:
        sort_key = lambda model: model.usd_in + model.usd_out
    return sorted(models, key=sort_key)
