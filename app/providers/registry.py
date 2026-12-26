import httpx

from app.catalog import ModelInfo, build_model_info
from app.config import Settings, split_csv
from app.providers.base import Provider
from app.providers.mock import MockProvider
from app.providers.openai_compat import OpenAICompatProvider


class Registry:
    def __init__(self, providers: list[Provider]):
        self.providers: dict[str, Provider] = {p.name: p for p in providers}
        self.models: dict[str, ModelInfo] = {}
        for p in providers:
            for m in p.models:
                self.models.setdefault(m, build_model_info(p.name, m))

    def names(self) -> list[str]:
        return list(self.providers)

    def all_models(self) -> list[ModelInfo]:
        return list(self.models.values())

    def routable(self) -> list[ModelInfo]:
        """Models used for policy routing. Mocks only join when no real provider is configured."""
        real = [m for m in self.models.values() if not m.provider.startswith("mock")]
        return real or self.all_models()


def build_registry(s: Settings, client: httpx.AsyncClient) -> Registry:
    providers: list[Provider] = []
    if s.groq_api_key:
        providers.append(OpenAICompatProvider(
            "groq", "https://api.groq.com/openai/v1", s.groq_api_key, split_csv(s.groq_models), client))
    if s.gemini_api_key:
        providers.append(OpenAICompatProvider(
            "gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
            s.gemini_api_key, split_csv(s.gemini_models), client))
    if s.openrouter_api_key and s.openrouter_models:
        providers.append(OpenAICompatProvider(
            "openrouter", "https://openrouter.ai/api/v1", s.openrouter_api_key,
            split_csv(s.openrouter_models), client, {"X-Title": "Tomato AI Gateway"}))
    if s.mock_enabled:
        # Two mock providers so fallback and chaos tests work with zero real keys
        providers.append(MockProvider("mock", ["mock-fast"], s.mock_latency_ms))
        providers.append(MockProvider("mock-b", ["mock-smart"], s.mock_latency_ms))
    return Registry(providers)
