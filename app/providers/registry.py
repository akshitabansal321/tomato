import httpx

from app.catalog import ModelInfo, build_model_info
from app.config import Settings, split_csv
from app.providers.base import Provider
from app.providers.mock import MockProvider
from app.providers.openai_compat import OpenAICompatProvider


class Registry:
    def __init__(self, providers: list[Provider]):
        self.providers: dict[str, Provider] = {provider.name: provider for provider in providers}
        self.models: dict[str, ModelInfo] = {}
        for provider in providers:
            for model in provider.models:
                self.models.setdefault(model, build_model_info(provider.name, model))

    def names(self) -> list[str]:
        return list(self.providers)

    def all_models(self) -> list[ModelInfo]:
        return list(self.models.values())

    def routable(self) -> list[ModelInfo]:
        """Models used for policy routing. Mocks only join when no real provider is configured."""
        real_models = [model_info for model_info in self.models.values() if not model_info.provider.startswith("mock")]
        return real_models or self.all_models()


def build_registry(settings: Settings, client: httpx.AsyncClient) -> Registry:
    providers: list[Provider] = []
    if settings.groq_api_key:
        providers.append(OpenAICompatProvider(
            "groq", "https://api.groq.com/openai/v1", settings.groq_api_key, split_csv(settings.groq_models), client))
    if settings.gemini_api_key:
        # Gemini's /models endpoint returns ids like "models/gemini-2.5-flash".
        # Strip the prefix so catalog lookups and .env values stay consistent.
        gemini_model_ids = [
            model_id.removeprefix("models/") for model_id in split_csv(settings.gemini_models)
        ]
        providers.append(OpenAICompatProvider(
            "gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
            settings.gemini_api_key, gemini_model_ids, client))
    if settings.openrouter_api_key and settings.openrouter_models:
        providers.append(OpenAICompatProvider(
            "openrouter", "https://openrouter.ai/api/v1", settings.openrouter_api_key,
            split_csv(settings.openrouter_models), client, {"X-Title": "Tomato AI Gateway"}))
    if settings.mock_enabled:
        # Two mock providers so fallback and chaos tests work with zero real keys
        providers.append(MockProvider("mock", ["mock-fast"], settings.mock_latency_ms,
                                      settings.mock_chunk_delay_ms))
        providers.append(MockProvider("mock-b", ["mock-smart"], settings.mock_latency_ms,
                                      settings.mock_chunk_delay_ms))
    return Registry(providers)
