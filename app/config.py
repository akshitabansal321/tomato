from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = ""
    gemini_api_key: str = ""
    openrouter_api_key: str = ""

    groq_models: str = "openai/gpt-oss-20b,openai/gpt-oss-120b"
    gemini_models: str = "gemini-2.5-flash-lite,gemini-2.5-flash"
    openrouter_models: str = ""

    mock_enabled: bool = True
    mock_latency_ms: int = 0

    database_url: str = "sqlite+aiosqlite:///./tomato.db"
    redis_url: str = "redis://localhost:6379/0"

    eval_hooks_enabled: bool = False
    usd_to_inr: float = 88.0
    upstream_timeout_s: float = 30.0

    # Default policy for new teams
    default_routing_policy: str = "cheapest"
    default_rpm: int = 60
    auth_cache_ttl_s: float = 30.0


@lru_cache
def get_settings() -> Settings:
    return Settings()


def split_csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]
