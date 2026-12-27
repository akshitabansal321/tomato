from functools import lru_cache

from pydantic import field_validator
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
    mock_chunk_delay_ms: int = 0         # pause between streamed chunks, to keep streams open like a real model

    database_url: str = "sqlite+aiosqlite:///./tomato.db"
    database_null_pool: bool = False      # tests only: pytest makes a new event loop per test, pooled connections can't follow
    redis_url: str = "redis://localhost:6379/0"

    eval_hooks_enabled: bool = False
    usd_to_inr: float = 88.0
    upstream_timeout_s: float = 30.0

    # Default policy for new teams
    @field_validator("database_url")
    @classmethod
    def _normalize_database_url(cls, value: str) -> str:
        return normalize_database_url(value)

    default_routing_policy: str = "cheapest"
    default_rpm: int = 60
    auth_cache_ttl_s: float = 30.0

    # Resilience (M2)
    retries_per_candidate: int = 1        # extra attempts on the same model for 5xx/timeouts
    backoff_base_ms: int = 100
    backoff_cap_ms: int = 1000
    max_attempts: int = 6                 # across all candidates
    request_deadline_s: float = 60.0      # stop trying new candidates after this
    first_token_timeout_s: float = 15.0   # streaming: time allowed to get the first chunk
    state_backend: str = "redis"          # redis | memory, for breaker and limits
    breaker_threshold: int = 3
    breaker_cooldown_s: float = 30.0
    breaker_window_s: float = 60.0
    breaker_probe_ttl_s: float = 10.0

    # Observability (M7)
    trace_stream_maxlen: int = 20000      # entries kept in the Redis trace stream (keep small on small Redis)
    trace_worker_inprocess: bool = True   # false when running `python -m app.trace_worker` separately
    trace_worker_autostart: bool = True   # tests drive the worker by hand
    admin_token: str = ""                 # protects dashboard and trace APIs when set

    # Prompt registry and evals (M6)
    prompt_cache_ttl_s: float = 5.0       # how fast other instances see a promotion
    eval_worker_inprocess: bool = True    # false when running `python -m app.evals` separately
    eval_worker_autostart: bool = True    # tests drive the worker by hand
    eval_concurrency: int = 2             # parallel eval calls; free tiers allow ~10-30 RPM
    eval_poll_s: float = 2.0
    eval_stale_after_s: float = 300.0     # a running eval with no heartbeat this long is re-claimed

    # Semantic cache (M4)
    semantic_cache_enabled: bool = True
    semantic_cache_similarity_threshold: float = 0.92   # cosine similarity required for a hit
    semantic_cache_ttl_seconds: int = 3600              # entries expire after this many seconds
    semantic_cache_max_entries_per_context: int = 500   # per team and context; oldest evicted beyond this
    semantic_cache_embedding_model: str = "gemini-embedding-001"  # run scripts.check_embeddings to verify
    semantic_cache_embedding_dimensions: int = 256
    semantic_cache_embed_timeout_s: float = 1.0
    semantic_cache_embedder: str = "auto"               # auto (gemini if a key is set, else local) | gemini | local

    # Guardrails (M5)
    pii_redaction: bool = True

    # Budgets and limits (M3)
    budget_period: str = "month"          # month | total
    completion_estimate_tokens: int = 1024  # reservation size when the request sets no max_tokens


def normalize_database_url(url: str) -> str:
    """Hosts hand out postgres:// or postgresql:// URLs. The async driver needs its own scheme."""
    for plain_scheme in ("postgres://", "postgresql://"):
        if url.startswith(plain_scheme):
            return "postgresql+asyncpg://" + url[len(plain_scheme):]
    return url


@lru_cache
def get_settings() -> Settings:
    return Settings()


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]
