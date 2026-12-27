from app.catalog import ModelInfo, rank
from app.providers.registry import Registry


def parse_chaos(header: str | None) -> set[str]:
    """'fail-provider=groq' or 'fail-provider=groq,gemini' -> {'groq', 'gemini'}."""
    failing: set[str] = set()
    for part in (header or "").split(";"):
        key, _, value = part.strip().partition("=")
        if key.strip().lower() == "fail-provider":
            failing.update(provider_name.strip() for provider_name in value.split(",") if provider_name.strip())
    return failing


def candidates(registry: Registry, requested_model: str | None, policy: str) -> list[ModelInfo]:
    """Ordered list of models to try. A known model goes first; unknown names (e.g. 'auto')
    route by the team policy."""
    ranked = rank(registry.routable(), policy)
    pinned = registry.models.get(requested_model or "")
    if pinned is None:
        return ranked
    return [pinned] + [model for model in ranked if model.model != pinned.model]
