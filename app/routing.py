from app.catalog import ModelInfo, rank
from app.providers.registry import Registry


def parse_chaos(header: str | None) -> set[str]:
    """'fail-provider=groq' or 'fail-provider=groq,gemini' -> {'groq', 'gemini'}."""
    failing: set[str] = set()
    for part in (header or "").split(";"):
        key, _, value = part.strip().partition("=")
        if key.strip().lower() == "fail-provider":
            failing.update(v.strip() for v in value.split(",") if v.strip())
    return failing


def candidates(reg: Registry, requested_model: str | None, policy: str) -> list[ModelInfo]:
    """Ordered list of models to try. A known model goes first; unknown names (e.g. 'auto')
    route by the team policy."""
    ranked = rank(reg.routable(), policy)
    pinned = reg.models.get(requested_model or "")
    if pinned is None:
        return ranked
    return [pinned] + [m for m in ranked if m.model != pinned.model]
