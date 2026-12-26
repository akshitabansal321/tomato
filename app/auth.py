import hashlib
import secrets
import time
from dataclasses import dataclass

from fastapi import Header
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.config import get_settings
from app.db import SessionLocal
from app.errors import openai_error
from app.models import ApiKey


@dataclass(frozen=True)
class Principal:
    key_id: str
    key_prefix: str
    rpm: int
    team_id: str
    team_name: str
    routing_policy: str
    budget_inr: float | None
    budget_tokens: int | None
    blocked_topics: tuple[str, ...]


def generate_key() -> tuple[str, str, str]:
    """Returns (plaintext, sha256 hash, display prefix)."""
    raw = "tk-" + secrets.token_urlsafe(32)
    return raw, hash_key(raw), raw[:10]


def hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


# In-process cache keeps the DB off the hot path. Short TTL bounds staleness.
_cache: dict[str, tuple[float, Principal | None]] = {}


def invalidate_auth_cache() -> None:
    _cache.clear()


async def _lookup(key_hash: str) -> Principal | None:
    async with SessionLocal() as s:
        row = await s.scalar(
            select(ApiKey).options(selectinload(ApiKey.team)).where(ApiKey.key_hash == key_hash)
        )
    if row is None or not row.active:
        return None
    t = row.team
    return Principal(
        key_id=row.id,
        key_prefix=row.prefix,
        rpm=row.rpm,
        team_id=t.id,
        team_name=t.name,
        routing_policy=t.routing_policy,
        budget_inr=t.budget_inr,
        budget_tokens=t.budget_tokens,
        blocked_topics=tuple(t.blocked_topics or ()),
    )


async def require_principal(authorization: str | None = Header(default=None)) -> Principal:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise openai_error(401, "Missing API key. Send 'Authorization: Bearer <key>'.", "invalid_api_key")
    key_hash = hash_key(authorization[7:].strip())

    now = time.monotonic()
    hit = _cache.get(key_hash)
    if hit and hit[0] > now:
        principal = hit[1]
    else:
        principal = await _lookup(key_hash)
        _cache[key_hash] = (now + get_settings().auth_cache_ttl_s, principal)

    if principal is None:
        raise openai_error(401, "Invalid API key.", "invalid_api_key")
    return principal
