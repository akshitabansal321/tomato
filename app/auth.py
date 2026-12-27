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
    plaintext_key = "tk-" + secrets.token_urlsafe(32)
    return plaintext_key, hash_key(plaintext_key), plaintext_key[:10]


def hash_key(plaintext_key: str) -> str:
    return hashlib.sha256(plaintext_key.encode()).hexdigest()


# In-process cache keeps the DB off the hot path. Short TTL bounds staleness.
_cache: dict[str, tuple[float, Principal | None]] = {}


def invalidate_auth_cache() -> None:
    _cache.clear()


async def _lookup(key_hash: str) -> Principal | None:
    async with SessionLocal() as session:
        row = await session.scalar(
            select(ApiKey).options(selectinload(ApiKey.team)).where(ApiKey.key_hash == key_hash)
        )
    if row is None or not row.active:
        return None
    team = row.team
    return Principal(
        key_id=row.id,
        key_prefix=row.prefix,
        rpm=row.rpm,
        team_id=team.id,
        team_name=team.name,
        routing_policy=team.routing_policy,
        budget_inr=team.budget_inr,
        budget_tokens=team.budget_tokens,
        blocked_topics=tuple(team.blocked_topics or ()),
    )


async def require_principal(authorization: str | None = Header(default=None)) -> Principal:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise openai_error(401, "Missing API key. Send 'Authorization: Bearer <key>'.", "invalid_api_key")
    key_hash = hash_key(authorization[7:].strip())

    now = time.monotonic()
    cached_entry = _cache.get(key_hash)
    if cached_entry and cached_entry[0] > now:
        principal = cached_entry[1]
    else:
        principal = await _lookup(key_hash)
        _cache[key_hash] = (now + get_settings().auth_cache_ttl_s, principal)

    if principal is None:
        raise openai_error(401, "Invalid API key.", "invalid_api_key")
    return principal
