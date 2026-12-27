import asyncio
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
from app.models import ApiKey, Team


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
_MAX_CACHED_KEYS = 10_000  # unknown keys are cached too, so random keys can't grow this without bound
# Lookups in progress, so a burst of requests with the same new key makes one database query, not one each
_lookups_in_flight: dict[str, asyncio.Task] = {}


def invalidate_auth_cache() -> None:
    _cache.clear()


async def _lookup_once(key_hash: str) -> Principal | None:
    task = _lookups_in_flight.get(key_hash)
    if task is None:
        task = asyncio.ensure_future(_lookup(key_hash))
        _lookups_in_flight[key_hash] = task
        task.add_done_callback(lambda _finished: _lookups_in_flight.pop(key_hash, None))
    return await asyncio.shield(task)  # shield: one caller giving up must not cancel the others' lookup


async def warm_auth_cache(limit: int = 1000) -> int:
    """Loads active keys into the cache at startup, so the first requests after a restart skip the database."""
    async with SessionLocal() as session:
        rows = (await session.scalars(
            select(ApiKey).options(selectinload(ApiKey.team)).where(ApiKey.active.is_(True)).limit(limit))).all()
    expires_at = time.monotonic() + get_settings().auth_cache_ttl_s
    for row in rows:
        _cache[row.key_hash] = (expires_at, _principal_from_row(row))
    return len(rows)


async def _lookup(key_hash: str) -> Principal | None:
    async with SessionLocal() as session:
        row = await session.scalar(
            select(ApiKey).options(selectinload(ApiKey.team)).where(ApiKey.key_hash == key_hash)
        )
    if row is None or not row.active:
        return None
    return _principal_from_row(row)


def _principal_from_row(row: ApiKey) -> Principal:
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


# Keys that exist only inside this process, for in-process callers like the eval runner.
# They never leave memory, so they can't be leaked or used from outside.
_internal_principals: dict[str, Principal] = {}


def issue_internal_key(principal: Principal) -> str:
    internal_key = "tk-internal-" + secrets.token_urlsafe(32)
    _internal_principals[hash_key(internal_key)] = principal
    return internal_key


def revoke_internal_key(internal_key: str) -> None:
    _internal_principals.pop(hash_key(internal_key), None)


async def principal_for_team(team_id: str, rpm: int, key_label: str) -> Principal | None:
    """Builds a principal for work done on a team's behalf (budgets and policy still apply)."""
    async with SessionLocal() as session:
        team = await session.get(Team, team_id)
    if team is None:
        return None
    return Principal(
        key_id=f"{key_label}:{team.id}", key_prefix=key_label[:16], rpm=rpm,
        team_id=team.id, team_name=team.name, routing_policy=team.routing_policy,
        budget_inr=team.budget_inr, budget_tokens=team.budget_tokens,
        blocked_topics=tuple(team.blocked_topics or ()),
    )


async def require_principal(authorization: str | None = Header(default=None)) -> Principal:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise openai_error(401, "Missing API key. Send 'Authorization: Bearer <key>'.", "invalid_api_key")
    key_hash = hash_key(authorization[7:].strip())
    internal_principal = _internal_principals.get(key_hash)
    if internal_principal is not None:
        return internal_principal

    now = time.monotonic()
    cached_entry = _cache.get(key_hash)
    if cached_entry and cached_entry[0] > now:
        principal = cached_entry[1]
    else:
        principal = await _lookup_once(key_hash)
        if len(_cache) >= _MAX_CACHED_KEYS:
            _cache.clear()
        _cache[key_hash] = (now + get_settings().auth_cache_ttl_s, principal)

    if principal is None:
        raise openai_error(401, "Invalid API key.", "invalid_api_key")
    return principal
