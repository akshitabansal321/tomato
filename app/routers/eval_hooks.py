"""Test hooks used by the graders' automated tests. Enabled with EVAL_HOOKS_ENABLED=true."""
import uuid

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from app.auth import generate_key
from app.catalog import POLICIES
from app.config import get_settings
from app.db import SessionLocal
from app.models import ApiKey, Team

router = APIRouter(prefix="/api/eval")


class TeamIn(BaseModel):
    rpm: int | None = Field(default=None, ge=1)
    budget_inr: float | None = Field(default=None, ge=0)
    budget_tokens: int | None = Field(default=None, ge=0)
    blocked_topics: list[str] | None = None
    routing_policy: str | None = None


@router.post("/team")
async def create_team(payload: TeamIn | None = None):
    payload = payload or TeamIn()
    settings = get_settings()
    policy = payload.routing_policy if payload.routing_policy in POLICIES else settings.default_routing_policy
    raw_key, key_hash, prefix = generate_key()
    async with SessionLocal() as session:
        team = Team(name=f"eval-{uuid.uuid4().hex[:10]}", routing_policy=policy,
                    budget_inr=payload.budget_inr,
                    budget_tokens=payload.budget_tokens, blocked_topics=payload.blocked_topics or [])
        session.add(team)
        await session.flush()
        session.add(ApiKey(team_id=team.id, key_hash=key_hash, prefix=prefix,
                           rpm=payload.rpm or settings.default_rpm))
        await session.commit()
    return {"api_key": raw_key}


@router.get("/providers")
async def providers(request: Request):
    return {"providers": request.app.state.registry.names()}
