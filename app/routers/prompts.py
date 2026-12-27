"""Control plane for prompts, eval datasets and eval runs. Scoped to the caller's team key."""
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.auth import Principal, require_principal
from app.db import SessionLocal
from app.errors import openai_error
from app.evals import SCORERS
from app.models import EvalCase, EvalDataset, EvalResult, EvalRun, Prompt, PromptPromotion, PromptVersion
from app.prompts import PROMPT_NAME_PATTERN, PromptError, extract_variables, render_messages, validate_template

router = APIRouter(prefix="/api")
MAX_EVAL_JOBS = 2000


# ---------- request bodies ----------

class PromptIn(BaseModel):
    name: str
    description: str | None = None


class VersionIn(BaseModel):
    messages: list[dict]
    model: str | None = None
    parameters: dict = Field(default_factory=dict)
    note: str | None = None


class PromoteIn(BaseModel):
    version: int
    reason: str | None = None
    eval_run_id: str | None = None


class RenderIn(BaseModel):
    variables: dict = Field(default_factory=dict)
    version: int | None = None


class CaseIn(BaseModel):
    variables: dict = Field(default_factory=dict)
    expected: Any


class DatasetIn(BaseModel):
    name: str
    cases: list[CaseIn] = Field(min_length=1, max_length=500)


class EvalRunIn(BaseModel):
    prompt: str
    versions: list[int] = Field(min_length=1, max_length=10)
    models: list[str] = Field(min_length=1, max_length=10)
    dataset: str
    scorer: str = "auto"


# ---------- helpers ----------

def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _version_dict(prompt_version: PromptVersion, live_version: int | None) -> dict:
    return {"version": prompt_version.version, "live": prompt_version.version == live_version,
            "messages": prompt_version.messages, "variables": prompt_version.variables,
            "model": prompt_version.model, "parameters": prompt_version.parameters,
            "note": prompt_version.note, "created_at": _iso(prompt_version.created_at)}


async def _get_prompt(session, team_id: str, name: str) -> Prompt:
    prompt = await session.scalar(select(Prompt).where(Prompt.team_id == team_id, Prompt.name == name))
    if prompt is None:
        raise openai_error(404, f"Prompt '{name}' not found.", "prompt_not_found")
    return prompt


async def _get_or_create_prompt(session, team_id: str, name: str) -> Prompt:
    if not PROMPT_NAME_PATTERN.match(name):
        raise openai_error(400, "Prompt names use lowercase letters, digits, '.', '_' and '-'.", "invalid_prompt")
    prompt = await session.scalar(select(Prompt).where(Prompt.team_id == team_id, Prompt.name == name))
    if prompt is None:
        prompt = Prompt(team_id=team_id, name=name)
        session.add(prompt)
        await session.flush()
    return prompt


# ---------- prompts ----------

@router.post("/prompts")
async def create_prompt(payload: PromptIn, principal: Principal = Depends(require_principal)):
    async with SessionLocal() as session:
        prompt = await _get_or_create_prompt(session, principal.team_id, payload.name)
        if payload.description is not None:
            prompt.description = payload.description
        await session.commit()
    return {"name": prompt.name, "description": prompt.description, "live_version": prompt.live_version}


@router.get("/prompts")
async def list_prompts(principal: Principal = Depends(require_principal)):
    async with SessionLocal() as session:
        prompts = (await session.scalars(
            select(Prompt).where(Prompt.team_id == principal.team_id).order_by(Prompt.name))).all()
        version_counts = dict((await session.execute(
            select(PromptVersion.prompt_id, func.count()).group_by(PromptVersion.prompt_id))).all())
    return {"data": [{"name": prompt.name, "description": prompt.description,
                      "live_version": prompt.live_version, "versions": version_counts.get(prompt.id, 0)}
                     for prompt in prompts]}


@router.post("/prompts/{name}/versions")
async def create_version(name: str, payload: VersionIn, request: Request,
                         principal: Principal = Depends(require_principal)):
    try:
        validate_template(payload.messages, payload.parameters)
    except PromptError as error:
        raise openai_error(400, str(error), "invalid_prompt")
    # Retry once if another request created the same version number at the same moment
    for attempt_number in range(2):
        try:
            async with SessionLocal() as session:
                prompt = await _get_or_create_prompt(session, principal.team_id, name)
                latest_version = await session.scalar(
                    select(func.max(PromptVersion.version)).where(PromptVersion.prompt_id == prompt.id)) or 0
                prompt_version = PromptVersion(
                    prompt_id=prompt.id, version=latest_version + 1, messages=payload.messages,
                    variables=extract_variables(payload.messages), model=payload.model,
                    parameters=payload.parameters, note=payload.note)
                session.add(prompt_version)
                became_live = prompt.live_version is None  # the first version goes live by itself
                if became_live:
                    prompt.live_version = prompt_version.version
                    session.add(PromptPromotion(prompt_id=prompt.id, from_version=None,
                                                to_version=prompt_version.version, reason="first version",
                                                promoted_by=principal.key_prefix))
                await session.commit()
            break
        except IntegrityError:
            if attempt_number == 1:
                raise openai_error(409, "Version conflict, try again.", "version_conflict")
    request.app.state.prompt_cache.invalidate(principal.team_id, name)
    return {"name": name, **_version_dict(prompt_version, prompt.live_version)}


@router.get("/prompts/{name}")
async def get_prompt(name: str, principal: Principal = Depends(require_principal)):
    async with SessionLocal() as session:
        prompt = await _get_prompt(session, principal.team_id, name)
        versions = (await session.scalars(select(PromptVersion).where(
            PromptVersion.prompt_id == prompt.id).order_by(PromptVersion.version))).all()
        promotions = (await session.scalars(select(PromptPromotion).where(
            PromptPromotion.prompt_id == prompt.id).order_by(PromptPromotion.created_at.desc()))).all()
    return {
        "name": prompt.name, "description": prompt.description, "live_version": prompt.live_version,
        "versions": [_version_dict(prompt_version, prompt.live_version) for prompt_version in versions],
        "promotions": [{"from_version": promotion.from_version, "to_version": promotion.to_version,
                        "reason": promotion.reason, "eval_run_id": promotion.eval_run_id,
                        "promoted_by": promotion.promoted_by, "at": _iso(promotion.created_at)}
                       for promotion in promotions],
    }


@router.post("/prompts/{name}/promote")
async def promote(name: str, payload: PromoteIn, request: Request,
                  principal: Principal = Depends(require_principal)):
    """Makes a version live. Takes effect on the next request; no deploy."""
    async with SessionLocal() as session:
        prompt = await _get_prompt(session, principal.team_id, name)
        exists = await session.scalar(select(PromptVersion.id).where(
            PromptVersion.prompt_id == prompt.id, PromptVersion.version == payload.version))
        if exists is None:
            raise openai_error(404, f"Prompt '{name}' has no version {payload.version}.", "version_not_found")
        if payload.eval_run_id:
            eval_run = await session.get(EvalRun, payload.eval_run_id)
            if eval_run is None or eval_run.team_id != principal.team_id or eval_run.prompt_id != prompt.id:
                raise openai_error(400, "eval_run_id does not belong to this prompt.", "invalid_eval_run")
        previous_version = prompt.live_version
        prompt.live_version = payload.version
        session.add(PromptPromotion(prompt_id=prompt.id, from_version=previous_version,
                                    to_version=payload.version, reason=payload.reason,
                                    eval_run_id=payload.eval_run_id, promoted_by=principal.key_prefix))
        await session.commit()
    request.app.state.prompt_cache.invalidate(principal.team_id, name)
    return {"name": name, "live_version": payload.version, "previous_version": previous_version}


@router.post("/prompts/{name}/render")
async def render(name: str, payload: RenderIn, request: Request,
                 principal: Principal = Depends(require_principal)):
    """Preview of what a version sends, without calling a model."""
    resolved = await request.app.state.prompt_cache.resolve(principal.team_id, name, payload.version)
    if resolved is None:
        raise openai_error(404, f"Prompt '{name}' version not found.", "prompt_not_found")
    try:
        messages = render_messages(resolved.messages, payload.variables)
    except PromptError as error:
        raise openai_error(400, str(error), "invalid_prompt")
    return {"name": name, "version": resolved.version, "model": resolved.model,
            "parameters": resolved.parameters, "messages": messages}


# ---------- datasets ----------

@router.post("/datasets")
async def create_dataset(payload: DatasetIn, principal: Principal = Depends(require_principal)):
    if not PROMPT_NAME_PATTERN.match(payload.name):
        raise openai_error(400, "Dataset names use lowercase letters, digits, '.', '_' and '-'.", "invalid_dataset")
    try:
        async with SessionLocal() as session:
            dataset = EvalDataset(team_id=principal.team_id, name=payload.name)
            session.add(dataset)
            await session.flush()
            for position, case in enumerate(payload.cases):
                session.add(EvalCase(dataset_id=dataset.id, position=position,
                                     variables=case.variables, expected=case.expected))
            await session.commit()
    except IntegrityError:
        raise openai_error(409, f"Dataset '{payload.name}' already exists. Datasets are immutable; "
                                f"use a new name.", "dataset_exists")
    return {"name": payload.name, "cases": len(payload.cases)}


@router.get("/datasets/{name}")
async def get_dataset(name: str, principal: Principal = Depends(require_principal)):
    async with SessionLocal() as session:
        dataset = await session.scalar(select(EvalDataset).where(
            EvalDataset.team_id == principal.team_id, EvalDataset.name == name))
        if dataset is None:
            raise openai_error(404, f"Dataset '{name}' not found.", "dataset_not_found")
        cases = (await session.scalars(select(EvalCase).where(
            EvalCase.dataset_id == dataset.id).order_by(EvalCase.position))).all()
    return {"name": name, "cases": [{"variables": case.variables, "expected": case.expected} for case in cases]}


# ---------- eval runs ----------

@router.post("/evals")
async def create_eval_run(payload: EvalRunIn, request: Request, principal: Principal = Depends(require_principal)):
    if payload.scorer not in SCORERS:
        raise openai_error(400, f"scorer must be one of {', '.join(SCORERS)}.", "invalid_scorer")
    registry = request.app.state.registry
    unknown_models = [model for model in payload.models if model not in registry.models]
    if unknown_models:
        raise openai_error(400, f"Unknown models: {', '.join(unknown_models)}. See GET /v1/models.", "unknown_model")
    async with SessionLocal() as session:
        prompt = await _get_prompt(session, principal.team_id, payload.prompt)
        existing_versions = set((await session.scalars(select(PromptVersion.version).where(
            PromptVersion.prompt_id == prompt.id))).all())
        missing_versions = [version for version in payload.versions if version not in existing_versions]
        if missing_versions:
            raise openai_error(400, f"Prompt has no version(s) {missing_versions}.", "version_not_found")
        dataset = await session.scalar(select(EvalDataset).where(
            EvalDataset.team_id == principal.team_id, EvalDataset.name == payload.dataset))
        if dataset is None:
            raise openai_error(404, f"Dataset '{payload.dataset}' not found.", "dataset_not_found")
        case_count = await session.scalar(select(func.count()).where(EvalCase.dataset_id == dataset.id))
        total_jobs = case_count * len(payload.versions) * len(payload.models)
        if total_jobs > MAX_EVAL_JOBS:
            raise openai_error(400, f"Run would make {total_jobs} calls; limit is {MAX_EVAL_JOBS}.", "eval_too_large")
        eval_run = EvalRun(team_id=principal.team_id, prompt_id=prompt.id, prompt_name=prompt.name,
                           dataset_id=dataset.id, versions=payload.versions, models=payload.models,
                           scorer=payload.scorer, total_jobs=total_jobs)
        session.add(eval_run)
        await session.commit()
    return {"id": eval_run.id, "status": eval_run.status, "total_jobs": total_jobs}


def _run_dict(eval_run: EvalRun) -> dict:
    return {"id": eval_run.id, "prompt": eval_run.prompt_name, "versions": eval_run.versions,
            "models": eval_run.models, "scorer": eval_run.scorer, "status": eval_run.status,
            "progress": f"{eval_run.completed_jobs}/{eval_run.total_jobs}", "error": eval_run.error,
            "created_at": _iso(eval_run.created_at), "finished_at": _iso(eval_run.finished_at),
            "summary": eval_run.summary}


@router.get("/evals")
async def list_eval_runs(principal: Principal = Depends(require_principal)):
    async with SessionLocal() as session:
        eval_runs = (await session.scalars(select(EvalRun).where(
            EvalRun.team_id == principal.team_id).order_by(EvalRun.created_at.desc()).limit(50))).all()
    return {"data": [_run_dict(eval_run) for eval_run in eval_runs]}


@router.get("/evals/{run_id}")
async def get_eval_run(run_id: str, include_results: bool = True, principal: Principal = Depends(require_principal)):
    """Comparison report. `summary` is ranked by accuracy, then cost, then p95 latency."""
    async with SessionLocal() as session:
        eval_run = await session.get(EvalRun, run_id)
        if eval_run is None or eval_run.team_id != principal.team_id:
            raise openai_error(404, "Eval run not found.", "eval_run_not_found")
        results = []
        if include_results:
            rows = (await session.execute(
                select(EvalResult, EvalCase.position, EvalCase.expected)
                .join(EvalCase, EvalCase.id == EvalResult.case_id).where(EvalResult.run_id == run_id)
                .order_by(EvalCase.position, EvalResult.version, EvalResult.model))).all()
            results = [{"case": position, "version": result.version, "model": result.model,
                        "served_by": result.served_by, "score": result.score, "expected": expected,
                        "output": result.output, "latency_ms": result.latency_ms, "cost_inr": result.cost_inr,
                        "tokens": result.total_tokens, "error": result.error, "trace_id": result.request_id}
                       for result, position, expected in rows]
    report = _run_dict(eval_run)
    if eval_run.summary:
        report["recommendation"] = eval_run.summary[0]
    report["results"] = results
    return report
