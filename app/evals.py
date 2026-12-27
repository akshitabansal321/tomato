"""Eval runner: background jobs that compare prompt versions across models.

Each job (case x version x model) is a normal chat request through the gateway, in-process,
with fallback off so each model is measured on its own. Results are stored per job, so a
run that crashes resumes where it stopped.

Run standalone:  python -m app.evals
Or in-process:   EVAL_WORKER_INPROCESS=true (default), started by the gateway lifespan.
"""
import asyncio
import logging
import os
import re
import socket
import time
from datetime import datetime, timedelta, timezone

import httpx
from sqlalchemy import and_, or_, select, update

from app.auth import issue_internal_key, principal_for_team, revoke_internal_key
from app.db import SessionLocal
from app.guardrails import parse_json
from app.models import EvalCase, EvalResult, EvalRun
from app.routers.observability import pct

log = logging.getLogger("tomato.evals")
SCORERS = ("auto", "exact", "contains", "regex", "json_fields")
RATE_LIMIT_RETRIES = 4


# ---------- scoring ----------

def _normalize(text) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def _values_match(expected_value, actual_value) -> bool:
    if isinstance(expected_value, str) and isinstance(actual_value, str):
        return _normalize(expected_value) == _normalize(actual_value)
    if isinstance(expected_value, (int, float)) and isinstance(actual_value, (int, float)):
        return abs(expected_value - actual_value) < 1e-9
    return expected_value == actual_value


def score_output(scorer: str, output: str | None, expected) -> float:
    """1.0 is a full match. json_fields gives partial credit per expected field."""
    if output is None:
        return 0.0
    if scorer == "auto":
        scorer = "json_fields" if isinstance(expected, dict) else "contains"
    if scorer == "exact":
        return float(_normalize(output) == _normalize(expected))
    if scorer == "contains":
        return float(_normalize(expected) in _normalize(output))
    if scorer == "regex":
        return float(re.search(str(expected), output, re.IGNORECASE | re.DOTALL) is not None)
    if scorer == "json_fields":
        if not isinstance(expected, dict) or not expected:
            return 0.0
        try:
            parsed_output = parse_json(output)
        except ValueError:
            return 0.0
        if not isinstance(parsed_output, dict):
            return 0.0
        matched_fields = sum(_values_match(expected_value, parsed_output.get(field_name))
                             for field_name, expected_value in expected.items())
        return matched_fields / len(expected)
    raise ValueError(f"unknown scorer {scorer}")


def summarize_results(results: list[EvalResult]) -> list[dict]:
    """One row per (version, model), ranked: accuracy first, then cost, then p95 latency."""
    groups: dict[tuple, list[EvalResult]] = {}
    for result in results:
        groups.setdefault((result.version, result.model), []).append(result)
    rows = []
    for (version, model), group_results in groups.items():
        successful = [result for result in group_results if result.error is None]
        latencies = sorted(result.latency_ms for result in successful)
        total_cost = sum(result.cost_inr for result in group_results)
        rows.append({
            "version": version, "model": model, "cases": len(group_results),
            "errors": len(group_results) - len(successful),
            # Errors (rate limits, timeouts) count as wrong here; accuracy_answered excludes them
            "accuracy": round(sum(result.score for result in group_results) / len(group_results), 4),
            "accuracy_answered": (round(sum(result.score for result in successful) / len(successful), 4)
                                  if successful else None),
            "p50_latency_ms": pct(latencies, 50), "p95_latency_ms": pct(latencies, 95),
            "total_cost_inr": round(total_cost, 8),
            "avg_cost_inr": round(total_cost / len(group_results), 8),
            "avg_tokens": round(sum(result.total_tokens for result in group_results) / len(group_results), 1),
        })
    rows.sort(key=lambda row: (-row["accuracy"], row["total_cost_inr"], row["p95_latency_ms"] or 0))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


# ---------- worker ----------

class EvalWorker:
    def __init__(self, app, settings):
        self.app = app
        self.settings = settings
        self.worker_name = f"{socket.gethostname()}-{os.getpid()}"
        self._stop = asyncio.Event()

    def _claimable(self):
        stale_before = datetime.now(timezone.utc) - timedelta(seconds=self.settings.eval_stale_after_s)
        # Queued runs, or runs whose worker stopped sending heartbeats (crashed)
        return or_(EvalRun.status == "queued",
                   and_(EvalRun.status == "running", EvalRun.heartbeat_at < stale_before))

    async def claim_next(self) -> str | None:
        async with SessionLocal() as session:
            run_id = await session.scalar(
                select(EvalRun.id).where(self._claimable()).order_by(EvalRun.created_at).limit(1))
            if run_id is None:
                return None
            # Compare-and-set, so two workers can never take the same run
            claim = await session.execute(
                update(EvalRun).where(EvalRun.id == run_id, self._claimable())
                .values(status="running", worker=self.worker_name, heartbeat_at=datetime.now(timezone.utc)))
            await session.commit()
        return run_id if claim.rowcount == 1 else None

    async def run_once(self) -> bool:
        run_id = await self.claim_next()
        if run_id is None:
            return False
        try:
            await self.execute_run(run_id)
        except Exception as error:
            log.exception("eval run %s failed", run_id)
            async with SessionLocal() as session:
                await session.execute(update(EvalRun).where(EvalRun.id == run_id).values(
                    status="failed", error=f"{type(error).__name__}: {error}"[:2000],
                    finished_at=datetime.now(timezone.utc)))
                await session.commit()
        return True

    async def run(self) -> None:
        log.info("eval worker started")
        while not self._stop.is_set():
            try:
                ran = await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                log.warning("eval worker error: %s", error)
                ran = False
            if not ran:
                await asyncio.sleep(self.settings.eval_poll_s)

    def stop(self) -> None:
        self._stop.set()

    async def execute_run(self, run_id: str) -> None:
        async with SessionLocal() as session:
            run = await session.get(EvalRun, run_id)
            cases = list((await session.scalars(
                select(EvalCase).where(EvalCase.dataset_id == run.dataset_id).order_by(EvalCase.position))).all())
            finished_jobs = {(result.case_id, result.version, result.model) for result in (await session.scalars(
                select(EvalResult).where(EvalResult.run_id == run_id))).all()}

        principal = await principal_for_team(run.team_id, rpm=100_000, key_label="eval-runner")
        if principal is None:
            raise RuntimeError("team no longer exists")
        internal_key = issue_internal_key(principal)
        pending_jobs = [(case, version, model) for version in run.versions for model in run.models
                        for case in cases if (case.id, version, model) not in finished_jobs]
        log.info("eval run %s: %d jobs (%d already done)", run_id, len(pending_jobs), len(finished_jobs))

        concurrency_limit = asyncio.Semaphore(self.settings.eval_concurrency)
        transport = httpx.ASGITransport(app=self.app)
        try:
            async with httpx.AsyncClient(transport=transport, base_url="http://gateway",
                                         timeout=self.settings.request_deadline_s + 30) as gateway_client:
                async def run_job(case, version, model):
                    async with concurrency_limit:
                        result = await self._run_job(gateway_client, internal_key, run, case, version, model)
                    async with SessionLocal() as session:
                        session.add(result)
                        await session.execute(update(EvalRun).where(EvalRun.id == run_id).values(
                            completed_jobs=EvalRun.completed_jobs + 1, heartbeat_at=datetime.now(timezone.utc)))
                        await session.commit()

                await asyncio.gather(*(run_job(case, version, model) for case, version, model in pending_jobs))
        finally:
            revoke_internal_key(internal_key)

        async with SessionLocal() as session:
            results = list((await session.scalars(select(EvalResult).where(EvalResult.run_id == run_id))).all())
            await session.execute(update(EvalRun).where(EvalRun.id == run_id).values(
                status="done", summary=summarize_results(results), finished_at=datetime.now(timezone.utc)))
            await session.commit()
        log.info("eval run %s done", run_id)

    async def _run_job(self, gateway_client, internal_key, run, case, version, model) -> EvalResult:
        request_body = {"model": model,
                        "prompt": {"name": run.prompt_name, "version": version, "variables": case.variables}}
        headers = {"Authorization": f"Bearer {internal_key}", "X-Tomato-Session": f"eval:{run.id}",
                   "X-Tomato-Fallback": "off"}
        result = EvalResult(run_id=run.id, case_id=case.id, version=version, model=model)
        for attempt_number in range(RATE_LIMIT_RETRIES + 1):
            started = time.perf_counter()
            response = await gateway_client.post("/v1/chat/completions", json=request_body, headers=headers)
            result.latency_ms = round((time.perf_counter() - started) * 1000, 2)
            # Free tiers rate-limit hard: wait and retry instead of scoring a 429 as a wrong answer
            if response.status_code == 429 and attempt_number < RATE_LIMIT_RETRIES:
                await asyncio.sleep(min(60, float(response.headers.get("retry-after", "5"))))
                continue
            break

        result.request_id = response.headers.get("x-request-id")
        if response.status_code != 200:
            error_body = response.json().get("error", {}) if response.headers.get(
                "content-type", "").startswith("application/json") else {}
            result.error = f"{response.status_code} {error_body.get('code')}: {error_body.get('message', '')}"[:1000]
            result.score = 0.0
            return result

        completion = response.json()
        first_choice = (completion.get("choices") or [{}])[0]
        message = first_choice.get("message") or {}
        result.output = message.get("content")
        if result.output is None and message.get("tool_calls"):
            result.output = str(message["tool_calls"])
        result.served_by = f"{response.headers.get('x-tomato-provider')}/{response.headers.get('x-tomato-model')}"
        result.cost_inr = float(response.headers.get("x-tomato-cost-inr", 0))
        result.total_tokens = int((completion.get("usage") or {}).get("total_tokens", 0))
        if not (result.output or "").strip():
            # Usually a reasoning model that spent max_tokens thinking. Report it, don't score it as wrong.
            result.error = f"empty output (finish_reason={first_choice.get('finish_reason')}); raise max_tokens"
            result.score = 0.0
            return result
        result.score = score_output(run.scorer, result.output, case.expected)
        return result


async def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    from app.config import get_settings
    from app.main import app

    get_settings().eval_worker_inprocess = False  # this process is the worker; don't start a second one
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one log line per eval call is noise
    async with app.router.lifespan_context(app):
        await EvalWorker(app, app.state.settings).run()


if __name__ == "__main__":
    asyncio.run(_main())
