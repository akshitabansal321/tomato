"""Metrics, trace lookup and the dashboard. Reads the trace store only, never the hot path."""
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import HTMLResponse
from sqlalchemy import select

from app.db import SessionLocal
from app.errors import openai_error
from app.models import Trace

router = APIRouter()

WINDOWS = {"15m": (timedelta(minutes=15), 60), "1h": (timedelta(hours=1), 60),
           "24h": (timedelta(hours=24), 1800), "7d": (timedelta(days=7), 6 * 3600)}  # (span, bucket seconds)
MAX_ROWS = 200_000


def require_admin(request: Request, authorization: str | None = Header(default=None),
                  token: str | None = Query(default=None)) -> None:
    expected = request.app.state.settings.admin_token
    if not expected:
        return  # local dev: open. Set ADMIN_TOKEN on any shared deployment.
    given = (authorization or "")[7:] if (authorization or "").lower().startswith("bearer ") else token
    if given != expected:
        raise openai_error(401, "Admin token required.", "admin_auth_required")


def pct(sorted_values: list[float], percentile: float) -> float | None:
    """Nearest-rank percentile."""
    if not sorted_values:
        return None
    percentile_rank = max(0, math.ceil(percentile / 100 * len(sorted_values)) - 1)
    return round(sorted_values[percentile_rank], 2)


def _lat_stats(rows) -> dict:
    latencies = sorted(row.latency_ms for row in rows)
    return {"p50_ms": pct(latencies, 50), "p95_ms": pct(latencies, 95)}


def _is_error(row) -> bool:
    return row.status >= 500 or row.error_code == "midstream_error"


def summarize(rows: list, bucket_seconds: int, since: datetime) -> dict:
    request_count = len(rows)
    successful_rows = [row for row in rows if row.status == 200]
    errors = sum(_is_error(row) for row in rows)
    rejected = sum(400 <= row.status < 500 for row in rows)
    overhead = sorted(row.overhead_ms for row in successful_rows)
    ttft = sorted(row.ttft_ms for row in successful_rows if row.ttft_ms is not None)

    teams: dict[str, list] = defaultdict(list)
    providers: dict[str, dict] = defaultdict(lambda: {"served": [], "attempts": 0, "failures": 0})
    for row in rows:
        teams[row.team_name].append(row)
        if row.provider:
            providers[row.provider]["served"].append(row)
        for attempt in row.attempts or ():
            if attempt.get("note") == "chaos":
                continue  # synthetic failures say nothing about provider health
            provider_stats = providers[attempt.get("provider")]
            provider_stats["attempts"] += 1
            provider_stats["failures"] += 0 if attempt.get("ok") else 1

    buckets: dict[int, list] = defaultdict(list)
    for row in rows:
        timestamp = row.ts if row.ts.tzinfo else row.ts.replace(tzinfo=timezone.utc)
        buckets[int(timestamp.timestamp() // bucket_seconds * bucket_seconds)].append(row)
    start = int(since.timestamp() // bucket_seconds * bucket_seconds)
    end = int(datetime.now(timezone.utc).timestamp() // bucket_seconds * bucket_seconds)
    series = []
    for bucket_start in range(start, end + 1, bucket_seconds):
        bucket_rows = buckets.get(bucket_start, [])
        latencies = sorted(row.latency_ms for row in bucket_rows if row.status == 200)
        series.append({"t": datetime.fromtimestamp(bucket_start, timezone.utc).isoformat(),
                       "requests": len(bucket_rows),
                       "errors": sum(_is_error(row) for row in bucket_rows),
                       "p50_ms": pct(latencies, 50), "p95_ms": pct(latencies, 95),
                       "spend_inr": round(sum(row.cost_inr for row in bucket_rows), 6)})

    return {
        "requests": request_count,
        "error_rate": round(errors / request_count, 4) if request_count else 0.0,
        "rejected_rate": round(rejected / request_count, 4) if request_count else 0.0,  # 4xx: limits, budgets, policy
        "latency": _lat_stats(successful_rows),
        "gateway_overhead": {"p50_ms": pct(overhead, 50), "p95_ms": pct(overhead, 95)},
        "ttft": {"p50_ms": pct(ttft, 50), "p95_ms": pct(ttft, 95)},
        "spend_inr": round(sum(row.cost_inr for row in rows), 6),
        "tokens": sum(row.total_tokens for row in rows),
        "cache_hit_rate": (round(sum(row.cache_hit for row in successful_rows) / len(successful_rows), 4)
                           if successful_rows else 0.0),
        "fallback_rate": (round(sum(row.fallback for row in successful_rows) / len(successful_rows), 4)
                          if successful_rows else 0.0),
        "by_team": sorted(({
            "team": team_name, "requests": len(team_rows),
            "spend_inr": round(sum(row.cost_inr for row in team_rows), 6),
            "tokens": sum(row.total_tokens for row in team_rows),
            "error_rate": round(sum(_is_error(row) for row in team_rows) / len(team_rows), 4),
            **_lat_stats([row for row in team_rows if row.status == 200]),
        } for team_name, team_rows in teams.items()), key=lambda team_summary: -team_summary["spend_inr"]),
        "by_provider": sorted(({
            "provider": provider_name, "served": len(provider_stats["served"]),
            "attempts": provider_stats["attempts"],
            "attempt_failure_rate": (round(provider_stats["failures"] / provider_stats["attempts"], 4)
                                     if provider_stats["attempts"] else 0.0),
            "spend_inr": round(sum(row.cost_inr for row in provider_stats["served"]), 6),
            **_lat_stats([row for row in provider_stats["served"] if row.status == 200]),
        } for provider_name, provider_stats in providers.items()),
            key=lambda provider_summary: -provider_summary["served"]),
        "series": series,
    }


async def load_rows(since: datetime, team: str | None = None) -> list:
    query = select(Trace).where(Trace.ts >= since).order_by(Trace.ts.desc()).limit(MAX_ROWS)
    if team:
        query = query.where(Trace.team_name == team)
    async with SessionLocal() as session:
        return list((await session.scalars(query)).all())


@router.get("/api/metrics", dependencies=[Depends(require_admin)])
async def metrics(request: Request, window: str = "1h", team: str | None = None):
    span, bucket_seconds = WINDOWS.get(window, WINDOWS["1h"])
    since = datetime.now(timezone.utc) - span
    rows = await load_rows(since, team)
    response = {"window": window, "since": since.isoformat(), **summarize(rows, bucket_seconds, since)}
    app_state = request.app.state
    trace_queue = app_state.trace_queue
    response["pipeline"] = {
        "queue_lag": await trace_queue.lag() if hasattr(trace_queue, "lag") else len(getattr(trace_queue, "items", ())),
        "dropped": getattr(trace_queue, "dropped", 0),
        "written_by_inprocess_worker": app_state.trace_worker.written if app_state.trace_worker else None,
        "event_loop_lag": app_state.loop_monitor.snapshot(),  # how late the loop wakes up: blocked loop = slow requests
    }
    return response


def _trace_dict(trace: Trace, full: bool) -> dict:
    trace_dict = {column.name: getattr(trace, column.name) for column in Trace.__table__.columns}
    trace_dict["ts"] = trace.ts.isoformat()
    if not full:
        for field in ("attempts", "pii", "request_preview", "response_preview"):
            trace_dict.pop(field)
    return trace_dict


@router.get("/api/traces", dependencies=[Depends(require_admin)])
async def list_traces(limit: int = Query(default=50, le=500), team: str | None = None,
                      session: str | None = None, errors_only: bool = False):
    query = select(Trace).order_by(Trace.ts.desc()).limit(limit)
    if team:
        query = query.where(Trace.team_name == team)
    if session:
        query = query.where(Trace.agent_session == session)
    if errors_only:
        query = query.where(Trace.status >= 400)
    async with SessionLocal() as db_session:
        rows = (await db_session.scalars(query)).all()
    return {"data": [_trace_dict(trace, full=bool(session)) for trace in rows]}


@router.get("/api/traces/{trace_id}", dependencies=[Depends(require_admin)])
async def get_trace(trace_id: str):
    async with SessionLocal() as session:
        trace = await session.get(Trace, trace_id)
    if trace is None:
        raise openai_error(404, "Trace not found.", "not_found")
    return _trace_dict(trace, full=True)


_DASHBOARD = Path(__file__).resolve().parent.parent / "static" / "dashboard.html"


@router.get("/dashboard", response_class=HTMLResponse, dependencies=[Depends(require_admin)])
async def dashboard():
    return HTMLResponse(_DASHBOARD.read_text(encoding="utf-8"))
