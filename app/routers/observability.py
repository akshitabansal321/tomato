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


def pct(sorted_vals: list[float], p: float) -> float | None:
    """Nearest-rank percentile."""
    if not sorted_vals:
        return None
    k = max(0, math.ceil(p / 100 * len(sorted_vals)) - 1)
    return round(sorted_vals[k], 2)


def _lat_stats(rows) -> dict:
    lat = sorted(r.latency_ms for r in rows)
    return {"p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95)}


def _is_error(r) -> bool:
    return r.status >= 500 or r.error_code == "midstream_error"


def summarize(rows: list, bucket_s: int, since: datetime) -> dict:
    n = len(rows)
    ok = [r for r in rows if r.status == 200]
    errors = sum(_is_error(r) for r in rows)
    rejected = sum(400 <= r.status < 500 for r in rows)
    overhead = sorted(r.overhead_ms for r in ok)
    ttft = sorted(r.ttft_ms for r in ok if r.ttft_ms is not None)

    teams: dict[str, list] = defaultdict(list)
    providers: dict[str, dict] = defaultdict(lambda: {"served": [], "attempts": 0, "failures": 0})
    for r in rows:
        teams[r.team_name].append(r)
        if r.provider:
            providers[r.provider]["served"].append(r)
        for a in r.attempts or ():
            if a.get("note") == "chaos":
                continue  # synthetic failures say nothing about provider health
            p = providers[a.get("provider")]
            p["attempts"] += 1
            p["failures"] += 0 if a.get("ok") else 1

    buckets: dict[int, list] = defaultdict(list)
    for r in rows:
        ts = r.ts if r.ts.tzinfo else r.ts.replace(tzinfo=timezone.utc)
        buckets[int(ts.timestamp() // bucket_s * bucket_s)].append(r)
    start = int(since.timestamp() // bucket_s * bucket_s)
    end = int(datetime.now(timezone.utc).timestamp() // bucket_s * bucket_s)
    series = []
    for b in range(start, end + 1, bucket_s):
        rs = buckets.get(b, [])
        lat = sorted(r.latency_ms for r in rs if r.status == 200)
        series.append({"t": datetime.fromtimestamp(b, timezone.utc).isoformat(), "requests": len(rs),
                       "errors": sum(_is_error(r) for r in rs), "p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95),
                       "spend_inr": round(sum(r.cost_inr for r in rs), 6)})

    return {
        "requests": n,
        "error_rate": round(errors / n, 4) if n else 0.0,
        "rejected_rate": round(rejected / n, 4) if n else 0.0,  # 4xx: limits, budgets, policy
        "latency": _lat_stats(ok),
        "gateway_overhead": {"p50_ms": pct(overhead, 50), "p95_ms": pct(overhead, 95)},
        "ttft": {"p50_ms": pct(ttft, 50), "p95_ms": pct(ttft, 95)},
        "spend_inr": round(sum(r.cost_inr for r in rows), 6),
        "tokens": sum(r.total_tokens for r in rows),
        "cache_hit_rate": round(sum(r.cache_hit for r in ok) / len(ok), 4) if ok else 0.0,
        "fallback_rate": round(sum(r.fallback for r in ok) / len(ok), 4) if ok else 0.0,
        "by_team": sorted(({
            "team": t, "requests": len(rs), "spend_inr": round(sum(r.cost_inr for r in rs), 6),
            "tokens": sum(r.total_tokens for r in rs),
            "error_rate": round(sum(_is_error(r) for r in rs) / len(rs), 4),
            **_lat_stats([r for r in rs if r.status == 200]),
        } for t, rs in teams.items()), key=lambda x: -x["spend_inr"]),
        "by_provider": sorted(({
            "provider": p, "served": len(v["served"]), "attempts": v["attempts"],
            "attempt_failure_rate": round(v["failures"] / v["attempts"], 4) if v["attempts"] else 0.0,
            "spend_inr": round(sum(r.cost_inr for r in v["served"]), 6),
            **_lat_stats([r for r in v["served"] if r.status == 200]),
        } for p, v in providers.items()), key=lambda x: -x["served"]),
        "series": series,
    }


async def load_rows(since: datetime, team: str | None = None) -> list:
    q = select(Trace).where(Trace.ts >= since).order_by(Trace.ts.desc()).limit(MAX_ROWS)
    if team:
        q = q.where(Trace.team_name == team)
    async with SessionLocal() as s:
        return list((await s.scalars(q)).all())


@router.get("/api/metrics", dependencies=[Depends(require_admin)])
async def metrics(request: Request, window: str = "1h", team: str | None = None):
    span, bucket_s = WINDOWS.get(window, WINDOWS["1h"])
    since = datetime.now(timezone.utc) - span
    rows = await load_rows(since, team)
    out = {"window": window, "since": since.isoformat(), **summarize(rows, bucket_s, since)}
    st = request.app.state
    q = st.trace_queue
    out["pipeline"] = {
        "queue_lag": await q.lag() if hasattr(q, "lag") else len(getattr(q, "items", ())),
        "dropped": getattr(q, "dropped", 0),
        "written_by_inprocess_worker": st.trace_worker.written if st.trace_worker else None,
    }
    return out


def _trace_dict(t: Trace, full: bool) -> dict:
    d = {c.name: getattr(t, c.name) for c in Trace.__table__.columns}
    d["ts"] = t.ts.isoformat()
    if not full:
        for k in ("attempts", "pii", "request_preview", "response_preview"):
            d.pop(k)
    return d


@router.get("/api/traces", dependencies=[Depends(require_admin)])
async def list_traces(limit: int = Query(default=50, le=500), team: str | None = None,
                      session: str | None = None, errors_only: bool = False):
    q = select(Trace).order_by(Trace.ts.desc()).limit(limit)
    if team:
        q = q.where(Trace.team_name == team)
    if session:
        q = q.where(Trace.agent_session == session)
    if errors_only:
        q = q.where(Trace.status >= 400)
    async with SessionLocal() as s:
        rows = (await s.scalars(q)).all()
    return {"data": [_trace_dict(t, full=bool(session)) for t in rows]}


@router.get("/api/traces/{trace_id}", dependencies=[Depends(require_admin)])
async def get_trace(trace_id: str):
    async with SessionLocal() as s:
        t = await s.get(Trace, trace_id)
    if t is None:
        raise openai_error(404, "Trace not found.", "not_found")
    return _trace_dict(t, full=True)


_DASHBOARD = Path(__file__).resolve().parent.parent / "static" / "dashboard.html"


@router.get("/dashboard", response_class=HTMLResponse, dependencies=[Depends(require_admin)])
async def dashboard():
    return HTMLResponse(_DASHBOARD.read_text(encoding="utf-8"))
