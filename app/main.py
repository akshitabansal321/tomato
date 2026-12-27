import logging
from contextlib import asynccontextmanager

import httpx
import redis.asyncio as aioredis
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.breaker import CircuitBreaker, FailoverStore, MemoryStore, RedisStore
from app.config import Settings, get_settings
from app.db import init_db
from app.guardrails import install_log_redaction
from app.limits import Limits, MemoryLimits, RedisLimits
from app.providers.registry import build_registry
from app.routers import chat, eval_hooks
from app.tasks import drain

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
install_log_redaction()


def build_breaker(s: Settings, redis) -> CircuitBreaker:
    store = FailoverStore(RedisStore(redis), MemoryStore()) if redis is not None else MemoryStore()
    return CircuitBreaker(store, s.breaker_threshold, s.breaker_cooldown_s,
                          s.breaker_window_s, s.breaker_probe_ttl_s)


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    await init_db()
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(s.upstream_timeout_s, connect=5.0),
        limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
    )
    # Short socket timeouts: a slow Redis must not stall the hot path
    redis = (aioredis.from_url(s.redis_url, socket_timeout=0.25, socket_connect_timeout=0.25)
             if s.state_backend == "redis" else None)
    app.state.settings = s
    app.state.redis = redis
    app.state.registry = build_registry(s, client)
    app.state.breaker = build_breaker(s, redis)
    app.state.limits = (Limits(RedisLimits(redis), MemoryLimits(), s.budget_period) if redis is not None
                        else Limits(MemoryLimits(), None, s.budget_period))
    yield
    await drain()
    await client.aclose()
    if redis is not None:
        await redis.aclose()


app = FastAPI(title="Tomato AI Gateway", lifespan=lifespan)
app.include_router(chat.router)
if get_settings().eval_hooks_enabled:
    app.include_router(eval_hooks.router)


@app.exception_handler(HTTPException)
async def http_error(_: Request, exc: HTTPException):
    body = exc.detail if isinstance(exc.detail, dict) else {
        "error": {"message": str(exc.detail), "type": "invalid_request_error", "code": None}}
    return JSONResponse(body, status_code=exc.status_code, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    return JSONResponse({"error": {"message": str(exc.errors()), "type": "invalid_request_error",
                                   "code": "invalid_body"}}, status_code=400)


@app.get("/healthz")
async def healthz(request: Request):
    st = request.app.state
    names = st.registry.names()
    return {"ok": True, "providers": names, "breakers": await st.breaker.status(names)}
