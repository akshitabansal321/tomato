import asyncio
import logging
import os
from contextlib import asynccontextmanager

import httpx
import redis.asyncio as aioredis
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.breaker import CircuitBreaker, FailoverStore, MemoryStore, RedisStore
from app.auth import warm_auth_cache
from app.config import Settings, get_settings
from app.db import init_db
from app.guardrails import install_log_redaction
from app.limits import Limits, MemoryLimits, RedisLimits
from app.loopmonitor import LoopLagMonitor
from app.providers.registry import build_registry
from app.evals import EvalWorker
from app.prompts import PromptCache
from app.routers import chat, eval_hooks, observability, prompts
from app.semantic_cache import (HashingEmbedder, MemoryCacheStore, OpenAICompatEmbedder, RedisCacheStore,
                                SemanticCache)
from app.tasks import drain
from app.trace_worker import TraceWorker
from app.tracing import MemoryQueue, RedisStreamQueue

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
install_log_redaction()


async def warm_hot_path(redis) -> None:
    """Pays first-request costs at startup: known API keys into the cache, Redis connections opened.
    Without this, the first burst of traffic after a deploy opens dozens of connections at once."""
    loaded = await warm_auth_cache()
    if redis is not None:
        try:
            await asyncio.gather(*(redis.ping() for _ in range(32)))
        except Exception as error:  # Redis down at boot: the gateway still starts and degrades
            logging.getLogger("tomato.startup").warning("redis warmup skipped: %s", error)
    logging.getLogger("tomato.startup").info("warmed %d api keys", loaded)


def build_semantic_cache(settings: Settings, client, redis) -> SemanticCache | None:
    if not settings.semantic_cache_enabled:
        return None
    use_gemini = settings.semantic_cache_embedder == "gemini" or (
        settings.semantic_cache_embedder == "auto" and settings.gemini_api_key)
    if use_gemini and settings.gemini_api_key:
        embedder = OpenAICompatEmbedder(
            client, "https://generativelanguage.googleapis.com/v1beta/openai", settings.gemini_api_key,
            settings.semantic_cache_embedding_model, settings.semantic_cache_embedding_dimensions,
            timeout_s=settings.semantic_cache_embed_timeout_s)
    else:
        embedder = HashingEmbedder(settings.semantic_cache_embedding_dimensions)
    store = RedisCacheStore(redis) if redis is not None else MemoryCacheStore()
    return SemanticCache(store, embedder, settings.semantic_cache_similarity_threshold,
                         settings.semantic_cache_ttl_seconds, settings.semantic_cache_max_entries_per_context)


def build_breaker(settings: Settings, redis) -> CircuitBreaker:
    store = FailoverStore(RedisStore(redis), MemoryStore()) if redis is not None else MemoryStore()
    return CircuitBreaker(store, settings.breaker_threshold, settings.breaker_cooldown_s,
                          settings.breaker_window_s, settings.breaker_probe_ttl_s)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    await init_db()
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(settings.upstream_timeout_s, connect=5.0),
        limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
    )
    # Short socket timeouts: a slow Redis must not stall the hot path
    redis = (aioredis.from_url(settings.redis_url, socket_timeout=0.25, socket_connect_timeout=0.25)
             if settings.state_backend == "redis" else None)
    app.state.settings = settings
    app.state.redis = redis
    app.state.registry = build_registry(settings, client)
    app.state.breaker = build_breaker(settings, redis)
    app.state.limits = (Limits(RedisLimits(redis), MemoryLimits(), settings.budget_period) if redis is not None
                        else Limits(MemoryLimits(), None, settings.budget_period))

    # Traces: the gateway publishes, a worker writes. The worker gets its own Redis client
    # because XREADGROUP blocks longer than the hot-path socket timeout.
    worker_redis = None
    if redis is not None:
        app.state.trace_queue = RedisStreamQueue(redis, maxlen=settings.trace_stream_maxlen)
        if settings.trace_worker_inprocess:
            worker_redis = aioredis.from_url(settings.redis_url)
            worker_queue = RedisStreamQueue(worker_redis, maxlen=settings.trace_stream_maxlen, consumer=f"inproc-{os.getpid()}")
    else:
        app.state.trace_queue = worker_queue = MemoryQueue()
    app.state.trace_worker = TraceWorker(worker_queue) if settings.trace_worker_inprocess else None
    worker_task = (asyncio.create_task(app.state.trace_worker.run())
                   if app.state.trace_worker and settings.trace_worker_autostart else None)

    await warm_hot_path(redis)
    app.state.loop_monitor = LoopLagMonitor()
    loop_monitor_task = asyncio.create_task(app.state.loop_monitor.run())
    app.state.prompt_cache = PromptCache(settings.prompt_cache_ttl_s)
    app.state.semantic_cache = build_semantic_cache(settings, client, redis)
    app.state.eval_worker = EvalWorker(app, settings) if settings.eval_worker_inprocess else None
    eval_task = (asyncio.create_task(app.state.eval_worker.run())
                 if app.state.eval_worker and settings.eval_worker_autostart else None)
    yield
    loop_monitor_task.cancel()
    if eval_task:
        app.state.eval_worker.stop()
        eval_task.cancel()
        await asyncio.gather(eval_task, return_exceptions=True)
    await drain()
    if worker_task:
        app.state.trace_worker.stop()
        worker_task.cancel()
        await asyncio.gather(worker_task, return_exceptions=True)
    await client.aclose()
    if redis is not None:
        await redis.aclose()
    if worker_redis is not None:
        await worker_redis.aclose()


app = FastAPI(title="Tomato AI Gateway", lifespan=lifespan)
app.include_router(chat.router)
app.include_router(observability.router)
app.include_router(prompts.router)
if get_settings().eval_hooks_enabled:
    app.include_router(eval_hooks.router)


@app.exception_handler(HTTPException)
async def http_error(_request: Request, exception: HTTPException):
    body = exception.detail if isinstance(exception.detail, dict) else {
        "error": {"message": str(exception.detail), "type": "invalid_request_error", "code": None}}
    return JSONResponse(body, status_code=exception.status_code, headers=exception.headers)


@app.exception_handler(RequestValidationError)
async def validation_error(_request: Request, exception: RequestValidationError):
    return JSONResponse({"error": {"message": str(exception.errors()), "type": "invalid_request_error",
                                   "code": "invalid_body"}}, status_code=400)


@app.get("/healthz")
async def healthz(request: Request):
    state = request.app.state
    names = state.registry.names()
    return {"ok": True, "providers": names, "breakers": await state.breaker.status(names)}
