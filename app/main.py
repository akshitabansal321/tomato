from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.db import init_db
from app.providers.registry import build_registry
from app.routers import chat, eval_hooks


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    await init_db()
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(s.upstream_timeout_s, connect=5.0),
        limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
    )
    app.state.registry = build_registry(s, client)
    yield
    await client.aclose()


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
    return {"ok": True, "providers": request.app.state.registry.names()}
