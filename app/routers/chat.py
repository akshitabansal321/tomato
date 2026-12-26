"""POST /v1/chat/completions: the hot path."""
import json
import time
import uuid

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.auth import Principal, require_principal
from app.catalog import ModelInfo
from app.errors import openai_error
from app.providers.base import ProviderError
from app.routing import candidates, parse_chaos

router = APIRouter()


def _validate(body: dict) -> None:
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise openai_error(400, "'messages' must be a non-empty array.", "invalid_messages")
    for m in msgs:
        if not isinstance(m, dict) or "role" not in m:
            raise openai_error(400, "Each message needs a 'role'.", "invalid_messages")


def _sse(obj: dict | str) -> bytes:
    data = obj if isinstance(obj, str) else json.dumps(obj, separators=(",", ":"))
    return f"data: {data}\n\n".encode()


@router.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    principal: Principal = Depends(require_principal),
    x_tomato_chaos: str | None = Header(default=None),
):
    try:
        body = await request.json()
    except ValueError:
        raise openai_error(400, "Request body must be JSON.", "invalid_json")
    if not isinstance(body, dict):
        raise openai_error(400, "Request body must be a JSON object.", "invalid_json")
    _validate(body)

    reg = request.app.state.registry
    chaos = parse_chaos(x_tomato_chaos)
    request_id = "req_" + uuid.uuid4().hex[:16]
    cands = candidates(reg, body.get("model"), principal.routing_policy)
    if not cands:
        raise openai_error(503, "No providers configured.", "no_providers")

    # M1: single attempt. M2 replaces this with retries, fallback and a circuit breaker.
    target: ModelInfo = cands[0]
    provider = reg.providers[target.provider]
    upstream_body = {**body, "model": target.model}
    headers = {"x-request-id": request_id, "x-tomato-provider": target.provider,
               "x-tomato-model": target.model}
    started = time.perf_counter()

    try:
        if target.provider in chaos:
            raise ProviderError(503, f"chaos: {target.provider} forced to fail")

        if not body.get("stream"):
            resp = await provider.complete(upstream_body)
            headers["x-tomato-upstream-ms"] = str(int((time.perf_counter() - started) * 1000))
            return JSONResponse(resp, headers=headers)

        agen = provider.stream(upstream_body)
        first = await agen.__anext__()  # errors here happen before any byte is sent
    except ProviderError as e:
        raise openai_error(e.status if e.status in (429, 504) else 502,
                           f"Upstream {target.provider} failed: {e.message}", "upstream_error",
                           headers={"x-request-id": request_id})
    except StopAsyncIteration:
        raise openai_error(502, f"Upstream {target.provider} returned an empty stream.", "upstream_error")

    want_usage = bool((body.get("stream_options") or {}).get("include_usage"))

    async def relay():
        usage = None
        try:
            chunk = first
            while True:
                if chunk.get("usage"):
                    usage = chunk["usage"]
                is_usage_only = not chunk.get("choices") and chunk.get("usage")
                if want_usage or not is_usage_only:
                    chunk.pop("x_groq", None)
                    yield _sse(chunk)
                chunk = await agen.__anext__()
        except StopAsyncIteration:
            pass
        except ProviderError as e:
            # Bytes already sent: report the failure in-band, OpenAI style
            yield _sse({"error": {"message": e.message, "type": "api_error", "code": "upstream_error"}})
        finally:
            await agen.aclose()
        # `usage` feeds budget accounting (M3) and traces (M7)
        yield _sse("[DONE]")

    return StreamingResponse(relay(), media_type="text/event-stream",
                             headers={**headers, "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/v1/models")
async def list_models(request: Request, _: Principal = Depends(require_principal)):
    reg = request.app.state.registry
    return {"object": "list", "data": [
        {"id": m.model, "object": "model", "owned_by": m.provider} for m in reg.all_models()
    ] + [{"id": "auto", "object": "model", "owned_by": "tomato"}]}
