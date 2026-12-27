"""POST /v1/chat/completions: the hot path."""
import asyncio
import json
import logging
import uuid

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.auth import Principal, require_principal
from app.errors import openai_error
from app.executor import execute
from app.providers.base import Provider, ProviderError
from app.routing import candidates, parse_chaos

router = APIRouter()
log = logging.getLogger("tomato.chat")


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


def _complete_call(timeout_s: float):
    async def call(provider: Provider, body: dict) -> dict:
        try:
            return await asyncio.wait_for(provider.complete(body), timeout_s)
        except asyncio.TimeoutError:
            raise ProviderError(504, f"{provider.name} timed out after {timeout_s}s")
    return call


def _stream_call(first_token_timeout_s: float):
    """Opens the upstream stream and waits for the first chunk. Failing here is still
    recoverable because nothing has been sent to the client yet."""
    async def call(provider: Provider, body: dict):
        agen = provider.stream(body)
        try:
            first = await asyncio.wait_for(agen.__anext__(), first_token_timeout_s)
        except StopAsyncIteration:
            await agen.aclose()
            raise ProviderError(502, f"{provider.name} returned an empty stream")
        except asyncio.TimeoutError:
            await agen.aclose()
            raise ProviderError(504, f"{provider.name}: no first token in {first_token_timeout_s}s")
        except BaseException:
            await agen.aclose()
            raise
        return first, agen
    return call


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

    st = request.app.state
    s = st.settings
    request_id = "req_" + uuid.uuid4().hex[:16]
    cands = candidates(st.registry, body.get("model"), principal.routing_policy)
    if not cands:
        raise openai_error(503, "No providers configured.", "no_providers")
    stream = bool(body.get("stream"))
    call = _stream_call(s.first_token_timeout_s) if stream else _complete_call(s.upstream_timeout_s)

    try:
        result, target, attempts, breaker_state = await execute(
            st.registry, st.breaker, s, cands, parse_chaos(x_tomato_chaos), body, call)
    except Exception as e:
        if hasattr(e, "headers"):
            e.headers = {**(e.headers or {}), "x-request-id": request_id}
        raise

    # Read by tracing (M7)
    request.state.route = {"request_id": request_id, "provider": target.provider, "model": target.model,
                           "attempts": [a.as_dict() for a in attempts],
                           "fallback": target.model != cands[0].model or len(attempts) > 1}
    headers = {"x-request-id": request_id, "x-tomato-provider": target.provider,
               "x-tomato-model": target.model, "x-tomato-attempts": str(len(attempts)),
               "x-tomato-fallback": str(request.state.route["fallback"]).lower()}

    if not stream:
        return JSONResponse(result, headers=headers)

    first, agen = result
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
        except Exception as e:
            # Bytes already sent, so no fallback is possible. Report in-band, OpenAI style.
            msg = e.message if isinstance(e, ProviderError) else f"{type(e).__name__}: {e}"
            log.warning("%s mid-stream failure on %s: %s", request_id, target.provider, msg)
            await st.breaker.on_failure(target.provider, breaker_state)
            yield _sse({"error": {"message": msg, "type": "api_error", "code": "upstream_error"}})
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
