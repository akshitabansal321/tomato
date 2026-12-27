"""POST /v1/chat/completions: the hot path."""
import asyncio
import json
import logging
import time
import uuid
from collections import Counter

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.auth import Principal, require_principal
from app.errors import openai_error
from app.executor import execute
from app.guardrails import (find_blocked_topic, output_schema, redact_body,
                            repair_messages, validate_output)
from app.limits import INR_EXCEEDED, RPM_EXCEEDED, Decision
from app.providers.base import Provider, ProviderError
from app.routing import candidates, parse_chaos
from app.tasks import spawn
from app.tracing import TraceCtx
from app.usage import Usage, estimate_prompt_tokens, from_provider, requested_completion_tokens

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


def _chars_to_tokens(text_or_len) -> int:
    n = text_or_len if isinstance(text_or_len, int) else len(text_or_len)
    return max(1, n // 4) if n else 0


def _inr(x: float) -> str:
    # 2 decimals for normal amounts, significant digits for tiny ones
    return f"{x:.2f}" if x >= 1 or x == 0 else f"{x:.3g}"


def _limit_error(dec: Decision, p: Principal, headers: dict):
    if dec.code == RPM_EXCEEDED:
        return openai_error(
            429, f"Rate limit reached for this API key: {p.rpm} requests per minute. "
                 f"Retry in {dec.retry_after_s}s.",
            "rate_limit_exceeded", "rate_limit_error",
            headers={**headers, "Retry-After": str(dec.retry_after_s),
                     "x-ratelimit-reset-requests": f"{dec.retry_after_s}s"})
    if dec.code == INR_EXCEEDED:
        msg = (f"Team '{p.team_name}' has used its budget: spent ₹{_inr(dec.spent_inr)} "
               f"of ₹{_inr(p.budget_inr)} this period.")
    else:
        msg = (f"Team '{p.team_name}' has used its token budget: {dec.spent_tokens} "
               f"of {p.budget_tokens} tokens this period.")
    return openai_error(429, msg, "budget_exceeded", "insufficient_quota", headers=headers)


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
    x_tomato_session: str | None = Header(default=None),
):
    """Thin wrapper: every outcome, including errors, produces exactly one trace."""
    started = time.perf_counter()
    request_id = "req_" + uuid.uuid4().hex[:16]
    tr = TraceCtx(request.app.state.trace_queue, request_id, principal, started)
    if x_tomato_session:
        tr.set(agent_session=x_tomato_session[:80])
    try:
        resp = await _handle(request, principal, x_tomato_chaos, request_id, tr)
    except HTTPException as e:
        detail = e.detail if isinstance(e.detail, dict) else {}
        tr.set(status=e.status_code, error_code=(detail.get("error") or {}).get("code"))
        if getattr(e, "attempts", None):
            tr.set(attempts=[a.as_dict() for a in e.attempts])
        tr.emit()
        raise
    except Exception:
        tr.set(status=500, error_code="internal_error")
        tr.emit()
        raise
    if not tr.deferred:
        tr.emit()
    return resp


async def _handle(request: Request, principal: Principal, x_tomato_chaos: str | None,
                  request_id: str, tr: TraceCtx):
    try:
        body = await request.json()
    except ValueError:
        raise openai_error(400, "Request body must be JSON.", "invalid_json")
    if not isinstance(body, dict):
        raise openai_error(400, "Request body must be a JSON object.", "invalid_json")
    _validate(body)
    tr.set(requested_model=str(body.get("model"))[:120] if body.get("model") else None,
           stream=bool(body.get("stream")))

    st = request.app.state
    s = st.settings
    base_headers = {"x-request-id": request_id}

    # Guardrail 1: blocked topics. Checked on the original text, before anything is spent.
    topic = find_blocked_topic(body, principal.blocked_topics)
    if topic:
        raise openai_error(400, f"Request blocked by team policy: topic '{topic}' is not allowed.",
                           "blocked_topic", headers=base_headers)

    # Guardrail 2: PII never leaves the gateway. Everything below sees only the redacted body.
    pii: Counter = Counter()
    if s.pii_redaction:
        body, pii = redact_body(body)
    tr.set(pii=dict(pii))
    tr.preview_request(body)
    if pii:
        base_headers["x-tomato-pii-redacted"] = ",".join(f"{k}:{v}" for k, v in sorted(pii.items()))

    cands = candidates(st.registry, body.get("model"), principal.routing_policy)
    if not cands:
        raise openai_error(503, "No providers configured.", "no_providers", headers=base_headers)
    chaos = parse_chaos(x_tomato_chaos)
    schema = output_schema(body)
    stream = bool(body.get("stream"))
    want_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    # Schema output must be validated before the client sees it, so the upstream call is buffered
    upstream_stream = stream and schema is None
    if not upstream_stream:
        body = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}

    # Rate limit + budget check and cost reservation: one Redis round trip
    prompt_est = estimate_prompt_tokens(body)
    completion_est = requested_completion_tokens(body, s.completion_estimate_tokens)
    est_tokens = prompt_est + completion_est
    est_inr = max(c.cost_inr(prompt_est, completion_est, s.usd_to_inr) for c in cands[:3])
    dec = await st.limits.admit(principal.key_id, principal.rpm, principal.team_id,
                                principal.budget_inr, principal.budget_tokens, est_inr, est_tokens)
    rl_headers = {**base_headers,
                  "x-ratelimit-limit-requests": str(principal.rpm),
                  "x-ratelimit-remaining-requests": str(dec.rpm_remaining)}
    if not dec.ok:
        raise _limit_error(dec, principal, rl_headers)
    admitted_at = time.time()

    def settle(cost: float, tokens: int) -> None:
        """Swaps the reservation for the real cost. Runs in the background."""
        spawn(st.limits.settle(principal.team_id, est_inr, est_tokens, cost, tokens, admitted_at))

    def cost_of(model, usage: Usage) -> float:
        return model.cost_inr(usage.prompt_tokens, usage.completion_tokens, s.usd_to_inr)

    complete = _complete_call(s.upstream_timeout_s)
    call = _stream_call(s.first_token_timeout_s) if upstream_stream else complete
    try:
        result, target, attempts, breaker_state = await execute(
            st.registry, st.breaker, s, cands, chaos, body, call)
    except Exception as e:
        settle(0.0, 0)  # nothing was served, release the reservation
        if hasattr(e, "headers"):
            e.headers = {**(e.headers or {}), **rl_headers}
        raise

    def route_headers() -> dict:
        request.state.route = {"request_id": request_id, "provider": target.provider, "model": target.model,
                               "attempts": [a.as_dict() for a in attempts],
                               "fallback": target.model != cands[0].model or len(attempts) > 1}
        tr.set(provider=target.provider, model=target.model, attempts=request.state.route["attempts"],
               fallback=request.state.route["fallback"],
               upstream_ms=round(sum(a.ms for a in attempts), 2))
        return {**rl_headers, "x-tomato-provider": target.provider,
                "x-tomato-model": target.model, "x-tomato-attempts": str(len(attempts)),
                "x-tomato-fallback": str(request.state.route["fallback"]).lower()}

    if not upstream_stream:
        usage = _usage_of(result, prompt_est)
        cost, tokens = cost_of(target, usage), usage.total
        schema_state = None

        # Guardrail 3: JSON-schema output, with one automatic repair call
        if schema is not None and not _message(result).get("tool_calls"):
            content = _message(result).get("content")
            data, errors = validate_output(content, schema)
            schema_state = "valid"
            if errors:
                log.info("%s schema invalid on %s, repairing: %s", request_id, target.model, errors[:3])
                repair_body = {**body, "messages": repair_messages(body["messages"], content, errors, schema)}
                repair_cands = [target] + [c for c in cands if c.model != target.model]
                try:
                    result, target, more, _ = await execute(
                        st.registry, st.breaker, s, repair_cands, chaos, repair_body, complete)
                except Exception:
                    settle(cost, tokens)
                    raise
                attempts = attempts + more
                usage2 = _usage_of(result, estimate_prompt_tokens(repair_body))
                cost, tokens = cost + cost_of(target, usage2), tokens + usage2.total
                usage = Usage(usage.prompt_tokens + usage2.prompt_tokens,
                              usage.completion_tokens + usage2.completion_tokens,
                              "provider" if "estimated" not in (usage.source, usage2.source) else "estimated")
                data, errors = validate_output(_message(result).get("content"), schema)
                schema_state = "repaired"
            if errors:
                settle(cost, tokens)
                tr.set(cost_inr=cost, total_tokens=tokens, schema_state="failed")
                raise openai_error(502, "Model output did not match the JSON schema after one repair "
                                        "attempt: " + "; ".join(errors), "schema_validation_failed",
                                   headers=route_headers())
            _message(result)["content"] = json.dumps(data, ensure_ascii=False)  # strip fences/prose
            result["usage"] = {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
                               "total_tokens": usage.total}

        settle(cost, tokens)
        tr.set(prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens,
               total_tokens=usage.total, cost_inr=cost, usage_source=usage.source, schema_state=schema_state)
        msg = _message(result)
        tr.preview_response(msg.get("content") or (json.dumps(msg["tool_calls"]) if msg.get("tool_calls") else None))
        headers = route_headers()
        headers["x-tomato-cost-inr"] = f"{cost:.10f}"
        headers["x-tomato-usage-source"] = usage.source
        if schema_state:
            headers["x-tomato-schema"] = schema_state
        if not stream:
            return JSONResponse(result, headers=headers)
        return StreamingResponse(_replay_as_stream(result, want_usage), media_type="text/event-stream",
                                 headers={**headers, "Cache-Control": "no-cache"})

    headers = route_headers()
    first, agen = result
    tr.deferred = True
    ttft = (time.perf_counter() - tr.started) * 1000
    tr.set(ttft_ms=round(ttft, 2), overhead_ms=round(max(0.0, ttft - tr.rec.upstream_ms), 2))

    async def relay():
        usage = None
        streamed_chars = 0
        preview: list[str] = []
        try:
            chunk = first
            while True:
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for ch in chunk.get("choices") or ():
                    d = ch.get("delta") or {}
                    streamed_chars += len(d.get("content") or "")
                    if d.get("content") and streamed_chars <= 2000:
                        preview.append(d["content"])
                    for tc in d.get("tool_calls") or ():
                        streamed_chars += len((tc.get("function") or {}).get("arguments") or "")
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
            spawn(st.breaker.on_failure(target.provider, breaker_state))
            tr.set(error_code="midstream_error")
            yield _sse({"error": {"message": msg, "type": "api_error", "code": "upstream_error"}})
        finally:
            # Also runs when the client disconnects. Charge what was generated so far.
            u = from_provider(usage) or Usage(prompt_est, _chars_to_tokens(streamed_chars), "estimated")
            settle(cost_of(target, u), u.total)
            tr.set(prompt_tokens=u.prompt_tokens, completion_tokens=u.completion_tokens,
                   total_tokens=u.total, cost_inr=cost_of(target, u), usage_source=u.source)
            tr.preview_response("".join(preview))
            tr.emit()
            await agen.aclose()
        yield _sse("[DONE]")

    return StreamingResponse(relay(), media_type="text/event-stream",
                             headers={**headers, "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _message(resp: dict) -> dict:
    choices = resp.get("choices") or [{}]
    return choices[0].setdefault("message", {})


def _usage_of(resp: dict, prompt_est: int) -> Usage:
    return from_provider(resp.get("usage")) or Usage(
        prompt_est, _chars_to_tokens(json.dumps(resp.get("choices", []))), "estimated")


async def _replay_as_stream(resp: dict, want_usage: bool):
    """Sends a finished (validated) completion as OpenAI-style SSE chunks."""
    base = {"id": resp.get("id"), "object": "chat.completion.chunk",
            "created": resp.get("created"), "model": resp.get("model")}
    for i, ch in enumerate(resp.get("choices") or []):
        msg = ch.get("message") or {}
        yield _sse({**base, "choices": [{"index": i, "delta": {"role": "assistant", "content": ""},
                                         "finish_reason": None}]})
        delta = {"content": msg.get("content")} if msg.get("content") is not None else {}
        if msg.get("tool_calls"):
            delta["tool_calls"] = [{**tc, "index": j} for j, tc in enumerate(msg["tool_calls"])]
        yield _sse({**base, "choices": [{"index": i, "delta": delta, "finish_reason": None}]})
        yield _sse({**base, "choices": [{"index": i, "delta": {}, "finish_reason": ch.get("finish_reason")}]})
    if want_usage and resp.get("usage"):
        yield _sse({**base, "choices": [], "usage": resp["usage"]})
    yield _sse("[DONE]")


@router.get("/v1/usage")
async def team_usage(request: Request, p: Principal = Depends(require_principal)):
    """Current-period spend for the caller's team."""
    lim = request.app.state.limits
    inr, tokens = await lim.spent(p.team_id)
    return {
        "team": p.team_name, "period": lim.period,
        "spent_inr": round(inr, 8), "budget_inr": p.budget_inr,
        "remaining_inr": None if p.budget_inr is None else round(max(0.0, p.budget_inr - inr), 8),
        "tokens": tokens, "budget_tokens": p.budget_tokens,
        "rpm_limit": p.rpm,
    }


@router.get("/v1/models")
async def list_models(request: Request, _: Principal = Depends(require_principal)):
    reg = request.app.state.registry
    return {"object": "list", "data": [
        {"id": m.model, "object": "model", "owned_by": m.provider} for m in reg.all_models()
    ] + [{"id": "auto", "object": "model", "owned_by": "tomato"}]}
