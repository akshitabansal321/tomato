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
from app.prompts import PromptError, apply_prompt, parse_prompt_reference
from app.providers.base import Provider, ProviderError
from app.routing import candidates, parse_chaos
from app.semantic_cache import build_context_key, is_cache_eligible, is_storable, last_user_text
from app.tasks import spawn
from app.tracing import TraceCtx
from app.usage import Usage, estimate_prompt_tokens, from_provider, requested_completion_tokens

router = APIRouter()
log = logging.getLogger("tomato.chat")


def _validate(body: dict) -> None:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise openai_error(400, "'messages' must be a non-empty array.", "invalid_messages")
    for message in messages:
        if not isinstance(message, dict) or "role" not in message:
            raise openai_error(400, "Each message needs a 'role'.", "invalid_messages")


def _sse(payload: dict | str) -> bytes:
    data = payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"))
    return f"data: {data}\n\n".encode()


def _chars_to_tokens(text_or_len) -> int:
    char_count = text_or_len if isinstance(text_or_len, int) else len(text_or_len)
    return max(1, char_count // 4) if char_count else 0


def _inr(amount_inr: float) -> str:
    # 2 decimals for normal amounts, significant digits for tiny ones
    return f"{amount_inr:.2f}" if amount_inr >= 1 or amount_inr == 0 else f"{amount_inr:.3g}"


def _limit_error(decision: Decision, principal: Principal, headers: dict):
    if decision.code == RPM_EXCEEDED:
        return openai_error(
            429, f"Rate limit reached for this API key: {principal.rpm} requests per minute. "
                 f"Retry in {decision.retry_after_s}s.",
            "rate_limit_exceeded", "rate_limit_error",
            headers={**headers, "Retry-After": str(decision.retry_after_s),
                     "x-ratelimit-reset-requests": f"{decision.retry_after_s}s"})
    if decision.code == INR_EXCEEDED:
        message = (f"Team '{principal.team_name}' has used its budget: spent ₹{_inr(decision.spent_inr)} "
                   f"of ₹{_inr(principal.budget_inr)} this period.")
    else:
        message = (f"Team '{principal.team_name}' has used its token budget: {decision.spent_tokens} "
                   f"of {principal.budget_tokens} tokens this period.")
    return openai_error(429, message, "budget_exceeded", "insufficient_quota", headers=headers)


async def _apply_prompt_reference(app_state, principal: Principal, body: dict, trace: TraceCtx,
                                  base_headers: dict) -> dict:
    try:
        reference = parse_prompt_reference(body)
        if reference is None:
            return body
        prompt_name, requested_version, variables = reference
        resolved = await app_state.prompt_cache.resolve(principal.team_id, prompt_name, requested_version)
        if resolved is None:
            version_text = f" version {requested_version}" if requested_version is not None else " (no live version)"
            raise openai_error(404, f"Prompt '{prompt_name}'{version_text} not found for this team.",
                               "prompt_not_found", headers=base_headers)
        applied_body = apply_prompt(body, resolved, variables)
    except PromptError as error:
        raise openai_error(400, str(error), "invalid_prompt", headers=base_headers)
    trace.set(prompt_name=resolved.name, prompt_version=resolved.version)
    base_headers["x-tomato-prompt"] = f"{resolved.name}@{resolved.version}"
    return applied_body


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
        upstream_chunks = provider.stream(body)
        try:
            first_chunk = await asyncio.wait_for(upstream_chunks.__anext__(), first_token_timeout_s)
        except StopAsyncIteration:
            await upstream_chunks.aclose()
            raise ProviderError(502, f"{provider.name} returned an empty stream")
        except asyncio.TimeoutError:
            await upstream_chunks.aclose()
            raise ProviderError(504, f"{provider.name}: no first token in {first_token_timeout_s}s")
        except BaseException:
            await upstream_chunks.aclose()
            raise
        return first_chunk, upstream_chunks
    return call


@router.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    principal: Principal = Depends(require_principal),
    x_tomato_chaos: str | None = Header(default=None),
    x_tomato_session: str | None = Header(default=None),
    x_tomato_fallback: str | None = Header(default=None),
):
    """Thin wrapper: every outcome, including errors, produces exactly one trace."""
    started = time.perf_counter()
    request_id = "req_" + uuid.uuid4().hex[:16]
    trace = TraceCtx(request.app.state.trace_queue, request_id, principal, started)
    if x_tomato_session:
        trace.set(agent_session=x_tomato_session[:80])
    try:
        allow_fallback = (x_tomato_fallback or "").lower() not in ("off", "false", "0")
        response = await _handle(request, principal, x_tomato_chaos, request_id, trace, allow_fallback)
    except HTTPException as error:
        detail = error.detail if isinstance(error.detail, dict) else {}
        trace.set(status=error.status_code, error_code=(detail.get("error") or {}).get("code"))
        if getattr(error, "attempts", None):
            trace.set(attempts=[attempt.as_dict() for attempt in error.attempts])
        trace.emit()
        raise
    except Exception:
        trace.set(status=500, error_code="internal_error")
        trace.emit()
        raise
    if not trace.deferred:
        trace.emit()
    return response


async def _handle(request: Request, principal: Principal, x_tomato_chaos: str | None,
                  request_id: str, trace: TraceCtx, allow_fallback: bool = True):
    try:
        body = await request.json()
    except ValueError:
        raise openai_error(400, "Request body must be JSON.", "invalid_json")
    if not isinstance(body, dict):
        raise openai_error(400, "Request body must be a JSON object.", "invalid_json")

    app_state = request.app.state
    settings = app_state.settings
    base_headers = {"x-request-id": request_id}

    # Prompt registry: {"prompt": {"name", "version"?, "variables"}} renders the live (or pinned) version
    body = await _apply_prompt_reference(app_state, principal, body, trace, base_headers)
    _validate(body)
    trace.set(requested_model=str(body.get("model"))[:120] if body.get("model") else None,
              stream=bool(body.get("stream")))

    # Guardrail 1: blocked topics. Checked on the original text, before anything is spent.
    topic = find_blocked_topic(body, principal.blocked_topics)
    if topic:
        raise openai_error(400, f"Request blocked by team policy: topic '{topic}' is not allowed.",
                           "blocked_topic", headers=base_headers)

    # Guardrail 2: PII never leaves the gateway. Everything below sees only the redacted body.
    pii: Counter = Counter()
    if settings.pii_redaction:
        body, pii = redact_body(body)
    trace.set(pii=dict(pii))
    trace.preview_request(body)
    if pii:
        base_headers["x-tomato-pii-redacted"] = ",".join(f"{pii_type}:{count}" for pii_type, count in sorted(pii.items()))

    candidate_models = candidates(app_state.registry, body.get("model"), principal.routing_policy)
    if not candidate_models:
        raise openai_error(503, "No providers configured.", "no_providers", headers=base_headers)
    if not allow_fallback:
        # X-Tomato-Fallback: off pins the first candidate (evals compare exact models)
        candidate_models = candidate_models[:1]
    chaos = parse_chaos(x_tomato_chaos)
    schema = output_schema(body)

    stream = bool(body.get("stream"))
    want_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    # Schema output must be validated before the client sees it, so the upstream call is buffered
    upstream_stream = stream and schema is None
    if not upstream_stream:
        body = {field: value for field, value in body.items() if field not in ("stream", "stream_options")}

    # Rate limit + budget check and cost reservation: one Redis round trip
    estimated_prompt_tokens = estimate_prompt_tokens(body)
    estimated_completion_tokens = requested_completion_tokens(body, settings.completion_estimate_tokens)
    estimated_tokens = estimated_prompt_tokens + estimated_completion_tokens
    estimated_cost_inr = max(
        candidate.cost_inr(estimated_prompt_tokens, estimated_completion_tokens, settings.usd_to_inr)
        for candidate in candidate_models[:3])
    decision = await app_state.limits.admit(
        principal.key_id, principal.rpm, principal.team_id, principal.budget_inr,
        principal.budget_tokens, estimated_cost_inr, estimated_tokens)
    rate_limit_headers = {**base_headers,
                          "x-ratelimit-limit-requests": str(principal.rpm),
                          "x-ratelimit-remaining-requests": str(decision.rpm_remaining)}
    if not decision.ok:
        raise _limit_error(decision, principal, rate_limit_headers)
    admitted_at = time.time()

    def settle(cost: float, tokens: int) -> None:
        """Swaps the reservation for the real cost. Runs in the background."""
        spawn(app_state.limits.settle(principal.team_id, estimated_cost_inr, estimated_tokens,
                                      cost, tokens, admitted_at))

    def cost_of(model, usage: Usage) -> float:
        return model.cost_inr(usage.prompt_tokens, usage.completion_tokens, settings.usd_to_inr)

    # Semantic cache. After limits, so cached answers still count toward RPM and budget checks. A hit
    # reserves nothing and costs nothing. Chaos requests skip it so fallback is really exercised.
    semantic_cache = app_state.semantic_cache
    cache_header = (request.headers.get("x-tomato-cache") or "").lower()
    cache_usable = (semantic_cache is not None and cache_header != "off" and not chaos
                    and is_cache_eligible(body))
    cache_context_key = cache_query_text = cache_embedding = None
    if cache_usable:
        cache_query_text = last_user_text(body["messages"])
        cache_context_key = build_context_key(
            principal.team_id, body,
            f"{trace.record.prompt_name}@{trace.record.prompt_version}" if trace.record.prompt_name else None)
        cache_embedding = await semantic_cache.embed(cache_query_text)
        cache_hit = (await semantic_cache.lookup(principal.team_id, cache_context_key, cache_query_text,
                                                 cache_embedding) if cache_embedding is not None else None)
        if cache_hit is not None:
            settle(0.0, 0)  # release the reservation: nothing was spent
            cached_completion = cache_hit.completion
            trace.set(cache_hit=True, provider="cache", model=cached_completion.get("model"),
                      cost_inr=0.0, usage_source="cache")
            cached_message = _message(cached_completion)
            trace.preview_response(cached_message.get("content"))
            hit_headers = {**rate_limit_headers, "x-tomato-cache": "hit",
                           "x-tomato-cache-similarity": f"{cache_hit.similarity:.4f}",
                           "x-tomato-cost-inr": "0"}
            if not stream:
                return JSONResponse(cached_completion, headers=hit_headers)
            return StreamingResponse(_replay_as_stream(cached_completion, want_usage),
                                     media_type="text/event-stream",
                                     headers={**hit_headers, "Cache-Control": "no-cache"})
        rate_limit_headers["x-tomato-cache"] = "miss"

    complete = _complete_call(settings.upstream_timeout_s)
    call = _stream_call(settings.first_token_timeout_s) if upstream_stream else complete
    try:
        result, target, attempts, breaker_state = await execute(
            app_state.registry, app_state.breaker, settings, candidate_models, chaos, body, call)
    except Exception as error:
        settle(0.0, 0)  # nothing was served, release the reservation
        if hasattr(error, "headers"):
            error.headers = {**(error.headers or {}), **rate_limit_headers}
        raise

    def route_headers() -> dict:
        request.state.route = {"request_id": request_id, "provider": target.provider, "model": target.model,
                               "attempts": [attempt.as_dict() for attempt in attempts],
                               "fallback": target.model != candidate_models[0].model or len(attempts) > 1}
        trace.set(provider=target.provider, model=target.model, attempts=request.state.route["attempts"],
                  fallback=request.state.route["fallback"],
                  upstream_ms=round(sum(attempt.ms for attempt in attempts), 2))
        return {**rate_limit_headers, "x-tomato-provider": target.provider,
                "x-tomato-model": target.model, "x-tomato-attempts": str(len(attempts)),
                "x-tomato-fallback": str(request.state.route["fallback"]).lower()}

    if not upstream_stream:
        usage = _usage_of(result, estimated_prompt_tokens)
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
                repair_candidates = [target] + [candidate for candidate in candidate_models if candidate.model != target.model]
                try:
                    result, target, repair_attempts, _ = await execute(
                        app_state.registry, app_state.breaker, settings, repair_candidates, chaos, repair_body, complete)
                except Exception:
                    settle(cost, tokens)
                    raise
                attempts = attempts + repair_attempts
                repair_usage = _usage_of(result, estimate_prompt_tokens(repair_body))
                cost, tokens = cost + cost_of(target, repair_usage), tokens + repair_usage.total
                usage = Usage(usage.prompt_tokens + repair_usage.prompt_tokens,
                              usage.completion_tokens + repair_usage.completion_tokens,
                              "provider" if "estimated" not in (usage.source, repair_usage.source) else "estimated")
                data, errors = validate_output(_message(result).get("content"), schema)
                schema_state = "repaired"
            if errors:
                settle(cost, tokens)
                trace.set(cost_inr=cost, total_tokens=tokens, schema_state="failed")
                raise openai_error(502, "Model output did not match the JSON schema after one repair "
                                        "attempt: " + "; ".join(errors), "schema_validation_failed",
                                   headers=route_headers())
            _message(result)["content"] = json.dumps(data, ensure_ascii=False)  # strip fences/prose
            result["usage"] = {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
                               "total_tokens": usage.total}

        settle(cost, tokens)
        trace.set(prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens,
                  total_tokens=usage.total, cost_inr=cost, usage_source=usage.source, schema_state=schema_state)
        message = _message(result)
        tool_calls_text = json.dumps(message["tool_calls"]) if message.get("tool_calls") else None
        trace.preview_response(message.get("content") or tool_calls_text)
        headers = route_headers()
        headers["x-tomato-cost-inr"] = f"{cost:.10f}"
        headers["x-tomato-usage-source"] = usage.source
        if schema_state:
            headers["x-tomato-schema"] = schema_state
        if cache_embedding is not None and schema_state != "failed" and is_storable(result):
            spawn(semantic_cache.store_answer(principal.team_id, cache_context_key, cache_query_text,
                                              cache_embedding, result))
        if not stream:
            return JSONResponse(result, headers=headers)
        return StreamingResponse(_replay_as_stream(result, want_usage), media_type="text/event-stream",
                                 headers={**headers, "Cache-Control": "no-cache"})

    headers = route_headers()
    first_chunk, upstream_chunks = result
    trace.deferred = True
    time_to_first_token_ms = (time.perf_counter() - trace.started) * 1000
    gateway_overhead_ms = max(0.0, time_to_first_token_ms - trace.record.upstream_ms)
    trace.set(ttft_ms=round(time_to_first_token_ms, 2), overhead_ms=round(gateway_overhead_ms, 2))

    async def relay():
        usage = None
        streamed_chars = 0
        preview: list[str] = []
        try:
            chunk = first_chunk
            while True:
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or ():
                    delta = choice.get("delta") or {}
                    streamed_chars += len(delta.get("content") or "")
                    if delta.get("content") and streamed_chars <= 2000:
                        preview.append(delta["content"])
                    for tool_call in delta.get("tool_calls") or ():
                        streamed_chars += len((tool_call.get("function") or {}).get("arguments") or "")
                is_usage_only = not chunk.get("choices") and chunk.get("usage")
                if want_usage or not is_usage_only:
                    chunk.pop("x_groq", None)
                    yield _sse(chunk)
                chunk = await upstream_chunks.__anext__()
        except StopAsyncIteration:
            pass
        except Exception as error:
            # Bytes already sent, so no fallback is possible. Report in-band, OpenAI style.
            error_message = error.message if isinstance(error, ProviderError) else f"{type(error).__name__}: {error}"
            log.warning("%s mid-stream failure on %s: %s", request_id, target.provider, error_message)
            spawn(app_state.breaker.on_failure(target.provider, breaker_state))
            trace.set(error_code="midstream_error")
            yield _sse({"error": {"message": error_message, "type": "api_error", "code": "upstream_error"}})
        finally:
            # Also runs when the client disconnects. Charge what was generated so far.
            final_usage = from_provider(usage) or Usage(
                estimated_prompt_tokens, _chars_to_tokens(streamed_chars), "estimated")
            settle(cost_of(target, final_usage), final_usage.total)
            trace.set(prompt_tokens=final_usage.prompt_tokens, completion_tokens=final_usage.completion_tokens,
                      total_tokens=final_usage.total, cost_inr=cost_of(target, final_usage), usage_source=final_usage.source)
            trace.preview_response("".join(preview))
            trace.emit()
            await upstream_chunks.aclose()
        yield _sse("[DONE]")

    return StreamingResponse(relay(), media_type="text/event-stream",
                             headers={**headers, "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _message(completion: dict) -> dict:
    choices = completion.get("choices") or [{}]
    return choices[0].setdefault("message", {})


def _usage_of(completion: dict, estimated_prompt_tokens: int) -> Usage:
    return from_provider(completion.get("usage")) or Usage(
        estimated_prompt_tokens, _chars_to_tokens(json.dumps(completion.get("choices", []))), "estimated")


async def _replay_as_stream(completion: dict, want_usage: bool):
    """Sends a finished (validated) completion as OpenAI-style SSE chunks."""
    base = {"id": completion.get("id"), "object": "chat.completion.chunk",
            "created": completion.get("created"), "model": completion.get("model")}
    for choice_index, choice in enumerate(completion.get("choices") or []):
        message = choice.get("message") or {}
        yield _sse({**base, "choices": [{"index": choice_index, "delta": {"role": "assistant", "content": ""},
                                         "finish_reason": None}]})
        delta = {"content": message.get("content")} if message.get("content") is not None else {}
        if message.get("tool_calls"):
            delta["tool_calls"] = [{**tool_call, "index": tool_index} for tool_index, tool_call in enumerate(message["tool_calls"])]
        yield _sse({**base, "choices": [{"index": choice_index, "delta": delta, "finish_reason": None}]})
        yield _sse({**base, "choices": [{"index": choice_index, "delta": {}, "finish_reason": choice.get("finish_reason")}]})
    if want_usage and completion.get("usage"):
        yield _sse({**base, "choices": [], "usage": completion["usage"]})
    yield _sse("[DONE]")


@router.get("/v1/usage")
async def team_usage(request: Request, principal: Principal = Depends(require_principal)):
    """Current-period spend for the caller's team."""
    limits = request.app.state.limits
    spent_inr, tokens = await limits.spent(principal.team_id)
    return {
        "team": principal.team_name, "period": limits.period,
        "spent_inr": round(spent_inr, 8), "budget_inr": principal.budget_inr,
        "remaining_inr": None if principal.budget_inr is None else round(max(0.0, principal.budget_inr - spent_inr), 8),
        "tokens": tokens, "budget_tokens": principal.budget_tokens,
        "rpm_limit": principal.rpm,
    }


@router.get("/v1/models")
async def list_models(request: Request, _: Principal = Depends(require_principal)):
    registry = request.app.state.registry
    return {"object": "list", "data": [
        {"id": model.model, "object": "model", "owned_by": model.provider} for model in registry.all_models()
    ] + [{"id": "auto", "object": "model", "owned_by": "tomato"}]}
