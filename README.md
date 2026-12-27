# Tomato AI Platform

An OpenAI-compatible LLM gateway with routing, fallbacks, budgets, caching, guardrails, a prompt registry, evals and tracing.

## Status

| Milestone | Scope | State |
|---|---|---|
| 1 | M1 gateway: chat completions, SSE streaming, tool calls, per-team keys, eval test hooks | Done |
| 2 | M2 routing policies, retries with backoff, fallback, circuit breaker, chaos header | Done |
| 3 | M3 budgets (tokens and ₹), per-key RPM, usage accounting | Done |
| 4 | M5 guardrails: PII redaction, blocked topics, JSON-schema validation with repair | Done |
| 5 | M7 async trace pipeline, metrics API, dashboard | Done |
| 6 | M6 prompt registry, eval datasets, background eval runner, promotion | Done |
| 7 | M4 semantic cache | Next |

## Run locally (no Docker needed)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env          # add GROQ_API_KEY / GEMINI_API_KEY when you have them
.venv/bin/uvicorn app.main:app --port 8000
```

Check it with the OpenAI SDK: `.venv/bin/python -m scripts.smoke`
Chaos check (fails each provider in turn): `.venv/bin/python -m scripts.chaos`
Breaker state: `curl localhost:8000/healthz`
Dashboard: http://localhost:8000/dashboard (demo traffic: `.venv/bin/python -m scripts.traffic`)
Prompt and eval demo: `.venv/bin/python -m scripts.eval_demo`
Refund agent demo: `.venv/bin/python -m scripts.refund_agent`
Separate eval worker (optional): `EVAL_WORKER_INPROCESS=false` on the gateway, then `.venv/bin/python -m app.evals`
Separate trace worker (optional): `TRACE_WORKER_INPROCESS=false` on the gateway, then `.venv/bin/python -m app.trace_worker`
Run tests: `.venv/bin/pytest -q`
After adding real keys, see which model ids your account has: `.venv/bin/python -m scripts.list_models`

## API

`POST /v1/chat/completions` takes the same body as OpenAI's, including `stream: true`,
`stream_options.include_usage`, `tools` and `tool_choice`. Authenticate with `Authorization: Bearer <team key>`.

- `model` set to a known model id (see `GET /v1/models`) pins that model.
- Any other name, for example `"auto"`, routes by the team's policy: `cheapest`, `fastest` or `best_quality`.
- Response headers `x-tomato-provider`, `x-tomato-model` and `x-request-id` show where the request went.
- `X-Tomato-Chaos: fail-provider=<name>` makes the gateway treat that provider as failing for that request.

Test hooks (enabled by `EVAL_HOOKS_ENABLED=true`):

- `POST /api/eval/team` with optional `{"rpm", "budget_inr", "blocked_topics"}` returns `{"api_key"}`.
- `GET /api/eval/providers` returns `{"providers": [...]}`.

`GET /v1/usage` returns the caller's team spend for the current period: ₹, tokens, budget left.

## Providers

| Name | Type | Notes |
|---|---|---|
| `groq` | real, free tier | Enabled when `GROQ_API_KEY` is set |
| `gemini` | real, free tier | Enabled when `GEMINI_API_KEY` is set, through Gemini's OpenAI-compatible endpoint |
| `openrouter` | real, optional | `:free` models |
| `mock`, `mock-b` | offline | Deterministic, support streaming and tool calls. Used by tests and load tests. Excluded from `auto` routing when a real provider is configured |

Groq, Gemini and OpenRouter all speak the OpenAI chat API, so one adapter (`app/providers/openai_compat.py`) covers them.

## Layout

```
app/
  main.py               FastAPI app, error format, lifespan
  auth.py               API key hashing, Bearer auth with a short in-process cache
  catalog.py            model prices, quality and speed scores, policy ranking
  routing.py            chaos header parsing, candidate ordering
  providers/            OpenAI-compatible adapter, mock provider, registry
  routers/chat.py       /v1/chat/completions and /v1/models
  routers/eval_hooks.py /api/eval/*
scripts/                smoke test, model lister
tests/
```

## Design notes

- **Hot path:** auth (cached in memory for 30 s, so no DB hit per request), then candidate selection, then the provider call. Nothing else blocks the request.
- **Streaming and fallback:** the gateway reads the first upstream chunk before it sends any byte to the client. A provider that fails at connect time or on its first chunk can still be swapped out (M2). After the first byte, errors are sent in-band as an SSE `error` event.
- **Keys:** only the SHA-256 hash is stored. The plaintext key is returned once, at creation.

## Routing and resilience (M2)

Code: `app/executor.py`, `app/breaker.py`.

**Candidate order.** A known `model` goes first, followed by the rest in team-policy order. `auto` or any unknown name uses policy order only. Providers whose breaker is open go to the end of the list as a last resort. If every breaker is open, the gateway still tries them rather than failing outright.

**What each failure does.**

| Upstream result | Retry same model | Fall back | Counts toward breaker |
|---|---|---|---|
| 5xx, timeout, no first token in time | yes, once, with jittered exponential backoff | yes | yes |
| 429 | no, a rate limit won't clear in milliseconds | yes | no: providers rate-limit per model, so a busy model shouldn't take its siblings offline. The upstream `Retry-After` is passed on. |
| 401 / 403 (bad provider key) | no | yes, and skips that provider's other models | yes |
| 404 (unknown model) | no | yes | no, it's one model, not the provider |
| 400 / 422 | no | no, returned to the caller | no |
| `X-Tomato-Chaos: fail-provider=X` | no | yes | **no** |

Chaos failures don't count toward the breaker. Otherwise a grader's chaos test would open the breaker for every other team's real traffic.

Caps: at most `MAX_ATTEMPTS` (6) attempts per request and `REQUEST_DEADLINE_S` (60 s) in total. If every candidate fails, the gateway returns 503 `all_providers_failed`, or 429 if every attempt was rate limited. That 429's `Retry-After` is the shortest wait any provider asked for. The error message lists each attempt.

**Circuit breaker, one per provider.**
- *Closed → open:* after `BREAKER_THRESHOLD` (3) failures within `BREAKER_WINDOW_S` (60 s). A success resets the count.
- *Open:* the provider is skipped for `BREAKER_COOLDOWN_S` (30 s).
- *Half-open:* after the cooldown, one request takes the probe lock (Redis `SET NX EX`) and is let through. Other requests keep skipping the provider.
- *Probe succeeds → closed. Probe fails → open* for another cooldown.

State lives in Redis, so every gateway instance shares it. On the hot path, the check is one `MGET` for all providers and makes no writes while things are healthy. Redis calls time out after 250 ms. On any Redis error, the breaker drops to in-process memory, so a Redis outage can't fail requests.

**Streaming.** The gateway waits for the first upstream chunk (`FIRST_TOKEN_TIMEOUT_S`, 15 s) before it sends anything. Until then, failures fall back with nothing visible to the client. Once bytes have been sent, a failure is reported in-band as an SSE `error` event followed by `[DONE]`, and it counts toward the breaker. That point is where fallback ends on the hot path.

Response headers: `x-tomato-provider`, `x-tomato-model`, `x-tomato-attempts`, `x-tomato-fallback`, `x-request-id`.

## Budgets and rate limits (M3)

Code: `app/limits.py`, with accounting in `app/routers/chat.py`.

**Before the provider call: one atomic Redis Lua script, one round trip.**
1. **Per-key RPM** uses a sliding window: `previous_minute × (1 − fraction of current minute elapsed) + current_minute`. This avoids the 2× burst a fixed window allows at the minute boundary.
2. **Per-team budgets** in ₹ and in tokens: the request is rejected when `spent + reserved ≥ budget`.
3. If both checks pass, the script counts the request and **reserves** the estimated cost. The estimate is prompt length / 4 plus `max_tokens` (default 1024), priced at the most expensive of the top 3 candidates.

Rejected requests aren't counted, so a client retrying in a loop doesn't push its own reset time further out.

**After the response: settled in the background.** The reservation is released and the real cost is added. The real cost uses the provider's own `usage` numbers and the price of the model that actually served the request, which may be a fallback. Streams always ask the upstream for usage (`stream_options.include_usage`), even when the client doesn't, and strip that final usage chunk unless the client asked for it. If the provider sends no usage, or the client disconnects mid-stream, the gateway charges an estimate from the characters it streamed. The `x-tomato-usage-source` header says which one was used (`provider` or `estimated`).

**Why reserve?** If 20 parallel requests all checked `spent < budget` before any of them was charged, all 20 would pass. With reservations, only as many start as the remaining headroom allows. A team can overshoot by at most the gap between one request's estimate and its actual cost. A test covers this.

**Errors.** Both cases return 429 with OpenAI-style bodies:

| Case | `error.type` | `error.code` | Extra headers |
|---|---|---|---|
| RPM exceeded | `rate_limit_error` | `rate_limit_exceeded` | `Retry-After`, `x-ratelimit-reset-requests` |
| ₹ or token budget used up | `insufficient_quota` | `budget_exceeded` | none |
| Every upstream provider rate limited | `rate_limit_error` | `upstream_rate_limited` | `Retry-After` |

Every response includes `x-ratelimit-limit-requests` and `x-ratelimit-remaining-requests`. Non-streaming responses also include `x-tomato-cost-inr`.

**Settings.**
- Budget period: `BUDGET_PERIOD=month` (the default; counters reset each calendar month, UTC) or `total`.
- Prices: list prices per model in `app/catalog.py`, converted with `USD_TO_INR`. Free-tier calls are still charged at list price, so spend shows what the traffic would really cost.
- Redis down: limits fall back to per-process memory. Requests keep flowing, and limits are enforced per instance until Redis returns.

## Guardrails (M5)

Code: `app/guardrails.py`. Order inside `/v1/chat/completions`:
blocked-topic check → PII redaction → limits → provider → schema validation and repair.

**PII redaction.** Masking happens before anything else sees the request: routing, the provider, cost estimates and logs all get the masked copy.

| Type | Pattern | Example |
|---|---|---|
| Aadhaar | 12 digits, optional space or dash between groups of 4 | `2345 6789 0123` → `[REDACTED_AADHAAR]` |
| PAN | 5 letters, 4 digits, 1 letter | `ABCDE1234F` → `[REDACTED_PAN]` |
| Email | standard address | `ravi@gmail.com` → `[REDACTED_EMAIL]` |
| Phone | Indian mobile, optional `+91`, `0091` or `0` prefix, starts with 6–9; also `+CC` international numbers | `+91 98765 43210` → `[REDACTED_PHONE]` |

- **Coverage:** string content, multi-part `text` content, `tool` messages, and assistant `tool_calls` arguments.
- **Devanagari digits (०–९):** matched too, so Hindi text like `मेरा नंबर ९८७६५४३२१० है` is caught.
- **Response header:** `x-tomato-pii-redacted: EMAIL:1,PHONE:2` reports what was masked.
- **Logs:** a logging filter on every handler masks the same patterns in every log line, as a safety net.
- **One-way:** masking can't be undone, so the model never sees the real values.
- **Trade-offs:** 12-digit numbers in 4-4-4 form are treated as Aadhaar even without a valid checksum. Missing a real Aadhaar number is worse than masking an extra number. Order IDs, amounts and 6-digit pincodes are left alone.
- **Turning it off:** `PII_REDACTION=false`.

**Blocked topics.** Each team has its own `blocked_topics`, set through `POST /api/eval/team`.
- **What's checked:** user messages only, so a system prompt that says "never discuss X" doesn't block itself.
- **Matching:** case-insensitive, at word boundaries, with light stemming. `politics` also matches "political" and "politician", `crypto` matches "cryptocurrency", and `stock tips` matches "stock tip". `art` does not match "start".
- **Response:** `400` with `code: blocked_topic`, before rate limits or budgets are touched. A blocked request costs nothing and doesn't count toward RPM.

**JSON-schema output.** Applies to `response_format: {"type": "json_schema", ...}` (validated against the schema) and `{"type": "json_object"}` (must be an object).
1. **Validation:** the output is validated with `jsonschema` (Draft 2020-12). Code fences and prose around the JSON are tolerated and stripped.
2. **Repair:** if validation fails, the gateway makes one repair call. It sends the bad output, the validation errors and the schema back, first to the same model and then to the usual fallbacks. Header `x-tomato-schema: valid | repaired` says which happened.
3. **Still invalid:** returns `502` with `code: schema_validation_failed` and the errors. Invalid output is never returned with a 200.
4. **Cost:** both calls are charged. The `usage` in the response is the sum of both calls, so it matches the charge.
5. **Streaming:** with `stream: true` and a schema, the upstream call is buffered, validated, then replayed to the client as SSE chunks. The client never receives output that fails validation.
6. **Tool calls:** responses where the model calls a tool are not schema-checked.

## Observability (M7)

Code: `app/tracing.py`, `app/trace_worker.py`, `app/routers/observability.py`, `app/static/dashboard.html`.

```
gateway ──XADD (background task)──▶ Redis Stream tomato:traces ──XREADGROUP──▶ trace worker ──batch insert──▶ traces table
                                                                     ◀──XACK after commit──┘
```

**One trace per request**, including rejected and failed requests. Each trace records:
- `requested_model`, `policy`, and the `provider` and `model` that served the request
- every attempt, with status, ms and note (`chaos`, `probe`, `last_resort`)
- `fallback`, `cache_hit`, `stream`, `schema_state`
- tokens, `cost_inr` and `usage_source`
- `latency_ms`, `upstream_ms`, `overhead_ms` (gateway time with provider time removed) and `ttft_ms` for streams
- `status` and `error_code`
- PII counts, and request and response previews. Previews are masked again because a model can echo PII.
- `agent_session`, from the `X-Tomato-Session` header

**Never blocks a request.** The handler only schedules `XADD` as a background task and doesn't wait for it. If Redis is slow or down, the trace is dropped and counted in `pipeline.dropped` on the metrics endpoint, and the request is unaffected. A test covers this with a queue that hangs and one that raises. A stream response is traced when the stream ends, including when the client disconnects.

**At-least-once delivery, written once.** The worker reads through a consumer group and acks entries only after the database commit. If the worker crashes, its entries stay pending, and `XAUTOCLAIM` gives them to another worker after 60 s. Inserts use `ON CONFLICT DO NOTHING` on the request id, so a redelivered entry never creates a duplicate row. The stream is capped at about 100k entries with `MAXLEN ~`.

**Where the worker runs.**
- *In-process (default):* `TRACE_WORKER_INPROCESS=true`, for single-host deploys.
- *Separate service:* `python -m app.trace_worker`. Several workers can run at once because they share the consumer group.

**Metrics:** `GET /api/metrics?window=15m|1h|24h|7d&team=` returns:
- p50 and p95 latency, TTFT, and gateway overhead
- error rate (5xx and mid-stream failures) and 4xx rejected rate
- spend and tokens, by team and by provider
- per-provider attempt failure rate (chaos attempts excluded)
- fallback rate and cache hit rate
- a time series, and trace queue lag

**Traces:** `GET /api/traces?team=&session=&errors_only=` and `GET /api/traces/{id}`.

**Dashboard:** `GET /dashboard`. It auto-refreshes every 5 s, has team and window filters, and opens trace details on click.

**Admin auth:** set `ADMIN_TOKEN` and the dashboard and trace APIs require `Authorization: Bearer <token>` or `?token=`. They are open when it's unset, for local use only.

The traces table is the durable spend ledger. Redis budget counters are fast enforcement state, and their sum matches the traces exactly (a test checks this).

## Prompt registry and evals (M6)

Code: `app/prompts.py`, `app/evals.py`, `app/routers/prompts.py`. All endpoints use the team's API key and only see that team's prompts, datasets and runs.

**Prompts.**
- **Immutable versions:** a prompt is a named list of versions that never change once created. Each version holds `messages` with `{{variable}}` placeholders, plus an optional default `model` and `parameters` (`temperature`, `max_tokens`, `response_format`, `tools` and similar).
- **Live version:** exactly one version is live at a time. The first version goes live by itself, and later versions only go live when someone promotes them.
- **Audit trail:** every promotion records the from and to versions, the reason, the eval run it was based on, and the key that did it. `GET /api/prompts/{name}` shows this history, so it's always clear which version is live and why.

```bash
# create v1 (goes live) and v2 (doesn't)
curl -XPOST localhost:8000/api/prompts/refund-triage/versions -H "Authorization: Bearer $KEY" \
  -d '{"messages":[{"role":"system","content":"..."},{"role":"user","content":"Order {{order_id}}: {{complaint}}"}],
       "parameters":{"temperature":0}}'
# promote, or roll back, without a deploy
curl -XPOST localhost:8000/api/prompts/refund-triage/promote -H "Authorization: Bearer $KEY" \
  -d '{"version":2,"reason":"eval winner","eval_run_id":"..."}'
```

**Using a prompt in a call.** Any normal chat request can name a prompt:

```json
{"model": "auto", "prompt": {"name": "refund-triage", "variables": {"order_id": "ORD-1", "complaint": "cold"}}}
```

- **Version:** the live version is used unless `"version": N` pins one.
- **Rendering and defaults:** the template is rendered and placed before any `messages` the caller sends. The version's model applies when `model` is `auto`. The version's parameters apply unless the request sets them.
- **Visible in responses:** the response header `x-tomato-prompt: refund-triage@2` and the trace record the version that was used.
- **Errors:** a missing variable returns `400 invalid_prompt`. An unknown prompt or version returns `404 prompt_not_found`.
- **Short form:** `"prompt": "refund-triage", "prompt_variables": {...}` also works.
- **Speed:** a promotion takes effect on the next request in the same process, because the in-process cache is cleared, and within `PROMPT_CACHE_TTL_S` (5 s) on other instances. Live-version lookups are cached, so prompts add no database query to most requests.

**Evals.**
1. `POST /api/datasets` takes `{"name", "cases": [{"variables", "expected"}]}`. Datasets are immutable, so a re-run always measures the same thing.
2. `POST /api/evals` takes `{"prompt", "versions": [1, 2], "models": ["m1", "m2"], "dataset", "scorer"}`. The run is queued and the response returns immediately.
3. The **eval worker** claims the run with a compare-and-set update, so two workers never take the same run. It then runs every case × version × model combination with limited concurrency (`EVAL_CONCURRENCY`).
4. `GET /api/evals/{id}` returns the comparison report. There is one row per version and model, with `accuracy` (errors count as wrong), `accuracy_answered` (errors excluded), p50 and p95 latency, total and average ₹ cost, average tokens and errors. Rows are ranked by accuracy, then cost, then p95. The `recommendation` is the top row, and per-case results link to their trace ids.

**How the eval worker runs calls.**
- **Through the gateway:** each eval call is a real `/v1/chat/completions` request, made in-process with a key that exists only in memory. Guardrails, budgets, accounting and tracing all apply. Traces are grouped under `X-Tomato-Session: eval:<run id>`.
- **No fallback:** eval calls send `X-Tomato-Fallback: off`, so a failing model is recorded as an error instead of being quietly answered by another model. Any client can use that header.
- **Free-tier limits:** a 429 is retried, up to 4 times, after the `Retry-After` the provider sent, instead of being scored as a wrong answer. An empty output, usually a reasoning model that used all of `max_tokens` thinking, is reported as an error that names `finish_reason`.
- **Reasoning models:** give gpt-oss and Gemini 2.5 a few hundred `max_tokens` or more. Versions can set `reasoning_effort`.
- **Crash recovery:** results are saved per call, and the worker sends a heartbeat. If a worker dies, a run with no heartbeat for `EVAL_STALE_AFTER_S` is claimed again and resumes with only the calls that are still missing.
- **Where the worker runs:** inside the gateway process by default, or as its own process with `python -m app.evals`.

**Scorers.**

| Scorer | Rule |
|---|---|
| `exact` | Equal after trimming spaces and ignoring case |
| `contains` | Expected text appears in the output |
| `regex` | Output matches the pattern |
| `json_fields` | Output parsed as JSON. Partial credit per expected field. |
| `auto` | `json_fields` when the expected value is an object, otherwise `contains` |
