# Tomato AI Platform

An OpenAI-compatible LLM gateway with routing, fallbacks, budgets, caching, guardrails, a prompt registry, evals and tracing.

## Status

| Milestone | Scope | State |
|---|---|---|
| 1 | M1 gateway: chat completions, SSE streaming, tool calls, per-team keys, eval test hooks | Done |
| 2 | M2 routing policies, retries with backoff, fallback, circuit breaker, chaos header | Next |

## Run locally (no Docker needed)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env          # add GROQ_API_KEY / GEMINI_API_KEY when you have them
.venv/bin/uvicorn app.main:app --port 8000
```

Check it with the OpenAI SDK: `.venv/bin/python -m scripts.smoke`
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
