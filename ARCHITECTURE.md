# Architecture

## Overview

Tomato is an OpenAI-compatible LLM gateway. Clients talk to it exactly like they talk to OpenAI. Internally it routes requests across multiple providers, enforces budgets and rate limits, caches answers, redacts PII, and records every request for observability.

```
Client (OpenAI SDK / curl)
        │  POST /v1/chat/completions
        ▼
┌─────────────────────────────────────────────────────┐
│                    FastAPI app                      │
│                                                     │
│  auth → guardrails → cache → limits → executor      │
│                                        │            │
│                              ┌─────────┴────────┐   │
│                              │  Provider calls  │   │
│                              │  Groq / Gemini / │   │
│                              │  OpenRouter/Mock  │   │
│                              └─────────┬────────┘   │
│                                        │            │
│              settle (background task)  │            │
│              tracing (background task) │            │
└─────────────────────────────────────────────────────┘
        │                          │
        ▼                          ▼
    Postgres                     Redis
  (teams, keys,            (rate limits, budgets,
   prompts, evals,          circuit breaker state,
   traces ledger)           trace queue, cache)
```

## Hot Path (per request)

1. **Auth** (`app/auth.py`) — SHA-256 key lookup, 30 s in-process cache, no DB hit on warm requests.
2. **Guardrails** (`app/guardrails.py`) — blocked-topic check, then PII redaction. Both happen before routing so the provider never sees raw PII.
3. **Semantic cache** (`app/semantic_cache.py`) — embedding-based lookup in Redis. Hit returns immediately, no provider call.
4. **Limits** (`app/limits.py`) — one Redis Lua script: sliding-window RPM check + budget reservation. Atomic, one round trip.
5. **Executor** (`app/executor.py`) — picks candidates by team policy, calls providers with retry + jittered backoff + fallback. Circuit breaker state read from Redis (`MGET`, one round trip).
6. **Settle** (background task) — releases reservation, charges real cost, stores cache entry.
7. **Trace** (background task) — `XADD` to Redis stream, picked up by trace worker, batch-inserted into Postgres.

Nothing after step 2 blocks on Postgres. The only synchronous DB hit is auth on a cold cache.

## Components

| File | Responsibility |
|---|---|
| `app/main.py` | FastAPI app, lifespan (DB pool, Redis, workers) |
| `app/auth.py` | Key hashing, Bearer auth, in-process cache |
| `app/catalog.py` | Model prices, quality/speed scores, policy ranking |
| `app/routing.py` | Chaos header parsing, candidate ordering |
| `app/executor.py` | Retry loop, fallback, attempt recording |
| `app/breaker.py` | Circuit breaker (Redis-backed, in-process fallback) |
| `app/limits.py` | RPM sliding window + budget reservation (Lua) |
| `app/guardrails.py` | PII redaction, blocked topics, JSON schema repair |
| `app/semantic_cache.py` | Embedding lookup, cosine similarity, Redis storage |
| `app/tracing.py` | Trace struct, Redis stream producer |
| `app/trace_worker.py` | Stream consumer, batch Postgres insert |
| `app/prompts.py` | Prompt registry, versioning, variable rendering |
| `app/evals.py` | Eval runner, scorer, crash recovery |
| `app/providers/` | OpenAI-compat adapter (Groq/Gemini/OpenRouter), mock |
| `scripts/refund_agent.py` | Reference agentic app using the gateway |
| `scripts/mcp_server.py` | MCP server exposing gateway analytics as tools |

## Data Stores

**Postgres** — durable ledger: teams, API keys (hashed), prompts, eval datasets and runs, traces.

**Redis** — fast enforcement state:
- Rate limit counters (sliding window, per key per minute)
- Budget counters (per team, per period)
- Circuit breaker state (per provider)
- Trace stream (`tomato:traces`, capped at ~100k entries)
- Semantic cache (sorted set of entry IDs + vector bytes + answer, per team+context)

Redis is never the source of truth for spend — Postgres traces are. Redis counters are fast enforcement; they match Postgres exactly (tested).

## Resilience

- **Retry:** 5xx and timeouts retry once with jittered exponential backoff on the same model.
- **Fallback:** after retry failure, the next candidate in policy order is tried. Up to 6 total attempts, 60 s deadline.
- **Circuit breaker:** 3 failures in 60 s opens the breaker for 30 s. Half-open probe uses Redis `SET NX EX` so only one instance probes at a time.
- **Redis down:** breaker drops to in-process memory, limits drop to per-process counters, cache pauses. Requests keep flowing.
- **Streaming fallback:** gateway waits for the first upstream chunk before sending anything to the client. Failures before the first byte fall back silently.

## Deployment

Single process on Render free tier: FastAPI + trace worker + eval worker all in one. Postgres and Redis are Render managed services linked via Blueprint (`render.yaml`).

```
Render web service (Docker)
  ├── FastAPI (uvicorn)
  ├── Trace worker (asyncio task)
  └── Eval worker (asyncio task)
        │                    │
        ▼                    ▼
  Render Postgres      Render Key Value (Redis)
```
