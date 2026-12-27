import os
import tempfile

# Offline config: only mock providers, fresh sqlite file. Must run before app imports.
_database_path = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ.update({
    # TEST_DATABASE_URL runs the whole suite on a real database, e.g. Postgres
    "DATABASE_URL": os.environ.get("TEST_DATABASE_URL") or f"sqlite+aiosqlite:///{_database_path}",
    "DATABASE_NULL_POOL": "true" if os.environ.get("TEST_DATABASE_URL") else "false",
    "EVAL_HOOKS_ENABLED": "true",
    "MOCK_ENABLED": "true",
    "GROQ_API_KEY": "",
    "GEMINI_API_KEY": "",
    "OPENROUTER_API_KEY": "",
    "STATE_BACKEND": "memory",
    "TRACE_WORKER_AUTOSTART": "false",
    "EVAL_WORKER_AUTOSTART": "false",
    "SEMANTIC_CACHE_ENABLED": "false",  # tests send identical prompts; test_semantic_cache turns it on
    "BACKOFF_BASE_MS": "1",
    "BACKOFF_CAP_MS": "5",
})

import httpx  # noqa: E402
import pytest_asyncio  # noqa: E402

from app.main import app  # noqa: E402


@pytest_asyncio.fixture
async def client():
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http_client:
            yield http_client


@pytest_asyncio.fixture
async def api_key(client):
    response = await client.post("/api/eval/team", json={"rpm": 100})
    return response.json()["api_key"]
