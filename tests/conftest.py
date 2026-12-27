import os
import tempfile

# Offline config: only mock providers, fresh sqlite file. Must run before app imports.
_db = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ.update({
    "DATABASE_URL": f"sqlite+aiosqlite:///{_db}",
    "EVAL_HOOKS_ENABLED": "true",
    "MOCK_ENABLED": "true",
    "GROQ_API_KEY": "",
    "GEMINI_API_KEY": "",
    "OPENROUTER_API_KEY": "",
    "STATE_BACKEND": "memory",
    "TRACE_WORKER_AUTOSTART": "false",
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
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


@pytest_asyncio.fixture
async def api_key(client):
    r = await client.post("/api/eval/team", json={"rpm": 100})
    return r.json()["api_key"]
