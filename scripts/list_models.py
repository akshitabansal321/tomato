"""Lists chat models each configured provider offers, so you can set *_MODELS in .env.

Usage: python -m scripts.list_models
"""
import httpx

from app.config import get_settings

s = get_settings()
targets = {
    "groq": ("https://api.groq.com/openai/v1/models", s.groq_api_key),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/models", s.gemini_api_key),
    "openrouter": ("https://openrouter.ai/api/v1/models", s.openrouter_api_key),
}
for name, (url, key) in targets.items():
    if not key:
        print(f"{name}: no key set")
        continue
    r = httpx.get(url, headers={"Authorization": f"Bearer {key}"}, timeout=20)
    if r.status_code != 200:
        print(f"{name}: HTTP {r.status_code} {r.text[:200]}")
        continue
    ids = sorted(m["id"] for m in r.json().get("data", []))
    if name == "openrouter":
        ids = [i for i in ids if i.endswith(":free")]
    print(f"{name} ({len(ids)}):", ", ".join(ids))
