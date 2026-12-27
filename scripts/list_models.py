"""Lists chat models each configured provider offers, so you can set *_MODELS in .env.

Usage: python -m scripts.list_models
"""
import httpx

from app.config import get_settings

settings = get_settings()
targets = {
    "groq": ("https://api.groq.com/openai/v1/models", settings.groq_api_key),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/models", settings.gemini_api_key),
    "openrouter": ("https://openrouter.ai/api/v1/models", settings.openrouter_api_key),
}
for name, (url, key) in targets.items():
    if not key:
        print(f"{name}: no key set")
        continue
    response = httpx.get(url, headers={"Authorization": f"Bearer {key}"}, timeout=20)
    if response.status_code != 200:
        print(f"{name}: HTTP {response.status_code} {response.text[:200]}")
        continue
    model_ids = sorted(model["id"] for model in response.json().get("data", []))
    if name == "openrouter":
        model_ids = [model_id for model_id in model_ids if model_id.endswith(":free")]
    print(f"{name} ({len(model_ids)}):", ", ".join(model_ids))
