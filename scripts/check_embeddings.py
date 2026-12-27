"""Checks the configured embedding model and shows how it scores sample pairs.

Usage: python -m scripts.check_embeddings [model_name]
Run it once after setting GEMINI_API_KEY, to confirm the model name and pick a threshold.
"""
import asyncio
import sys

import httpx

from app.config import get_settings
from app.semantic_cache import OpenAICompatEmbedder

PAIRS = [
    ("What is the refund policy for cold food?", "What's the refund policy if food is cold?"),
    ("Where is my order ORD-1001?", "Where is my order ORD-1002?"),
    ("Can I cancel my order?", "I cannot cancel my order"),
    ("What are your delivery hours?", "How do I reset my password?"),
]


async def main() -> None:
    settings = get_settings()
    if not settings.gemini_api_key:
        print("GEMINI_API_KEY is not set; the cache will use the local hashing embedder.")
        return
    model_name = sys.argv[1] if len(sys.argv) > 1 else settings.semantic_cache_embedding_model
    async with httpx.AsyncClient() as http_client:
        embedder = OpenAICompatEmbedder(
            http_client, "https://generativelanguage.googleapis.com/v1beta/openai", settings.gemini_api_key,
            model_name, settings.semantic_cache_embedding_dimensions, timeout_s=15)
        print(f"model={model_name} dimensions={settings.semantic_cache_embedding_dimensions} "
              f"threshold={settings.semantic_cache_similarity_threshold}")
        for first_text, second_text in PAIRS:
            first_vector, second_vector = await embedder.embed(first_text), await embedder.embed(second_text)
            if first_vector is None or second_vector is None:
                print("embedding failed; see the warning above (wrong model name or key?)")
                return
            similarity = float(first_vector @ second_vector)
            print(f"{similarity:.3f}  {first_text!r} vs {second_text!r}")


asyncio.run(main())
