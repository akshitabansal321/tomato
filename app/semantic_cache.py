"""Semantic cache: embedding-based lookup with cosine similarity, per-team TTL, per-team namespace.

Cache key components: team_id, model, system_prompt, prompt_name@version, user messages.
Only eligible requests are cached: low temperature (<=0.3) and no tool calls.
"""
import hashlib
import json
import logging
import math
import time

from redis.exceptions import RedisError

log = logging.getLogger("tomato.semantic_cache")

# Redis key layout:
#   tomato:scache:{team_id}:meta:{entry_id}  -> JSON metadata (response, model, etc.)
#   tomato:scache:{team_id}:vec:{entry_id}   -> raw float bytes (embedding vector)
#   tomato:scache:{team_id}:index            -> sorted set: entry_id -> insertion_timestamp
_KEY_PREFIX = "tomato:scache"
_INDEX_SUFFIX = "index"
_META_SUFFIX = "meta"
_VEC_SUFFIX = "vec"


def _redis_meta_key(team_id: str, entry_id: str) -> str:
    return f"{_KEY_PREFIX}:{team_id}:{_META_SUFFIX}:{entry_id}"


def _redis_vec_key(team_id: str, entry_id: str) -> str:
    return f"{_KEY_PREFIX}:{team_id}:{_VEC_SUFFIX}:{entry_id}"


def _redis_index_key(team_id: str) -> str:
    return f"{_KEY_PREFIX}:{team_id}:{_INDEX_SUFFIX}"


def _cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0
    return dot_product / (magnitude_a * magnitude_b)


def _floats_to_bytes(vector: list[float]) -> bytes:
    import struct
    return struct.pack(f"{len(vector)}f", *vector)


def _bytes_to_floats(raw_bytes: bytes) -> list[float]:
    import struct
    count = len(raw_bytes) // 4
    return list(struct.unpack(f"{count}f", raw_bytes))


def build_cache_lookup_key(
    team_id: str,
    model: str,
    system_prompt: str | None,
    prompt_name_and_version: str | None,
) -> str:
    """Stable string that identifies the 'context' of a request (everything except the user query).
    Used as a namespace discriminator so embeddings from different contexts are never compared."""
    parts = [team_id, model or "", system_prompt or "", prompt_name_and_version or ""]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def extract_user_query_text(messages: list[dict]) -> str:
    """Concatenates all user message content for embedding. Tool messages are excluded."""
    parts = []
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    parts.append(part["text"])
    return "\n".join(parts)


def is_cache_eligible(body: dict) -> bool:
    """Cache only runs on low-temperature, tool-call-free requests to avoid serving wrong answers."""
    if body.get("tools"):
        return False
    temperature = body.get("temperature")
    if temperature is not None and temperature > 0.3:
        return False
    return True


class SemanticCache:
    def __init__(self, redis, http_client, embedding_model: str, similarity_threshold: float,
                 ttl_seconds: int, max_entries_per_team: int):
        self._redis = redis
        self._http_client = http_client
        self._embedding_model = embedding_model
        self._similarity_threshold = similarity_threshold
        self._ttl_seconds = ttl_seconds
        self._max_entries_per_team = max_entries_per_team

    async def _get_embedding(self, text: str) -> list[float] | None:
        """Calls the embedding model. Returns None on any failure so cache misses gracefully."""
        try:
            response = await self._http_client.post(
                "https://api.groq.com/openai/v1/embeddings",
                json={"model": self._embedding_model, "input": text},
                timeout=5.0,
            )
            response.raise_for_status()
            return response.json()["data"][0]["embedding"]
        except Exception as error:
            log.warning("embedding call failed, treating as cache miss: %s", error)
            return None

    async def lookup(
        self,
        team_id: str,
        context_key: str,
        query_text: str,
    ) -> dict | None:
        """Returns the cached completion dict if a similar enough entry exists, else None."""
        if not query_text.strip():
            return None
        query_embedding = await self._get_embedding(query_text)
        if query_embedding is None:
            return None

        try:
            now = time.time()
            index_key = _redis_index_key(team_id)
            # Remove expired entries from the index first
            await self._redis.zremrangebyscore(index_key, "-inf", now - self._ttl_seconds)
            entry_ids = await self._redis.zrange(index_key, 0, -1)
        except (RedisError, OSError) as error:
            log.warning("semantic cache redis read failed: %s", error)
            return None

        best_similarity = -1.0
        best_entry_id = None

        for raw_entry_id in entry_ids:
            entry_id = raw_entry_id.decode() if isinstance(raw_entry_id, bytes) else raw_entry_id
            try:
                stored_meta_raw, stored_vec_raw = await self._redis.mget(
                    _redis_meta_key(team_id, entry_id),
                    _redis_vec_key(team_id, entry_id),
                )
            except (RedisError, OSError):
                continue
            if stored_meta_raw is None or stored_vec_raw is None:
                continue
            try:
                stored_meta = json.loads(stored_meta_raw)
            except (ValueError, TypeError):
                continue
            # Only compare entries with the same context (model + system prompt + prompt version)
            if stored_meta.get("context_key") != context_key:
                continue
            stored_embedding = _bytes_to_floats(stored_vec_raw)
            similarity = _cosine_similarity(query_embedding, stored_embedding)
            if similarity > best_similarity:
                best_similarity = similarity
                best_entry_id = entry_id

        if best_entry_id is not None and best_similarity >= self._similarity_threshold:
            log.debug("semantic cache hit (similarity=%.4f, entry=%s)", best_similarity, best_entry_id)
            try:
                hit_meta_raw = await self._redis.get(_redis_meta_key(team_id, best_entry_id))
                if hit_meta_raw:
                    return json.loads(hit_meta_raw).get("completion")
            except (RedisError, OSError) as error:
                log.warning("semantic cache hit fetch failed: %s", error)
        return None

    async def store(
        self,
        team_id: str,
        context_key: str,
        query_text: str,
        completion: dict,
    ) -> None:
        """Embeds the query and stores the completion. Fires-and-forgets on any error."""
        if not query_text.strip():
            return
        query_embedding = await self._get_embedding(query_text)
        if query_embedding is None:
            return

        entry_id = hashlib.sha256(
            f"{context_key}:{query_text}:{time.time()}".encode()
        ).hexdigest()[:24]

        meta = json.dumps({"context_key": context_key, "completion": completion})
        vec_bytes = _floats_to_bytes(query_embedding)
        now = time.time()

        try:
            pipeline = self._redis.pipeline()
            pipeline.set(_redis_meta_key(team_id, entry_id), meta, ex=self._ttl_seconds)
            pipeline.set(_redis_vec_key(team_id, entry_id), vec_bytes, ex=self._ttl_seconds)
            pipeline.zadd(_redis_index_key(team_id), {entry_id: now})
            pipeline.expire(_redis_index_key(team_id), self._ttl_seconds)
            # Trim to max entries per team (keep newest)
            pipeline.zremrangebyrank(_redis_index_key(team_id), 0, -(self._max_entries_per_team + 1))
            await pipeline.execute()
        except (RedisError, OSError) as error:
            log.warning("semantic cache store failed: %s", error)
