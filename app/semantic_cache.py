"""Semantic cache: embedding lookup with cosine similarity, isolated per team, with a TTL.

A cached answer is served only when ALL of these hold:
  1. Same team (entries are stored under the team id, so one team never sees another's).
  2. Same context: model, prompt version, earlier conversation turns, response_format, sampling
     parameters. Only the last user message is compared by meaning.
  3. Embedding similarity >= the threshold.
  4. Same "guard signature": numbers, capitalised names and negations must match exactly.
     Embeddings rate "refund for ORD-12" and "refund for ORD-13", or "can" and "cannot", as
     nearly identical, and a wrong answer is worse than a miss.
Only complete answers (finish_reason "stop", no tool calls) are stored.
"""
import hashlib
import json
import logging
import re
import time
import uuid
import zlib
from dataclasses import dataclass

import numpy as np
from redis.exceptions import RedisError

log = logging.getLogger("tomato.semantic_cache")
KEY_PREFIX = "tomato:scache"
# Request fields that never change the answer, so they stay out of the context key
_IGNORED_FOR_CONTEXT = ("messages", "stream", "stream_options", "user")
_NEGATIONS = {"not", "no", "never", "dont", "don't", "cannot", "can't", "cant", "without", "cancel", "cancelled"}


# ---------- request analysis ----------

def last_user_text(messages: list[dict]) -> str:
    """Text of the final message if it is a user message, else ''."""
    if not messages or messages[-1].get("role") != "user":
        return ""
    content = messages[-1].get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(part["text"] for part in content
                         if isinstance(part, dict) and isinstance(part.get("text"), str)).strip()
    return ""


def is_cache_eligible(body: dict) -> bool:
    """Tool use, multiple choices and hot sampling are not repeatable, so they skip the cache."""
    if body.get("tools") or body.get("tool_choice") or (body.get("n") or 1) > 1:
        return False
    temperature = body.get("temperature")
    if temperature is not None and temperature > 0.3:
        return False
    messages = body.get("messages") or []
    if any(message.get("role") == "tool" for message in messages):
        return False
    return bool(last_user_text(messages))


def build_context_key(team_id: str, body: dict, prompt_name_and_version: str | None) -> str:
    """Everything that makes two requests 'the same question' except the wording of the last message."""
    material = {
        "team": team_id,
        "prompt": prompt_name_and_version,
        "history": (body.get("messages") or [])[:-1],
        "settings": {field: value for field, value in sorted(body.items()) if field not in _IGNORED_FOR_CONTEXT},
    }
    return hashlib.sha256(json.dumps(material, sort_keys=True, default=str).encode()).hexdigest()[:24]


def guard_signature(text: str) -> str:
    words = re.findall(r"[\w'-]+", text)
    digit_words = {word.lower() for word in words if any(char.isdigit() for char in word)}
    negations = {word.lower() for word in words if word.lower() in _NEGATIONS}
    # Title-case words after the first one look like names (Delhi, Mumbai). ALL-CAPS is just emphasis.
    names = {word.lower() for index, word in enumerate(words)
             if index > 0 and len(word) > 1 and word[0].isupper() and word[1:].islower()}
    return "|".join(",".join(sorted(group)) for group in (digit_words, negations, names))


# ---------- embedders ----------

def _normalized(vector) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    return array / norm if norm else array


class HashingEmbedder:
    """Offline fallback: hashes words and word pairs into a fixed-size vector. Catches
    rewording of the same words, not true paraphrases. Used in tests and without a Gemini key."""
    name = "local-hashing"

    def __init__(self, dimensions: int = 256):
        self.dimensions = dimensions

    async def embed(self, text: str) -> np.ndarray | None:
        words = re.findall(r"\w+", text.lower())
        features = words + [f"{first} {second}" for first, second in zip(words, words[1:])]
        vector = np.zeros(self.dimensions, dtype=np.float32)
        for feature in features:
            hashed = zlib.crc32(feature.encode())
            vector[hashed % self.dimensions] += 1.0 if (hashed >> 16) & 1 else -1.0
        return _normalized(vector) if features else None


class OpenAICompatEmbedder:
    """Calls an OpenAI-style /embeddings endpoint (Gemini's compatibility layer by default).
    After a failure it stays quiet for `cooldown_s`, so a dead embedding API costs requests
    nothing instead of a timeout each."""

    def __init__(self, http_client, base_url: str, api_key: str, model: str, dimensions: int,
                 timeout_s: float = 1.0, cooldown_s: float = 30.0, name: str = "gemini"):
        self.name = name
        self.dimensions = dimensions
        self._client = http_client
        self._url = base_url.rstrip("/") + "/embeddings"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._model = model
        self._timeout_s = timeout_s
        self._cooldown_s = cooldown_s
        self._skip_until = 0.0

    async def embed(self, text: str) -> np.ndarray | None:
        if time.monotonic() < self._skip_until:
            return None
        try:
            response = await self._client.post(
                self._url, headers=self._headers, timeout=self._timeout_s,
                json={"model": self._model, "input": text, "dimensions": self.dimensions})
            response.raise_for_status()
            return _normalized(response.json()["data"][0]["embedding"])
        except Exception as error:
            self._skip_until = time.monotonic() + self._cooldown_s
            log.warning("embedding call failed, cache bypassed for %ss: %s", self._cooldown_s, error)
            return None


# ---------- storage ----------

class MemoryCacheStore:
    """In-process storage: single instance, no Redis."""

    def __init__(self):
        self._indexes: dict[tuple, dict[str, float]] = {}
        self._vectors: dict[str, bytes] = {}
        self._entries: dict[tuple, dict] = {}

    async def candidates(self, team_id, context_key, ttl_s, limit, now):
        index = self._indexes.setdefault((team_id, context_key), {})
        for entry_id in [entry_id for entry_id, stored_at in index.items() if stored_at < now - ttl_s]:
            index.pop(entry_id)
            self._vectors.pop(entry_id, None)
            self._entries.pop((team_id, entry_id), None)
        newest_first = sorted(index, key=index.get, reverse=True)[:limit]
        return [(entry_id, self._vectors[entry_id]) for entry_id in newest_first if entry_id in self._vectors]

    async def get_entry(self, team_id, entry_id):
        return self._entries.get((team_id, entry_id))

    async def put(self, team_id, context_key, entry_id, vector_bytes, entry, now, ttl_s, max_entries):
        index = self._indexes.setdefault((team_id, context_key), {})
        index[entry_id] = now
        self._vectors[entry_id] = vector_bytes
        self._entries[(team_id, entry_id)] = entry
        for oldest_id in sorted(index, key=index.get)[:-max_entries]:
            index.pop(oldest_id)
            self._vectors.pop(oldest_id, None)
            self._entries.pop((team_id, oldest_id), None)


class RedisCacheStore:
    """Per (team, context): a sorted set of entry ids by time, plus one key per vector and per
    answer. A lookup is three round trips however many entries exist."""

    def __init__(self, redis, prefix: str = KEY_PREFIX):
        self.redis = redis
        self.prefix = prefix

    def _index_key(self, team_id, context_key):
        return f"{self.prefix}:{team_id}:{context_key}:index"

    def _vector_key(self, team_id, entry_id):
        return f"{self.prefix}:{team_id}:vec:{entry_id}"

    def _entry_key(self, team_id, entry_id):
        return f"{self.prefix}:{team_id}:entry:{entry_id}"

    async def candidates(self, team_id, context_key, ttl_s, limit, now):
        index_key = self._index_key(team_id, context_key)
        await self.redis.zremrangebyscore(index_key, "-inf", now - ttl_s)
        entry_ids = await self.redis.zrevrange(index_key, 0, limit - 1)
        if not entry_ids:
            return []
        decoded_ids = [entry_id.decode() if isinstance(entry_id, bytes) else entry_id for entry_id in entry_ids]
        vectors = await self.redis.mget([self._vector_key(team_id, entry_id) for entry_id in decoded_ids])
        return [(entry_id, vector) for entry_id, vector in zip(decoded_ids, vectors) if vector]

    async def get_entry(self, team_id, entry_id):
        raw_entry = await self.redis.get(self._entry_key(team_id, entry_id))
        return json.loads(raw_entry) if raw_entry else None

    async def put(self, team_id, context_key, entry_id, vector_bytes, entry, now, ttl_s, max_entries):
        index_key = self._index_key(team_id, context_key)
        pipeline = self.redis.pipeline()
        pipeline.set(self._vector_key(team_id, entry_id), vector_bytes, ex=int(ttl_s))
        pipeline.set(self._entry_key(team_id, entry_id), json.dumps(entry), ex=int(ttl_s))
        pipeline.zadd(index_key, {entry_id: now})
        pipeline.expire(index_key, int(ttl_s))
        pipeline.zremrangebyrank(index_key, 0, -(max_entries + 1))  # keep the newest `max_entries`
        await pipeline.execute()


# ---------- the cache ----------

@dataclass
class CacheHit:
    completion: dict
    similarity: float


class SemanticCache:
    def __init__(self, store, embedder, similarity_threshold: float, ttl_seconds: int,
                 max_entries_per_context: int, clock=time.time):
        self.store = store
        self.embedder = embedder
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries_per_context = max_entries_per_context
        self.clock = clock

    async def embed(self, text: str) -> np.ndarray | None:
        return await self.embedder.embed(text)

    async def lookup(self, team_id: str, context_key: str, query_text: str, embedding: np.ndarray) -> CacheHit | None:
        try:
            candidates = await self.store.candidates(
                team_id, context_key, self.ttl_seconds, self.max_entries_per_context, self.clock())
            compatible = [(entry_id, vector) for entry_id, vector in candidates if len(vector) == embedding.nbytes]
            if not compatible:
                return None
            matrix = np.stack([np.frombuffer(vector, dtype=np.float32) for _, vector in compatible])
            similarities = matrix @ embedding
            query_guard = guard_signature(query_text)
            for position in np.argsort(-similarities)[:3]:
                similarity = float(similarities[position])
                if similarity < self.similarity_threshold:
                    break
                entry = await self.store.get_entry(team_id, compatible[position][0])
                if entry and entry["guard"] == query_guard:
                    return CacheHit(entry["completion"], similarity)
        except (RedisError, OSError) as error:
            log.warning("semantic cache lookup failed, treating as a miss: %s", error)
        return None

    async def store_answer(self, team_id: str, context_key: str, query_text: str,
                           embedding: np.ndarray, completion: dict) -> None:
        entry = {"guard": guard_signature(query_text), "completion": completion}
        try:
            await self.store.put(team_id, context_key, uuid.uuid4().hex[:24], embedding.astype(np.float32).tobytes(),
                                 entry, self.clock(), self.ttl_seconds, self.max_entries_per_context)
        except (RedisError, OSError) as error:
            log.warning("semantic cache store failed: %s", error)


def is_storable(completion: dict) -> bool:
    """Only finished, plain-text answers. A truncated or tool-calling answer must never be replayed."""
    choices = completion.get("choices") or []
    if len(choices) != 1:
        return False
    message = choices[0].get("message") or {}
    return (choices[0].get("finish_reason") == "stop" and not message.get("tool_calls")
            and bool((message.get("content") or "").strip()))
