"""Upstash Redis exact + language/script-bucketed semantic cache with fail-open resilience."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from upstash_redis.asyncio import Redis

from app.language.normalize import normalize_for_cache
from app.logging_utils import log_event
from app.text_utils import (
    exact_cache_key,
    extract_negation_tokens,
    l2_normalize,
    semantic_bucket_key,
    tokenize_words,
)

logger = logging.getLogger(__name__)

_STARTUP_PROBE_KEY = "startup:v1:rw_check"
_SEMANTIC_BUCKETS_KEY = "sem:v2:buckets"


def _bucket_entries_key(bucket: str) -> str:
    return f"sem:v2:{bucket}:entries"


def _bucket_lru_key(bucket: str) -> str:
    return f"sem:v2:{bucket}:lru"


def _bucket_version_key(bucket: str) -> str:
    return f"sem:v2:{bucket}:version"


@dataclass(frozen=True)
class ExactCacheResult:
    reply: str
    sentiment: Literal["Positive", "Negative"]
    confidence: float
    original_query: str
    detected_script: str


@dataclass(frozen=True)
class SemanticCacheResult:
    reply: str
    matched_query: str
    similarity: float
    matched_script: str
    cross_lingual_reuse: bool
    sentiment: Literal["Positive", "Negative"]
    confidence: float


@dataclass
class _CachedEntry:
    entry_id: str
    query: str
    reply: str
    sentiment: Literal["Positive", "Negative"]
    confidence: float
    detected_language: str
    detected_script: str
    negation_tokens: frozenset[str]
    vec: np.ndarray
    created_at: float


@dataclass
class _BucketIndex:
    version: int
    entries: list[_CachedEntry]
    matrix: np.ndarray | None


def _encode_f16(vec: np.ndarray) -> str:
    arr16 = l2_normalize(vec).astype(np.float16)
    return base64.b64encode(arr16.tobytes()).decode("ascii")


def _decode_f16(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str.encode("ascii"))
    arr32 = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    return l2_normalize(arr32)


class SemanticCache:
    """Two-tier cache (O(1) exact + bucketed NumPy semantic search) backed by Upstash Redis."""

    def __init__(
        self,
        redis_url: str = "",
        redis_token: str = "",
        semantic_mode: Literal["cross_lingual", "script_partitioned"] = "script_partitioned",
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 604800,
        max_semantic_entries: int = 500,
        min_semantic_tokens: int = 4,
        timeout_seconds: float = 2.5,
        namespace: str = "",
        redis_client: Any = None,
    ) -> None:
        self._semantic_mode = semantic_mode
        self._similarity_threshold = similarity_threshold
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_semantic_entries
        self._min_semantic_tokens = min_semantic_tokens
        self._timeout = timeout_seconds
        self._namespace = namespace.strip().strip(":")
        self._buckets_set_key = (
            f"sem:v2:{self._namespace}:buckets" if self._namespace else _SEMANTIC_BUCKETS_KEY
        )

        if redis_client is not None:
            self._redis = redis_client
        elif redis_url.strip() and redis_token.strip():
            self._redis = Redis(url=redis_url.strip(), token=redis_token.strip())
        else:
            self._redis = None

        self._buckets: dict[str, _BucketIndex] = {}

    @property
    def enabled(self) -> bool:
        return self._redis is not None

    async def _run(self, coro: Any) -> Any:
        return await asyncio.wait_for(coro, timeout=self._timeout)

    async def initialize(self) -> bool:
        """Verify Redis SET/GET/DELETE permissions at startup and rebuild local index."""
        if not self.enabled:
            return False

        nonce = uuid.uuid4().hex
        try:
            await self._run(self._redis.set(_STARTUP_PROBE_KEY, nonce, ex=30))
            got = await self._run(self._redis.get(_STARTUP_PROBE_KEY))
            await self._run(self._redis.delete(_STARTUP_PROBE_KEY))
            if got != nonce:
                raise RuntimeError(f"Redis startup GET mismatch (expected={nonce}, got={got})")
        except Exception as exc:
            log_event(
                logger,
                logging.WARNING,
                "redis_startup_rw_check_failed_falling_back_to_no_cache",
                error=str(exc),
            )
            self._redis = None
            self._buckets.clear()
            return False

        await self.rebuild_index()
        return True

    def _scoped_bucket(self, bucket: str) -> str:
        return f"{self._namespace}:{bucket}" if self._namespace else bucket

    async def rebuild_index(self) -> int:
        """Rebuild all per-(language, script) in-memory semantic indices from Redis."""
        if not self.enabled:
            return 0
        try:
            raw_buckets = await self._run(self._redis.smembers(self._buckets_set_key)) or set()
            buckets = sorted(str(b) for b in raw_buckets)
            total_entries = 0
            for bucket in buckets:
                idx = await self._sync_bucket(bucket, force=True)
                if idx is not None:
                    total_entries += len(idx.entries)
            log_event(
                logger,
                logging.INFO,
                "redis_index_rebuilt",
                buckets=len(buckets),
                total_entries=total_entries,
            )
            return total_entries
        except Exception as exc:
            log_event(logger, logging.WARNING, "redis_rebuild_index_failed", error=str(exc))
            return 0

    async def ping(self) -> bool | None:
        """Check Redis connectivity; returns None when Redis is disabled/unconfigured."""
        if not self.enabled:
            return None
        try:
            res = await self._run(self._redis.ping())
            return str(res).upper() == "PONG" or res is True
        except Exception as exc:
            log_event(logger, logging.WARNING, "redis_ping_failed", error=str(exc))
            return False

    async def get_exact(
        self,
        text: str,
        detected_language: str = "",
        detected_script: str = "",
    ) -> ExactCacheResult | None:
        """Look up normalized text hash in Redis; fails open on errors/timeouts."""
        if not self.enabled:
            return None
        canonical_input = normalize_for_cache(text, script=detected_script, lang=detected_language)
        key = exact_cache_key(
            canonical_input, prefix="exact:v2", language=detected_language, script=detected_script
        )
        try:
            raw = await self._run(self._redis.get(key))
            if not raw:
                return None
            data = json.loads(raw)
            return ExactCacheResult(
                reply=str(data["reply"]),
                sentiment=data["sentiment"],
                confidence=float(data["confidence"]),
                original_query=str(data.get("original_query", "")),
                detected_script=str(data.get("detected_script", "Latin/English")),
            )
        except Exception as exc:
            log_event(logger, logging.WARNING, "redis_exact_get_failed", error=str(exc))
            return None

    async def _sync_bucket(self, bucket: str, force: bool = False) -> _BucketIndex | None:
        """Sync one (language, script) semantic bucket only when its Redis version changes."""
        if not self.enabled:
            return None

        raw_ver = await self._run(self._redis.get(_bucket_version_key(self._scoped_bucket(bucket))))
        remote_ver = int(raw_ver) if raw_ver is not None else 0
        cached_bucket = self._buckets.get(bucket)
        if not force and cached_bucket is not None and cached_bucket.version == remote_ver:
            return cached_bucket

        raw_entries: dict[str, str] = (
            await self._run(self._redis.hgetall(_bucket_entries_key(self._scoped_bucket(bucket))))
            or {}
        )
        parsed: list[_CachedEntry] = []
        for entry_id, payload_str in raw_entries.items():
            try:
                item = json.loads(payload_str)
                query_text = str(item["query"])
                vec = _decode_f16(item["vec_f16_b64"])
                parsed.append(
                    _CachedEntry(
                        entry_id=entry_id,
                        query=query_text,
                        reply=str(item["reply"]),
                        sentiment=item["sentiment"],
                        confidence=float(item["confidence"]),
                        detected_language=str(item.get("detected_language", "")),
                        detected_script=str(item["detected_script"]),
                        negation_tokens=extract_negation_tokens(
                            normalize_for_cache(
                                query_text,
                                script=str(item["detected_script"]),
                                lang=str(item.get("detected_language", "")),
                            )
                        ),
                        vec=vec,
                        created_at=float(item.get("created_at", 0.0)),
                    )
                )
            except Exception:
                continue

        matrix = np.stack([e.vec for e in parsed]).astype(np.float32) if parsed else None
        bucket_idx = _BucketIndex(version=remote_ver, entries=parsed, matrix=matrix)
        self._buckets[bucket] = bucket_idx
        return bucket_idx

    async def get_semantic(
        self,
        text: str,
        embedding: np.ndarray,
        sentiment: Literal["Positive", "Negative"],
        detected_language: str,
        detected_script: str,
    ) -> SemanticCacheResult | None:
        """Search semantic cache within the same (language, script) bucket with safety guards."""
        if not self.enabled:
            return None

        normalized_query = normalize_for_cache(text, script=detected_script, lang=detected_language)

        # Skip semantic lookup on short queries (< 4 tokens) to avoid noisy hits
        if len(tokenize_words(normalized_query)) < self._min_semantic_tokens:
            return None

        bucket = semantic_bucket_key(detected_language, detected_script)
        try:
            bucket_idx = await self._sync_bucket(bucket)
        except Exception as exc:
            log_event(logger, logging.WARNING, "redis_semantic_sync_failed", error=str(exc))
            return None

        if bucket_idx is None or bucket_idx.matrix is None or not bucket_idx.entries:
            return None

        query_vec = l2_normalize(embedding)
        if query_vec.shape[0] != bucket_idx.matrix.shape[1]:
            return None

        query_negs = extract_negation_tokens(normalized_query)
        sims = bucket_idx.matrix @ query_vec
        best_idx = -1
        best_sim = -1.0

        for idx, entry in enumerate(bucket_idx.entries):
            if entry.sentiment != sentiment:
                continue
            # Block semantic reuse if negation tokens differ between query and cached text
            if entry.negation_tokens != query_negs:
                continue
            sim = float(sims[idx])
            if sim >= self._similarity_threshold and sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_idx < 0:
            return None

        match = bucket_idx.entries[best_idx]
        return SemanticCacheResult(
            reply=match.reply,
            matched_query=match.query,
            similarity=round(min(1.0, max(0.0, best_sim)), 4),
            matched_script=match.detected_script,
            cross_lingual_reuse=(match.detected_script != detected_script),
            sentiment=match.sentiment,
            confidence=match.confidence,
        )

    async def set_entry(
        self,
        text: str,
        embedding: np.ndarray,
        reply: str,
        sentiment: Literal["Positive", "Negative"],
        confidence: float,
        detected_language: str,
        detected_script: str,
    ) -> bool:
        """Persist exact + (language, script)-bucketed semantic entry with LRU eviction."""
        if not self.enabled:
            return False

        normalized_query = normalize_for_cache(text, script=detected_script, lang=detected_language)
        now = time.time()
        bucket = semantic_bucket_key(detected_language, detected_script)
        exact_key = exact_cache_key(
            normalized_query,
            prefix="exact:v2",
            language=detected_language,
            script=detected_script,
        )
        entry_id = hashlib.sha256(f"{bucket}|{normalized_query}|{sentiment}".encode()).hexdigest()[
            :24
        ]
        vec_norm = l2_normalize(embedding)

        exact_payload = json.dumps(
            {
                "reply": reply,
                "sentiment": sentiment,
                "confidence": round(confidence, 4),
                "original_query": normalized_query,
                "detected_language": detected_language,
                "detected_script": detected_script,
                "created_at": now,
            },
            ensure_ascii=False,
        )
        sem_payload = json.dumps(
            {
                "query": normalized_query,
                "reply": reply,
                "sentiment": sentiment,
                "confidence": round(confidence, 4),
                "detected_language": detected_language,
                "detected_script": detected_script,
                "vec_f16_b64": _encode_f16(vec_norm),
                "created_at": now,
            },
            ensure_ascii=False,
        )

        scoped_bucket = self._scoped_bucket(bucket)
        entries_key = _bucket_entries_key(scoped_bucket)
        lru_key = _bucket_lru_key(scoped_bucket)
        ver_key = _bucket_version_key(scoped_bucket)

        try:
            await self._run(self._redis.set(exact_key, exact_payload, ex=self._ttl_seconds))
            await self._run(self._redis.sadd(self._buckets_set_key, bucket))
            await self._run(self._redis.hset(entries_key, entry_id, sem_payload))
            await self._run(self._redis.zadd(lru_key, {entry_id: now}))

            card = int(await self._run(self._redis.zcard(lru_key)))
            evicted = False
            if card > self._max_entries:
                excess = card - self._max_entries
                old_ids = list(await self._run(self._redis.zrange(lru_key, 0, excess - 1)))
                if old_ids:
                    await self._run(self._redis.hdel(entries_key, *old_ids))
                    await self._run(self._redis.zrem(lru_key, *old_ids))
                    evicted = True

            new_ver = int(await self._run(self._redis.incr(ver_key)))

            cached_bucket = self._buckets.get(bucket)
            if not evicted and cached_bucket is not None and new_ver == cached_bucket.version + 1:
                new_entry = _CachedEntry(
                    entry_id=entry_id,
                    query=normalized_query,
                    reply=reply,
                    sentiment=sentiment,
                    confidence=confidence,
                    detected_language=detected_language,
                    detected_script=detected_script,
                    negation_tokens=extract_negation_tokens(normalized_query),
                    vec=_decode_f16(_encode_f16(vec_norm)),
                    created_at=now,
                )
                existing_idx = next(
                    (i for i, e in enumerate(cached_bucket.entries) if e.entry_id == entry_id),
                    None,
                )
                if existing_idx is not None:
                    cached_bucket.entries[existing_idx] = new_entry
                else:
                    cached_bucket.entries.append(new_entry)
                cached_bucket.matrix = np.stack([e.vec for e in cached_bucket.entries]).astype(
                    np.float32
                )
                cached_bucket.version = new_ver
            else:
                self._buckets.pop(bucket, None)

            return True
        except Exception as exc:
            log_event(logger, logging.WARNING, "redis_set_entry_failed", error=str(exc))
            return False
