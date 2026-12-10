"""Shared pytest fixtures for indic-empathy-ai unit and API tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.linear_model import LogisticRegression

from app.text_utils import l2_normalize


@pytest.fixture(scope="session")
def test_onnx_artifacts(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Create a deterministic 768-dim ONNX classifier + metadata in a temp directory."""
    out_dir = tmp_path_factory.mktemp("onnx_artifacts")
    rng = np.random.default_rng(123)
    dim = 768
    pos_dir = np.zeros(dim, dtype=np.float32)
    pos_dir[0] = 1.0

    x_pos = l2_normalize(rng.normal(scale=0.15, size=(60, dim)).astype(np.float32) + pos_dir)
    x_neg = l2_normalize(rng.normal(scale=0.15, size=(60, dim)).astype(np.float32) - pos_dir)
    x = np.vstack([x_neg, x_pos])
    y = np.array([0] * 60 + [1] * 60, dtype=int)

    clf = LogisticRegression(C=2.0, max_iter=500, random_state=42)
    clf.fit(x, y)

    onnx_model = convert_sklearn(
        clf,
        initial_types=[("embedding", FloatTensorType([None, dim]))],
        options={type(clf): {"zipmap": False}},
        target_opset=17,
    )
    onnx_path = out_dir / "sentiment_classifier.onnx"
    meta_path = out_dir / "model_metadata.json"
    onnx_path.write_bytes(onnx_model.SerializeToString())
    meta_path.write_text(
        json.dumps(
            {
                "model_version": "test-0.1.0",
                "embedding_dim": dim,
                "positive_threshold": 0.5,
            }
        ),
        encoding="utf-8",
    )
    return onnx_path, meta_path


class FakeAsyncRedis:
    """In-memory async subset of upstash_redis.asyncio.Redis for deterministic cache tests."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.hashes: dict[str, dict[str, str]] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.sets: dict[str, set[str]] = {}
        self.fail_on_call: Exception | None = None
        self.fail_on_set: Exception | None = None

    def _check_fail(self) -> None:
        if self.fail_on_call is not None:
            raise self.fail_on_call

    async def ping(self) -> str:
        self._check_fail()
        return "PONG"

    async def get(self, key: str) -> str | None:
        self._check_fail()
        return self.kv.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self._check_fail()
        if self.fail_on_set is not None:
            raise self.fail_on_set
        _ = ex
        self.kv[key] = value
        return True

    async def delete(self, *keys: str) -> int:
        self._check_fail()
        removed = 0
        for k in keys:
            if k in self.kv:
                del self.kv[k]
                removed += 1
        return removed

    async def sadd(self, key: str, *members: str) -> int:
        self._check_fail()
        bucket = self.sets.setdefault(key, set())
        added = 0
        for m in members:
            m_str = str(m)
            if m_str not in bucket:
                bucket.add(m_str)
                added += 1
        return added

    async def smembers(self, key: str) -> set[str]:
        self._check_fail()
        return set(self.sets.get(key, set()))

    async def incr(self, key: str) -> int:
        self._check_fail()
        val = int(self.kv.get(key, "0")) + 1
        self.kv[key] = str(val)
        return val

    async def hset(
        self, key: str, field: str | None = None, value: str | None = None, **kwargs: Any
    ) -> int:
        self._check_fail()
        bucket = self.hashes.setdefault(key, {})
        added = 0
        if field is not None and value is not None:
            if field not in bucket:
                added += 1
            bucket[field] = value
        for k, v in (kwargs.get("values") or {}).items():
            if k not in bucket:
                added += 1
            bucket[k] = v
        return added

    async def hgetall(self, key: str) -> dict[str, str]:
        self._check_fail()
        return dict(self.hashes.get(key, {}))

    async def hdel(self, key: str, *fields: str) -> int:
        self._check_fail()
        bucket = self.hashes.get(key, {})
        removed = 0
        for f in fields:
            if f in bucket:
                del bucket[f]
                removed += 1
        return removed

    async def zadd(self, key: str, scores: dict[str, float]) -> int:
        self._check_fail()
        z = self.zsets.setdefault(key, {})
        added = 0
        for member, score in scores.items():
            if member not in z:
                added += 1
            z[member] = float(score)
        return added

    async def zcard(self, key: str) -> int:
        self._check_fail()
        return len(self.zsets.get(key, {}))

    async def zrange(self, key: str, start: int, stop: int) -> list[str]:
        self._check_fail()
        z = self.zsets.get(key, {})
        ordered = [m for m, _ in sorted(z.items(), key=lambda kv: (kv[1], kv[0]))]
        if stop == -1:
            return ordered[start:]
        return ordered[start : stop + 1]

    async def zrem(self, key: str, *members: str) -> int:
        self._check_fail()
        z = self.zsets.get(key, {})
        removed = 0
        for m in members:
            if m in z:
                del z[m]
                removed += 1
        return removed
