"""Cold vs. Exact Cache vs. Semantic Cache latency and hit-rate benchmark.

Usage:
    # Offline deterministic benchmark (no external keys or Redis required):
    .venv\\Scripts\\python.exe scripts/benchmark.py --offline-mock

    # Live benchmark against a running server:
    .venv\\Scripts\\python.exe scripts/benchmark.py --base-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.text_utils import l2_normalize  # noqa: E402

# Curated multilingual workload: 4 Cold -> 4 Exact Repeats -> 4 Same-Script Semantic Paraphrases
COLD_QUERIES = [
    "आज मेरा दिन बहुत खराब गया, बहुत थक गया हूँ",
    "Machan semma happy da exam clear panniten today!",
    "இன்று வேலை மிகவும் கடினமாக இருந்தது நண்பா",
    "Yaar aaj office mein bahut stress ho gaya mujhe",
]

EXACT_QUERIES = [
    "  आज मेरा दिन बहुत खराब गया, बहुत थक गया हूँ ",
    "machan semma happy da exam clear panniten today!",
    "இன்று வேலை மிகவும் கடினமாக இருந்தது நண்பா",
    "  yaar aaj office mein bahut stress ho gaya mujhe ",
]

SEMANTIC_QUERIES = [
    "आज का दिन काफी मुश्किल और थकाऊ रहा है",
    "Machan semma happy da test clear panniten today!",
    "இன்று அலுவலக வேலை மிகவும் சோர்வாக இருந்தது நண்பா",
    "Yaar aaj office mein kaafi pressure feel ho raha hai",
]


class _BenchmarkFakeRedis:
    """Minimal in-memory async Redis for --offline-mock benchmarking."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.hashes: dict[str, dict[str, str]] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.sets: dict[str, set[str]] = {}

    async def ping(self) -> str:
        return "PONG"

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        _ = ex
        self.kv[key] = value
        return True

    async def delete(self, *keys: str) -> int:
        removed = 0
        for k in keys:
            if k in self.kv:
                del self.kv[k]
                removed += 1
        return removed

    async def incr(self, key: str) -> int:
        val = int(self.kv.get(key, "0")) + 1
        self.kv[key] = str(val)
        return val

    async def sadd(self, key: str, *members: str) -> int:
        bucket = self.sets.setdefault(key, set())
        added = 0
        for m in members:
            if str(m) not in bucket:
                bucket.add(str(m))
                added += 1
        return added

    async def smembers(self, key: str) -> set[str]:
        return set(self.sets.get(key, set()))

    async def hset(self, key: str, field: str, value: str) -> int:
        bucket = self.hashes.setdefault(key, {})
        added = 0 if field in bucket else 1
        bucket[field] = value
        return added

    async def hgetall(self, key: str) -> dict[str, str]:
        return dict(self.hashes.get(key, {}))

    async def hdel(self, key: str, *fields: str) -> int:
        bucket = self.hashes.get(key, {})
        removed = 0
        for f in fields:
            if f in bucket:
                del bucket[f]
                removed += 1
        return removed

    async def zadd(self, key: str, scores: dict[str, float]) -> int:
        z = self.zsets.setdefault(key, {})
        added = 0
        for m, s in scores.items():
            if m not in z:
                added += 1
            z[m] = float(s)
        return added

    async def zcard(self, key: str) -> int:
        return len(self.zsets.get(key, {}))

    async def zrange(self, key: str, start: int, stop: int) -> list[str]:
        z = self.zsets.get(key, {})
        ordered = [m for m, _ in sorted(z.items(), key=lambda kv: (kv[1], kv[0]))]
        return ordered[start:] if stop == -1 else ordered[start : stop + 1]

    async def zrem(self, key: str, *members: str) -> int:
        z = self.zsets.get(key, {})
        removed = 0
        for m in members:
            if m in z:
                del z[m]
                removed += 1
        return removed


def _topic_vector(text: str) -> list[float]:
    """Deterministic orthogonal topic vectors matching the 4 benchmark clusters (>= 0.92 sim)."""
    t = text.lower()
    vec = np.zeros(768, dtype=np.float32)
    if any(k in t for k in ("खराब", "थक", "मुश्किल", "थकाऊ")):
        vec[10] = 1.0
        vec[0] = -0.15
    elif any(k in t for k in ("exam", "test", "panniten")):
        vec[20] = 1.0
        vec[0] = 0.15
    elif any(k in t for k in ("வேலை", "கடின", "சோர்வாக")):
        vec[30] = 1.0
        vec[0] = -0.15
    else:
        vec[40] = 1.0
        vec[0] = -0.15

    # Slight paraphrase perturbation (cosine ~ 0.988 >= 0.92)
    if any(k in t for k in ("मुश्किल", "test", "சோர்வாக", "pressure")):
        vec[99] = 0.15
    return l2_normalize(vec).tolist()


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _summarize(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    totals = [float(r["latency_ms"]["total_ms"]) for r in rows]
    llms = [float(r["latency_ms"]["llm_ms"]) for r in rows]
    hits = sum(1 for r in rows if r["cache_status"] in ("exact_hit", "semantic_hit"))
    return {
        "stage": name,
        "count": len(rows),
        "hit_rate": f"{(hits / len(rows) * 100):.0f}%",
        "mean_ms": f"{statistics.mean(totals):.2f}",
        "p50_ms": f"{_percentile(totals, 50):.2f}",
        "p95_ms": f"{_percentile(totals, 95):.2f}",
        "mean_llm_ms": f"{statistics.mean(llms):.2f}",
    }


async def run_benchmark(offline_mock: bool, base_url: str) -> None:
    if offline_mock:
        settings = Settings(
            _env_file=None,
            gemini_api_key="mock-key",
            groq_api_key="",
            upstash_redis_rest_url="",
            upstash_redis_rest_token="",
            semantic_cache_mode="script_partitioned",
            semantic_similarity_threshold=0.92,
        )
        fake_redis = _BenchmarkFakeRedis()
        app = create_app(settings, redis_client=fake_redis)

        async def mock_handler(request: httpx.Request) -> httpx.Response:
            if ":embedContent" in str(request.url):
                await asyncio.sleep(0.045)
                req_json = json.loads(request.content)
                txt = req_json["content"]["parts"][0]["text"]
                return httpx.Response(200, json={"embedding": {"values": _topic_vector(txt)}})
            if ":generateContent" in str(request.url):
                await asyncio.sleep(0.180)
                return httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {"content": {"parts": [{"text": "Simulated empathetic reply."}]}}
                        ]
                    },
                )
            return httpx.Response(404)

        mock_transport = httpx.MockTransport(mock_handler)
        async with app.router.lifespan_context(app):
            mocked_http = httpx.AsyncClient(transport=mock_transport)
            app.state.pipeline.embedder._client = mocked_http
            app.state.pipeline.llm._client = mocked_http
            try:
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    await _execute_phases(client)
            finally:
                await mocked_http.aclose()
    else:
        async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
            await _execute_phases(client)


async def _execute_phases(client: httpx.AsyncClient) -> None:
    cold_rows, exact_rows, sem_rows = [], [], []

    for q in COLD_QUERIES:
        r = await client.post("/chat", json={"text": q})
        r.raise_for_status()
        cold_rows.append(r.json())

    for q in EXACT_QUERIES:
        r = await client.post("/chat", json={"text": q})
        r.raise_for_status()
        exact_rows.append(r.json())

    for q in SEMANTIC_QUERIES:
        r = await client.post("/chat", json={"text": q})
        r.raise_for_status()
        sem_rows.append(r.json())

    summaries = [
        _summarize("Cold (Fresh LLM)", cold_rows),
        _summarize("Exact Cache Hit", exact_rows),
        _summarize("Semantic Cache Hit", sem_rows),
    ]

    all_rows = cold_rows + exact_rows + sem_rows
    llm_calls = sum(1 for r in all_rows if r["provider"] in ("gemini", "groq"))
    saved_pct = ((len(all_rows) - llm_calls) / len(all_rows)) * 100.0

    print("\n### Cache Latency & LLM Savings Benchmark\n")
    print(
        "| Phase | Queries | Cache Hit Rate | Mean Total (ms) | "
        "p50 (ms) | p95 (ms) | Mean LLM (ms) |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for s in summaries:
        print(
            f"| {s['stage']} | {s['count']} | {s['hit_rate']} | {s['mean_ms']} | "
            f"{s['p50_ms']} | {s['p95_ms']} | {s['mean_llm_ms']} |"
        )
    print(
        f"\nTotal queries: {len(all_rows)} | LLM calls made: {llm_calls} | "
        f"LLM calls saved: {saved_pct:.1f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Cold vs Exact vs Semantic Cache")
    parser.add_argument(
        "--offline-mock",
        action="store_true",
        help="Run in-process ASGI benchmark with simulated API latencies (0 external calls).",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Target server URL when running without --offline-mock.",
    )
    args = parser.parse_args()
    asyncio.run(run_benchmark(offline_mock=args.offline_mock, base_url=args.base_url))


if __name__ == "__main__":
    main()
