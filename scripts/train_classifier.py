"""Multi-dataset, leak-free sentiment classifier training and ONNX export pipeline.

Usage:
    # 1. Verify all Hugging Face Parquet datasets load cleanly (0 Gemini API calls):
    .venv\\Scripts\\python.exe scripts/train_classifier.py --verify-datasets

    # 2. Generate a valid smoke-test ONNX artifact locally (0 Gemini API calls):
    .venv\\Scripts\\python.exe scripts/train_classifier.py --smoke-synthetic

    # 3. Full live training using free-tier Gemini embeddings (reads GEMINI_API_KEY from .env):
    .venv\\Scripts\\python.exe scripts/train_classifier.py
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import onnxruntime as ort
import pandas as pd
from huggingface_hub import hf_hub_download
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

# Ensure project root is importable when running as `python scripts/train_classifier.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import get_settings  # noqa: E402
from app.text_utils import (  # noqa: E402
    clean_for_training,
    l2_normalize,
    normalize_for_cache_key,
)

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DATA_DIR = ROOT_DIR / "data"
EMBEDDINGS_CACHE_PATH = DATA_DIR / "embeddings_cache.npz"

INDIC_SENTIMENT_REPO = "ai4bharat/IndicSentiment"
HINGLISH_YT_REPO = "shae2977/hinglish-youtube-sentiments-dataset"
HINGLISH_TWEETS_REPO = "Abhishek4896/hindi-english-code-mixed-tweets-sentiment"
TAMIL_MIX_REPO = "community-datasets/tamilmixsentiment"
MALAYALAM_MIX_REPO = "wlkla/Malayalam_first_ready_for_sentiment"

ALL_INDIC_LANGS: tuple[str, ...] = (
    "as",
    "bd",
    "bn",
    "gu",
    "hi",
    "kn",
    "ml",
    "mr",
    "or",
    "pa",
    "ta",
    "te",
    "ur",
)
V1_MAJOR_INDIC_LANGS: tuple[str, ...] = ("hi", "bn", "ta", "te", "mr")
ALL_SOURCES: tuple[str, ...] = ("indic_native", "hinglish", "dravidian_codemix")
V1_MAJOR_SOURCES: tuple[str, ...] = ("indic_native", "hinglish")


@dataclass
class SampleRow:
    text: str
    label: int  # 0 = Negative, 1 = Positive
    source: str  # "indic_native" | "hinglish" | "dravidian_codemix"
    language: str
    group_id: str


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_indic_sentiment(
    limit_per_lang: int | None = None,
    langs: Sequence[str] | None = None,
    local_files_only: bool = False,
) -> list[SampleRow]:
    target_langs = sorted(langs) if langs else list(ALL_INDIC_LANGS)
    rows: list[SampleRow] = []
    for lang in target_langs:
        count = 0
        for split in ("test", "validation"):
            fname = f"translation-{lang}/{split}/0000.parquet"
            local_path = hf_hub_download(
                repo_id=INDIC_SENTIMENT_REPO,
                repo_type="dataset",
                revision="refs/convert/parquet",
                filename=fname,
                local_files_only=local_files_only,
            )
            df = pd.read_parquet(local_path)
            for rec in df.to_dict(orient="records"):
                raw_lbl = str(rec.get("LABEL", "")).strip().lower()
                if raw_lbl not in {"positive", "negative"}:
                    continue
                indic_text = clean_for_training(str(rec.get("INDIC REVIEW", "") or ""))
                if len(indic_text) < 3:
                    continue
                eng_text = normalize_for_cache_key(str(rec.get("ENGLISH REVIEW", "") or ""))
                # Parallel translations share ENGLISH REVIEW -> group_id prevents leakage
                group_id = (
                    f"ind_{_sha256_text(eng_text)}"
                    if eng_text
                    else f"ind_{_sha256_text(indic_text)}"
                )
                rows.append(
                    SampleRow(
                        text=indic_text,
                        label=1 if raw_lbl == "positive" else 0,
                        source="indic_native",
                        language=lang,
                        group_id=group_id,
                    )
                )
                count += 1
                if limit_per_lang and count >= limit_per_lang:
                    break
            if limit_per_lang and count >= limit_per_lang:
                break
    return rows


def _load_hinglish_with_datasets(
    limit: int | None = None,
    local_files_only: bool = False,
) -> list[tuple[SampleRow, str]]:
    rows: list[tuple[SampleRow, str]] = []
    yt_path = hf_hub_download(
        repo_id=HINGLISH_YT_REPO,
        repo_type="dataset",
        revision="refs/convert/parquet",
        filename="default/train/0000.parquet",
        local_files_only=local_files_only,
    )
    df_yt = pd.read_parquet(yt_path)
    for rec in df_yt.to_dict(orient="records"):
        raw_lbl = str(rec.get("sentiment", "")).strip().lower()
        if raw_lbl not in {"positive", "negative"}:
            continue
        text = clean_for_training(str(rec.get("comment", "") or ""))
        if len(text) < 3:
            continue
        rows.append(
            (
                SampleRow(
                    text=text,
                    label=1 if raw_lbl == "positive" else 0,
                    source="hinglish",
                    language="hi-en",
                    group_id=f"hi_{_sha256_text(normalize_for_cache_key(text))}",
                ),
                HINGLISH_YT_REPO,
            )
        )
        if limit and len(rows) >= limit:
            return rows

    tw_path = hf_hub_download(
        repo_id=HINGLISH_TWEETS_REPO,
        repo_type="dataset",
        revision="refs/convert/parquet",
        filename="default/train/0000.parquet",
        local_files_only=local_files_only,
    )
    df_tw = pd.read_parquet(tw_path)
    for rec in df_tw.to_dict(orient="records"):
        raw_lbl = str(rec.get("sentiment", "")).strip().lower()
        if raw_lbl not in {"positive", "negative"}:
            continue
        text = clean_for_training(str(rec.get("tweet", "") or ""))
        if len(text) < 3:
            continue
        rows.append(
            (
                SampleRow(
                    text=text,
                    label=1 if raw_lbl == "positive" else 0,
                    source="hinglish",
                    language="hi-en",
                    group_id=f"hi_{_sha256_text(normalize_for_cache_key(text))}",
                ),
                HINGLISH_TWEETS_REPO,
            )
        )
        if limit and len(rows) >= limit:
            break
    return rows


def _load_hinglish(limit: int | None = None, local_files_only: bool = False) -> list[SampleRow]:
    return [
        r for r, _ in _load_hinglish_with_datasets(limit=limit, local_files_only=local_files_only)
    ]


def _load_dravidian_with_datasets(
    limit: int | None = None,
    local_files_only: bool = False,
) -> list[tuple[SampleRow, str]]:
    rows: list[tuple[SampleRow, str]] = []
    for fname in (
        "data/train-00000-of-00001.parquet",
        "data/validation-00000-of-00001.parquet",
        "data/test-00000-of-00001.parquet",
    ):
        ta_path = hf_hub_download(
            repo_id=TAMIL_MIX_REPO,
            repo_type="dataset",
            filename=fname,
            local_files_only=local_files_only,
        )
        df_ta = pd.read_parquet(ta_path)
        for rec in df_ta.to_dict(orient="records"):
            # Verified ClassLabel: 0 = Positive, 1 = Negative; 2..4 = Mixed/Unknown/not-Tamil
            lbl = rec.get("label")
            if lbl not in (0, 1):
                continue
            text = clean_for_training(str(rec.get("text", "") or ""))
            if len(text) < 3:
                continue
            rows.append(
                (
                    SampleRow(
                        text=text,
                        label=1 if lbl == 0 else 0,
                        source="dravidian_codemix",
                        language="ta-en",
                        group_id=f"dr_{_sha256_text(normalize_for_cache_key(text))}",
                    ),
                    TAMIL_MIX_REPO,
                )
            )
            if limit and len(rows) >= limit:
                return rows

    ml_path = hf_hub_download(
        repo_id=MALAYALAM_MIX_REPO,
        repo_type="dataset",
        revision="refs/convert/parquet",
        filename="default/train/0000.parquet",
        local_files_only=local_files_only,
    )
    df_ml = pd.read_parquet(ml_path)
    for rec in df_ml.to_dict(orient="records"):
        raw_lbl = str(rec.get("label", "")).strip().lower()
        if raw_lbl not in {"positive", "negative"}:
            continue
        text = clean_for_training(str(rec.get("query", "") or ""))
        if len(text) < 3:
            continue
        rows.append(
            (
                SampleRow(
                    text=text,
                    label=1 if raw_lbl == "positive" else 0,
                    source="dravidian_codemix",
                    language="ml-en",
                    group_id=f"dr_{_sha256_text(normalize_for_cache_key(text))}",
                ),
                MALAYALAM_MIX_REPO,
            )
        )
        if limit and len(rows) >= limit:
            break
    return rows


def _load_dravidian_codemix(
    limit: int | None = None, local_files_only: bool = False
) -> list[SampleRow]:
    return [
        r for r, _ in _load_dravidian_with_datasets(limit=limit, local_files_only=local_files_only)
    ]


def load_clean_pool(
    sources: Sequence[str] = ALL_SOURCES,
    indic_langs: Sequence[str] = ALL_INDIC_LANGS,
    local_files_only: bool = False,
) -> tuple[list[SampleRow], dict[str, list[SampleRow]]]:
    """Load requested datasets, run exact dedup, and return clean rows + per-dataset lists."""
    tagged: list[tuple[SampleRow, str]] = []
    if "indic_native" in sources:
        for row in _load_indic_sentiment(langs=indic_langs, local_files_only=local_files_only):
            tagged.append((row, INDIC_SENTIMENT_REPO))
    if "hinglish" in sources:
        tagged.extend(_load_hinglish_with_datasets(local_files_only=local_files_only))
    if "dravidian_codemix" in sources:
        tagged.extend(_load_dravidian_with_datasets(local_files_only=local_files_only))

    seen: set[str] = set()
    deduped: list[SampleRow] = []
    by_dataset: dict[str, list[SampleRow]] = defaultdict(list)
    for row, ds_name in tagged:
        key = normalize_for_cache_key(row.text)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(row)
        by_dataset[ds_name].append(row)
    return deduped, dict(by_dataset)


def verify_datasets() -> None:
    """Download small Parquet samples from all three dataset families and print summary."""
    print("Verifying Hugging Face Parquet datasets (no Gemini API calls)...")
    indic = _load_indic_sentiment(limit_per_lang=20)
    hinglish = _load_hinglish(limit=50)
    dravidian = _load_dravidian_codemix(limit=50)
    for name, subset in (
        ("ai4bharat/IndicSentiment", indic),
        ("Hinglish (YT + Tweets)", hinglish),
        ("Dravidian CodeMix (TamilMix + MalayalamMix)", dravidian),
    ):
        pos = sum(1 for r in subset if r.label == 1)
        neg = sum(1 for r in subset if r.label == 0)
        sample = subset[0] if subset else None
        print(f"  [OK] {name}: {len(subset)} rows (pos={pos}, neg={neg})")
        if sample:
            print(f"       sample[{sample.language} lbl={sample.label}]: {sample.text[:90]}")


def deduplicate_exact(rows: list[SampleRow]) -> list[SampleRow]:
    """Remove exact text duplicates before splitting."""
    seen: set[str] = set()
    unique: list[SampleRow] = []
    for row in rows:
        key = normalize_for_cache_key(row.text)
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def _pick_cache_first_round_robin(
    candidates: list[SampleRow],
    count: int,
    cached_hashes: set[str],
    rng: np.random.Generator,
) -> list[SampleRow]:
    """Pick cached rows first, then spread uncached picks evenly across languages."""
    if count <= 0 or not candidates:
        return []
    cached: list[SampleRow] = []
    uncached: list[SampleRow] = []
    for r in candidates:
        h = _sha256_text(normalize_for_cache_key(r.text))
        (cached if h in cached_hashes else uncached).append(r)

    picked: list[SampleRow] = []
    if cached:
        perm = rng.permutation(len(cached))
        picked.extend(cached[i] for i in perm[:count])

    need = count - len(picked)
    if need > 0 and uncached:
        by_lang: dict[str, list[SampleRow]] = {}
        for r in uncached:
            by_lang.setdefault(r.language, []).append(r)
        queues: list[list[SampleRow]] = []
        for lang in sorted(by_lang):
            lang_rows = by_lang[lang]
            perm = rng.permutation(len(lang_rows))
            queues.append([lang_rows[i] for i in perm])
        idx = 0
        while len(picked) < count and any(queues):
            q = queues[idx % len(queues)]
            if q:
                picked.append(q.pop(0))
            queues = [item for item in queues if item]
            idx += 1
    return picked


def balanced_sample_per_source(
    rows: list[SampleRow],
    max_per_source: int,
    cached_hashes: set[str] | None = None,
    seed: int = 42,
) -> list[SampleRow]:
    """Sample balanced Positive/Negative rows per source, reusing cached embeddings first."""
    rng = np.random.default_rng(seed)
    cached_set = cached_hashes or set()
    by_source: dict[str, list[SampleRow]] = {}
    for r in rows:
        by_source.setdefault(r.source, []).append(r)

    selected: list[SampleRow] = []
    for source, source_rows in sorted(by_source.items()):
        pos = [r for r in source_rows if r.label == 1]
        neg = [r for r in source_rows if r.label == 0]
        half = max_per_source // 2
        n_pos = min(len(pos), half)
        n_neg = min(len(neg), half)
        # Top up from whichever class has remainder if one side is smaller
        rem = max_per_source - (n_pos + n_neg)
        if rem > 0 and len(pos) > n_pos:
            n_pos = min(len(pos), n_pos + rem)
        elif rem > 0 and len(neg) > n_neg:
            n_neg = min(len(neg), n_neg + rem)

        pos_picked = _pick_cache_first_round_robin(pos, n_pos, cached_set, rng)
        neg_picked = _pick_cache_first_round_robin(neg, n_neg, cached_set, rng)
        selected.extend(pos_picked)
        selected.extend(neg_picked)
        reused = sum(
            1
            for r in pos_picked + neg_picked
            if _sha256_text(normalize_for_cache_key(r.text)) in cached_set
        )
        print(
            f"Sampled {source}: {len(pos_picked)} positive + {len(neg_picked)} negative "
            f"= {len(pos_picked) + len(neg_picked)} (reused {reused} cached)"
        )
    return selected


def _parse_429_details(resp: httpx.Response) -> tuple[bool, float | None, str]:
    """Inspect Gemini 429 JSON error details for daily vs per-minute quota and retryDelay."""
    is_daily = False
    retry_delay_s: float | None = None
    quota_tags: list[str] = []
    with contextlib.suppress(Exception):
        details = resp.json().get("error", {}).get("details", [])
        for detail in details:
            for violation in detail.get("violations", []):
                qid = str(violation.get("quotaId", ""))
                qmetric = str(violation.get("quotaMetric", ""))
                tag = qid or qmetric
                if tag:
                    quota_tags.append(tag)
                if "PerDay" in qid or "PerDay" in qmetric or "Daily" in qid:
                    is_daily = True
            raw_delay = detail.get("retryDelay")
            if isinstance(raw_delay, str) and raw_delay.endswith("s"):
                with contextlib.suppress(ValueError):
                    retry_delay_s = float(raw_delay[:-1])
    summary = ", ".join(quota_tags) if quota_tags else "unknown_quota"
    return is_daily, retry_delay_s, summary


def _load_embedding_cache(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    data = np.load(path, allow_pickle=False)
    keys = data["keys"]
    vecs = data["vectors"]
    return {str(k): vecs[i] for i, k in enumerate(keys)}


def _save_embedding_cache(path: Path, cache: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = np.array(list(cache.keys()), dtype=str)
    vecs = (
        np.stack(list(cache.values())).astype(np.float32)
        if cache
        else np.empty((0, 768), dtype=np.float32)
    )
    np.savez_compressed(path, keys=keys, vectors=vecs)


def fetch_gemini_embeddings_resumable(
    texts: list[str],
    api_key: str,
    model: str,
    dim: int,
    batch_size: int = 50,
    min_interval_seconds: float = 33.0,
) -> np.ndarray:
    """Embed texts using Gemini batchEmbedContents with local .npz checkpointing."""
    cache = _load_embedding_cache(EMBEDDINGS_CACHE_PATH)
    hashes = [_sha256_text(normalize_for_cache_key(t)) for t in texts]
    missing_pairs = [(h, t) for h, t in zip(hashes, texts, strict=True) if h not in cache]
    # Deduplicate missing pairs by hash
    missing_unique: dict[str, str] = {}
    for h, t in missing_pairs:
        missing_unique.setdefault(h, t)

    if missing_unique:
        print(
            f"Fetching {len(missing_unique)} embeddings from Gemini "
            f"({model}, dim={dim}, batch_size={batch_size})..."
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
        headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
        items = list(missing_unique.items())
        last_success_ts = 0.0

        with httpx.Client(timeout=30.0) as client:
            for start in tqdm(range(0, len(items), batch_size), desc="Embedding batches"):
                batch = items[start : start + batch_size]
                body = {
                    "requests": [
                        {
                            "model": f"models/{model}",
                            "content": {"parts": [{"text": text[:1500]}]},
                            "taskType": "SEMANTIC_SIMILARITY",
                            "outputDimensionality": dim,
                        }
                        for _, text in batch
                    ]
                }
                if last_success_ts > 0.0:
                    elapsed = time.monotonic() - last_success_ts
                    if elapsed < min_interval_seconds:
                        time.sleep(min_interval_seconds - elapsed)

                for attempt in range(6):
                    try:
                        resp = client.post(url, headers=headers, json=body)
                    except (httpx.RequestError, httpx.TimeoutException) as exc:
                        wait_s = min(60.0, 4.0 * (2**attempt))
                        print(
                            f"Network error ({type(exc).__name__}) during batch embed; "
                            f"sleeping {wait_s:.1f}s (attempt {attempt + 1}/6)..."
                        )
                        time.sleep(wait_s)
                        continue
                    if resp.status_code == 200:
                        embs = resp.json()["embeddings"]
                        for (h, _), item in zip(batch, embs, strict=True):
                            vec = l2_normalize(np.asarray(item["values"], dtype=np.float32))
                            cache[h] = vec
                        _save_embedding_cache(EMBEDDINGS_CACHE_PATH, cache)
                        last_success_ts = time.monotonic()
                        break
                    if resp.status_code == 429:
                        is_daily, retry_delay_s, quota_info = _parse_429_details(resp)
                        if is_daily:
                            raise RuntimeError(
                                f"Daily Gemini embedding quota reached ({quota_info}); "
                                f"{len(cache)} embeddings saved in {EMBEDDINGS_CACHE_PATH}. "
                                "Re-run after quota reset to resume."
                            )
                        wait_s = max((retry_delay_s or 0.0) + 2.0, 62.0)
                        print(
                            f"HTTP 429 ({quota_info}, retryDelay={retry_delay_s}s); "
                            f"sleeping {wait_s:.1f}s (attempt {attempt + 1}/6)..."
                        )
                        time.sleep(wait_s)
                    elif resp.status_code in (500, 502, 503, 504):
                        wait_s = min(60.0, 4.0 * (2**attempt))
                        print(
                            f"HTTP {resp.status_code} during batch embed; sleeping {wait_s:.1f}s..."
                        )
                        time.sleep(wait_s)
                    else:
                        raise RuntimeError(
                            f"Gemini batchEmbedContents failed ({resp.status_code}): "
                            f"{resp.text[:300]}"
                        )
                else:
                    raise RuntimeError(
                        "Exhausted retries during Gemini batchEmbedContents; "
                        "partial progress saved."
                    )
    else:
        print(f"All {len(texts)} embeddings found in local cache {EMBEDDINGS_CACHE_PATH}.")

    return np.stack([cache[h] for h in hashes]).astype(np.float32)


def cluster_near_duplicates(
    embeddings: np.ndarray, group_ids: list[str], sim_threshold: float = 0.95
) -> tuple[list[str], int]:
    """Union near-duplicate embeddings (cosine >= sim_threshold) into shared group IDs."""
    n = len(embeddings)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Also union items that already share a parallel-translation group_id
    gid_first: dict[str, int] = {}
    for idx, gid in enumerate(group_ids):
        if gid in gid_first:
            union(gid_first[gid], idx)
        else:
            gid_first[gid] = idx

    # Blockwise cosine similarity to keep memory O(block * N)
    block_size = 512
    merged_pairs = 0
    for start in range(0, n, block_size):
        end = min(n, start + block_size)
        sims = embeddings[start:end] @ embeddings[start:].T
        local_rows, local_cols = np.where(sims >= sim_threshold)
        for lr, lc in zip(local_rows.tolist(), local_cols.tolist(), strict=True):
            i = start + lr
            j = start + lc
            if i < j and find(i) != find(j):
                union(i, j)
                merged_pairs += 1

    clustered_groups = [f"grp_{find(i)}" for i in range(n)]
    return clustered_groups, merged_pairs


def leak_free_group_split(
    strata: list[str], group_ids: list[str], seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perform leak-free 80/10/10 train/val/test split grouped by group_id."""
    n = len(strata)
    indices = np.arange(n)
    groups_arr = np.array(group_ids)
    strata_arr = np.array(strata)

    # 10-fold StratifiedGroupKFold -> 8 folds train, 1 fold val, 1 fold test (80/10/10)
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    folds = list(sgkf.split(indices, strata_arr, groups_arr))

    # Each fold[k][1] is a ~10% held-out test index slice
    test_idx = folds[0][1]
    val_idx = folds[1][1]
    train_idx = np.concatenate([folds[k][1] for k in range(2, 10)])

    train_groups = set(groups_arr[train_idx])
    val_groups = set(groups_arr[val_idx])
    test_groups = set(groups_arr[test_idx])

    assert len(train_groups & val_groups) == 0, "Data leakage: train/val group overlap!"
    assert len(train_groups & test_groups) == 0, "Data leakage: train/test group overlap!"
    assert len(val_groups & test_groups) == 0, "Data leakage: val/test group overlap!"

    return train_idx, val_idx, test_idx


def _wilson_ci(successes: int, total: int, z: float = 1.959964) -> list[float] | None:
    """Compute Wilson score 95% confidence interval [low, high] for a proportion."""
    if total < 1:
        return None
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _bootstrap_ci(
    y: np.ndarray,
    values: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 2000,
    seed: int = 42,
    require_two_classes: bool = False,
) -> list[float] | None:
    """Compute non-parametric percentile 95% confidence interval [low, high]."""
    n = len(y)
    if n < 2:
        return None
    rng = np.random.default_rng(seed)
    scores: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if require_two_classes and len(np.unique(yb)) < 2:
            continue
        scores.append(float(metric_fn(yb, values[idx])))
    if not scores:
        return None
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _compute_slice_metrics(
    ym: np.ndarray,
    pm: np.ndarray,
    prob_m: np.ndarray,
    include_ci: bool = False,
) -> dict[str, Any]:
    """Compute Macro-F1, Accuracy, ROC-AUC, Brier Score, and non-degenerate 95% CIs."""
    n = int(len(ym))
    two_classes = len(np.unique(ym)) == 2
    acc = round(float(accuracy_score(ym, pm)), 4)
    macro_f1 = round(float(f1_score(ym, pm, average="macro")), 4)
    roc_auc = round(float(roc_auc_score(ym, prob_m)), 4) if two_classes else None
    brier = round(float(brier_score_loss(ym, prob_m)), 4)

    entry: dict[str, Any] = {
        "count": n,
        "macro_f1": macro_f1,
        "accuracy": acc,
        "roc_auc": roc_auc,
        "brier_score": brier,
    }
    if include_ci:
        entry["accuracy_ci95"] = _wilson_ci(int(np.sum(ym == pm)), n)

        f1_ci = _bootstrap_ci(ym, pm, lambda yt, yp: f1_score(yt, yp, average="macro"))
        if macro_f1 >= 0.9999 or (f1_ci is not None and f1_ci[0] == f1_ci[1] == 1.0):
            f1_ci = _wilson_ci(n, n)
        entry["macro_f1_ci95"] = f1_ci

        if two_classes and roc_auc is not None:
            auc_ci = _bootstrap_ci(ym, prob_m, roc_auc_score, require_two_classes=True)
            if roc_auc >= 0.9999 or (auc_ci is not None and auc_ci[0] == auc_ci[1] == 1.0):
                auc_ci = _wilson_ci(n, n)
            entry["roc_auc_ci95"] = auc_ci
        else:
            entry["roc_auc_ci95"] = None

        entry["brier_score_ci95"] = _bootstrap_ci(ym, prob_m, brier_score_loss)
    return entry


def _evaluate_probs(
    probs: np.ndarray,
    y: np.ndarray,
    sources: list[str],
    languages: list[str] | None = None,
    include_ci: bool = False,
) -> dict[str, Any]:
    preds = (probs >= 0.5).astype(int)
    metrics = _compute_slice_metrics(y, preds, probs, include_ci=include_ci)
    metrics["per_source"] = {}
    metrics["per_language"] = {}

    src_arr = np.array(sources)
    for src in sorted(set(sources)):
        mask = src_arr == src
        if np.sum(mask) < 2:
            continue
        metrics["per_source"][src] = _compute_slice_metrics(
            y[mask], preds[mask], probs[mask], include_ci=include_ci
        )

    if languages is not None:
        lang_arr = np.array(languages)
        for lang in sorted(set(languages)):
            mask = (src_arr == "indic_native") & (lang_arr == lang)
            if np.sum(mask) < 2:
                continue
            metrics["per_language"][lang] = _compute_slice_metrics(
                y[mask], preds[mask], probs[mask], include_ci=include_ci
            )
    return metrics


def train_and_export(
    embeddings: np.ndarray,
    labels: np.ndarray,
    sources: list[str],
    group_ids: list[str],
    dim: int,
    is_smoke_artifact: bool,
    dataset_summary: dict[str, int],
    languages: list[str] | None = None,
) -> None:
    """Cluster near-dups, select C via grouped 5-fold CV, train balanced LR, export ONNX."""
    clustered_groups, merged_pairs = cluster_near_duplicates(
        embeddings, group_ids, sim_threshold=0.95
    )
    print(f"Near-duplicate clustering merged {merged_pairs} high-similarity pairs (>= 0.95).")

    n = len(labels)
    indices = np.arange(n)
    groups_arr = np.array(clustered_groups)
    strata_arr = np.array([f"{s}_{int(y)}" for s, y in zip(sources, labels, strict=True)])

    # Leak-free 80/20 outer split (fold 0 = 20% held-out test, folds 1-4 = 80% train/CV)
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    outer_folds = list(outer_cv.split(indices, strata_arr, groups_arr))
    train_idx, test_idx = outer_folds[0][0], outer_folds[0][1]

    assert len(set(groups_arr[train_idx]) & set(groups_arr[test_idx])) == 0, (
        "Data leakage: train/test group overlap!"
    )
    print(f"Leak-free split sizes -> train={len(train_idx)}, test={len(test_idx)}")

    x_train, y_train = embeddings[train_idx], labels[train_idx]
    x_test, y_test = embeddings[test_idx], labels[test_idx]
    src_train = [sources[i] for i in train_idx]
    src_test = [sources[i] for i in test_idx]
    lang_train = [languages[i] for i in train_idx] if languages is not None else None
    lang_test = [languages[i] for i in test_idx] if languages is not None else None
    grp_train = groups_arr[train_idx]
    strata_train = strata_arr[train_idx]

    # Grouped 5-fold CV on train split to select LogisticRegression regularization C
    inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_splits = list(inner_cv.split(x_train, strata_train, grp_train))
    for tr_f, va_f in cv_splits:
        assert len(set(grp_train[tr_f]) & set(grp_train[va_f])) == 0, (
            "Data leakage inside 5-fold CV!"
        )

    c_grid = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0)
    best_c = 1.0
    best_macro_f1 = -1.0
    best_oof_probs = np.zeros(len(y_train), dtype=np.float32)
    cv_results: dict[str, dict[str, Any]] = {}

    for c_val in c_grid:
        oof_probs = np.zeros(len(y_train), dtype=np.float32)
        for tr_f, va_f in cv_splits:
            clf = LogisticRegression(
                C=c_val, class_weight="balanced", max_iter=1000, random_state=42
            )
            clf.fit(x_train[tr_f], y_train[tr_f])
            oof_probs[va_f] = clf.predict_proba(x_train[va_f])[:, 1]
        m = _evaluate_probs(oof_probs, y_train, src_train, languages=lang_train, include_ci=False)
        cv_results[str(c_val)] = m
        if m["macro_f1"] > best_macro_f1:
            best_macro_f1 = m["macro_f1"]
            best_oof_probs = oof_probs
            best_c = c_val

    best_cv_metrics = _evaluate_probs(
        best_oof_probs, y_train, src_train, languages=lang_train, include_ci=True
    )

    winner = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000, random_state=42)
    winner.fit(x_train, y_train)
    winner_name = f"LogisticRegression(C={best_c}, class_weight='balanced')"

    test_probs = winner.predict_proba(x_test)[:, 1]
    test_metrics = _evaluate_probs(
        test_probs, y_test, src_test, languages=lang_test, include_ci=True
    )

    print(f"Selected via grouped 5-fold CV: {winner_name}")
    print(f"5-Fold CV OOF Metrics: {json.dumps(best_cv_metrics)}")
    print(f"Held-out Test Metrics: {json.dumps(test_metrics)}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = ARTIFACTS_DIR / "sentiment_classifier.onnx"
    meta_path = ARTIFACTS_DIR / "model_metadata.json"

    onnx_model = convert_sklearn(
        winner,
        initial_types=[("embedding", FloatTensorType([None, dim]))],
        options={type(winner): {"zipmap": False}},
        target_opset=17,
    )
    onnx_path.write_bytes(onnx_model.SerializeToString())

    # Verify ONNX Runtime parity against scikit-learn
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_outputs = session.run(None, {input_name: x_test[:32].astype(np.float32)})
    ort_probs = np.asarray(ort_outputs[1], dtype=np.float32)
    sk_probs = winner.predict_proba(x_test[:32]).astype(np.float32)
    if not np.allclose(ort_probs, sk_probs, atol=1e-5):
        raise RuntimeError("ONNX exported probabilities diverge from scikit-learn beyond 1e-5!")
    print("ONNX Runtime parity check passed (atol=1e-5).")

    metadata = {
        "model_version": "0.1.0-smoke" if is_smoke_artifact else "1.2.0-v1-major-lr",
        "is_smoke_artifact": is_smoke_artifact,
        "architecture": winner_name,
        "best_c": best_c,
        "class_weight": "balanced",
        "ci_method": "bootstrap_2000_with_wilson_95_at_boundary",
        "embedding_model": "gemini-embedding-001",
        "embedding_dim": dim,
        "positive_threshold": 0.5,
        "classes": ["Negative", "Positive"],
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "dataset_summary": dataset_summary,
        "near_dup_pairs_merged": merged_pairs,
        "split_sizes": {
            "train": int(len(train_idx)),
            "test": int(len(test_idx)),
        },
        "cv_5fold_oof_metrics": best_cv_metrics,
        "cv_grid_macro_f1": {k: v["macro_f1"] for k, v in cv_results.items()},
        "test_metrics": test_metrics,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved ONNX model -> {onnx_path} ({onnx_path.stat().st_size} bytes)")
    print(f"Saved metadata   -> {meta_path}")


def run_smoke_synthetic(dim: int = 768) -> None:
    """Create deterministic synthetic embeddings and run the full leak-free ONNX pipeline."""
    print("Running synthetic smoke training pipeline (0 external API calls)...")
    rng = np.random.default_rng(42)
    n_total = 2400
    sources = ["indic_native"] * 800 + ["hinglish"] * 800 + ["dravidian_codemix"] * 800
    labels = np.tile([0, 1], n_total // 2).astype(int)

    # Create informative directional cluster + source nuisance directions + duplicate groups
    pos_dir = l2_normalize(rng.normal(size=dim).astype(np.float32))
    embeddings = rng.normal(scale=0.35, size=(n_total, dim)).astype(np.float32)
    for i in range(n_total):
        sign = 1.0 if labels[i] == 1 else -1.0
        embeddings[i] += sign * 0.45 * pos_dir
    embeddings = l2_normalize(embeddings)

    # Inject simulated parallel-translation groups and near-duplicates to exercise dedup assertions
    group_ids = [f"syn_grp_{i // 2}" if i < 600 else f"syn_grp_{i}" for i in range(n_total)]
    embeddings[1] = embeddings[0]  # Exact duplicate embedding
    embeddings[3] = l2_normalize(embeddings[2] + 0.01 * rng.normal(size=dim).astype(np.float32))

    train_and_export(
        embeddings=embeddings,
        labels=labels,
        sources=sources,
        group_ids=group_ids,
        dim=dim,
        is_smoke_artifact=True,
        dataset_summary={"indic_native": 800, "hinglish": 800, "dravidian_codemix": 800},
    )


def _resolve_scope(
    profile: str,
    sources_arg: str | None,
    indic_langs_arg: str | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if profile == "v1_major":
        sources = V1_MAJOR_SOURCES
        langs = V1_MAJOR_INDIC_LANGS
    else:
        sources = ALL_SOURCES
        langs = ALL_INDIC_LANGS

    if sources_arg:
        sources = tuple(s.strip() for s in sources_arg.split(",") if s.strip())
    if indic_langs_arg:
        langs = tuple(lang.strip() for lang in indic_langs_arg.split(",") if lang.strip())
    return sources, langs


def run_audit(sources: Sequence[str], indic_langs: Sequence[str]) -> None:
    """Print exact clean pool, unique group, and embedding cache counts (0 API calls)."""
    try:
        deduped, by_dataset = load_clean_pool(
            sources=sources, indic_langs=indic_langs, local_files_only=True
        )
    except Exception:
        deduped, by_dataset = load_clean_pool(
            sources=sources, indic_langs=indic_langs, local_files_only=False
        )

    cached_hashes = set(_load_embedding_cache(EMBEDDINGS_CACHE_PATH).keys())

    print(f"\n### Clean Pool Audit (sources={list(sources)}, indic_langs={list(indic_langs)})\n")

    if "indic_native" in sources:
        by_lang: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"pos": 0, "neg": 0, "groups": set(), "cached_pos": 0, "cached_neg": 0}
        )
        for r in deduped:
            if r.source != "indic_native":
                continue
            b = by_lang[r.language]
            h = _sha256_text(normalize_for_cache_key(r.text))
            is_cached = h in cached_hashes
            if r.label == 1:
                b["pos"] += 1
                if is_cached:
                    b["cached_pos"] += 1
            else:
                b["neg"] += 1
                if is_cached:
                    b["cached_neg"] += 1
            b["groups"].add(r.group_id)

        print("#### `indic_native` Breakdown by Language\n")
        print("| Language | Positive | Negative | Total | Unique `group_id`s | Cached (Pos/Neg) |")
        print("| :--- | ---: | ---: | ---: | ---: | :---: |")
        for lang in sorted(by_lang):
            b = by_lang[lang]
            tot = b["pos"] + b["neg"]
            print(
                f"| `{lang}` | {b['pos']} | {b['neg']} | {tot} | "
                f"{len(b['groups'])} | {b['cached_pos']} / {b['cached_neg']} |"
            )

    print("\n#### Individual Datasets\n")
    print("| Dataset | Source Group | Positive | Negative | Total | Unique `group_id`s |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: |")
    for ds_name, ds_rows in by_dataset.items():
        pos = sum(1 for r in ds_rows if r.label == 1)
        neg = sum(1 for r in ds_rows if r.label == 0)
        grps = len({r.group_id for r in ds_rows})
        src = ds_rows[0].source if ds_rows else "-"
        print(f"| `{ds_name}` | `{src}` | {pos} | {neg} | {pos + neg} | {grps} |")

    by_src: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"pos": 0, "neg": 0, "groups": set(), "cached_pos": 0, "cached_neg": 0}
    )
    for r in deduped:
        b = by_src[r.source]
        h = _sha256_text(normalize_for_cache_key(r.text))
        is_cached = h in cached_hashes
        if r.label == 1:
            b["pos"] += 1
            if is_cached:
                b["cached_pos"] += 1
        else:
            b["neg"] += 1
            if is_cached:
                b["cached_neg"] += 1
        b["groups"].add(r.group_id)

    print("\n#### Combined Source Groups & Cache Coverage\n")
    print(
        "| Source Group | Positive | Negative | Total | Unique `group_id`s | "
        "Cached Total (Pos / Neg) |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | :---: |")
    tot_pos = tot_neg = tot_c_pos = tot_c_neg = 0
    all_groups: set[str] = set()
    for src in sorted(by_src):
        b = by_src[src]
        tot = b["pos"] + b["neg"]
        c_tot = b["cached_pos"] + b["cached_neg"]
        tot_pos += b["pos"]
        tot_neg += b["neg"]
        tot_c_pos += b["cached_pos"]
        tot_c_neg += b["cached_neg"]
        all_groups |= b["groups"]
        print(
            f"| `{src}` | {b['pos']} | {b['neg']} | {tot} | {len(b['groups'])} | "
            f"{c_tot} ({b['cached_pos']} / {b['cached_neg']}) |"
        )
    print(
        f"| **Total Clean Pool** | **{tot_pos}** | **{tot_neg}** | "
        f"**{tot_pos + tot_neg}** | **{len(all_groups)}** | "
        f"**{tot_c_pos + tot_c_neg} ({tot_c_pos} / {tot_c_neg})** |"
    )

    min_per_class = min(min(b["pos"], b["neg"]) for b in by_src.values())
    max_bal_per_src = min_per_class * 2
    max_bal_total = max_bal_per_src * len(by_src)
    print(f"\nMax strictly balanced pool (50/50 Pos/Neg, equal per source): {max_bal_total} rows")
    for target_per_src in sorted({1800, max_bal_per_src}):
        if target_per_src > max_bal_per_src:
            continue
        half = target_per_src // 2
        reused = sum(
            min(b["cached_pos"], half) + min(b["cached_neg"], half) for b in by_src.values()
        )
        total_target = target_per_src * len(by_src)
        print(
            f"- Target `{total_target}` balanced (`{target_per_src}`/source = "
            f"`{half}` Pos + `{half}` Neg): reuses **{reused}** cached, "
            f"needs **{total_target - reused}** new embeddings."
        )


def _prioritize_uncached_rows(uncached_rows: list[SampleRow], seed: int = 42) -> list[SampleRow]:
    """Order uncached rows weakest-slice first (hinglish -> dravidian_codemix -> indic_native)."""
    rng = np.random.default_rng(seed)
    priority_order = ("hinglish", "dravidian_codemix", "indic_native")
    present_sources = set(r.source for r in uncached_rows)
    ordered_sources = [s for s in priority_order if s in present_sources] + sorted(
        present_sources - set(priority_order)
    )

    ordered: list[SampleRow] = []
    for src in ordered_sources:
        src_rows = [r for r in uncached_rows if r.source == src]
        pos = _pick_cache_first_round_robin(
            [r for r in src_rows if r.label == 1], len(src_rows), set(), rng
        )
        neg = _pick_cache_first_round_robin(
            [r for r in src_rows if r.label == 0], len(src_rows), set(), rng
        )
        # Interleave Positive and Negative evenly so incremental batches stay balanced
        max_len = max(len(pos), len(neg))
        for i in range(max_len):
            if i < len(pos):
                ordered.append(pos[i])
            if i < len(neg):
                ordered.append(neg[i])
    return ordered


def run_live_training(
    max_per_source: int | None = None,
    max_new_embeddings: int | None = None,
    embed_sources: Sequence[str] | None = None,
    batch_size: int = 50,
    sources: Sequence[str] = V1_MAJOR_SOURCES,
    indic_langs: Sequence[str] = V1_MAJOR_INDIC_LANGS,
    cached_only: bool = False,
) -> None:
    """Train balanced LogisticRegression on all rows (or cached/incremental) and export ONNX."""
    settings = get_settings()
    api_key = settings.gemini_api_key.strip() or os.getenv("GEMINI_API_KEY", "").strip()
    if not cached_only and not api_key:
        raise SystemExit(
            "GEMINI_API_KEY is missing. Set it in .env or environment before live training, "
            "or run with --cached-only / --smoke-synthetic / --verify-datasets / --audit-only."
        )

    print(f"Loading clean pool (sources={list(sources)}, indic_langs={list(indic_langs)})...")
    deduped, _ = load_clean_pool(
        sources=sources,
        indic_langs=indic_langs,
        local_files_only=cached_only,
    )
    print(f"Retained {len(deduped)} unique binary-aligned rows after exact deduplication.")

    cache = _load_embedding_cache(EMBEDDINGS_CACHE_PATH)
    cached_hashes = set(cache.keys())

    if cached_only:
        selected = [
            r for r in deduped if _sha256_text(normalize_for_cache_key(r.text)) in cached_hashes
        ]
        if not selected:
            raise SystemExit("No cached embeddings matched the selected profile.")
        print(f"Using {len(selected)} cached rows (--cached-only, 0 Gemini API calls).")
        embeddings = np.stack(
            [cache[_sha256_text(normalize_for_cache_key(r.text))] for r in selected]
        ).astype(np.float32)
    elif max_new_embeddings is not None:
        allowed_embed_sources = set(embed_sources) if embed_sources else set(sources)
        uncached = [
            r
            for r in deduped
            if r.source in allowed_embed_sources
            and _sha256_text(normalize_for_cache_key(r.text)) not in cached_hashes
        ]
        prioritized = _prioritize_uncached_rows(uncached)[:max_new_embeddings]
        if prioritized:
            src_counts = {
                s: sum(1 for r in prioritized if r.source == s)
                for s in sorted({r.source for r in prioritized})
            }
            lang_counts = {
                lang: sum(1 for r in prioritized if r.language == lang)
                for lang in sorted({r.language for r in prioritized})
            }
            print(
                f"Incrementally embedding {len(prioritized)} new rows "
                f"(sources={src_counts}, languages={lang_counts})..."
            )
            try:
                fetch_gemini_embeddings_resumable(
                    texts=[r.text for r in prioritized],
                    api_key=api_key,
                    model=settings.gemini_embedding_model,
                    dim=settings.gemini_embedding_dim,
                    batch_size=batch_size,
                )
            except RuntimeError as exc:
                print(
                    f"Stopped embedding cleanly ({exc}); "
                    f"proceeding with all embeddings saved in {EMBEDDINGS_CACHE_PATH}."
                )
        else:
            print("All clean rows matching --embed-source are already cached.")

        cache = _load_embedding_cache(EMBEDDINGS_CACHE_PATH)
        cached_hashes = set(cache.keys())
        selected = [
            r for r in deduped if _sha256_text(normalize_for_cache_key(r.text)) in cached_hashes
        ]
        print(f"Training on {len(selected)} total cached rows in profile.")
        embeddings = np.stack(
            [cache[_sha256_text(normalize_for_cache_key(r.text))] for r in selected]
        ).astype(np.float32)
    else:
        if max_per_source is not None:
            selected = balanced_sample_per_source(
                deduped, max_per_source=max_per_source, cached_hashes=cached_hashes
            )
        else:
            selected = deduped
            print(f"Using ALL {len(selected)} clean rows (class_weight='balanced').")
        texts = [r.text for r in selected]
        embeddings = fetch_gemini_embeddings_resumable(
            texts=texts,
            api_key=api_key,
            model=settings.gemini_embedding_model,
            dim=settings.gemini_embedding_dim,
            batch_size=batch_size,
        )

    labels = np.array([r.label for r in selected], dtype=int)
    sampled_sources = [r.source for r in selected]
    sampled_languages = [r.language for r in selected]
    group_ids = [r.group_id for r in selected]
    summary = {s: sampled_sources.count(s) for s in sorted(set(sampled_sources))}
    train_and_export(
        embeddings=embeddings,
        labels=labels,
        sources=sampled_sources,
        languages=sampled_languages,
        group_ids=group_ids,
        dim=settings.gemini_embedding_dim,
        is_smoke_artifact=False,
        dataset_summary=summary,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Indic + Code-Mixed ONNX sentiment classifier"
    )
    parser.add_argument(
        "--verify-datasets",
        action="store_true",
        help="Verify Hugging Face Parquet dataset loading without calling Gemini.",
    )
    parser.add_argument(
        "--smoke-synthetic",
        action="store_true",
        help="Generate synthetic 768-dim ONNX smoke artifact without network/API calls.",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Print clean pool & cache audit for the selected profile/sources (0 API calls).",
    )
    parser.add_argument(
        "--cached-only",
        action="store_true",
        help="Train on already-cached embeddings in data/embeddings_cache.npz (0 API calls).",
    )
    parser.add_argument(
        "--profile",
        choices=["v1_major", "all"],
        default="v1_major",
        help="Dataset scope: v1_major (hi,bn,ta,te,mr + hinglish) or all (default: v1_major).",
    )
    parser.add_argument(
        "--sources",
        type=str,
        default=None,
        help="Comma-separated source groups override (indic_native,hinglish,dravidian_codemix).",
    )
    parser.add_argument(
        "--indic-langs",
        type=str,
        default=None,
        help="Comma-separated IndicSentiment language codes override (e.g. hi,bn,ta,te,mr).",
    )
    parser.add_argument(
        "--max-per-source",
        type=int,
        default=None,
        help="Optional cap per source group (default: None -> use all clean rows).",
    )
    parser.add_argument(
        "--max-new-embeddings",
        type=int,
        default=None,
        help="Embed at most N new uncached rows (weakest-slice first) and train on all cached.",
    )
    parser.add_argument(
        "--embed-source",
        type=str,
        default=None,
        help="Optional comma-separated source filter for --max-new-embeddings (e.g. indic_native).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Embedding batch size per batchEmbedContents call (default: 50).",
    )
    args = parser.parse_args()
    sources, indic_langs = _resolve_scope(args.profile, args.sources, args.indic_langs)
    embed_sources = (
        tuple(s.strip() for s in args.embed_source.split(",") if s.strip())
        if args.embed_source
        else None
    )

    if args.verify_datasets:
        verify_datasets()
    elif args.smoke_synthetic:
        run_smoke_synthetic()
    elif args.audit_only:
        run_audit(sources=sources, indic_langs=indic_langs)
    else:
        run_live_training(
            max_per_source=args.max_per_source,
            max_new_embeddings=args.max_new_embeddings,
            embed_sources=embed_sources,
            batch_size=args.batch_size,
            sources=sources,
            indic_langs=indic_langs,
            cached_only=args.cached_only,
        )


if __name__ == "__main__":
    main()
