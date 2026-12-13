"""Apples-to-apples Phase 3 encoder benchmark: Gemini vs. multilingual-e5-small vs. MuRIL.

Reconstructs the exact 1,526-row Phase 0 `v1_major` cached dataset and exact leak-free
80/20 StratifiedGroupKFold split (Train=1,220, Test=306), then evaluates:
1. `gemini-embedding-001` (768-d, cached)
2. `intfloat/multilingual-e5-small` (384-d, ONNX int8 via LocalOnnxEmbedder)
3. `google/muril-base-cased` (768-d, mean-pooled CPU PyTorch)

Usage:
    .venv\\Scripts\\python.exe -u scripts/benchmark_encoders.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.local_embeddings import LocalOnnxEmbedder  # noqa: E402
from app.text_utils import l2_normalize, normalize_for_cache_key  # noqa: E402
from scripts.train_classifier import (  # noqa: E402
    EMBEDDINGS_CACHE_PATH,
    V1_MAJOR_INDIC_LANGS,
    V1_MAJOR_SOURCES,
    _evaluate_probs,
    _load_embedding_cache,
    _sha256_text,
    _wilson_ci,
    cluster_near_duplicates,
    load_clean_pool,
)

ARTIFACTS_DIR = ROOT_DIR / "artifacts"


def _fast_slice_metrics(ym: np.ndarray, pm: np.ndarray, prob_m: np.ndarray) -> dict[str, Any]:
    """Compute exact Macro-F1, Accuracy, ROC-AUC, Brier, and 2,000-boot CIs quickly in NumPy."""
    from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score

    n = int(len(ym))
    two_classes = len(np.unique(ym)) == 2
    acc = round(float(accuracy_score(ym, pm)), 4)
    macro_f1 = round(float(f1_score(ym, pm, average="macro")), 4)
    roc_auc = round(float(roc_auc_score(ym, prob_m)), 4) if two_classes else None
    brier = round(float(brier_score_loss(ym, prob_m)), 4)

    rng = np.random.default_rng(42)
    n_boot = 2000
    f1_scores = np.empty(n_boot, dtype=np.float64)
    brier_scores = np.empty(n_boot, dtype=np.float64)
    sq_err = (ym.astype(np.float64) - prob_m.astype(np.float64)) ** 2
    tp1 = (ym == 1) & (pm == 1)
    fp1 = (ym == 0) & (pm == 1)
    fn1 = (ym == 1) & (pm == 0)
    tn0 = (ym == 0) & (pm == 0)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        brier_scores[b] = float(sq_err[idx].mean())
        c11 = float(tp1[idx].sum())
        c01 = float(fp1[idx].sum())
        c10 = float(fn1[idx].sum())
        c00 = float(tn0[idx].sum())
        d1 = 2.0 * c11 + c01 + c10
        d0 = 2.0 * c00 + c10 + c01
        f1_1 = (2.0 * c11 / d1) if d1 > 0.0 else 0.0
        f1_0 = (2.0 * c00 / d0) if d0 > 0.0 else 0.0
        f1_scores[b] = 0.5 * (f1_1 + f1_0)

    f1_ci = (
        _wilson_ci(n, n)
        if macro_f1 >= 0.9999
        else [
            round(float(np.percentile(f1_scores, 2.5)), 4),
            round(float(np.percentile(f1_scores, 97.5)), 4),
        ]
    )
    return {
        "count": n,
        "macro_f1": macro_f1,
        "macro_f1_ci95": f1_ci,
        "accuracy": acc,
        "accuracy_ci95": _wilson_ci(int(np.sum(ym == pm)), n),
        "roc_auc": roc_auc,
        "brier_score": brier,
        "brier_score_ci95": [
            round(float(np.percentile(brier_scores, 2.5)), 4),
            round(float(np.percentile(brier_scores, 97.5)), 4),
        ],
    }


def _fast_eval_test(
    probs: np.ndarray,
    y: np.ndarray,
    sources: list[str],
    languages: list[str],
) -> dict[str, Any]:
    preds = (probs >= 0.5).astype(int)
    metrics = _fast_slice_metrics(y, preds, probs)
    metrics["per_source"] = {}
    metrics["per_language"] = {}
    src_arr = np.array(sources)
    lang_arr = np.array(languages)
    for src in sorted(set(sources)):
        mask = src_arr == src
        if np.sum(mask) >= 2:
            metrics["per_source"][src] = _fast_slice_metrics(y[mask], preds[mask], probs[mask])
    for lang in sorted(set(languages)):
        mask = (src_arr == "indic_native") & (lang_arr == lang)
        if np.sum(mask) >= 2:
            metrics["per_language"][lang] = _fast_slice_metrics(y[mask], preds[mask], probs[mask])
    return metrics


def _eval_embeddings_on_fixed_split(
    name: str,
    embeddings: np.ndarray,
    labels: np.ndarray,
    sources: list[str],
    languages: list[str],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    x_train, y_train = embeddings[train_idx], labels[train_idx]
    x_test, y_test = embeddings[test_idx], labels[test_idx]
    src_train = [sources[i] for i in train_idx]
    src_test = [sources[i] for i in test_idx]
    lang_train = [languages[i] for i in train_idx]
    lang_test = [languages[i] for i in test_idx]

    c_grid = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0)
    best_c = 1.0
    best_macro_f1 = -1.0
    best_oof = np.zeros(len(y_train), dtype=np.float32)

    for c_val in c_grid:
        oof = np.zeros(len(y_train), dtype=np.float32)
        for tr_f, va_f in cv_splits:
            clf = LogisticRegression(
                C=c_val, class_weight="balanced", max_iter=1000, random_state=42
            )
            clf.fit(x_train[tr_f], y_train[tr_f])
            oof[va_f] = clf.predict_proba(x_train[va_f])[:, 1]
        m = _evaluate_probs(oof, y_train, src_train, languages=lang_train, include_ci=False)
        if m["macro_f1"] > best_macro_f1:
            best_macro_f1 = m["macro_f1"]
            best_c = c_val
            best_oof = oof

    cv_metrics = _evaluate_probs(
        best_oof, y_train, src_train, languages=lang_train, include_ci=False
    )
    winner = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000, random_state=42)
    winner.fit(x_train, y_train)
    test_probs = winner.predict_proba(x_test)[:, 1]
    test_metrics = _fast_eval_test(test_probs, y_test, src_test, lang_test)
    print(
        f"[{name}] best_C={best_c} | CV F1={cv_metrics['macro_f1']:.4f} | "
        f"Test F1={test_metrics['macro_f1']:.4f} | "
        f"Hinglish Test F1={test_metrics['per_source']['hinglish']['macro_f1']:.4f} | "
        f"Native Test F1={test_metrics['per_source']['indic_native']['macro_f1']:.4f}"
    )
    return {
        "best_c": best_c,
        "dim": int(embeddings.shape[1]),
        "cv_5fold_oof_metrics": cv_metrics,
        "test_metrics": test_metrics,
    }


def _encode_muril_mean_pooled(texts: list[str]) -> tuple[np.ndarray, dict[str, float]]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    model_id = "google/muril-base-cased"
    print(f"Loading {model_id} on CPU...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval()

    chunks: list[np.ndarray] = []
    batch_size = 32
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            out = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            chunks.append(l2_normalize(pooled.cpu().numpy()))
            if (start // batch_size) % 10 == 0:
                print(f"  MuRIL embedded {min(start + batch_size, len(texts))}/{len(texts)}")

        lat_ms: list[float] = []
        for idx in range(50):
            sample = texts[idx % len(texts)]
            t0 = time.perf_counter()
            enc = tokenizer(
                [sample],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            out = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            _ = l2_normalize(pooled.cpu().numpy())
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

    return np.vstack(chunks).astype(np.float32), {
        "p50": round(float(np.percentile(lat_ms, 50)), 2),
        "p95": round(float(np.percentile(lat_ms, 95)), 2),
    }


def main() -> None:
    deduped, _ = load_clean_pool(
        sources=V1_MAJOR_SOURCES,
        indic_langs=V1_MAJOR_INDIC_LANGS,
        local_files_only=True,
    )
    cache = _load_embedding_cache(EMBEDDINGS_CACHE_PATH)
    cached_hashes = set(cache.keys())
    selected = [
        r for r in deduped if _sha256_text(normalize_for_cache_key(r.text)) in cached_hashes
    ]
    gemini_emb = np.stack(
        [cache[_sha256_text(normalize_for_cache_key(r.text))] for r in selected]
    ).astype(np.float32)

    texts = [r.text for r in selected]
    labels = np.array([r.label for r in selected], dtype=int)
    sources = [r.source for r in selected]
    languages = [r.language for r in selected]
    group_ids = [r.group_id for r in selected]

    clustered_groups, merged_pairs = cluster_near_duplicates(
        gemini_emb, group_ids, sim_threshold=0.95
    )
    groups_arr = np.array(clustered_groups)
    strata_arr = np.array([f"{s}_{int(y)}" for s, y in zip(sources, labels, strict=True)])

    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(outer_cv.split(np.arange(len(labels)), strata_arr, groups_arr))
    assert set(groups_arr[train_idx]).isdisjoint(set(groups_arr[test_idx]))

    inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_splits = list(
        inner_cv.split(np.arange(len(train_idx)), strata_arr[train_idx], groups_arr[train_idx])
    )
    print(
        f"Aligned split: total={len(labels)} (merged={merged_pairs}), "
        f"train={len(train_idx)}, test={len(test_idx)}"
    )

    results: dict[str, Any] = {}

    # 1. Gemini API baseline (cached)
    gem_res = _eval_embeddings_on_fixed_split(
        "gemini-embedding-001",
        gemini_emb,
        labels,
        sources,
        languages,
        train_idx,
        test_idx,
        cv_splits,
    )
    gem_res["model_size_mb"] = 0.0
    gem_res["cpu_latency_ms"] = {"p50": None, "p95": None, "note": "External API (network)"}
    results["gemini-embedding-001"] = gem_res

    # 2. multilingual-e5-small int8 ONNX
    e5 = LocalOnnxEmbedder()
    if not e5.is_loaded:
        raise RuntimeError("LocalOnnxEmbedder not loaded; run scripts/download_encoder.py first.")
    t0 = time.perf_counter()
    e5_emb = e5.embed_batch(texts, batch_size=32)
    e5_batch_s = round(time.perf_counter() - t0, 2)
    e5_lat: list[float] = []
    for i in range(100):
        ts = time.perf_counter()
        _ = e5.embed_sync(texts[i % len(texts)])
        e5_lat.append((time.perf_counter() - ts) * 1000.0)
    e5_res = _eval_embeddings_on_fixed_split(
        "multilingual-e5-small-int8",
        e5_emb,
        labels,
        sources,
        languages,
        train_idx,
        test_idx,
        cv_splits,
    )
    e5_res["model_size_mb"] = round(
        Path("artifacts/encoder/model_int8.onnx").stat().st_size / 1e6, 2
    )
    e5_res["cpu_latency_ms"] = {
        "p50": round(float(np.percentile(e5_lat, 50)), 2),
        "p95": round(float(np.percentile(e5_lat, 95)), 2),
        "batch_1526_seconds": e5_batch_s,
    }
    results["intfloat/multilingual-e5-small (int8 ONNX)"] = e5_res

    # 3. google/muril-base-cased (offline CPU PyTorch mean-pooled)
    muril_emb, muril_lat = _encode_muril_mean_pooled(texts)
    muril_res = _eval_embeddings_on_fixed_split(
        "muril-base-cased",
        muril_emb,
        labels,
        sources,
        languages,
        train_idx,
        test_idx,
        cv_splits,
    )
    muril_res["model_size_mb"] = 953.5
    muril_res["estimated_int8_mb"] = 238.4
    muril_res["cpu_latency_ms"] = muril_lat
    results["google/muril-base-cased (fp32 CPU)"] = muril_res

    payload = {
        "benchmarked_at_utc": datetime.now(UTC).isoformat(),
        "dataset": {
            "total": len(labels),
            "train": int(len(train_idx)),
            "test": int(len(test_idx)),
            "merged_near_dups": merged_pairs,
        },
        "encoders": results,
    }
    out_path = ARTIFACTS_DIR / "encoder_benchmark.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")
    print(
        "\n| Encoder | Dim | Overall F1 (Test) | Hinglish F1 | Native F1 "
        "| Size (MB) | Single CPU p95 (ms) |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | ---: | ---: |")
    for enc_name, data in results.items():
        tm = data["test_metrics"]
        p95 = data["cpu_latency_ms"]["p95"]
        p95_str = f"{p95:.2f}" if isinstance(p95, float) else "API"
        print(
            f"| {enc_name} | {data['dim']} | {tm['macro_f1']:.4f} | "
            f"{tm['per_source']['hinglish']['macro_f1']:.4f} | "
            f"{tm['per_source']['indic_native']['macro_f1']:.4f} | "
            f"{data['model_size_mb']:.1f} | {p95_str} |"
        )


if __name__ == "__main__":
    main()
