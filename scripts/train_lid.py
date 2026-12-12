"""Phase 1 Stage B Language Identification (LID) training, evaluation, and NumPy export.

Trains a char 1-4-gram TF-IDF + LogisticRegression classifier on:
- Google Dakshina bitext mirror (`cidcodes/dakshina-romanized-bitext`) for Romanized
  `hi`, `bn`, `ta`, `te`, `mr` plus Devanagari `hi` and `mr` (grouped by parallel sentence pair).
- `ai4bharat/IndicSentiment` ENGLISH REVIEW + clean ASCII English rows from
  `airzipm/sentiment-dataset-en-hi-hinglish-v2` for `en`.

Usage:
    .venv\\Scripts\\python.exe scripts/train_lid.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.language.lid import LanguageDetector  # noqa: E402
from app.text_utils import _ROMANIZED_INDIC_TOKENS, _WORD_RE, clean_for_training  # noqa: E402

ARTIFACTS_DIR = ROOT_DIR / "artifacts"

DAKSHINA_REPO = "cidcodes/dakshina-romanized-bitext"
INDIC_SENTIMENT_REPO = "ai4bharat/IndicSentiment"
ENGLISH_AIRZIPM_REPO = "airzipm/sentiment-dataset-en-hi-hinglish-v2"

DAKSHINA_CONFIGS: dict[str, str] = {
    "hi": "hin_Deva-hin_Latn/test.parquet",
    "bn": "ben_Beng-ben_Latn/test.parquet",
    "ta": "tam_Taml-tam_Latn/test.parquet",
    "te": "tel_Telu-tel_Latn/test.parquet",
    "mr": "mar_Deva-mar_Latn/test.parquet",
}
LABELS: tuple[str, ...] = ("bn", "en", "hi", "mr", "ta", "te")


@dataclass(frozen=True)
class LidRow:
    text: str
    label: str
    script_source: str  # "latin" | "devanagari"
    group_id: str
    source_name: str


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _norm_space(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split()).strip()


def load_lid_dataset(
    *,
    max_en_rows: int = 4500,
    local_files_only: bool = False,
) -> list[LidRow]:
    """Load Dakshina (Romanized hi/bn/ta/te/mr + Devanagari hi/mr) and clean English rows."""
    raw_rows: list[LidRow] = []

    for lang, parquet_file in DAKSHINA_CONFIGS.items():
        path = hf_hub_download(
            repo_id=DAKSHINA_REPO,
            repo_type="dataset",
            filename=parquet_file,
            local_files_only=local_files_only,
        )
        df = pd.read_parquet(path)
        for rec in df.to_dict(orient="records"):
            native = _norm_space(str(rec.get("sentence1", "") or ""))
            roman = _norm_space(str(rec.get("sentence2", "") or ""))
            if not roman or len(roman) < 3:
                continue
            gid_base = native or roman
            gid = f"dak_{lang}_{_sha16(gid_base.casefold())}"
            raw_rows.append(
                LidRow(
                    text=roman,
                    label=lang,
                    script_source="latin",
                    group_id=gid,
                    source_name=DAKSHINA_REPO,
                )
            )
            if lang in {"hi", "mr"} and len(native) >= 3:
                raw_rows.append(
                    LidRow(
                        text=native,
                        label=lang,
                        script_source="devanagari",
                        group_id=gid,
                        source_name=DAKSHINA_REPO,
                    )
                )

    en_candidates: list[LidRow] = []
    for split in ("test", "validation"):
        ind_path = hf_hub_download(
            repo_id=INDIC_SENTIMENT_REPO,
            repo_type="dataset",
            revision="refs/convert/parquet",
            filename=f"translation-hi/{split}/0000.parquet",
            local_files_only=local_files_only,
        )
        df_ind = pd.read_parquet(ind_path)
        for val in df_ind["ENGLISH REVIEW"].dropna().tolist():
            cleaned = clean_for_training(str(val))
            if len(cleaned) >= 6 and cleaned.isascii():
                en_candidates.append(
                    LidRow(
                        text=cleaned,
                        label="en",
                        script_source="latin",
                        group_id=f"ind_en_{_sha16(cleaned.casefold())}",
                        source_name=INDIC_SENTIMENT_REPO,
                    )
                )

    air_path = hf_hub_download(
        repo_id=ENGLISH_AIRZIPM_REPO,
        repo_type="dataset",
        revision="refs/convert/parquet",
        filename="default/test/0000.parquet",
        local_files_only=local_files_only,
    )
    df_air = pd.read_parquet(air_path)
    # Labels 0 and 2 are clean English movie/review text; filter out any Romanized Indic rows.
    for rec in df_air.to_dict(orient="records"):
        if rec.get("label") not in (0, 2):
            continue
        cleaned = clean_for_training(str(rec.get("text", "") or ""))
        if len(cleaned) < 20 or not cleaned.isascii():
            continue
        words = {w.lower() for w in _WORD_RE.findall(cleaned)}
        if words & _ROMANIZED_INDIC_TOKENS:
            continue
        en_candidates.append(
            LidRow(
                text=cleaned,
                label="en",
                script_source="latin",
                group_id=f"air_en_{_sha16(cleaned.casefold())}",
                source_name=ENGLISH_AIRZIPM_REPO,
            )
        )

    # Deduplicate (text.casefold(), label) while keeping first occurrence, and cap EN cleanly.
    seen_pairs: set[tuple[str, str]] = set()
    deduped: list[LidRow] = []
    for row in raw_rows:
        key = (row.text.casefold(), row.label)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        deduped.append(row)

    en_kept = 0
    for row in en_candidates:
        if en_kept >= max_en_rows:
            break
        key = (row.text.casefold(), row.label)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        deduped.append(row)
        en_kept += 1

    return deduped


def _bootstrap_macro_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    labels: list[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    n = len(y_true)
    if n < 2:
        return (0.0, 1.0)
    k = len(labels)
    lbl_to_id = {lbl: i for i, lbl in enumerate(labels)}
    yt_id = np.array([lbl_to_id.get(str(v), -1) for v in y_true], dtype=np.int32)
    yp_id = np.array([lbl_to_id.get(str(v), -1) for v in y_pred], dtype=np.int32)
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt_s = yt_id[idx]
        yp_s = yp_id[idx]
        valid = (yt_s >= 0) & (yp_s >= 0)
        cm = np.bincount(yt_s[valid] * k + yp_s[valid], minlength=k * k).reshape(k, k)
        tp = np.diag(cm).astype(np.float64)
        fp = np.sum(cm, axis=0) - tp
        fn = np.sum(cm, axis=1) - tp
        denom = 2.0 * tp + fp + fn
        f1s = np.where(denom > 0.0, (2.0 * tp) / np.where(denom > 0.0, denom, 1.0), 0.0)
        vals.append(float(np.mean(f1s)))
    return (round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4))


def _bootstrap_binary_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    pos_label: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    n = len(y_true)
    if n < 2:
        return (0.0, 1.0)
    rng = np.random.default_rng(seed)
    yt_bin = (y_true == pos_label).astype(np.int32)
    yp_bin = (y_pred == pos_label).astype(np.int32)
    tp_arr = ((yt_bin == 1) & (yp_bin == 1)).astype(np.int32)
    fp_arr = ((yt_bin == 0) & (yp_bin == 1)).astype(np.int32)
    fn_arr = ((yt_bin == 1) & (yp_bin == 0)).astype(np.int32)
    vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        tp = int(tp_arr[idx].sum())
        fp = int(fp_arr[idx].sum())
        fn = int(fn_arr[idx].sum())
        denom = 2 * tp + fp + fn
        if denom == 0:
            continue
        vals.append((2.0 * tp) / denom)
    if not vals:
        return (0.0, 1.0)
    return (round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4))


def _evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    labels: list[str],
    n_boot: int = 2000,
) -> dict[str, Any]:
    overall_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    overall_acc = float(accuracy_score(y_true, y_pred))
    f1_ci = _bootstrap_macro_f1_ci(y_true, y_pred, labels=labels, n_boot=n_boot)

    per_lang: dict[str, Any] = {}
    for lang in labels:
        support = int(np.sum(y_true == lang))
        yt_bin = (y_true == lang).astype(int)
        yp_bin = (y_pred == lang).astype(int)
        lang_f1 = float(f1_score(yt_bin, yp_bin, average="binary", zero_division=0))
        lang_ci = _bootstrap_binary_f1_ci(y_true, y_pred, pos_label=lang, n_boot=n_boot)
        per_lang[lang] = {
            "f1": round(lang_f1, 4),
            "f1_ci95": list(lang_ci),
            "support": support,
        }

    return {
        "n": int(len(y_true)),
        "accuracy": round(overall_acc, 4),
        "macro_f1": round(overall_f1, 4),
        "macro_f1_ci95": list(f1_ci),
        "per_language": per_lang,
    }


def _hi_mr_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    cm = confusion_matrix(y_true, y_pred, labels=["hi", "mr"])
    return {
        "hi_as_hi": int(cm[0, 0]),
        "hi_as_mr": int(cm[0, 1]),
        "mr_as_hi": int(cm[1, 0]),
        "mr_as_mr": int(cm[1, 1]),
    }


def _build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(1, 4),
        lowercase=True,
        sublinear_tf=True,
        min_df=2,
        max_features=40000,
        dtype=np.float32,
    )


def export_lid_artifacts(
    vectorizer: TfidfVectorizer,
    classifier: LogisticRegression,
    artifacts_dir: Path,
) -> tuple[Path, Path]:
    """Export TF-IDF + LogisticRegression weights for zero-sklearn runtime inference."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "lid_model.npz"
    vocab_path = artifacts_dir / "lid_vocab.json"

    vocab_clean = {str(k): int(v) for k, v in vectorizer.vocabulary_.items()}
    vocab_payload = {
        "analyzer": "char_wb",
        "ngram_range": [int(vectorizer.ngram_range[0]), int(vectorizer.ngram_range[1])],
        "sublinear_tf": bool(vectorizer.sublinear_tf),
        "lowercase": bool(vectorizer.lowercase),
        "vocab": vocab_clean,
    }
    vocab_path.write_text(json.dumps(vocab_payload, ensure_ascii=False), encoding="utf-8")

    np.savez_compressed(
        model_path,
        idf=np.asarray(vectorizer.idf_, dtype=np.float32),
        coef=np.asarray(classifier.coef_, dtype=np.float32),
        intercept=np.asarray(classifier.intercept_, dtype=np.float32),
        classes=np.asarray([str(c) for c in classifier.classes_]),
    )
    return model_path, vocab_path


def _grouped_stratified_kfold(
    strata: np.ndarray,
    groups: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fast O(N) grouped stratified k-fold guaranteeing zero group leakage."""
    group_to_indices: dict[str, list[int]] = {}
    group_to_stratum: dict[str, str] = {}
    for idx, (grp, strat) in enumerate(zip(groups, strata, strict=True)):
        g_key = str(grp)
        group_to_indices.setdefault(g_key, []).append(idx)
        group_to_stratum.setdefault(g_key, str(strat))

    by_stratum: dict[str, list[str]] = {}
    for grp, strat in group_to_stratum.items():
        by_stratum.setdefault(strat, []).append(grp)

    rng = np.random.default_rng(seed)
    fold_indices: list[list[int]] = [[] for _ in range(n_splits)]
    for strat in sorted(by_stratum):
        grp_list = by_stratum[strat]
        order = rng.permutation(len(grp_list))
        for rank, pos in enumerate(order):
            fold = rank % n_splits
            fold_indices[fold].extend(group_to_indices[grp_list[int(pos)]])

    all_idx = np.arange(len(groups))
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in range(n_splits):
        val_mask = np.zeros(len(groups), dtype=bool)
        val_idx = np.array(sorted(fold_indices[fold]), dtype=np.int64)
        val_mask[val_idx] = True
        train_idx = all_idx[~val_mask]
        splits.append((train_idx, val_idx))
    return splits


def train_and_evaluate(
    rows: list[LidRow],
    *,
    artifacts_dir: Path = ARTIFACTS_DIR,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Run leak-free grouped split, 5-fold CV for C, test evaluation, parity, and latency."""
    texts = [r.text for r in rows]
    labels = np.array([r.label for r in rows])
    scripts = np.array([r.script_source for r in rows])
    groups = np.array([r.group_id for r in rows])
    strata = np.array([f"{r.label}_{r.script_source}" for r in rows])

    train_idx, test_idx = _grouped_stratified_kfold(strata, groups, n_splits=5, seed=42)[0]
    assert set(groups[train_idx]).isdisjoint(set(groups[test_idx])), "Group leakage in outer split!"

    x_train_text = [texts[i] for i in train_idx]
    y_train = labels[train_idx]
    grp_train = groups[train_idx]
    strata_train = strata[train_idx]

    x_test_text = [texts[i] for i in test_idx]
    y_test = labels[test_idx]
    scr_test = scripts[test_idx]

    cv_splits = _grouped_stratified_kfold(strata_train, grp_train, n_splits=5, seed=42)
    for tr_f, va_f in cv_splits:
        assert set(grp_train[tr_f]).isdisjoint(set(grp_train[va_f])), "Group leakage in inner CV!"

    c_grid = (0.5, 1.0, 2.0, 4.0)
    best_c = 1.0
    best_cv_f1 = -1.0
    cv_scores: dict[str, float] = {}
    best_oof_pred = np.empty(len(y_train), dtype=object)

    # Fit TF-IDF once per CV fold so regularization grid search reuses sparse matrices.
    fold_matrices = []
    for fold_idx, (tr_f, va_f) in enumerate(cv_splits, start=1):
        vec = _build_vectorizer()
        x_tr_mat = vec.fit_transform([x_train_text[i] for i in tr_f])
        x_va_mat = vec.transform([x_train_text[i] for i in va_f])
        fold_matrices.append((tr_f, va_f, x_tr_mat, x_va_mat))
        print(f"Prepared CV fold {fold_idx}/5 (nnz={x_tr_mat.nnz})")

    for c_val in c_grid:
        oof_pred = np.empty(len(y_train), dtype=object)
        for tr_f, va_f, x_tr_mat, x_va_mat in fold_matrices:
            clf = LogisticRegression(
                C=c_val, class_weight="balanced", max_iter=300, tol=1e-3, random_state=42
            )
            clf.fit(x_tr_mat, y_train[tr_f])
            oof_pred[va_f] = clf.predict(x_va_mat)
        f1_macro = float(
            f1_score(y_train, oof_pred, labels=list(LABELS), average="macro", zero_division=0)
        )
        cv_scores[str(c_val)] = round(f1_macro, 4)
        print(f"5-fold grouped CV C={c_val}: macro_f1={f1_macro:.4f}")
        if f1_macro > best_cv_f1:
            best_cv_f1 = f1_macro
            best_c = c_val
            best_oof_pred = oof_pred.copy()

    cv_metrics = _evaluate_predictions(y_train, best_oof_pred, labels=list(LABELS), n_boot=n_boot)

    # Fit winning vectorizer + LogisticRegression on full 80% training split
    final_vec = _build_vectorizer()
    x_train_mat = final_vec.fit_transform(x_train_text)
    x_test_mat = final_vec.transform(x_test_text)
    final_clf = LogisticRegression(
        C=best_c, class_weight="balanced", max_iter=500, tol=1e-4, random_state=42
    )
    final_clf.fit(x_train_mat, y_train)

    y_test_pred = final_clf.predict(x_test_mat)
    overall_test = _evaluate_predictions(y_test, y_test_pred, labels=list(LABELS), n_boot=n_boot)

    latin_mask = scr_test == "latin"
    latin_test = _evaluate_predictions(
        y_test[latin_mask], y_test_pred[latin_mask], labels=list(LABELS), n_boot=n_boot
    )

    deva_mask = scr_test == "devanagari"
    # During runtime serving, Devanagari restricts candidates to {"hi", "mr"}
    hi_mr_indices = [list(final_clf.classes_).index("hi"), list(final_clf.classes_).index("mr")]
    test_probs_full = final_clf.predict_proba(x_test_mat)
    deva_sub_probs = test_probs_full[deva_mask][:, hi_mr_indices]
    deva_pred = np.where(deva_sub_probs[:, 0] >= deva_sub_probs[:, 1], "hi", "mr")
    deva_test = _evaluate_predictions(
        y_test[deva_mask], deva_pred, labels=["hi", "mr"], n_boot=n_boot
    )

    short_mask = np.array([len(t.split()) < 4 for t in x_test_text])
    short_test = _evaluate_predictions(
        y_test[short_mask],
        y_test_pred[short_mask],
        labels=list(LABELS),
        n_boot=min(n_boot, 1000),
    )

    model_path, vocab_path = export_lid_artifacts(final_vec, final_clf, artifacts_dir)
    meta_path = artifacts_dir / "lid_metadata.json"

    detector = LanguageDetector(
        model_path=model_path,
        vocab_path=vocab_path,
        metadata_path=meta_path,
    )

    # Exact numerical parity check on 200 test samples (including Latin + Devanagari)
    parity_slice = x_test_text[:200]
    sk_probs = final_clf.predict_proba(final_vec.transform(parity_slice)).astype(np.float32)
    np_probs = np.stack([detector.predict_proba_dict(t) for t in parity_slice])
    cls_order = [str(c) for c in final_clf.classes_]
    np_probs_ordered = np.array(
        [[d[c] for c in cls_order] for d in np_probs],
        dtype=np.float32,
    )
    max_abs_diff = float(np.max(np.abs(sk_probs - np_probs_ordered)))
    if max_abs_diff >= 1e-5:
        raise RuntimeError(f"NumPy vs sklearn LID parity failed: max_abs_diff={max_abs_diff:.6f}")

    # Single-sample CPU latency benchmark (500 iterations across test texts)
    lat_samples = x_test_text[:250] * 2
    latencies_ms: list[float] = []
    for sample in lat_samples:
        t0 = time.perf_counter()
        detector.detect(sample)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    p50_ms = round(float(np.percentile(latencies_ms, 50)), 4)
    p95_ms = round(float(np.percentile(latencies_ms, 95)), 4)

    train_counts = Counter(f"{labels[i]}_{scripts[i]}" for i in train_idx)
    test_counts = Counter(f"{labels[i]}_{scripts[i]}" for i in test_idx)
    source_counts = Counter(r.source_name for r in rows)

    metadata = {
        "model_version": "1.0.0-dakshina-charwb-lr",
        "artifact_format": "numpy_tfidf_lr",
        "export_note": (
            "skl2onnx does not support TfidfVectorizer(analyzer='char_wb'); "
            "exported exact float32 vocab/idf/coef/intercept to lid_model.npz + lid_vocab.json "
            f"(verified max_abs_diff={max_abs_diff:.2e} < 1e-5)."
        ),
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "classes": cls_order,
        "best_c": best_c,
        "cv_scores_by_c": cv_scores,
        "vocab_size": len(final_vec.vocabulary_),
        "dataset_sources": dict(source_counts),
        "split_sizes": {
            "total": len(rows),
            "train": int(len(train_idx)),
            "test": int(len(test_idx)),
            "train_by_lang_script": dict(sorted(train_counts.items())),
            "test_by_lang_script": dict(sorted(test_counts.items())),
        },
        "cv_5fold_oof_metrics": cv_metrics,
        "test_metrics_overall": overall_test,
        "test_metrics_latin": latin_test,
        "test_metrics_devanagari_hi_mr": deva_test,
        "test_metrics_short_under_4_tokens": short_test,
        "hi_vs_mr_confusion": {
            "latin_test": _hi_mr_confusion(
                y_test[latin_mask & np.isin(y_test, ["hi", "mr"])],
                y_test_pred[latin_mask & np.isin(y_test, ["hi", "mr"])],
            ),
            "devanagari_test": _hi_mr_confusion(y_test[deva_mask], deva_pred),
        },
        "parity_max_abs_diff": max_abs_diff,
        "single_sample_cpu_latency_ms": {"p50": p50_ms, "p95": p95_ms},
        "artifact_sizes_bytes": {
            "lid_model.npz": model_path.stat().st_size,
            "lid_vocab.json": vocab_path.stat().st_size,
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 1 Stage B LID classifier.")
    parser.add_argument("--local-only", action="store_true", help="Use cached HF Parquet only.")
    parser.add_argument("--max-en-rows", type=int, default=4500)
    args = parser.parse_args()

    rows = load_lid_dataset(max_en_rows=args.max_en_rows, local_files_only=args.local_only)
    print(f"Loaded {len(rows)} deduplicated LID rows across {len(LABELS)} classes.")
    meta = train_and_evaluate(rows)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
