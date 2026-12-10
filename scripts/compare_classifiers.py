"""5-fold StratifiedGroupKFold CV & ONNX benchmark on cached v1 embeddings (0 API calls).

Usage:
    .venv\\Scripts\\python.exe scripts/compare_classifiers.py
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.text_utils import normalize_for_cache_key  # noqa: E402
from scripts.train_classifier import (  # noqa: E402
    EMBEDDINGS_CACHE_PATH,
    V1_MAJOR_INDIC_LANGS,
    V1_MAJOR_SOURCES,
    _load_embedding_cache,
    _sha256_text,
    cluster_near_duplicates,
    load_clean_pool,
)


class InnerTunedLogisticRegression(BaseEstimator, ClassifierMixin):
    """LogisticRegression tuned over C via inner StratifiedGroupKFold (zero OOF leakage)."""

    def __init__(self, c_grid: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 5.0)) -> None:
        self.c_grid = c_grid
        self.best_c_: float = 1.0
        self.model_: LogisticRegression | None = None

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> InnerTunedLogisticRegression:
        best_score = -1.0
        best_c = self.c_grid[0]
        if groups is not None and len(np.unique(groups)) >= 3:
            inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
            splits = list(inner_cv.split(x, y, groups))
            for c_val in self.c_grid:
                f1s: list[float] = []
                for tr, va in splits:
                    clf = LogisticRegression(C=c_val, max_iter=1000, random_state=42)
                    clf.fit(x[tr], y[tr])
                    preds = clf.predict(x[va])
                    f1s.append(float(f1_score(y[va], preds, average="macro")))
                mean_f1 = float(np.mean(f1s))
                if mean_f1 > best_score:
                    best_score = mean_f1
                    best_c = c_val
        self.best_c_ = best_c
        self.model_ = LogisticRegression(C=best_c, max_iter=1000, random_state=42)
        self.model_.fit(x, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        return self.model_.predict_proba(x)

    def predict(self, x: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        return self.model_.predict(x)


@dataclass
class CandidateSpec:
    name: str
    builder: Callable[[], Any]


def _extract_probs(ort_outputs: list[Any]) -> np.ndarray:
    raw = ort_outputs[1]
    if isinstance(raw, list) and raw and isinstance(raw[0], dict):
        return np.array(
            [[float(d.get(0, 0.0)), float(d.get(1, 0.0))] for d in raw], dtype=np.float32
        )
    return np.asarray(raw, dtype=np.float32)


def _export_and_bench_onnx(estimator: Any, x_full: np.ndarray) -> tuple[str, str]:
    """Export fitted estimator to ONNX in-memory and measure size (KB) + CPU latency (ms)."""
    export_est = (
        estimator.model_ if isinstance(estimator, InnerTunedLogisticRegression) else estimator
    )
    final_clf = export_est.steps[-1][1] if isinstance(export_est, Pipeline) else export_est
    dim = x_full.shape[1]

    # Try zipmap=False on the final classifier first; fall back without options if unsupported
    onnx_model = None
    for options in (
        {type(final_clf): {"zipmap": False}},
        None,
    ):
        try:
            onnx_model = convert_sklearn(
                export_est,
                initial_types=[("embedding", FloatTensorType([None, dim]))],
                options=options,
                target_opset={"": 17, "ai.onnx.ml": 3},
            )
            break
        except Exception as exc:
            last_err = exc
            onnx_model = None

    if onnx_model is None:
        return f"ERR: {type(last_err).__name__}", "-"

    onnx_bytes = onnx_model.SerializeToString()
    size_kb = len(onnx_bytes) / 1024.0

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        onnx_bytes, sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name

    # Parity check on first 16 samples
    sk_probs = export_est.predict_proba(x_full[:16]).astype(np.float32)
    ort_probs = _extract_probs(session.run(None, {input_name: x_full[:16]}))
    if ort_probs.shape != sk_probs.shape or not np.allclose(ort_probs, sk_probs, atol=1e-3):
        return f"{size_kb:.1f}", "PARITY_ERR"

    sample = x_full[:1]
    for _ in range(10):
        session.run(None, {input_name: sample})
    timings_ms: list[float] = []
    for _ in range(200):
        t0 = time.perf_counter()
        session.run(None, {input_name: sample})
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    median_ms = float(np.median(timings_ms))
    return f"{size_kb:.1f}", f"{median_ms:.3f}"


def main() -> None:
    deduped, _ = load_clean_pool(
        sources=V1_MAJOR_SOURCES,
        indic_langs=V1_MAJOR_INDIC_LANGS,
        local_files_only=True,
    )
    cache = _load_embedding_cache(EMBEDDINGS_CACHE_PATH)

    cached_rows = []
    vecs = []
    for r in deduped:
        h = _sha256_text(normalize_for_cache_key(r.text))
        if h in cache:
            cached_rows.append(r)
            vecs.append(cache[h])

    if not cached_rows:
        raise SystemExit("No cached v1 embeddings found in data/embeddings_cache.npz.")

    x = np.stack(vecs).astype(np.float32)
    y = np.array([r.label for r in cached_rows], dtype=int)
    sources = np.array([r.source for r in cached_rows])
    raw_groups = [r.group_id for r in cached_rows]
    clustered_groups, merged = cluster_near_duplicates(x, raw_groups, sim_threshold=0.95)
    groups_arr = np.array(clustered_groups)
    strata = np.array([f"{s}_{int(lbl)}" for s, lbl in zip(sources, y, strict=True)])

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(x, strata, groups_arr))
    for fold_idx, (tr, va) in enumerate(folds):
        assert len(set(groups_arr[tr]) & set(groups_arr[va])) == 0, f"Leak in fold {fold_idx}"

    min_train_n = min(len(tr) for tr, _ in folds)
    pca_256_k = min(256, min_train_n - 1)
    pca_256_label = "PCA(256)" if pca_256_k == 256 else f"PCA(256->{pca_256_k})"

    print(
        f"Cached v1 benchmark dataset: n={len(x)} "
        f"(indic_native={int(np.sum(sources == 'indic_native'))}, "
        f"hinglish={int(np.sum(sources == 'hinglish'))}), "
        f"unique_groups={len(set(clustered_groups))} (near_dup_merged={merged}), "
        f"min_train_fold={min_train_n}\n"
    )

    candidates: list[CandidateSpec] = [
        CandidateSpec(
            "LogisticRegression (tuned C)",
            lambda: InnerTunedLogisticRegression(),
        ),
        CandidateSpec(
            "PCA(64) + LogisticRegression",
            lambda: Pipeline(
                [
                    ("pca", PCA(n_components=64, random_state=42)),
                    ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=42)),
                ]
            ),
        ),
        CandidateSpec(
            "PCA(128) + LogisticRegression",
            lambda: Pipeline(
                [
                    ("pca", PCA(n_components=128, random_state=42)),
                    ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=42)),
                ]
            ),
        ),
        CandidateSpec(
            f"{pca_256_label} + LogisticRegression",
            lambda: Pipeline(
                [
                    ("pca", PCA(n_components=pca_256_k, random_state=42)),
                    ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=42)),
                ]
            ),
        ),
        CandidateSpec(
            "SVC(rbf, prob=True)",
            lambda: SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
        ),
        CandidateSpec(
            "PCA(64) + SVC(rbf, prob=True)",
            lambda: Pipeline(
                [
                    ("pca", PCA(n_components=64, random_state=42)),
                    ("clf", SVC(kernel="rbf", C=1.0, probability=True, random_state=42)),
                ]
            ),
        ),
        CandidateSpec(
            "PCA(128) + SVC(rbf, prob=True)",
            lambda: Pipeline(
                [
                    ("pca", PCA(n_components=128, random_state=42)),
                    ("clf", SVC(kernel="rbf", C=1.0, probability=True, random_state=42)),
                ]
            ),
        ),
        CandidateSpec(
            "CalibratedClassifierCV(LinearSVC)",
            lambda: CalibratedClassifierCV(LinearSVC(random_state=42), cv=3),
        ),
        CandidateSpec(
            "LDA(lsqr, shrinkage=auto)",
            lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        ),
        CandidateSpec(
            "MLPClassifier(128)",
            lambda: MLPClassifier(
                hidden_layer_sizes=(128,),
                alpha=1e-2,
                early_stopping=True,
                n_iter_no_change=8,
                max_iter=80,
                random_state=42,
            ),
        ),
        CandidateSpec(
            "PCA(64) + MLPClassifier(128)",
            lambda: Pipeline(
                [
                    ("pca", PCA(n_components=64, random_state=42)),
                    (
                        "clf",
                        MLPClassifier(
                            hidden_layer_sizes=(128,),
                            alpha=1e-2,
                            early_stopping=True,
                            n_iter_no_change=8,
                            max_iter=80,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
        CandidateSpec(
            "PCA(128) + MLPClassifier(128)",
            lambda: Pipeline(
                [
                    ("pca", PCA(n_components=128, random_state=42)),
                    (
                        "clf",
                        MLPClassifier(
                            hidden_layer_sizes=(128,),
                            alpha=1e-2,
                            early_stopping=True,
                            n_iter_no_change=8,
                            max_iter=80,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
        CandidateSpec(
            "PCA(64) + HistGradientBoosting",
            lambda: Pipeline(
                [
                    ("pca", PCA(n_components=64, random_state=42)),
                    (
                        "clf",
                        HistGradientBoostingClassifier(max_depth=4, max_iter=100, random_state=42),
                    ),
                ]
            ),
        ),
    ]

    results: list[dict[str, Any]] = []
    for spec in candidates:
        oof_probs = np.zeros(len(y), dtype=np.float32)
        for tr, va in folds:
            est = clone(spec.builder())
            if isinstance(est, InnerTunedLogisticRegression):
                est.fit(x[tr], y[tr], groups=groups_arr[tr])
            else:
                est.fit(x[tr], y[tr])
            oof_probs[va] = est.predict_proba(x[va])[:, 1]

        oof_preds = (oof_probs >= 0.5).astype(int)
        macro_f1 = float(f1_score(y, oof_preds, average="macro"))
        roc_auc = float(roc_auc_score(y, oof_probs))
        brier = float(brier_score_loss(y, oof_probs))

        ind_mask = sources == "indic_native"
        hi_mask = sources == "hinglish"
        ind_f1 = float(f1_score(y[ind_mask], oof_preds[ind_mask], average="macro"))
        hi_f1 = float(f1_score(y[hi_mask], oof_preds[hi_mask], average="macro"))

        full_est = clone(spec.builder())
        if isinstance(full_est, InnerTunedLogisticRegression):
            full_est.fit(x, y, groups=groups_arr)
            display_name = f"{spec.name} [C={full_est.best_c_}]"
        else:
            full_est.fit(x, y)
            display_name = spec.name

        size_kb, lat_ms = _export_and_bench_onnx(full_est, x)
        results.append(
            {
                "name": display_name,
                "macro_f1": macro_f1,
                "roc_auc": roc_auc,
                "brier": brier,
                "indic_f1": ind_f1,
                "hinglish_f1": hi_f1,
                "size_kb": size_kb,
                "lat_ms": lat_ms,
            }
        )

    results.sort(key=lambda r: r["macro_f1"], reverse=True)
    print(
        "| Model | Overall OOF Macro-F1 | ROC-AUC | Brier Score | "
        "`indic_native` F1 | `hinglish` F1 | ONNX Size (KB) | CPU Latency (ms) |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |")
    for r in results:
        print(
            f"| {r['name']} | {r['macro_f1']:.4f} | {r['roc_auc']:.4f} | {r['brier']:.4f} | "
            f"{r['indic_f1']:.4f} | {r['hinglish_f1']:.4f} | {r['size_kb']} | {r['lat_ms']} |"
        )


if __name__ == "__main__":
    main()
