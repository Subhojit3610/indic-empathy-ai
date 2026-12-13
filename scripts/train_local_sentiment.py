"""Phase 3 augmented training pipeline using self-hosted multilingual-e5-small int8 ONNX.

Builds the full augmented training dataset with ZERO Gemini API calls:
1. All 8,194 clean `v1_major` rows (`5,760 indic_native` + `2,434 hinglish`).
2. `romanized_indic` augmentation: back-transliterates all `indic_native` reviews
   (`hi, bn, ta, te, mr`) using Phase 2 IndicXlit `indic2en` CT2 int8, sharing the
   exact `group_id` of each source review to guarantee zero train/test leakage.
3. SemEval-2020 Hinglish SentiMix (`RTT1/SentiMix`): binary positive/negative Hinglish
   tweets, deduplicated against existing `hinglish` rows.

Embeds all rows via `LocalOnnxEmbedder` (`384`-d), runs leak-free grouped 5-fold CV for
`LogisticRegression(class_weight="balanced")`, exports `artifacts/sentiment_classifier_local.onnx`,
verifies ONNX parity at `atol=1e-5`, and saves `artifacts/local_model_metadata.json`.

Usage:
    .venv\\Scripts\\python.exe -u scripts/train_local_sentiment.py
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
import zipfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
from huggingface_hub import hf_hub_download
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.language.script import _classify_script_char  # noqa: E402
from app.local_embeddings import LocalOnnxEmbedder  # noqa: E402
from app.text_utils import clean_for_training, normalize_for_cache_key  # noqa: E402
from app.transliteration import LANG_TO_NATIVE_SCRIPT, IndicTransliterator  # noqa: E402
from app.transliteration.engine import _split_spans_for_script  # noqa: E402
from scripts.benchmark_encoders import _fast_slice_metrics  # noqa: E402
from scripts.train_classifier import (  # noqa: E402
    V1_MAJOR_INDIC_LANGS,
    V1_MAJOR_SOURCES,
    SampleRow,
    _evaluate_probs,
    _sha256_text,
    cluster_near_duplicates,
    load_clean_pool,
)

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
LOCAL_CACHE_PATH = ROOT_DIR / "data" / "local_embeddings_cache.npz"
ROMANIZED_CACHE_PATH = ROOT_DIR / "data" / "romanized_indic_cache.json"
SENTIMIX_REPO = "RTT1/SentiMix"


def _load_sentimix_hinglish(*, local_files_only: bool = True) -> list[SampleRow]:
    """Parse SemEval-2020 SentiMix CoNLL lines into clean binary Hinglish SampleRows."""
    pq_path = hf_hub_download(
        repo_id=SENTIMIX_REPO,
        repo_type="dataset",
        revision="refs/convert/parquet",
        filename="default/train/0000.parquet",
        local_files_only=local_files_only,
    )
    df = pd.read_parquet(pq_path)

    rows: list[SampleRow] = []
    current_label: int | None = None
    tokens: list[str] = []

    def _flush() -> None:
        if current_label is None or not tokens:
            return
        raw_text = " ".join(tokens)
        cleaned = clean_for_training(raw_text)
        if len(cleaned) < 3:
            return
        # Ensure we drop purely numeric/URL noise
        if not any(_classify_script_char(ch) is not None for ch in cleaned):
            return
        rows.append(
            SampleRow(
                text=cleaned,
                label=current_label,
                source="hinglish",
                language="hi-en",
                group_id=f"smx_{_sha256_text(normalize_for_cache_key(cleaned))}",
            )
        )

    for line in df["text"].dropna().astype(str):
        if line.startswith("meta\t"):
            _flush()
            tokens = []
            parts = line.split("\t")
            lbl_str = parts[2].strip().lower() if len(parts) >= 3 else ""
            current_label = 1 if lbl_str == "positive" else (0 if lbl_str == "negative" else None)
        elif "\t" in line:
            tok = line.split("\t", 1)[0].strip()
            if tok:
                tokens.append(tok)
    _flush()
    return rows


def _augment_romanized_indic(
    indic_rows: list[SampleRow],
    xlit: IndicTransliterator,
    *,
    beam_size: int = 1,
) -> list[SampleRow]:
    """Back-transliterate native IndicSentiment reviews into Romanized script in bulk."""
    if not xlit.is_loaded or xlit._indic2en is None:
        raise RuntimeError("IndicTransliterator indic2en must be loaded for augmentation.")

    by_lang: dict[str, list[SampleRow]] = defaultdict(list)
    for row in indic_rows:
        by_lang[row.language].append(row)

    out_rows: list[SampleRow] = []
    for lang, rows in sorted(by_lang.items()):
        native_script = LANG_TO_NATIVE_SCRIPT[lang]
        spans_per_row: list[list[tuple[str, bool]]] = []
        unique_words: list[str] = []
        seen_words: set[str] = set()

        for row in rows:
            spans = _split_spans_for_script(row.text, native_script)
            spans_per_row.append(spans)
            for tok, is_word in spans:
                if is_word and tok not in seen_words:
                    seen_words.add(tok)
                    unique_words.append(tok)

        lang_tag = f"__{lang}__"
        word_map: dict[str, str] = {}
        batch_size = 256
        for start in range(0, len(unique_words), batch_size):
            chunk = unique_words[start : start + batch_size]
            tokenized = [[lang_tag, *list(w)] for w in chunk]
            res = xlit._indic2en.translate_batch(
                tokenized,
                beam_size=beam_size,
                max_decoding_length=64,
            )
            for orig, hyp in zip(chunk, res, strict=True):
                word_map[orig] = "".join(hyp.hypotheses[0]) if hyp.hypotheses else orig

        for row, spans in zip(rows, spans_per_row, strict=True):
            roman_text = "".join(
                word_map.get(tok, tok) if is_word else tok for tok, is_word in spans
            )
            roman_text = " ".join(roman_text.split()).strip()
            if len(roman_text) < 3:
                continue
            out_rows.append(
                SampleRow(
                    text=roman_text,
                    label=row.label,
                    source="romanized_indic",
                    language=lang,
                    # Share source IndicSentiment group_id so parallel forms stay in same split!
                    group_id=row.group_id,
                )
            )
        print(
            f"  Back-transliterated {len(rows)} rows for {lang} ({len(unique_words)} unique words)"
        )

    return out_rows


def _lower_process_priority() -> None:
    """Lower process priority on Windows so background embedding never stalls UI/OS."""
    if sys.platform == "win32":
        with contextlib.suppress(Exception):
            import ctypes

            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, 0x00004000)


def _load_local_embedding_cache() -> dict[str, np.ndarray]:
    """Load cached local embeddings safely, ignoring corrupted archives."""
    cache: dict[str, np.ndarray] = {}
    if not LOCAL_CACHE_PATH.exists():
        return cache
    try:
        with np.load(LOCAL_CACHE_PATH, allow_pickle=False) as data:
            for k, v in zip(data["keys"], data["vectors"], strict=True):
                cache[str(k)] = v
    except (zipfile.BadZipFile, EOFError, OSError, ValueError) as exc:
        print(f"Warning: ignoring corrupted cache {LOCAL_CACHE_PATH} ({exc}); rebuilding.")
        cache = {}
    return cache


def _save_local_embedding_cache(cache: dict[str, np.ndarray]) -> None:
    """Atomically write uncompressed float32 embeddings cache so crashes never corrupt it."""
    LOCAL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = LOCAL_CACHE_PATH.with_suffix(".tmp.npz")
    keys_arr = np.array(list(cache.keys()), dtype=str)
    vecs_arr = np.stack(list(cache.values())).astype(np.float32)
    with tmp_path.open("wb") as fh:
        np.savez(fh, keys=keys_arr, vectors=vecs_arr)
    os.replace(tmp_path, LOCAL_CACHE_PATH)


def _embed_all_local(
    texts: list[str],
    embedder: LocalOnnxEmbedder,
    *,
    batch_size: int = 16,
    checkpoint_size: int = 256,
    sleep_ms: int = 150,
    max_new: int = 0,
) -> tuple[np.ndarray, bool]:
    """Embed texts using LocalOnnxEmbedder with throttled checkpoints and max_new cap."""
    cache = _load_local_embedding_cache()

    hashes = [_sha256_text(normalize_for_cache_key(t)) for t in texts]
    missing_texts: list[str] = []
    missing_hashes: list[str] = []
    seen_missing: set[str] = set()
    for text, h in zip(texts, hashes, strict=True):
        if h not in cache and h not in seen_missing:
            seen_missing.add(h)
            missing_texts.append(text)
            missing_hashes.append(h)

    if missing_texts:
        # Sort by text length before chunking so batches stay tightly padded on CPU.
        paired_missing = sorted(
            zip(missing_texts, missing_hashes, strict=True),
            key=lambda item: len(item[0]),
        )
        if max_new > 0:
            paired_missing = paired_missing[:max_new]
        missing_texts = [t for t, _ in paired_missing]
        missing_hashes = [h for _, h in paired_missing]

        print(
            f"Embedding {len(missing_texts)} texts locally "
            f"(batch_size={batch_size}, sleep={sleep_ms}ms)..."
        )
        t0 = time.perf_counter()
        for start in range(0, len(missing_texts), checkpoint_size):
            chunk_texts = missing_texts[start : start + checkpoint_size]
            chunk_hashes = missing_hashes[start : start + checkpoint_size]
            for b_start in range(0, len(chunk_texts), batch_size):
                b_texts = chunk_texts[b_start : b_start + batch_size]
                b_hashes = chunk_hashes[b_start : b_start + batch_size]
                vecs = embedder.embed_batch(b_texts, batch_size=len(b_texts))
                for h, vec in zip(b_hashes, vecs, strict=True):
                    cache[h] = vec
                if sleep_ms > 0:
                    time.sleep(sleep_ms / 1000.0)
            _save_local_embedding_cache(cache)
            done = min(start + len(chunk_texts), len(missing_texts))
            elapsed = time.perf_counter() - t0
            print(f"  Embedded & checkpointed {done}/{len(missing_texts)} ({elapsed:.1f}s)")

        print(f"Saved local embeddings cache to {LOCAL_CACHE_PATH}")
    else:
        print(f"All {len(texts)} local embeddings loaded from {LOCAL_CACHE_PATH}")

    still_missing = any(h not in cache for h in hashes)
    if still_missing:
        return np.empty((0, embedder.output_dim), dtype=np.float32), True
    return np.stack([cache[h] for h in hashes]).astype(np.float32), False


def _evaluate_with_romanized(
    probs: np.ndarray,
    y: np.ndarray,
    sources: list[str],
    languages: list[str],
    *,
    include_ci: bool,
) -> dict[str, Any]:
    if not include_ci:
        return _evaluate_probs(probs, y, sources, languages=languages, include_ci=False)

    preds = (probs >= 0.5).astype(int)
    metrics = _fast_slice_metrics(y, preds, probs)
    metrics["per_source"] = {}
    metrics["per_language"] = {}
    metrics["per_language_romanized"] = {}
    src_arr = np.array(sources)
    lang_arr = np.array(languages)

    for src in sorted(set(sources)):
        mask = src_arr == src
        if np.sum(mask) >= 2:
            metrics["per_source"][src] = _fast_slice_metrics(y[mask], preds[mask], probs[mask])

    for lang in sorted(set(languages)):
        mask_nat = (src_arr == "indic_native") & (lang_arr == lang)
        if np.sum(mask_nat) >= 2:
            metrics["per_language"][lang] = _fast_slice_metrics(
                y[mask_nat], preds[mask_nat], probs[mask_nat]
            )
        mask_rom = (src_arr == "romanized_indic") & (lang_arr == lang)
        if np.sum(mask_rom) >= 2:
            metrics["per_language_romanized"][lang] = _fast_slice_metrics(
                y[mask_rom], preds[mask_rom], probs[mask_rom]
            )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 3 local ONNX sentiment classifier.")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--intra-threads", type=int, default=1)
    parser.add_argument("--checkpoint-size", type=int, default=256)
    parser.add_argument("--sleep-ms", type=int, default=150)
    parser.add_argument("--max-new", type=int, default=0)
    parser.add_argument(
        "--cached-only",
        action="store_true",
        help="Train directly on already-cached vectors without running the ONNX encoder.",
    )
    parser.add_argument(
        "--exclude-romanized",
        action="store_true",
        help="Exclude synthetic IndicXlit back-transliterated romanized_indic rows.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    v1_rows, _ = load_clean_pool(
        sources=V1_MAJOR_SOURCES,
        indic_langs=V1_MAJOR_INDIC_LANGS,
        local_files_only=True,
    )
    indic_native_rows = [r for r in v1_rows if r.source == "indic_native"]
    print(f"Loaded {len(v1_rows)} v1_major rows (indic_native={len(indic_native_rows)}).")

    if args.exclude_romanized:
        romanized_rows = []
    elif ROMANIZED_CACHE_PATH.exists():
        try:
            cached_rom = json.loads(ROMANIZED_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(cached_rom, list) and len(cached_rom) > 0:
                romanized_rows = [SampleRow(**item) for item in cached_rom]
                print(
                    f"Loaded {len(romanized_rows)} cached romanized_indic rows "
                    f"from {ROMANIZED_CACHE_PATH}"
                )
            else:
                romanized_rows = []
        except (json.JSONDecodeError, OSError, TypeError):
            romanized_rows = []
    else:
        romanized_rows = []

    if not args.exclude_romanized and not romanized_rows:
        xlit = IndicTransliterator(beam_size=args.beam_size, intra_threads=4)
        romanized_rows = _augment_romanized_indic(indic_native_rows, xlit, beam_size=args.beam_size)
        ROMANIZED_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_rom = ROMANIZED_CACHE_PATH.with_suffix(".tmp.json")
        tmp_rom.write_text(
            json.dumps(
                [
                    {
                        "text": r.text,
                        "label": r.label,
                        "source": r.source,
                        "language": r.language,
                        "group_id": r.group_id,
                    }
                    for r in romanized_rows
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        os.replace(tmp_rom, ROMANIZED_CACHE_PATH)
        print(f"Saved romanized_indic cache to {ROMANIZED_CACHE_PATH}")
    sentimix_rows = _load_sentimix_hinglish(local_files_only=True)
    print(f"Loaded {len(sentimix_rows)} binary SemEval-2020 SentiMix Hinglish rows.")

    # Exact dedup across combined pool preserving existing v1 rows + group_ids first
    seen_keys: set[str] = set()
    all_rows: list[SampleRow] = []
    for row in v1_rows + romanized_rows + sentimix_rows:
        key = f"{row.source}:{normalize_for_cache_key(row.text)}"
        # Also block identical text across hinglish sources
        text_key = normalize_for_cache_key(row.text)
        if not text_key or text_key in seen_keys or key in seen_keys:
            continue
        seen_keys.add(text_key)
        all_rows.append(row)

    src_summary = {
        s: sum(1 for r in all_rows if r.source == s) for s in sorted({r.source for r in all_rows})
    }
    print(f"Final augmented pool: {len(all_rows)} rows -> {src_summary}")

    if args.cached_only:
        cache = _load_local_embedding_cache()
        all_rows = [r for r in all_rows if _sha256_text(normalize_for_cache_key(r.text)) in cache]
        if not all_rows:
            raise RuntimeError("No cached local embeddings found; run without --cached-only first.")
        src_summary = {
            s: sum(1 for r in all_rows if r.source == s)
            for s in sorted({r.source for r in all_rows})
        }
        print(f"Cached-only subset: {len(all_rows)} rows -> {src_summary}")
        hashes = [_sha256_text(normalize_for_cache_key(r.text)) for r in all_rows]
        embeddings = np.stack([cache[h] for h in hashes]).astype(np.float32)
    else:
        _lower_process_priority()
        embedder = LocalOnnxEmbedder(intra_threads=args.intra_threads)
        if not embedder.is_loaded:
            raise RuntimeError(
                "LocalOnnxEmbedder not loaded; run scripts/download_encoder.py first."
            )

        embeddings, incomplete = _embed_all_local(
            [r.text for r in all_rows],
            embedder,
            batch_size=args.batch_size,
            checkpoint_size=args.checkpoint_size,
            sleep_ms=args.sleep_ms,
            max_new=args.max_new,
        )
        if incomplete:
            print(
                "Stopped after --max-new checkpoint; re-run to finish "
                "or pass --cached-only to train now."
            )
            return
    dim = int(embeddings.shape[1])

    labels = np.array([r.label for r in all_rows], dtype=int)
    sources = [r.source for r in all_rows]
    languages = [r.language for r in all_rows]
    group_ids = [r.group_id for r in all_rows]

    clustered_groups, merged_pairs = cluster_near_duplicates(
        embeddings, group_ids, sim_threshold=0.95
    )
    print(f"Near-duplicate clustering merged {merged_pairs} high-similarity pairs (>= 0.95).")

    groups_arr = np.array(clustered_groups)
    strata_arr = np.array([f"{s}_{int(y)}" for s, y in zip(sources, labels, strict=True)])
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(outer_cv.split(np.arange(len(labels)), strata_arr, groups_arr))
    assert set(groups_arr[train_idx]).isdisjoint(set(groups_arr[test_idx])), "Group leakage!"

    x_train, y_train = embeddings[train_idx], labels[train_idx]
    x_test, y_test = embeddings[test_idx], labels[test_idx]
    src_train = [sources[i] for i in train_idx]
    src_test = [sources[i] for i in test_idx]
    lang_train = [languages[i] for i in train_idx]
    lang_test = [languages[i] for i in test_idx]
    grp_train = groups_arr[train_idx]
    strata_train = strata_arr[train_idx]

    inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_splits = list(inner_cv.split(x_train, strata_train, grp_train))
    for tr_f, va_f in cv_splits:
        assert set(grp_train[tr_f]).isdisjoint(set(grp_train[va_f])), "Inner CV group leakage!"

    c_grid = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0)
    best_c = 1.0
    best_f1 = -1.0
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
        print(f"5-fold grouped CV C={c_val}: macro_f1={m['macro_f1']:.4f}")
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_c = c_val
            best_oof = oof

    cv_metrics = _evaluate_with_romanized(best_oof, y_train, src_train, lang_train, include_ci=True)
    winner = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000, random_state=42)
    winner.fit(x_train, y_train)
    test_probs = winner.predict_proba(x_test)[:, 1]
    test_metrics = _evaluate_with_romanized(
        test_probs, y_test, src_test, lang_test, include_ci=True
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = ARTIFACTS_DIR / "sentiment_classifier_local.onnx"
    meta_path = ARTIFACTS_DIR / "local_model_metadata.json"

    onnx_model = convert_sklearn(
        winner,
        initial_types=[("embedding", FloatTensorType([None, dim]))],
        options={type(winner): {"zipmap": False}},
        target_opset=17,
    )
    onnx_path.write_bytes(onnx_model.SerializeToString())

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_probs = np.asarray(
        session.run(None, {input_name: x_test[:32].astype(np.float32)})[1], dtype=np.float32
    )
    sk_probs = winner.predict_proba(x_test[:32]).astype(np.float32)
    if not np.allclose(ort_probs, sk_probs, atol=1e-5):
        raise RuntimeError("Local ONNX parity check failed beyond atol=1e-5!")

    metadata = {
        "model_version": "2.0.0-e5small-augmented-lr",
        "is_smoke_artifact": False,
        "architecture": f"LogisticRegression(C={best_c}, class_weight='balanced')",
        "best_c": best_c,
        "class_weight": "balanced",
        "ci_method": "bootstrap_2000_with_wilson_95_at_boundary",
        "embedding_model": "intfloat/multilingual-e5-small (int8 ONNX)",
        "embedding_dim": dim,
        "positive_threshold": 0.5,
        "classes": ["Negative", "Positive"],
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "dataset_summary": src_summary,
        "near_dup_pairs_merged": merged_pairs,
        "split_sizes": {
            "total": len(all_rows),
            "train": int(len(train_idx)),
            "test": int(len(test_idx)),
        },
        "cv_5fold_oof_metrics": cv_metrics,
        "test_metrics": test_metrics,
        "onnx_size_bytes": onnx_path.stat().st_size,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"\nExported {onnx_path} ({onnx_path.stat().st_size} bytes) "
        f"in {metadata['elapsed_seconds']}s"
    )
    print(
        f"CV overall Macro-F1: {cv_metrics['macro_f1']} | "
        f"Test overall Macro-F1: {test_metrics['macro_f1']}"
    )
    print(
        "Held-out per-source Macro-F1:",
        {k: v["macro_f1"] for k, v in test_metrics["per_source"].items()},
    )


if __name__ == "__main__":
    main()
