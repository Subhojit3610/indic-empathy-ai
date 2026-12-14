"""Evaluate Phase 2 CTranslate2 int8 IndicXlit models on official Aksharantar test splits.

Computes per-language (hi, bn, ta, te, mr) and bidirectional (en2indic, indic2en)
Top-1 Word Accuracy (with 95% bootstrap CIs), Character Error Rate (CER), miss error
taxonomy (vowel length/matra, schwa/halant, nasal/nukta, other), and p50/p95 latency.

Usage:
    .venv\\Scripts\\python.exe scripts/evaluate_transliteration.py --max-words 2000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import ctranslate2
import numpy as np
from huggingface_hub import hf_hub_download

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.transliteration import (  # noqa: E402
    IndicTransliterator,
    normalize_roman_word,
    rescore_candidates,
)

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
AKSHARANTAR_REPO = "ai4bharat/Aksharantar"
LANG_ARCHIVES: dict[str, tuple[str, str]] = {
    "hi": ("hin.zip", "hin"),
    "bn": ("ben.zip", "ben"),
    "ta": ("tam.zip", "tam"),
    "te": ("tel.zip", "tel"),
    "mr": ("mar.zip", "mar"),
}
LANGS: tuple[str, ...] = ("hi", "bn", "ta", "te", "mr")

_INDIC_VOWEL_SIGNS = frozenset(
    list("आइईउऊएऐओऔािीुूेैोौअ")
    + list("আইঈউঊএঐওঔািীুূেৈোৌঅ")
    + list("ஆஇஈஉஊஎஏஐஒஓஔாிீுூெேைொோௌஅ")
    + list("ఆఇఈఉఊఎఏఐఒఓఔాిీుూెేైొోౌఅ")
)
_HALANT_SIGNS = frozenset({"्", "্", "்", "్"})
_NASAL_NUKTA_SIGNS = frozenset({"ं", "ँ", "ः", "़", "ং", "ঁ", "ঃ", "਼", "ಂ", "ం", "ః", "ஃ"})


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for ch_a in a:
        curr = [prev[0] + 1]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _classify_error(pred: str, ref: str, direction: str) -> str:
    """Categorize a word mismatch into linguistic error buckets."""
    # Symmetric character multiset difference gives a fast, clean diagnostic of what differed
    c_pred = Counter(pred)
    c_ref = Counter(ref)
    diff_chars = set((c_pred - c_ref).keys()) | set((c_ref - c_pred).keys())
    if not diff_chars:
        return "consonant_or_other"

    if direction == "en2indic":
        if diff_chars <= _NASAL_NUKTA_SIGNS:
            return "nasal_or_nukta"
        if diff_chars <= _HALANT_SIGNS:
            return "schwa_or_halant"
        if diff_chars <= _INDIC_VOWEL_SIGNS:
            return "vowel_length_or_matra"
        return "consonant_or_other"

    if diff_chars <= {"n", "m"}:
        return "nasal_or_nukta"
    if diff_chars <= {"a"}:
        return "schwa_or_halant"
    if diff_chars <= {"a", "e", "i", "o", "u"}:
        return "vowel_length_or_matra"
    return "consonant_or_other"


def _bootstrap_acc_ci(hits: np.ndarray, n_boot: int = 2000, seed: int = 42) -> list[float]:
    n = len(hits)
    if n < 2:
        return [0.0, 1.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = hits[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def load_aksharantar_pairs(
    lang: str,
    *,
    split: str = "test",
    local_files_only: bool = False,
) -> list[tuple[str, str]]:
    """Load gold (roman, native) pairs from official Aksharantar split ('valid' or 'test')."""
    zip_name, prefix = LANG_ARCHIVES[lang]
    inner_name = f"{prefix}_{split}.json"
    zip_path = hf_hub_download(
        repo_id=AKSHARANTAR_REPO,
        repo_type="dataset",
        filename=zip_name,
        local_files_only=local_files_only,
    )
    pairs: list[tuple[str, str]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        raw_lines = zf.read(inner_name).decode("utf-8").splitlines()
        for line in raw_lines:
            if not line.strip():
                continue
            rec = json.loads(line)
            eng = str(rec.get("english word", "")).strip().lower()
            nat = str(rec.get("native word", "")).strip()
            if eng and nat:
                pairs.append((eng, nat))
    return pairs


def load_aksharantar_test_pairs(
    lang: str,
    *,
    local_files_only: bool = False,
) -> list[tuple[str, str]]:
    """Backward-compatible helper loading official Aksharantar test split."""
    return load_aksharantar_pairs(lang, split="test", local_files_only=local_files_only)


def _prepare_grouped_words(
    pairs: list[tuple[str, str]],
    *,
    direction: str,
    max_words: int,
) -> tuple[list[str], dict[str, list[str]]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for eng, nat in pairs:
        src, tgt = (eng, nat) if direction == "en2indic" else (nat, eng)
        if tgt not in grouped[src]:
            grouped[src].append(tgt)

    src_words = sorted(grouped.keys())
    rng = np.random.default_rng(42)
    if len(src_words) > max_words:
        chosen_idx = np.sort(rng.choice(len(src_words), size=max_words, replace=False))
        src_words = [src_words[int(i)] for i in chosen_idx]
    return src_words, grouped


def _score_predictions(
    src_words: list[str],
    preds: list[str],
    grouped: dict[str, list[str]],
    direction: str,
) -> dict[str, Any]:
    exact_hits = np.zeros(len(src_words), dtype=np.float32)
    total_edits = 0
    total_ref_chars = 0
    error_counts: Counter[str] = Counter()

    for idx, (src, pred) in enumerate(zip(src_words, preds, strict=True)):
        refs = grouped[src]
        if pred in refs:
            exact_hits[idx] = 1.0
            best_ref = pred
            best_dist = 0
        else:
            best_dist, best_ref = min((_levenshtein(pred, r), r) for r in refs)
            error_counts[_classify_error(pred, best_ref, direction)] += 1
        total_edits += best_dist
        total_ref_chars += max(len(best_ref), 1)

    acc = float(exact_hits.mean()) if len(exact_hits) else 0.0
    cer = total_edits / max(total_ref_chars, 1)
    misses = int(len(src_words) - exact_hits.sum())
    return {
        "n_unique_words": len(src_words),
        "top1_accuracy": round(acc, 4),
        "top1_ci95": _bootstrap_acc_ci(exact_hits),
        "cer": round(cer, 4),
        "misses": misses,
        "error_breakdown": {
            bucket: error_counts.get(bucket, 0)
            for bucket in (
                "vowel_length_or_matra",
                "schwa_or_halant",
                "nasal_or_nukta",
                "consonant_or_other",
            )
        },
    }


def evaluate_direction(
    translator_or_xlit: ctranslate2.Translator | IndicTransliterator,
    pairs: list[tuple[str, str]],
    *,
    lang: str,
    direction: str,
    max_words: int = 2000,
    beam_size: int = 4,
    rescore: bool = False,
    alpha: float = 0.9,
    no_overrides: bool = True,
) -> dict[str, Any]:
    """Evaluate Top-1 multi-ref accuracy, CER, and error buckets for one language & direction."""
    src_words, grouped = _prepare_grouped_words(pairs, direction=direction, max_words=max_words)

    if isinstance(translator_or_xlit, IndicTransliterator):
        xlit = translator_or_xlit
        xlit._word_cache.clear()
        batch_size = 128
        preds: list[str] = []
        for start in range(0, len(src_words), batch_size):
            chunk = src_words[start : start + batch_size]
            mapping = xlit._translate_words_batch(
                direction,  # type: ignore[arg-type]
                chunk,
                lang,
                beam_size,
                rescore=rescore,
                rescore_alpha=alpha,
                use_overrides=not no_overrides,
            )
            for w in chunk:
                key = normalize_roman_word(w) if direction == "en2indic" else w
                preds.append(mapping.get(key, ""))
        return _score_predictions(src_words, preds, grouped, direction)

    translator = translator_or_xlit
    lang_tag = f"__{lang}__"
    preds = []
    batch_size = 128
    for start in range(0, len(src_words), batch_size):
        chunk = src_words[start : start + batch_size]
        tokenized = [[lang_tag, *list(w)] for w in chunk]
        out = translator.translate_batch(tokenized, beam_size=beam_size, max_decoding_length=64)
        for hyp in out:
            preds.append("".join(hyp.hypotheses[0]) if hyp.hypotheses else "")

    return _score_predictions(src_words, preds, grouped, direction)


def _decode_nbest_raw(
    translator: ctranslate2.Translator,
    words: list[str],
    lang: str,
    beam_size: int,
) -> list[tuple[list[str], list[float]]]:
    lang_tag = f"__{lang}__"
    raw_out: list[tuple[list[str], list[float]]] = []
    batch_size = 128
    for start in range(0, len(words), batch_size):
        chunk = words[start : start + batch_size]
        tokenized = [[lang_tag, *list(normalize_roman_word(w))] for w in chunk]
        out = translator.translate_batch(
            tokenized,
            beam_size=beam_size,
            num_hypotheses=beam_size,
            return_scores=True,
            max_decoding_length=64,
        )
        for hyp in out:
            cands = ["".join(h) for h in hyp.hypotheses]
            scores = [float(s) for s in getattr(hyp, "scores", [])]
            raw_out.append((cands, scores))
    return raw_out


def _fast_exact_acc(
    src_words: list[str],
    preds: list[str],
    grouped: dict[str, list[str]],
) -> float:
    hits = sum(1 for w, p in zip(src_words, preds, strict=True) if p in grouped[w])
    return round(hits / max(len(src_words), 1), 4)


def run_phase4_tuning_and_eval(*, local_only: bool = False) -> dict[str, Any]:
    """Tune beam/alpha/top_k on Aksharantar valid (1,000/lang) then report on test (2,000/lang)."""
    import itertools

    xlit_full = IndicTransliterator(
        beam_size=4,
        intra_threads=2,
        rescore=True,
        lexicon_top_k=200_000,
        overrides_enabled=False,
    )
    if not xlit_full.is_loaded or xlit_full._en2indic is None or xlit_full._indic2en is None:
        raise RuntimeError("CT2 transliteration artifacts not found; run convert_indicxlit_ct2.py.")

    ckpt_path = ROOT_DIR / "data" / "xlit_phase4_decode_cache.json"
    decode_cache: dict[str, Any] = (
        json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}
    )

    def _cached_decode(
        key: str,
        translator: ctranslate2.Translator,
        words: list[str],
        lang: str,
        beam: int,
    ) -> list[tuple[list[str], list[float]]]:
        if key in decode_cache and len(decode_cache[key]) == len(words):
            return [(c, s) for c, s in decode_cache[key]]
        t0 = time.perf_counter()
        res = _decode_nbest_raw(translator, words, lang, beam)
        decode_cache[key] = [[c, s] for c, s in res]
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_path.write_text(json.dumps(decode_cache, ensure_ascii=False), encoding="utf-8")
        print(f"  Decoded {key} ({len(words)} words) in {time.perf_counter() - t0:.1f}s")
        return res

    # Load full 200k sorted lexicons once; smaller top_k slices are exact dict prefixes.
    full_lexicons: dict[str, dict[str, float]] = {}
    for lang in LANGS:
        lex = xlit_full._get_lexicon_locked(lang)
        if lex is None:
            raise RuntimeError(f"Lexicon for {lang} not found; run build_xlit_lexicon.py first.")
        full_lexicons[lang] = lex

    valid_data: dict[str, tuple[list[str], dict[str, list[str]]]] = {}
    for lang in LANGS:
        pairs = load_aksharantar_pairs(lang, split="valid", local_files_only=local_only)
        valid_data[lang] = _prepare_grouped_words(pairs, direction="en2indic", max_words=1000)
        print(f"Loaded {len(valid_data[lang][0])} validation words for {lang}.")

    beams = (4, 8)
    alphas = (0.5, 0.7, 0.8, 0.9, 0.95)
    top_ks = (50_000, 100_000, 200_000)

    # Pre-decode n-best once per (lang, beam) for instant grid sweeps.
    nbest_valid: dict[tuple[str, int], list[tuple[list[str], list[float]]]] = {}
    valid_no_rescore: dict[tuple[str, int], float] = {}
    for beam in beams:
        for lang in LANGS:
            words, grouped = valid_data[lang]
            decoded = _cached_decode(
                f"valid_en2in_{lang}_b{beam}", xlit_full._en2indic, words, lang, beam
            )
            nbest_valid[(lang, beam)] = decoded
            top1_preds = [cands[0] if cands else "" for cands, _ in decoded]
            valid_no_rescore[(lang, beam)] = _fast_exact_acc(words, top1_preds, grouped)

    lex_slices = {
        tk: {lang: dict(itertools.islice(full_lexicons[lang].items(), tk)) for lang in LANGS}
        for tk in top_ks
    }
    grid_rows: list[dict[str, Any]] = []
    for beam in beams:
        for top_k in top_ks:
            sliced = lex_slices[top_k]
            for alpha in alphas:
                per_lang_acc: dict[str, float] = {}
                for lang in LANGS:
                    words, grouped = valid_data[lang]
                    preds = [
                        rescore_candidates(cands, scores, sliced[lang], alpha=alpha)
                        for cands, scores in nbest_valid[(lang, beam)]
                    ]
                    per_lang_acc[lang] = _fast_exact_acc(words, preds, grouped)
                mean_acc = round(sum(per_lang_acc.values()) / len(LANGS), 4)
                grid_rows.append(
                    {
                        "beam": beam,
                        "top_k": top_k,
                        "alpha": alpha,
                        "mean_valid_acc": mean_acc,
                        "per_lang_valid_acc": per_lang_acc,
                    }
                )

    best_overall = max(grid_rows, key=lambda r: r["mean_valid_acc"])
    best_b4 = max((r for r in grid_rows if r["beam"] == 4), key=lambda r: r["mean_valid_acc"])
    best_b8 = max((r for r in grid_rows if r["beam"] == 8), key=lambda r: r["mean_valid_acc"])
    # Prompt rule: prefer beam 4 if beam 8 gains < 1.0 point (0.01)
    chosen_beam = 8 if (best_b8["mean_valid_acc"] - best_b4["mean_valid_acc"]) >= 0.01 else 4

    beam_rows = [r for r in grid_rows if r["beam"] == chosen_beam]
    beam_best_acc = max(r["mean_valid_acc"] for r in beam_rows)
    # Pick smallest top_k within 0.5 points (0.005) of best accuracy on chosen beam
    chosen_top_k = 200_000
    for tk in top_ks:
        tk_best = max(r["mean_valid_acc"] for r in beam_rows if r["top_k"] == tk)
        if (beam_best_acc - tk_best) <= 0.005:
            chosen_top_k = tk
            break
    chosen_row = max(
        (r for r in beam_rows if r["top_k"] == chosen_top_k),
        key=lambda r: r["mean_valid_acc"],
    )
    chosen_alpha = chosen_row["alpha"]

    # Per-language safeguard: disable rescoring where it lowers valid accuracy vs no-rescore
    disabled_langs: list[str] = []
    enabled_langs: list[str] = []
    for lang in LANGS:
        base_valid_acc = valid_no_rescore[(lang, chosen_beam)]
        rescore_valid_acc = chosen_row["per_lang_valid_acc"][lang]
        if rescore_valid_acc < base_valid_acc:
            disabled_langs.append(lang)
        else:
            enabled_langs.append(lang)

    print(
        f"\nTuning result: chosen_beam={chosen_beam}, chosen_alpha={chosen_alpha}, "
        f"chosen_top_k={chosen_top_k}, valid_mean_acc={chosen_row['mean_valid_acc']:.4f} "
        f"(beam4_best={best_b4['mean_valid_acc']:.4f}, beam8_best={best_b8['mean_valid_acc']:.4f})"
    )
    print(f"Per-language rescore enabled={enabled_langs}, disabled={disabled_langs}")

    # Test evaluation (2,000 words/lang, no overrides; reuse decoded beam hypotheses)
    xlit_final = IndicTransliterator(
        beam_size=chosen_beam,
        intra_threads=2,
        rescore=True,
        rescore_alpha=chosen_alpha,
        rescore_languages=enabled_langs,
        lexicon_top_k=chosen_top_k,
        overrides_enabled=False,
    )
    final_lexicons = {
        lang: dict(list(full_lexicons[lang].items())[:chosen_top_k]) for lang in LANGS
    }
    test_baseline: dict[str, Any] = {}
    test_beam_only: dict[str, Any] = {}
    test_final: dict[str, Any] = {}
    test_indic2en: dict[str, Any] = {}

    for lang in LANGS:
        pairs = load_aksharantar_pairs(lang, split="test", local_files_only=local_only)
        src_en, grp_en = _prepare_grouped_words(pairs, direction="en2indic", max_words=2000)

        decoded_chosen = _cached_decode(
            f"test_en2in_{lang}_b{chosen_beam}",
            xlit_full._en2indic,
            src_en,
            lang,
            chosen_beam,
        )
        beam_only_preds = [cands[0] if cands else "" for cands, _ in decoded_chosen]
        test_beam_only[lang] = _score_predictions(src_en, beam_only_preds, grp_en, "en2indic")

        if chosen_beam == 4:
            test_baseline[lang] = test_beam_only[lang]
        else:
            decoded_b4 = _cached_decode(
                f"test_en2in_{lang}_b4", xlit_full._en2indic, src_en, lang, 4
            )
            base_preds = [cands[0] if cands else "" for cands, _ in decoded_b4]
            test_baseline[lang] = _score_predictions(src_en, base_preds, grp_en, "en2indic")

        if lang in enabled_langs:
            final_preds = [
                rescore_candidates(cands, scores, final_lexicons[lang], alpha=chosen_alpha)
                for cands, scores in decoded_chosen
            ]
            test_final[lang] = _score_predictions(src_en, final_preds, grp_en, "en2indic")
        else:
            test_final[lang] = test_beam_only[lang]

        test_indic2en[lang] = evaluate_direction(
            xlit_full._indic2en,
            pairs,
            lang=lang,
            direction="indic2en",
            max_words=2000,
            beam_size=4,
            rescore=False,
            no_overrides=True,
        )
        print(
            f"  [test:{lang}] base={test_baseline[lang]['top1_accuracy']:.4f} -> "
            f"beam{chosen_beam}={test_beam_only[lang]['top1_accuracy']:.4f} -> "
            f"final={test_final[lang]['top1_accuracy']:.4f} "
            f"(indic2en={test_indic2en[lang]['top1_accuracy']:.4f})"
        )

    lat_report = benchmark_runtime_latency(xlit_final)
    return {
        "validation_tuning": {
            "n_words_per_lang": 1000,
            "best_overall": best_overall,
            "beam4_best": best_b4,
            "beam8_best": best_b8,
            "valid_no_rescore": {
                f"beam_{b}": {lang_code: valid_no_rescore[(lang_code, b)] for lang_code in LANGS}
                for b in beams
            },
            "chosen_config": {
                "beam_size": chosen_beam,
                "alpha": chosen_alpha,
                "top_k": chosen_top_k,
                "rescore_enabled_languages": enabled_langs,
                "rescore_disabled_languages": disabled_langs,
            },
            "grid": grid_rows,
        },
        "test_en2indic_baseline_beam4_no_rescore": test_baseline,
        "test_en2indic_beam_only": test_beam_only,
        "test_en2indic_final": test_final,
        "test_indic2en_unchanged": test_indic2en,
        "uncached_cpu_latency_ms": lat_report,
    }


def benchmark_runtime_latency(xlit: IndicTransliterator) -> dict[str, Any]:
    """Measure uncached single-word and 5-word sentence CPU latency on the live engine."""
    hi_words = ["namaste", "bharat", "duniya", "khushi", "mohabbat", "samajh", "zindagi", "pyaar"]
    nat_words = ["नमस्ते", "भारत", "दुनिया", "खुशी", "मोहब्बत", "समझ", "जिंदगी", "प्यार"]

    word_ms: list[float] = []
    sent_ms: list[float] = []
    for i in range(200):
        xlit._word_cache.clear()
        t0 = time.perf_counter()
        xlit.transliterate(
            hi_words[i % len(hi_words)],
            source_script="Latin",
            target_script="Devanagari",
            language="hi",
        )
        word_ms.append((time.perf_counter() - t0) * 1000.0)

        xlit._word_cache.clear()
        t1 = time.perf_counter()
        xlit.transliterate(
            "aaj office mein bahut accha laga",
            source_script="Latin",
            target_script="Devanagari",
            language="hi",
        )
        sent_ms.append((time.perf_counter() - t1) * 1000.0)

    in2en_ms: list[float] = []
    for i in range(200):
        xlit._word_cache.clear()
        t2 = time.perf_counter()
        xlit.transliterate(
            nat_words[i % len(nat_words)],
            source_script="Devanagari",
            target_script="Latin",
            language="hi",
        )
        in2en_ms.append((time.perf_counter() - t2) * 1000.0)

    return {
        "en2indic_single_word_ms": {
            "p50": round(float(np.percentile(word_ms, 50)), 3),
            "p95": round(float(np.percentile(word_ms, 95)), 3),
        },
        "indic2en_single_word_ms": {
            "p50": round(float(np.percentile(in2en_ms, 50)), 3),
            "p95": round(float(np.percentile(in2en_ms, 95)), 3),
        },
        "en2indic_6word_sentence_ms": {
            "p50": round(float(np.percentile(sent_ms, 50)), 3),
            "p95": round(float(np.percentile(sent_ms, 95)), 3),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate IndicXlit CT2 int8 on Aksharantar.")
    parser.add_argument("--max-words", type=int, default=2000)
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument(
        "--rescore",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--alpha", type=float, default=0.9)
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--no-overrides", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument(
        "--tune-phase4",
        action="store_true",
        help="Run Phase 4 validation grid search + test comparison and update xlit_metadata.json.",
    )
    args = parser.parse_args()

    meta_path = ARTIFACTS_DIR / "xlit_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    if args.tune_phase4:
        phase4_res = run_phase4_tuning_and_eval(local_only=args.local_only)
        meta["phase4_rescoring"] = phase4_res
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved Phase 4 results to {meta_path}")
        print(
            "\n| Lang | Baseline Acc (beam4) | Beam-Only Acc | Final +Rescore Acc (95% CI) "
            "| Baseline CER | Final CER |"
        )
        print("| :---: | :---: | :---: | :--- | ---: | ---: |")
        for lang in LANGS:
            b = phase4_res["test_en2indic_baseline_beam4_no_rescore"][lang]
            bo = phase4_res["test_en2indic_beam_only"][lang]
            f = phase4_res["test_en2indic_final"][lang]
            print(
                f"| `{lang}` | {b['top1_accuracy']:.4f} | {bo['top1_accuracy']:.4f} | "
                f"{f['top1_accuracy']:.4f} `[{f['top1_ci95'][0]:.4f}, {f['top1_ci95'][1]:.4f}]` | "
                f"{b['cer']:.4f} | {f['cer']:.4f} |"
            )
        print(
            "\nCPU Latency (final config):",
            json.dumps(phase4_res["uncached_cpu_latency_ms"], indent=2),
        )
        return

    xlit = IndicTransliterator(
        beam_size=args.beam_size,
        intra_threads=2,
        rescore=args.rescore,
        rescore_alpha=args.alpha,
        overrides_enabled=not args.no_overrides,
    )
    if not xlit.is_loaded or xlit._en2indic is None or xlit._indic2en is None:
        raise RuntimeError("CT2 transliteration artifacts not found; run convert_indicxlit_ct2.py.")

    report: dict[str, Any] = {"en2indic": {}, "indic2en": {}}
    for lang in LANGS:
        pairs = load_aksharantar_pairs(lang, split=args.split, local_files_only=args.local_only)
        print(f"Loaded {len(pairs)} Aksharantar {args.split} pairs for {lang}.")
        report["en2indic"][lang] = evaluate_direction(
            xlit,
            pairs,
            lang=lang,
            direction="en2indic",
            max_words=args.max_words,
            beam_size=args.beam_size,
            rescore=args.rescore,
            alpha=args.alpha,
            no_overrides=args.no_overrides,
        )
        report["indic2en"][lang] = evaluate_direction(
            xlit,
            pairs,
            lang=lang,
            direction="indic2en",
            max_words=args.max_words,
            beam_size=args.beam_size,
            rescore=False,
            no_overrides=args.no_overrides,
        )

    lat_report = benchmark_runtime_latency(xlit)
    meta["aksharantar_evaluation"] = {
        "max_words_per_lang": args.max_words,
        "beam_size": args.beam_size,
        "directions": report,
        "uncached_cpu_latency_ms": lat_report,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n### Aksharantar Evaluation Results")
    print(
        "| Direction | Lang | Words | Top-1 Acc (95% CI) | CER | "
        "Vowel/Matra | Schwa/Halant | Nasal/Nukta | Other |"
    )
    print("| :--- | :---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |")
    for direction in ("en2indic", "indic2en"):
        for lang in ("hi", "bn", "ta", "te", "mr"):
            r = report[direction][lang]
            eb = r["error_breakdown"]
            print(
                f"| {direction} | `{lang}` | {r['n_unique_words']} | "
                f"{r['top1_accuracy']:.4f} `[{r['top1_ci95'][0]:.4f}, {r['top1_ci95'][1]:.4f}]` | "
                f"{r['cer']:.4f} | {eb['vowel_length_or_matra']} | "
                f"{eb['schwa_or_halant']} | {eb['nasal_or_nukta']} | {eb['consonant_or_other']} |"
            )
    print("\nCPU Latency (uncached):", json.dumps(lat_report, indent=2))


if __name__ == "__main__":
    main()
