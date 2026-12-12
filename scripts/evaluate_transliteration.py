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

from app.transliteration import IndicTransliterator  # noqa: E402

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
AKSHARANTAR_REPO = "ai4bharat/Aksharantar"
LANG_ARCHIVES: dict[str, tuple[str, str]] = {
    "hi": ("hin.zip", "hin_test.json"),
    "bn": ("ben.zip", "ben_test.json"),
    "ta": ("tam.zip", "tam_test.json"),
    "te": ("tel.zip", "tel_test.json"),
    "mr": ("mar.zip", "mar_test.json"),
}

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


def load_aksharantar_test_pairs(
    lang: str,
    *,
    local_files_only: bool = False,
) -> list[tuple[str, str]]:
    """Load gold (roman, native) pairs from official Aksharantar test JSON."""
    zip_name, inner_name = LANG_ARCHIVES[lang]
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


def evaluate_direction(
    translator: ctranslate2.Translator,
    pairs: list[tuple[str, str]],
    *,
    lang: str,
    direction: str,
    max_words: int = 2000,
    beam_size: int = 4,
) -> dict[str, Any]:
    """Evaluate Top-1 multi-ref accuracy, CER, and error buckets for one language & direction."""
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

    lang_tag = f"__{lang}__"
    preds: list[str] = []
    batch_size = 128
    for start in range(0, len(src_words), batch_size):
        chunk = src_words[start : start + batch_size]
        tokenized = [[lang_tag, *list(w)] for w in chunk]
        out = translator.translate_batch(tokenized, beam_size=beam_size, max_decoding_length=64)
        for hyp in out:
            preds.append("".join(hyp.hypotheses[0]) if hyp.hypotheses else "")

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
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

    xlit = IndicTransliterator(beam_size=args.beam_size, intra_threads=2)
    if not xlit.is_loaded or xlit._en2indic is None or xlit._indic2en is None:
        raise RuntimeError("CT2 transliteration artifacts not found; run convert_indicxlit_ct2.py.")

    report: dict[str, Any] = {"en2indic": {}, "indic2en": {}}
    for lang in ("hi", "bn", "ta", "te", "mr"):
        pairs = load_aksharantar_test_pairs(lang, local_files_only=args.local_only)
        print(f"Loaded {len(pairs)} Aksharantar test pairs for {lang}.")
        report["en2indic"][lang] = evaluate_direction(
            xlit._en2indic,
            pairs,
            lang=lang,
            direction="en2indic",
            max_words=args.max_words,
            beam_size=args.beam_size,
        )
        report["indic2en"][lang] = evaluate_direction(
            xlit._indic2en,
            pairs,
            lang=lang,
            direction="indic2en",
            max_words=args.max_words,
            beam_size=args.beam_size,
        )

    lat_report = benchmark_runtime_latency(xlit)
    meta_path = ARTIFACTS_DIR / "xlit_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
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
