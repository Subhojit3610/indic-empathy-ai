"""Phase 1 Stage B Language Identifier (zero-sklearn NumPy TF-IDF + LogisticRegression)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from app.language.normalize import normalize_for_cache
from app.language.script import ScriptName, TokenScript, detect_script
from app.text_utils import detect_language_and_script as _heuristic_detect_lang_and_script

_WHITESPACES_RE = re.compile(r"\s\s+")
_DETERMINISTIC_SCRIPT_LANG: dict[str, str] = {
    "Bengali": "bn",
    "Tamil": "ta",
    "Telugu": "te",
}
_DEVANAGARI_CANDIDATES: tuple[str, str] = ("hi", "mr")


@dataclass(frozen=True)
class LanguageDetectionResult:
    """Combined Stage A + Stage B + Stage C language detection and cache-normalization output."""

    language: str
    script: ScriptName
    is_code_mixed: bool
    confidence: float
    normalized_text: str
    tokens: tuple[TokenScript, ...]
    latency_ms: float


def prompt_script_label(language: str, script: str) -> str:
    """Map (language, script) to the prompt/fallback script bucket used by EmpatheticLLM."""
    if script == "Latin":
        return "Latin/English" if language == "en" else "Romanized-Indic"
    return script


class LanguageDetector:
    """Lightweight char 1-4-gram TF-IDF + LogisticRegression language detector."""

    def __init__(
        self,
        model_path: str | Path = "artifacts/lid_model.npz",
        vocab_path: str | Path = "artifacts/lid_vocab.json",
        metadata_path: str | Path = "artifacts/lid_metadata.json",
    ) -> None:
        self._model_path = Path(model_path)
        self._vocab_path = Path(vocab_path)
        self._metadata_path = Path(metadata_path)

        self._loaded = False
        self._version = "fallback-heuristic"
        self._vocab: dict[str, int] = {}
        self._min_n = 1
        self._max_n = 4
        self._sublinear_tf = True
        self._lowercase = True
        self._idf: np.ndarray | None = None
        self._coef: np.ndarray | None = None
        self._intercept: np.ndarray | None = None
        self._classes: tuple[str, ...] = ()
        self._class_to_idx: dict[str, int] = {}

        self._load_artifacts()

    def _load_artifacts(self) -> None:
        if not (self._model_path.exists() and self._vocab_path.exists()):
            return

        vocab_raw = json.loads(self._vocab_path.read_text(encoding="utf-8"))
        self._vocab = {str(k): int(v) for k, v in vocab_raw["vocab"].items()}
        ngram_range = vocab_raw.get("ngram_range", [1, 4])
        self._min_n = int(ngram_range[0])
        self._max_n = int(ngram_range[1])
        self._sublinear_tf = bool(vocab_raw.get("sublinear_tf", True))
        self._lowercase = bool(vocab_raw.get("lowercase", True))

        with np.load(self._model_path, allow_pickle=False) as weights:
            self._idf = np.asarray(weights["idf"], dtype=np.float32)
            self._coef = np.asarray(weights["coef"], dtype=np.float32)
            self._intercept = np.asarray(weights["intercept"], dtype=np.float32)
            self._classes = tuple(str(c) for c in weights["classes"].tolist())
        self._class_to_idx = {c: idx for idx, c in enumerate(self._classes)}

        if self._metadata_path.exists():
            meta = json.loads(self._metadata_path.read_text(encoding="utf-8"))
            self._version = str(meta.get("model_version", "1.0.0-lid"))
        else:
            self._version = "1.0.0-lid"
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model_version(self) -> str:
        return self._version

    def _extract_char_wb_counts(self, text: str) -> Counter[int]:
        """Match scikit-learn CountVectorizer._char_wb_ngrams exactly."""
        doc = text.lower() if self._lowercase else text
        doc = _WHITESPACES_RE.sub(" ", doc)
        counts: Counter[int] = Counter()
        vocab = self._vocab
        min_n = self._min_n
        max_n = self._max_n

        for word in doc.split():
            padded = " " + word + " "
            w_len = len(padded)
            for n in range(min_n, max_n + 1):
                offset = 0
                idx = vocab.get(padded[offset : offset + n])
                if idx is not None:
                    counts[idx] += 1
                while offset + n < w_len:
                    offset += 1
                    idx = vocab.get(padded[offset : offset + n])
                    if idx is not None:
                        counts[idx] += 1
                if offset == 0:
                    break
        return counts

    def predict_proba_dict(self, text: str) -> dict[str, float]:
        """Return probability distribution over trained classes using exact float32 TF-IDF + LR."""
        if not self._loaded or self._idf is None or self._coef is None or self._intercept is None:
            lang, _ = _heuristic_detect_lang_and_script(text)
            base_lang = lang.split("-")[0] if "-" in lang else lang
            classes = self._classes or ("bn", "en", "hi", "mr", "ta", "te")
            return {c: (1.0 if c == base_lang else 0.0) for c in classes}

        counts = self._extract_char_wb_counts(text)
        if counts:
            indices = np.fromiter(counts.keys(), dtype=np.int32)
            raw_tf = np.fromiter(counts.values(), dtype=np.float32)
            tf = 1.0 + np.log(raw_tf).astype(np.float32) if self._sublinear_tf else raw_tf
            tfidf = tf * self._idf[indices]
            norm = float(math.sqrt(float(np.dot(tfidf, tfidf))))
            if norm > 0.0:
                tfidf = (tfidf / norm).astype(np.float32)
            logits = self._intercept + self._coef[:, indices] @ tfidf
        else:
            logits = self._intercept.copy()

        shifted = logits.astype(np.float64) - float(np.max(logits))
        exp_vals = np.exp(shifted)
        probs = exp_vals / float(np.sum(exp_vals))
        return {cls_name: float(probs[i]) for i, cls_name in enumerate(self._classes)}

    def detect(self, text: str) -> LanguageDetectionResult:
        """Run Stage A script detection, Stage B LID routing, and Stage C cache normalization."""
        started = perf_counter()
        script_res = detect_script(text)
        dom_script = script_res.dominant_script

        if dom_script in _DETERMINISTIC_SCRIPT_LANG:
            language = _DETERMINISTIC_SCRIPT_LANG[dom_script]
            if not script_res.is_mixed:
                confidence = 1.0
            else:
                dom_tokens = sum(1 for t in script_res.tokens if t.script == dom_script)
                confidence = dom_tokens / max(len(script_res.tokens), 1)
            is_code_mixed = script_res.is_mixed
        elif dom_script == "Devanagari":
            probs = self.predict_proba_dict(text)
            p_hi = probs.get("hi", 0.5)
            p_mr = probs.get("mr", 0.5)
            total = p_hi + p_mr
            if total > 0.0:
                p_hi_norm = p_hi / total
                p_mr_norm = p_mr / total
            else:
                p_hi_norm, p_mr_norm = 0.5, 0.5
            if p_hi_norm >= p_mr_norm:
                language, confidence = _DEVANAGARI_CANDIDATES[0], p_hi_norm
            else:
                language, confidence = _DEVANAGARI_CANDIDATES[1], p_mr_norm
            is_code_mixed = script_res.is_mixed
        else:
            probs = self.predict_proba_dict(text)
            language, confidence = max(probs.items(), key=lambda kv: kv[1])
            en_prob = probs.get("en", 0.0)
            is_code_mixed = bool(
                script_res.is_mixed
                or (dom_script == "Latin" and language != "en" and en_prob >= 0.15)
            )

        normalized_text = normalize_for_cache(text, script=dom_script, lang=language)
        latency_ms = round((perf_counter() - started) * 1000.0, 3)

        return LanguageDetectionResult(
            language=language,
            script=dom_script,
            is_code_mixed=is_code_mixed,
            confidence=round(float(confidence), 4),
            normalized_text=normalized_text,
            tokens=script_res.tokens,
            latency_ms=latency_ms,
        )
