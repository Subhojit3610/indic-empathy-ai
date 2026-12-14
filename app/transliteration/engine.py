"""Self-hosted CTranslate2 int8 IndicXlit transliteration engine (zero PyTorch)."""

from __future__ import annotations

import gzip
import json
import logging
import math
import re
import threading
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal

import ctranslate2

from app.language.script import _classify_script_char

SUPPORTED_XLIT_LANGUAGES: tuple[str, ...] = ("hi", "bn", "ta", "te", "mr")
SUPPORTED_XLIT_SCRIPTS: tuple[str, ...] = ("Devanagari", "Bengali", "Tamil", "Telugu", "Latin")

SCRIPT_TO_DEFAULT_LANG: dict[str, str] = {
    "Bengali": "bn",
    "Tamil": "ta",
    "Telugu": "te",
    "Devanagari": "hi",
}

LANG_TO_NATIVE_SCRIPT: dict[str, str] = {
    "hi": "Devanagari",
    "mr": "Devanagari",
    "bn": "Bengali",
    "ta": "Tamil",
    "te": "Telugu",
}

_URL_OR_ASCII_WORD_RE = re.compile(r"(https?://\S+|www\.\S+|[A-Za-z]+)")
_REPEAT_3PLUS_RE = re.compile(r"([a-z])\1{2,}")
_JOINERS = frozenset({"\u200c", "\u200d"})
logger = logging.getLogger(__name__)

ProviderName = Literal["indicxlit_ct2", "noop", "gemini_fallback"]


def normalize_roman_word(word: str) -> str:
    """Lowercase a Romanized word and collapse 3+ consecutive letters down to 2."""
    return _REPEAT_3PLUS_RE.sub(r"\1\1", word.lower())


def rescore_candidates(
    candidates: list[str],
    model_scores: list[float],
    lexicon: dict[str, float] | None,
    alpha: float = 0.9,
) -> str:
    """Re-rank n-best IndicXlit candidates using normalized log-probs and lexicon frequencies."""
    if not candidates:
        return ""
    if lexicon is None:
        return candidates[0]

    lex_weights = [lexicon.get(cand) for cand in candidates]
    lex_sum = sum(w for w in lex_weights if w is not None and w > 0.0)
    if lex_sum <= 0.0:
        return candidates[0]

    scores = model_scores[: len(candidates)]
    if len(scores) < len(candidates):
        scores = list(scores) + [0.0] * (len(candidates) - len(scores))
    max_s = max(scores)
    exps = [math.exp(s - max_s) for s in scores]
    exp_sum = sum(exps) or 1.0

    best_cand = candidates[0]
    best_score = -1.0
    for cand, exp_s, lex_w in zip(candidates, exps, lex_weights, strict=True):
        if lex_w is None or lex_w <= 0.0:
            continue
        p_model = exp_s / exp_sum
        p_lex = lex_w / lex_sum
        final_score = alpha * p_model + (1.0 - alpha) * p_lex
        # Strict > preserves original model rank on exact ties.
        if final_score > best_score:
            best_score = final_score
            best_cand = cand
    return best_cand


@dataclass(frozen=True)
class TransliterationResult:
    """Result returned by IndicTransliterator."""

    text: str
    source_script: str
    target_script: str
    language: str
    words_transliterated: int
    provider: ProviderName
    latency_ms: float


def resolve_language_for_pair(
    source_script: str,
    target_script: str,
    language: str | None = None,
) -> str:
    """Validate script pair and resolve target Indic ISO language code."""
    if source_script not in SUPPORTED_XLIT_SCRIPTS:
        raise ValueError(f"Unsupported source_script: {source_script}")
    if target_script not in SUPPORTED_XLIT_SCRIPTS:
        raise ValueError(f"Unsupported target_script: {target_script}")

    if source_script == target_script:
        if language is not None and language not in SUPPORTED_XLIT_LANGUAGES:
            raise ValueError(f"Unsupported language: {language}")
        if language is not None:
            return language
        return SCRIPT_TO_DEFAULT_LANG.get(source_script, "hi")

    if source_script != "Latin" and target_script != "Latin":
        raise ValueError("Only Roman (Latin) <-> Native Indic transliteration is supported")

    native_script = target_script if source_script == "Latin" else source_script
    if language is None:
        return SCRIPT_TO_DEFAULT_LANG[native_script]

    if language not in SUPPORTED_XLIT_LANGUAGES:
        raise ValueError(f"Unsupported language: {language}")
    expected_script = LANG_TO_NATIVE_SCRIPT[language]
    if expected_script != native_script:
        raise ValueError(
            f"Language '{language}' uses script '{expected_script}', not '{native_script}'"
        )
    return language


def _split_spans_for_script(text: str, source_script: str) -> list[tuple[str, bool]]:
    """Split text into (span, is_transliterable_word) while preserving URLs and punctuation."""
    if not text:
        return []

    if source_script == "Latin":
        spans: list[tuple[str, bool]] = []
        pos = 0
        for match in _URL_OR_ASCII_WORD_RE.finditer(text):
            if match.start() > pos:
                spans.append((text[pos : match.start()], False))
            tok = match.group(0)
            is_url = tok.lower().startswith(("http://", "https://", "www."))
            spans.append((tok, not is_url))
            pos = match.end()
        if pos < len(text):
            spans.append((text[pos:], False))
        return spans

    # Native script span splitting (preserves ZWJ/ZWNJ inside contiguous native script words)
    spans = []
    n = len(text)
    i = 0
    while i < n:
        if _classify_script_char(text[i]) == source_script:
            j = i + 1
            while j < n:
                ch = text[j]
                if _classify_script_char(ch) == source_script or (
                    ch in _JOINERS
                    and j + 1 < n
                    and _classify_script_char(text[j + 1]) == source_script
                ):
                    j += 1
                else:
                    break
            spans.append((text[i:j], True))
            i = j
        else:
            j = i + 1
            while j < n and _classify_script_char(text[j]) != source_script:
                j += 1
            spans.append((text[i:j], False))
            i = j
    return spans


class IndicTransliterator:
    """Thread-safe CTranslate2 int8 wrapper for Roman <-> Native Indic transliteration."""

    def __init__(
        self,
        en2indic_dir: str | Path = "artifacts/xlit_en2indic_ct2",
        indic2en_dir: str | Path = "artifacts/xlit_indic2en_ct2",
        metadata_path: str | Path = "artifacts/xlit_metadata.json",
        *,
        enabled: bool = True,
        beam_size: int = 4,
        intra_threads: int = 2,
        cache_maxsize: int = 4096,
        rescore: bool = True,
        rescore_alpha: float = 0.9,
        rescore_languages: Iterable[str] | None = None,
        lexicon_dir: str | Path = "artifacts/xlit_lexicon",
        lexicon_top_k: int | None = None,
        overrides_dir: str | Path = "artifacts/xlit_overrides",
        overrides_enabled: bool = True,
    ) -> None:
        self._en2indic_dir = Path(en2indic_dir)
        self._indic2en_dir = Path(indic2en_dir)
        self._metadata_path = Path(metadata_path)
        self._enabled = enabled
        self._default_beam = beam_size
        self._intra_threads = intra_threads
        self._cache_maxsize = cache_maxsize
        self._rescore = rescore
        self._rescore_alpha = rescore_alpha
        self._rescore_languages = (
            frozenset(rescore_languages)
            if rescore_languages is not None
            else frozenset(SUPPORTED_XLIT_LANGUAGES)
        )
        self._lexicon_dir = Path(lexicon_dir)
        self._lexicon_top_k = lexicon_top_k
        self._overrides_dir = Path(overrides_dir)
        self._overrides_enabled = overrides_enabled

        self._en2indic: ctranslate2.Translator | None = None
        self._indic2en: ctranslate2.Translator | None = None
        self._loaded = False
        self._version = "unavailable"
        self._word_cache: OrderedDict[tuple[str, str, int, bool, bool, str], str] = OrderedDict()
        self._lexicons: dict[str, dict[str, float] | None] = {}
        self._overrides: dict[str, dict[str, str]] = {}
        self._missing_lexicons_warned: set[str] = set()
        self._lock = threading.Lock()

        self._load()

    def _load(self) -> None:
        if not self._enabled:
            self._version = "disabled"
            return
        if not (
            (self._en2indic_dir / "model.bin").exists()
            and (self._indic2en_dir / "model.bin").exists()
        ):
            return

        self._en2indic = ctranslate2.Translator(
            str(self._en2indic_dir),
            device="cpu",
            compute_type="int8",
            intra_threads=self._intra_threads,
            inter_threads=1,
        )
        self._indic2en = ctranslate2.Translator(
            str(self._indic2en_dir),
            device="cpu",
            compute_type="int8",
            intra_threads=self._intra_threads,
            inter_threads=1,
        )
        if self._metadata_path.exists():
            meta = json.loads(self._metadata_path.read_text(encoding="utf-8"))
            base_version = str(meta.get("model_version", "indicxlit-v1.0-ct2-int8"))
        else:
            base_version = "indicxlit-v1.0-ct2-int8"
        if self._rescore and "+lexrescore" not in base_version:
            self._version = f"{base_version}+lexrescore"
        else:
            self._version = base_version
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model_version(self) -> str:
        return self._version

    @property
    def rescore_enabled(self) -> bool:
        return self._rescore

    @property
    def lexicon_languages_loaded(self) -> list[str]:
        with self._lock:
            return sorted(lang for lang, lex in self._lexicons.items() if lex is not None)

    def _get_overrides_locked(self, language: str) -> dict[str, str]:
        if language in self._overrides:
            return self._overrides[language]
        path = self._overrides_dir / f"{language}.json"
        if not path.exists():
            self._overrides[language] = {}
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            raw = data.get("overrides", {})
            mapping = {
                str(k).lower(): str(v)
                for k, v in raw.items()
                if isinstance(k, str) and isinstance(v, str)
            }
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load xlit overrides for '%s' (%s).", language, exc)
            mapping = {}
        self._overrides[language] = mapping
        return mapping

    def _get_lexicon_locked(self, language: str) -> dict[str, float] | None:
        if language in self._lexicons:
            return self._lexicons[language]
        path = self._lexicon_dir / f"{language}.tsv.gz"
        if not path.exists():
            if language not in self._missing_lexicons_warned:
                logger.warning(
                    "Transliteration lexicon missing for '%s' at %s; falling back to model top-1.",
                    language,
                    path,
                )
                self._missing_lexicons_warned.add(language)
            self._lexicons[language] = None
            return None
        lex: dict[str, float] = {}
        try:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) != 2:
                        continue
                    word, prob_str = parts
                    lex[word] = float(prob_str)
                    if self._lexicon_top_k is not None and len(lex) >= self._lexicon_top_k:
                        break
        except (OSError, ValueError) as exc:
            logger.warning(
                "Failed to load transliteration lexicon for '%s' (%s); falling back to top-1.",
                language,
                exc,
            )
            self._lexicons[language] = None
            return None
        self._lexicons[language] = lex
        return lex

    def _translate_words_batch(
        self,
        direction: Literal["en2indic", "indic2en"],
        words: list[str],
        language: str,
        beam_size: int,
        *,
        rescore: bool | None = None,
        rescore_alpha: float | None = None,
        use_overrides: bool | None = None,
    ) -> dict[str, str]:
        if not words:
            return {}

        translator = self._en2indic if direction == "en2indic" else self._indic2en
        if translator is None:
            raise RuntimeError("CTranslate2 translator is not loaded")

        use_rescore = (
            (self._rescore if rescore is None else rescore)
            and direction == "en2indic"
            and language in self._rescore_languages
        )
        effective_alpha = self._rescore_alpha if rescore_alpha is None else rescore_alpha
        apply_overrides = (
            self._overrides_enabled if use_overrides is None else use_overrides
        ) and direction == "en2indic"

        results: dict[str, str] = {}
        missing_inputs: list[str] = []
        missing_keys: list[tuple[str, str, int, bool, bool, str]] = []
        lexicon: dict[str, float] | None = None

        with self._lock:
            overrides = self._get_overrides_locked(language) if apply_overrides else {}
            if use_rescore:
                lexicon = self._get_lexicon_locked(language)
            effective_rescore = use_rescore and lexicon is not None

            for w in words:
                norm_w = normalize_roman_word(w) if direction == "en2indic" else w
                if apply_overrides and norm_w in overrides:
                    results[norm_w] = overrides[norm_w]
                    continue
                cache_key = (
                    direction,
                    language,
                    beam_size,
                    effective_rescore,
                    apply_overrides,
                    norm_w,
                )
                cached = self._word_cache.get(cache_key)
                if cached is not None:
                    self._word_cache.move_to_end(cache_key)
                    results[norm_w] = cached
                elif norm_w not in results and cache_key not in missing_keys:
                    missing_inputs.append(norm_w)
                    missing_keys.append(cache_key)

        if missing_inputs:
            lang_tag = f"__{language}__"
            tokenized = [[lang_tag, *list(w)] for w in missing_inputs]
            num_hyp = beam_size if effective_rescore else 1
            batch_out = translator.translate_batch(
                tokenized,
                beam_size=beam_size,
                num_hypotheses=num_hyp,
                return_scores=True,
                max_decoding_length=64,
            )
            with self._lock:
                for norm_w, cache_key, hyp_res in zip(
                    missing_inputs, missing_keys, batch_out, strict=True
                ):
                    if hyp_res.hypotheses:
                        cands = ["".join(h) for h in hyp_res.hypotheses]
                        if effective_rescore and lexicon is not None:
                            scores = [float(s) for s in getattr(hyp_res, "scores", [])]
                            pred = (
                                rescore_candidates(cands, scores, lexicon, alpha=effective_alpha)
                                or norm_w
                            )
                        else:
                            pred = cands[0]
                    else:
                        pred = norm_w
                    results[norm_w] = pred
                    self._word_cache[cache_key] = pred
                    self._word_cache.move_to_end(cache_key)
                    if len(self._word_cache) > self._cache_maxsize:
                        self._word_cache.popitem(last=False)

        return results

    def transliterate(
        self,
        text: str,
        *,
        source_script: str,
        target_script: str,
        language: str | None = None,
        beam_size: int | None = None,
        rescore: bool | None = None,
        rescore_alpha: float | None = None,
        use_overrides: bool | None = None,
    ) -> TransliterationResult:
        """Transliterate words in `source_script` into `target_script` preserving non-words."""
        started = perf_counter()
        resolved_lang = resolve_language_for_pair(source_script, target_script, language)

        if source_script == target_script:
            return TransliterationResult(
                text=text,
                source_script=source_script,
                target_script=target_script,
                language=resolved_lang,
                words_transliterated=0,
                provider="noop",
                latency_ms=round((perf_counter() - started) * 1000.0, 3),
            )

        if not self._loaded:
            raise RuntimeError("Transliteration engine is not loaded")

        direction: Literal["en2indic", "indic2en"] = (
            "en2indic" if source_script == "Latin" else "indic2en"
        )
        beam = beam_size if beam_size is not None else self._default_beam
        spans = _split_spans_for_script(text, source_script)

        words = [tok for tok, is_word in spans if is_word]
        if not words:
            return TransliterationResult(
                text=text,
                source_script=source_script,
                target_script=target_script,
                language=resolved_lang,
                words_transliterated=0,
                provider="indicxlit_ct2",
                latency_ms=round((perf_counter() - started) * 1000.0, 3),
            )

        mapping = self._translate_words_batch(
            direction,
            words,
            resolved_lang,
            beam,
            rescore=rescore,
            rescore_alpha=rescore_alpha,
            use_overrides=use_overrides,
        )
        out_parts: list[str] = []
        for tok, is_word in spans:
            if is_word:
                lookup_key = normalize_roman_word(tok) if direction == "en2indic" else tok
                out_parts.append(mapping.get(lookup_key, tok))
            else:
                out_parts.append(tok)

        return TransliterationResult(
            text="".join(out_parts),
            source_script=source_script,
            target_script=target_script,
            language=resolved_lang,
            words_transliterated=len(words),
            provider="indicxlit_ct2",
            latency_ms=round((perf_counter() - started) * 1000.0, 3),
        )
