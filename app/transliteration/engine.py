"""Self-hosted CTranslate2 int8 IndicXlit transliteration engine (zero PyTorch)."""

from __future__ import annotations

import json
import re
import threading
from collections import OrderedDict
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
_JOINERS = frozenset({"\u200c", "\u200d"})

ProviderName = Literal["indicxlit_ct2", "noop", "gemini_fallback"]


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
    ) -> None:
        self._en2indic_dir = Path(en2indic_dir)
        self._indic2en_dir = Path(indic2en_dir)
        self._metadata_path = Path(metadata_path)
        self._enabled = enabled
        self._default_beam = beam_size
        self._intra_threads = intra_threads
        self._cache_maxsize = cache_maxsize

        self._en2indic: ctranslate2.Translator | None = None
        self._indic2en: ctranslate2.Translator | None = None
        self._loaded = False
        self._version = "unavailable"
        self._word_cache: OrderedDict[tuple[str, str, int, str], str] = OrderedDict()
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
            self._version = str(meta.get("model_version", "indicxlit-v1.0-ct2-int8"))
        else:
            self._version = "indicxlit-v1.0-ct2-int8"
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model_version(self) -> str:
        return self._version

    def _translate_words_batch(
        self,
        direction: Literal["en2indic", "indic2en"],
        words: list[str],
        language: str,
        beam_size: int,
    ) -> dict[str, str]:
        if not words:
            return {}

        translator = self._en2indic if direction == "en2indic" else self._indic2en
        if translator is None:
            raise RuntimeError("CTranslate2 translator is not loaded")

        results: dict[str, str] = {}
        missing_inputs: list[str] = []
        missing_keys: list[tuple[str, str, int, str]] = []

        with self._lock:
            for w in words:
                norm_w = w.lower() if direction == "en2indic" else w
                cache_key = (direction, language, beam_size, norm_w)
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
            batch_out = translator.translate_batch(
                tokenized,
                beam_size=beam_size,
                max_decoding_length=64,
            )
            with self._lock:
                for norm_w, cache_key, hyp_res in zip(
                    missing_inputs, missing_keys, batch_out, strict=True
                ):
                    pred = "".join(hyp_res.hypotheses[0]) if hyp_res.hypotheses else norm_w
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

        mapping = self._translate_words_batch(direction, words, resolved_lang, beam)
        out_parts: list[str] = []
        for tok, is_word in spans:
            if is_word:
                lookup_key = tok.lower() if direction == "en2indic" else tok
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
