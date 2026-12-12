"""Romanized and native-script text normalization for Phase 1 caching and LID."""

from __future__ import annotations

import re
import unicodedata

from app.language.script import _classify_script_char

_WHITESPACE_RE = re.compile(r"\s+")
_REPEAT_3PLUS_ASCII_RE = re.compile(r"([a-z])\1{2,}")
_TOKEN_SEPARATORS = ("\u200b", "\ufeff")

try:
    from indicnlp.normalize.indic_normalize import IndicNormalizerFactory as _IndicNormalizerFactory
except Exception:  # pragma: no cover - optional runtime dependency
    _IndicNormalizerFactory = None

_INDIC_FACTORY = _IndicNormalizerFactory() if _IndicNormalizerFactory is not None else None

ROMANIZED_VARIANT_MAP: dict[str, str] = {
    "bohot": "bahut",
    "bhot": "bahut",
    "bahot": "bahut",
    "nai": "nahi",
    "nahin": "nahi",
    "nhi": "nahi",
    "kia": "kya",
    "kyaa": "kya",
    "acha": "accha",
    "achha": "accha",
    "acchaa": "accha",
}


def _collapse_repeated_ascii(word: str) -> str:
    """Collapse 3+ consecutive identical ASCII letters to 1 while keeping valid doubles."""
    return _REPEAT_3PLUS_ASCII_RE.sub(r"\1", word)


def _has_latin_letters(token: str) -> bool:
    return any(_classify_script_char(ch) == "Latin" for ch in token)


def normalize_romanized_token(token: str) -> str:
    """Lowercase, collapse 3+ repeats, and map common Romanized Hinglish variants."""
    if not token:
        return ""
    lowered = unicodedata.normalize("NFKC", token).casefold()
    start = 0
    end = len(lowered)
    while start < end and not lowered[start].isalnum():
        start += 1
    while end > start and not lowered[end - 1].isalnum():
        end -= 1
    if start >= end:
        return lowered

    prefix = lowered[:start]
    core = lowered[start:end]
    suffix = lowered[end:]

    if core.isascii() and core.isalpha():
        collapsed = _collapse_repeated_ascii(core)
        mapped = ROMANIZED_VARIANT_MAP.get(collapsed, collapsed)
        return f"{prefix}{mapped}{suffix}"
    return lowered


def normalize_native_text(text: str, lang: str | None = None) -> str:
    """Apply NFKC, clean zero-width separators, collapse whitespace, and optional IndicNLP norm."""
    cleaned = unicodedata.normalize("NFKC", text or "")
    for sep in _TOKEN_SEPARATORS:
        cleaned = cleaned.replace(sep, " ")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    if _INDIC_FACTORY is not None and lang in {"hi", "bn", "ta", "te", "mr"}:
        try:
            normalizer = _INDIC_FACTORY.get_normalizer(lang)
            cleaned = _WHITESPACE_RE.sub(" ", normalizer.normalize(cleaned)).strip()
        except Exception:
            pass
    return cleaned


def normalize_for_cache(text: str, script: str | None = None, lang: str | None = None) -> str:
    """Normalize text for cache keys/lookup across native, Romanized, and mixed scripts."""
    # Inspect each token's script directly so mixed-script text is handled cleanly.
    del script
    native_clean = normalize_native_text(text, lang=lang)
    if not native_clean:
        return ""

    out_tokens: list[str] = []
    for tok in native_clean.split(" "):
        if _has_latin_letters(tok):
            out_tokens.append(normalize_romanized_token(tok))
        else:
            out_tokens.append(tok)
    return " ".join(out_tokens)
