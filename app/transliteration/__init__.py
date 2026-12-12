"""Phase 2 self-hosted IndicXlit transliteration package."""

from app.transliteration.engine import (
    LANG_TO_NATIVE_SCRIPT,
    SCRIPT_TO_DEFAULT_LANG,
    SUPPORTED_XLIT_LANGUAGES,
    SUPPORTED_XLIT_SCRIPTS,
    IndicTransliterator,
    TransliterationResult,
    resolve_language_for_pair,
)

__all__ = [
    "IndicTransliterator",
    "LANG_TO_NATIVE_SCRIPT",
    "SCRIPT_TO_DEFAULT_LANG",
    "SUPPORTED_XLIT_LANGUAGES",
    "SUPPORTED_XLIT_SCRIPTS",
    "TransliterationResult",
    "resolve_language_for_pair",
]
