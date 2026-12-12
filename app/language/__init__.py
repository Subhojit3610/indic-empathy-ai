"""Phase 1 Indic & multilingual script detection, LID, and text normalization package."""

from app.language.lid import LanguageDetectionResult, LanguageDetector, prompt_script_label
from app.language.normalize import (
    ROMANIZED_VARIANT_MAP,
    normalize_for_cache,
    normalize_native_text,
    normalize_romanized_token,
)
from app.language.script import (
    ScriptDetectionResult,
    ScriptName,
    TokenScript,
    detect_script,
)

__all__ = [
    "LanguageDetectionResult",
    "LanguageDetector",
    "ROMANIZED_VARIANT_MAP",
    "ScriptDetectionResult",
    "ScriptName",
    "TokenScript",
    "detect_script",
    "normalize_for_cache",
    "normalize_native_text",
    "normalize_romanized_token",
    "prompt_script_label",
]
