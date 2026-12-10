"""Text normalization, exact cache hashing, Indic script detection, and vector utils."""

import hashlib
import re
import unicodedata

import numpy as np

_WHITESPACE_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+:?")
_RT_PREFIX_RE = re.compile(r"^\s*RT\s*:?\s*", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-zA-Z]+")
_PUNCT_STRIP_CHARS = ".,!?;:\"'()[]{}।॥-–—"

_RAW_NEGATION_TOKENS: tuple[str, ...] = (
    "nahi",
    "nai",
    "na",
    "mat",
    "not",
    "illa",
    "kaadu",
    "nahin",
    "नहीं",
    "नही",
    "ना",
    "मत",
    "नाही",
    "না",
    "নেই",
    "இல்லை",
    "வேண்டாம்",
    "లేదు",
    "వద్దు",
)

NEGATION_TOKENS: frozenset[str] = frozenset(
    unicodedata.normalize("NFKC", tok).casefold() for tok in _RAW_NEGATION_TOKENS
)

_SCRIPT_TO_LANG: dict[str, str] = {
    "Devanagari": "hi",
    "Bengali": "bn",
    "Gurmukhi": "pa",
    "Gujarati": "gu",
    "Odia": "or",
    "Tamil": "ta",
    "Telugu": "te",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Urdu/Arabic": "ur",
}

_TANGLISH_TOKENS: frozenset[str] = frozenset(
    {
        "machan",
        "macha",
        "da",
        "semma",
        "sema",
        "panniten",
        "panna",
        "iruku",
        "irukku",
        "enna",
        "romba",
        "nalladhu",
        "vanakkam",
        "nanba",
        "seri",
        "illa",
        "aama",
        "sollu",
        "thambi",
        "akka",
        "anna",
    }
)

# Unicode blocks for major Indic & Urdu scripts
_INDIC_BLOCKS: tuple[tuple[str, int, int], ...] = (
    ("Devanagari", 0x0900, 0x097F),
    ("Bengali", 0x0980, 0x09FF),
    ("Gurmukhi", 0x0A00, 0x0A7F),
    ("Gujarati", 0x0A80, 0x0AFF),
    ("Odia", 0x0B00, 0x0B7F),
    ("Tamil", 0x0B80, 0x0BFF),
    ("Telugu", 0x0C00, 0x0C7F),
    ("Kannada", 0x0C80, 0x0CFF),
    ("Malayalam", 0x0D00, 0x0D7F),
    ("Urdu/Arabic", 0x0600, 0x06FF),
)

# High-signal Romanized Hinglish / Tanglish / Bengali / Indic tokens
# (Excludes ambiguous English words like "hi" or "super".)
_ROMANIZED_INDIC_TOKENS: frozenset[str] = frozenset(
    {
        "yaar",
        "bhai",
        "bahut",
        "bohot",
        "nahi",
        "nhi",
        "hai",
        "hain",
        "mera",
        "meri",
        "mere",
        "aaj",
        "kal",
        "kya",
        "accha",
        "achha",
        "badiya",
        "badhiya",
        "dil",
        "khush",
        "thak",
        "gaya",
        "gayi",
        "kar",
        "raha",
        "rahi",
        "hona",
        "hoon",
        "hu",
        "mein",
        "kuch",
        "theek",
        "thik",
        "chal",
        "kharab",
        "mast",
        "dost",
        "pyaar",
        "maza",
        "shukriya",
        "dhanyawad",
        "toh",
        "lekin",
        "aur",
        "abhi",
        "chahiye",
        "machan",
        "macha",
        "da",
        "semma",
        "sema",
        "panniten",
        "panna",
        "iruku",
        "irukku",
        "enna",
        "romba",
        "nalladhu",
        "vanakkam",
        "nanba",
        "seri",
        "illa",
        "aama",
        "sollu",
        "thambi",
        "akka",
        "anna",
        "bhalo",
        "kemon",
        "khub",
        "chhilo",
        "korbo",
    }
)


def normalize_text(text: str) -> str:
    """Apply NFKC Unicode normalization and collapse whitespace."""
    normalized = unicodedata.normalize("NFKC", text)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def normalize_for_cache_key(text: str) -> str:
    """Canonical lowercase form used for exact cache keys and exact deduplication."""
    return normalize_text(text).casefold()


def semantic_bucket_key(language: str, script: str) -> str:
    """Return a Redis-safe bucket identifier for (language, script)."""
    lang = (language or "unknown").strip().lower().replace("/", "-").replace(" ", "-")
    scr = (script or "unknown").strip().lower().replace("/", "-").replace(" ", "-")
    return f"{lang}:{scr}"


def exact_cache_key(
    text: str,
    prefix: str = "exact:v1",
    language: str = "",
    script: str = "",
) -> str:
    """Return deterministic SHA-256 exact cache key (optionally scoped by lang/script)."""
    canonical = normalize_for_cache_key(text)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if language or script:
        return f"{prefix}:{semantic_bucket_key(language, script)}:{digest}"
    return f"{prefix}:{digest}"


def tokenize_words(text: str) -> list[str]:
    """Split normalized text on whitespace and strip punctuation (preserving Indic matras)."""
    tokens: list[str] = []
    for raw in normalize_text(text).split():
        cleaned = raw.strip(_PUNCT_STRIP_CHARS)
        if cleaned:
            tokens.append(cleaned)
    return tokens


def extract_negation_tokens(text: str) -> frozenset[str]:
    """Extract normalized negation tokens present in text."""
    return frozenset(tok.casefold() for tok in tokenize_words(text)) & NEGATION_TOKENS


def clean_for_training(text: str) -> str:
    """Strip social-media boilerplate while preserving Indic scripts, slang, and emojis."""
    cleaned = _RT_PREFIX_RE.sub("", text)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _MENTION_RE.sub(" ", cleaned)
    return normalize_text(cleaned)


def detect_script(text: str) -> str:
    """Detect dominant Indic Unicode block or distinguish Romanized-Indic vs Latin/English."""
    counts: dict[str, int] = {}
    latin_count = 0

    for ch in text:
        code = ord(ch)
        matched = False
        for name, start, end in _INDIC_BLOCKS:
            if start <= code <= end:
                counts[name] = counts.get(name, 0) + 1
                matched = True
                break
        if not matched and ("a" <= ch <= "z" or "A" <= ch <= "Z"):
            latin_count += 1

    if counts:
        dominant_indic, indic_total = max(counts.items(), key=lambda kv: kv[1])
        # Even short code-mixed messages with 2+ native characters should use that native script.
        if indic_total >= 2 or indic_total >= latin_count:
            return dominant_indic

    tokens = {tok.lower() for tok in _WORD_RE.findall(text)}
    if len(tokens & _ROMANIZED_INDIC_TOKENS) >= 1:
        return "Romanized-Indic"

    return "Latin/English"


def detect_language_and_script(text: str) -> tuple[str, str]:
    """Return (language_code, script) using Unicode blocks and Romanized-Indic heuristics."""
    script = detect_script(text)
    if script in _SCRIPT_TO_LANG:
        return _SCRIPT_TO_LANG[script], script
    if script == "Romanized-Indic":
        tokens = {tok.lower() for tok in _WORD_RE.findall(text)}
        if tokens & _TANGLISH_TOKENS:
            return "ta-en", script
        return "hi-en", script
    return "en", script


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Safely L2-normalize a 1D or 2D float32 numpy array."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-12:
            return np.zeros_like(arr, dtype=np.float32)
        return (arr / norm).astype(np.float32)
    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms <= 1e-12, 1.0, norms)
        return (arr / norms).astype(np.float32)
    raise ValueError(f"Expected 1D or 2D array for l2_normalize, got ndim={arr.ndim}")
