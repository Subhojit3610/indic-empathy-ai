"""Unit tests for text normalization, cache keys, language/script detection, and negation."""

import unicodedata

import numpy as np

from app.text_utils import (
    NEGATION_TOKENS,
    clean_for_training,
    detect_language_and_script,
    detect_script,
    exact_cache_key,
    extract_negation_tokens,
    l2_normalize,
    normalize_for_cache_key,
    normalize_text,
    semantic_bucket_key,
    tokenize_words,
)


def test_normalize_and_cache_key_stability() -> None:
    a = "  Yaar   aaj  bahut   stress hai! "
    b = "yaar aaj bahut stress hai!"
    assert normalize_text(a) == "Yaar aaj bahut stress hai!"
    assert normalize_for_cache_key(a) == b
    assert exact_cache_key(a) == exact_cache_key(b)
    assert exact_cache_key(a).startswith("exact:v1:")
    assert exact_cache_key(a, language="hi-en", script="Romanized-Indic") != exact_cache_key(
        a, language="en", script="Latin/English"
    )


def test_clean_for_training_preserves_scripts_and_strips_boilerplate() -> None:
    raw = "RT @user123: आज का दिन बहुत अच्छा रहा 😊 https://example.com/post"
    cleaned = clean_for_training(raw)
    assert cleaned == "आज का दिन बहुत अच्छा रहा 😊"
    assert "@user123" not in cleaned
    assert "https://" not in cleaned


def test_detect_script_and_language_indic_and_codemixed() -> None:
    assert detect_script("आज मेरा दिन बहुत खराब गया") == "Devanagari"
    assert detect_script("இன்று எனக்கு மிகவும் மகிழ்ச்சியான நாள்") == "Tamil"
    assert detect_script("আজকের দিনটা অসাধারণ ছিল") == "Bengali"
    assert detect_script("నాకు ఈ రోజు చాలా సంతోషంగా ఉంది") == "Telugu"
    assert detect_script("ನನಗೆ ತುಂಬಾ ಖುಷಿಯಾಗಿದೆ") == "Kannada"
    assert detect_script("ഇന്ന് എനിക്ക് വളരെ സന്തോഷമുള്ള ദിവസമാണ്") == "Malayalam"
    assert detect_script("આજે મારો દિવસ બહુ સરસ ગયો") == "Gujarati"
    assert detect_script("ਅੱਜ ਮੇਰਾ ਦਿਨ ਬਹੁਤ ਵਧੀਆ ਸੀ") == "Gurmukhi"
    assert detect_script("آج میرا دن بہت اچھا گزرا") == "Urdu/Arabic"
    assert detect_script("Yaar aaj office mein bahut stress ho gaya") == "Romanized-Indic"
    assert detect_script("Machan semma happy da exam clear panniten!") == "Romanized-Indic"
    assert detect_script("Hi, I had a super productive and happy day!") == "Latin/English"

    assert detect_language_and_script("आज मेरा दिन अच्छा है") == ("hi", "Devanagari")
    assert detect_language_and_script("Yaar aaj kaam accha laga") == ("hi-en", "Romanized-Indic")
    assert detect_language_and_script("Machan semma happy da") == ("ta-en", "Romanized-Indic")
    assert detect_language_and_script("I had a really productive day") == ("en", "Latin/English")
    assert semantic_bucket_key("hi-en", "Romanized-Indic") == "hi-en:romanized-indic"


def test_tokenize_words_and_extract_negation_tokens() -> None:
    assert tokenize_words("aaj office mein kaam!") == ["aaj", "office", "mein", "kaam"]
    assert tokenize_words("आज दिन अच्छा है।") == ["आज", "दिन", "अच्छा", "है"]
    assert extract_negation_tokens("aaj office mein kaam accha nahi laga!") == frozenset({"nahi"})
    assert extract_negation_tokens("I am NOT happy, mat karo, illa kaadu") == frozenset(
        {"not", "mat", "illa", "kaadu"}
    )
    expected_negs = frozenset(
        {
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
        }
    )
    assert expected_negs == NEGATION_TOKENS
    assert extract_negation_tokens(unicodedata.normalize("NFD", "काम अच्छा नहीं है")) == frozenset(
        {"नहीं"}
    )
    assert extract_negation_tokens("ভালো লাগে না, টাকা নেই") == frozenset({"না", "নেই"})
    assert extract_negation_tokens("நல்லா இல்லை, வேண்டாம்") == frozenset({"இல்லை", "வேண்டாம்"})
    assert extract_negation_tokens("బాగా లేదు, నాకు వద్దు") == frozenset({"లేదు", "వద్దు"})
    assert extract_negation_tokens("मला हे आवडले नाही") == frozenset({"नाही"})


def test_l2_normalize_1d_2d_and_zero() -> None:
    v1 = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
    assert np.allclose(v1, np.array([0.6, 0.8], dtype=np.float32))
    assert np.isclose(np.linalg.norm(v1), 1.0)

    v_zero = l2_normalize(np.zeros(4, dtype=np.float32))
    assert np.allclose(v_zero, np.zeros(4, dtype=np.float32))

    v2 = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert np.allclose(v2[0], np.array([0.6, 0.8], dtype=np.float32))
    assert np.allclose(v2[1], np.array([0.0, 0.0], dtype=np.float32))
