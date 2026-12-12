"""Stage A unit tests for app.language.script.detect_script."""

from __future__ import annotations

from app.language import TokenScript, detect_script


def test_pure_devanagari_hindi() -> None:
    res = detect_script("आज मेरा मन बहुत खुश है")
    assert res.dominant_script == "Devanagari"
    assert res.is_mixed is False
    assert res.scripts_present == frozenset({"Devanagari"})
    assert [t.script for t in res.tokens] == ["Devanagari"] * 6


def test_pure_devanagari_marathi() -> None:
    res = detect_script("आज मला खूप आनंद झाला आहे")
    assert res.dominant_script == "Devanagari"
    assert res.is_mixed is False
    assert len(res.tokens) == 6
    assert all(t.script == "Devanagari" for t in res.tokens)


def test_pure_bengali() -> None:
    res = detect_script("আজকের দিনটা অনেক ভালো কেটেছে")
    assert res.dominant_script == "Bengali"
    assert res.is_mixed is False
    assert res.scripts_present == frozenset({"Bengali"})
    assert [t.token for t in res.tokens] == ["আজকের", "দিনটা", "অনেক", "ভালো", "কেটেছে"]


def test_pure_tamil() -> None:
    res = detect_script("இன்று எனக்கு மிகவும் மகிழ்ச்சியாக இருக்கிறது")
    assert res.dominant_script == "Tamil"
    assert res.is_mixed is False
    assert res.scripts_present == frozenset({"Tamil"})
    assert all(t.script == "Tamil" for t in res.tokens)


def test_pure_telugu() -> None:
    res = detect_script("ఈ రోజు నాకు చాలా ఆనందంగా ఉంది")
    assert res.dominant_script == "Telugu"
    assert res.is_mixed is False
    assert res.scripts_present == frozenset({"Telugu"})
    assert len(res.tokens) == 6


def test_pure_latin_hinglish() -> None:
    res = detect_script("Yaar aaj dil bahut khush hai")
    assert res.dominant_script == "Latin"
    assert res.is_mixed is False
    assert res.scripts_present == frozenset({"Latin"})
    assert all(t.script == "Latin" for t in res.tokens)


def test_mixed_hinglish_exact_phrase() -> None:
    res = detect_script("mujhe यह बहुत accha laga")
    assert res.is_mixed is True
    assert res.dominant_script == "Latin"
    assert res.scripts_present == frozenset({"Latin", "Devanagari"})
    assert res.tokens == (
        TokenScript("mujhe", "Latin"),
        TokenScript("यह", "Devanagari"),
        TokenScript("बहुत", "Devanagari"),
        TokenScript("accha", "Latin"),
        TokenScript("laga", "Latin"),
    )


def test_mixed_bengali_and_latin() -> None:
    res = detect_script("aj office ta খুব bhalo laglo")
    assert res.is_mixed is True
    assert res.dominant_script == "Latin"
    assert res.scripts_present == frozenset({"Latin", "Bengali"})
    assert res.tokens[3] == TokenScript("খুব", "Bengali")


def test_mixed_tamil_and_latin() -> None:
    res = detect_script("Today எனக்கு மிகவும் happy day")
    assert res.is_mixed is True
    assert res.dominant_script == "Latin"
    assert [t.script for t in res.tokens] == ["Latin", "Tamil", "Tamil", "Latin", "Latin"]


def test_mixed_telugu_and_latin() -> None:
    res = detect_script("Office లో చాలా tension గా ఉంది")
    assert res.is_mixed is True
    assert res.scripts_present == frozenset({"Latin", "Telugu"})
    assert res.tokens[0] == TokenScript("Office", "Latin")
    assert res.tokens[3] == TokenScript("tension", "Latin")


def test_mixed_two_native_indic_scripts() -> None:
    res = detect_script("नमस्ते বন্ধু")
    assert res.is_mixed is True
    assert res.scripts_present == frozenset({"Devanagari", "Bengali"})
    assert res.tokens == (
        TokenScript("नमस्ते", "Devanagari"),
        TokenScript("বন্ধু", "Bengali"),
    )


def test_ascii_digits_and_punctuation_ignored() -> None:
    latin_res = detect_script("hello 2026! 100%...")
    assert latin_res.dominant_script == "Latin"
    assert latin_res.is_mixed is False
    assert latin_res.tokens == (TokenScript("hello", "Latin"),)

    hi_res = detect_script("आज 2026 में 100% बढ़िया!!।")
    assert hi_res.dominant_script == "Devanagari"
    assert hi_res.is_mixed is False
    assert [t.token for t in hi_res.tokens] == ["आज", "में", "बढ़िया"]


def test_native_indic_digits_and_danda_ignored() -> None:
    res = detect_script("आज २०२६ साल आहे॥")
    assert res.dominant_script == "Devanagari"
    assert res.is_mixed is False
    assert res.scripts_present == frozenset({"Devanagari"})
    assert [t.token for t in res.tokens] == ["आज", "साल", "आहे"]


def test_zwj_and_zwnj_preserve_conjunct_tokens_and_single_script() -> None:
    dev = detect_script("क्\u200dष र\u200d्य")
    assert dev.dominant_script == "Devanagari"
    assert dev.is_mixed is False
    assert dev.scripts_present == frozenset({"Devanagari"})
    assert [t.token for t in dev.tokens] == ["क्\u200dष", "र\u200d्य"]

    ben = detect_script("র\u200d্যা মন\u200cটা")
    assert ben.dominant_script == "Bengali"
    assert ben.is_mixed is False
    assert len(ben.tokens) == 2


def test_zwsp_and_bom_ignored_without_other() -> None:
    res = detect_script("\ufeffआज\u200bबहुत\u200bअच्छा")
    assert res.dominant_script == "Devanagari"
    assert res.is_mixed is False
    assert "Other" not in res.scripts_present
    assert [t.token for t in res.tokens] == ["आज", "बहुत", "अच्छा"]


def test_nfkc_normalization_fullwidth_and_accented_latin() -> None:
    fullwidth = detect_script("\uff28\uff45\uff4c\uff4c\uff4f \uff57\uff4f\uff52\uff4c\uff44")
    assert fullwidth.dominant_script == "Latin"
    assert fullwidth.is_mixed is False
    assert fullwidth.tokens == (
        TokenScript("Hello", "Latin"),
        TokenScript("world", "Latin"),
    )

    decomposed = detect_script("cafe\u0301 re\u0301sume\u0301")
    assert decomposed.dominant_script == "Latin"
    assert decomposed.is_mixed is False
    assert [t.token for t in decomposed.tokens] == ["café", "résumé"]


def test_unsupported_scripts_and_emojis() -> None:
    kannada = detect_script("ಕನ್ನಡ")
    assert kannada.dominant_script == "Other"
    assert kannada.is_mixed is False
    assert kannada.scripts_present == frozenset({"Other"})

    mixed_other = detect_script("hello ಕನ್ನಡ")
    assert mixed_other.is_mixed is True
    assert mixed_other.scripts_present == frozenset({"Latin", "Other"})

    emoji_hi = detect_script("शुक्रिया 🙏✨")
    assert emoji_hi.dominant_script == "Devanagari"
    assert emoji_hi.is_mixed is False
    assert emoji_hi.tokens == (TokenScript("शुक्रिया", "Devanagari"),)


def test_empty_whitespace_digits_and_intratoken_codemix() -> None:
    for raw in ("", "   \n\t ", "12345 67890 !@#"):
        empty_res = detect_script(raw)
        assert empty_res.dominant_script == "Other"
        assert empty_res.is_mixed is False
        assert empty_res.tokens == ()
        assert empty_res.scripts_present == frozenset()

    intratoken = detect_script("veryअच्छा")
    assert intratoken.is_mixed is True
    assert intratoken.scripts_present == frozenset({"Latin", "Devanagari"})
    assert intratoken.tokens == (TokenScript("veryअच्छा", "Devanagari"),)
