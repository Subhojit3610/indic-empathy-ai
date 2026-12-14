"""Unit and API tests for Phase 2 CTranslate2 IndicXlit transliteration & /chat enforcement."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.text_utils import l2_normalize
from app.transliteration import (
    IndicTransliterator,
    normalize_roman_word,
    rescore_candidates,
    resolve_language_for_pair,
)
from app.transliteration.engine import _split_spans_for_script
from tests.conftest import FakeAsyncRedis

REAL_EN2IN_DIR = Path("artifacts/xlit_en2indic_ct2")
REAL_IN2EN_DIR = Path("artifacts/xlit_indic2en_ct2")
REAL_XLIT_META = Path("artifacts/xlit_metadata.json")
HAS_REAL_XLIT = (REAL_EN2IN_DIR / "model.bin").exists() and (REAL_IN2EN_DIR / "model.bin").exists()


def test_resolve_language_for_pair_validation() -> None:
    assert resolve_language_for_pair("Latin", "Bengali") == "bn"
    assert resolve_language_for_pair("Latin", "Tamil") == "ta"
    assert resolve_language_for_pair("Latin", "Telugu") == "te"
    assert resolve_language_for_pair("Latin", "Devanagari") == "hi"
    assert resolve_language_for_pair("Latin", "Devanagari", "mr") == "mr"
    assert resolve_language_for_pair("Latin", "Latin") == "hi"

    with pytest.raises(ValueError, match="Roman"):
        resolve_language_for_pair("Devanagari", "Bengali")

    with pytest.raises(ValueError, match="uses script"):
        resolve_language_for_pair("Latin", "Bengali", "hi")


def test_span_splitting_preserves_urls_punctuation_and_digits() -> None:
    text = "See https://example.com/test?a=1 — namaste 123 😊!"
    spans = _split_spans_for_script(text, "Latin")
    rebuilt = "".join(tok for tok, _ in spans)
    assert rebuilt == text
    words = [tok for tok, is_word in spans if is_word]
    assert words == ["See", "namaste"]

    deva_text = "नमस्ते! https://example.com 42 भारत।"
    deva_spans = _split_spans_for_script(deva_text, "Devanagari")
    assert "".join(tok for tok, _ in deva_spans) == deva_text
    assert [tok for tok, is_word in deva_spans if is_word] == ["नमस्ते", "भारत"]


def test_unloaded_transliterator_fails_gracefully(tmp_path: Path) -> None:
    xlit = IndicTransliterator(
        en2indic_dir=tmp_path / "missing1",
        indic2en_dir=tmp_path / "missing2",
        metadata_path=tmp_path / "missing.json",
    )
    assert xlit.is_loaded is False

    noop = xlit.transliterate("namaste", source_script="Latin", target_script="Latin")
    assert noop.provider == "noop"
    assert noop.text == "namaste"
    assert noop.words_transliterated == 0

    with pytest.raises(RuntimeError, match="not loaded"):
        xlit.transliterate("namaste", source_script="Latin", target_script="Devanagari")


@pytest.mark.skipif(not HAS_REAL_XLIT, reason="Converted CT2 artifacts not present")
def test_real_ct2_transliteration_all_languages_and_span_preservation() -> None:
    xlit = IndicTransliterator(
        en2indic_dir=REAL_EN2IN_DIR,
        indic2en_dir=REAL_IN2EN_DIR,
        metadata_path=REAL_XLIT_META,
    )
    assert xlit.is_loaded is True

    # Roman -> Native
    hi_res = xlit.transliterate(
        "namaste bharat! https://example.com 2026 😊",
        source_script="Latin",
        target_script="Devanagari",
        language="hi",
    )
    assert hi_res.provider == "indicxlit_ct2"
    assert "नमस्ते भारत!" in hi_res.text
    assert "https://example.com 2026 😊" in hi_res.text
    assert hi_res.words_transliterated == 2

    assert (
        xlit.transliterate(
            "aaj", source_script="Latin", target_script="Bengali", language="bn"
        ).text
        == "আজ"
    )
    assert (
        xlit.transliterate(
            "indru", source_script="Latin", target_script="Tamil", language="ta"
        ).text
        == "இன்று"
    )
    assert (
        xlit.transliterate(
            "telugu", source_script="Latin", target_script="Telugu", language="te"
        ).text
        == "తెలుగు"
    )
    assert (
        xlit.transliterate(
            "maharashtra", source_script="Latin", target_script="Devanagari", language="mr"
        ).text
        == "महाराष्ट्र"
    )

    # Native -> Roman
    rev = xlit.transliterate(
        "नमस्ते! आज का दिन 😊",
        source_script="Devanagari",
        target_script="Latin",
        language="hi",
    )
    assert rev.provider == "indicxlit_ct2"
    assert "namaste!" in rev.text.lower()
    assert "😊" in rev.text
    assert rev.words_transliterated == 4


@pytest.mark.skipif(not HAS_REAL_XLIT, reason="Converted CT2 artifacts not present")
@respx.mock
def test_post_transliterate_and_chat_script_enforcement(
    test_onnx_artifacts: tuple[Path, Path],
) -> None:
    onnx_path, meta_path = test_onnx_artifacts
    cfg = Settings(
        _env_file=None,
        gemini_api_key="test-gemini-key",
        model_path=str(onnx_path),
        model_metadata_path=str(meta_path),
        admin_username="admin",
        admin_password="secret-password",
    )
    pos_vec_1 = l2_normalize([0.8, 0.6] + [0.0] * 766).tolist()
    pos_vec_2 = l2_normalize([0.8, 0.0, 0.6] + [0.0] * 765).tolist()
    pos_vec_3 = l2_normalize([0.8, -0.6] + [0.0] * 766).tolist()
    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"
    ).mock(
        side_effect=[
            httpx.Response(200, json={"embedding": {"values": pos_vec_1}}),
            httpx.Response(200, json={"embedding": {"values": pos_vec_2}}),
            httpx.Response(200, json={"embedding": {"values": pos_vec_3}}),
        ]
    )

    # Intentionally alternate LLM script:
    # Call 1: returns Devanagari for Romanized Hinglish user input -> triggers indic2en!
    # Call 2: returns Romanized Latin for Devanagari user input -> triggers en2indic!
    # Call 3: returns matching Latin for Romanized user input -> no transliteration needed!
    llm_route = respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemma-4-26b-a4b-it:generateContent"
    ).mock(
        side_effect=[
            httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "नमस्ते दोस्त!"}]}}]},
            ),
            httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "namaste bharat"}]}}]},
            ),
            httpx.Response(
                200,
                json={
                    "candidates": [
                        {"content": {"parts": [{"text": "Wah bahut badhiya lag raha hai!"}]}}
                    ]
                },
            ),
        ]
    )

    app = create_app(cfg, redis_client=FakeAsyncRedis())
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["transliterator_loaded"] is True
        assert health["transliterator_version"] == "indicxlit-v1.0-ct2-int8+lexrescore"
        assert health["rescore"] is True
        assert health["lexicon_languages_loaded"] == []

        # 1. Direct POST /transliterate 200 and 422 checks
        r_xlit = client.post(
            "/transliterate",
            json={
                "text": "namaste bharat",
                "source_script": "Latin",
                "target_script": "Devanagari",
                "language": "hi",
            },
        )
        assert r_xlit.status_code == 200
        assert r_xlit.json()["text"] == "नमस्ते भारत"
        assert r_xlit.json()["provider"] == "indicxlit_ct2"

        r_bad = client.post(
            "/transliterate",
            json={
                "text": "नमस्ते",
                "source_script": "Devanagari",
                "target_script": "Bengali",
            },
        )
        assert r_bad.status_code == 422

        # 2. /chat mismatched Devanagari reply on Romanized input -> enforced to Latin
        c1 = client.post("/chat", json={"text": "yaar aaj office mein bahut maza aaya"})
        assert c1.status_code == 200
        b1 = c1.json()
        assert b1["transliteration_applied"] is True
        assert b1["latency_ms"]["transliteration_ms"] > 0.0
        assert "namaste" in b1["reply"].lower()

        # 3. /chat mismatched Romanized reply on Devanagari input -> enforced to Devanagari
        c2 = client.post("/chat", json={"text": "आज काम बहुत अच्छा रहा और मन खुश है"})
        assert c2.status_code == 200
        b2 = c2.json()
        assert b2["transliteration_applied"] is True
        assert "नमस्ते भारत" in b2["reply"]

        # 4. /chat already-matched script -> no transliteration
        c3 = client.post("/chat", json={"text": "aaj ka din sabse badhiya tha dost"})
        assert c3.status_code == 200
        b3 = c3.json()
        assert b3["transliteration_applied"] is False
        assert b3["latency_ms"]["transliteration_ms"] == 0.0
        assert llm_route.call_count == 3

        # 5. /admin exposes Transliteration Playground while GET / stays untouched
        client.post(
            "/admin/login",
            data={"username": "admin", "password": "secret-password"},
            follow_redirects=False,
        )
        admin_html = client.get("/admin").text
        assert "Transliteration Playground (POST /transliterate)" in admin_html

        public_html = client.get("/").text
        assert "/admin" not in public_html
        assert "/transliterate" not in public_html


@respx.mock
def test_transliterate_gemini_fallback_and_503_when_unloaded(
    test_onnx_artifacts: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    onnx_path, meta_path = test_onnx_artifacts

    # Case A: unloaded CT2 + valid Gemini key -> provider="gemini_fallback"
    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemma-4-26b-a4b-it:generateContent"
    ).mock(
        return_value=httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "नमस्ते"}]}}]},
        )
    )
    cfg_fallback = Settings(
        _env_file=None,
        gemini_api_key="test-gemini-key",
        model_path=str(onnx_path),
        model_metadata_path=str(meta_path),
        xlit_en2indic_dir=str(tmp_path / "missing1"),
        xlit_indic2en_dir=str(tmp_path / "missing2"),
        xlit_metadata_path=str(tmp_path / "missing.json"),
    )
    with TestClient(create_app(cfg_fallback, redis_client=FakeAsyncRedis())) as client:
        r = client.post(
            "/transliterate",
            json={
                "text": "namaste",
                "source_script": "Latin",
                "target_script": "Devanagari",
                "language": "hi",
            },
        )
        assert r.status_code == 200
        assert r.json()["provider"] == "gemini_fallback"
        assert r.json()["text"] == "नमस्ते"

    # Case B: unloaded CT2 + no Gemini key -> HTTP 503
    cfg_no_key = Settings(
        _env_file=None,
        gemini_api_key="",
        model_path=str(onnx_path),
        model_metadata_path=str(meta_path),
        xlit_enabled=False,
    )
    with TestClient(create_app(cfg_no_key, redis_client=FakeAsyncRedis())) as client:
        r_503 = client.post(
            "/transliterate",
            json={
                "text": "namaste",
                "source_script": "Latin",
                "target_script": "Devanagari",
                "language": "hi",
            },
        )
        assert r_503.status_code == 503


def test_normalize_roman_word_collapses_repeats() -> None:
    assert normalize_roman_word("Acchaaaa") == "acchaa"
    assert normalize_roman_word("nahiiii") == "nahii"
    assert normalize_roman_word("Bhaarat") == "bhaarat"
    assert normalize_roman_word("ooohhh") == "oohh"


def test_rescore_candidates_behavior() -> None:
    # Lexicon word beats higher-scored non-lexicon candidate
    assert (
        rescore_candidates(
            ["नहि", "नहीं"],
            [-0.1, -0.2],
            {"नहीं": 1e-3},
            alpha=0.9,
        )
        == "नहीं"
    )
    # High-frequency lexicon word overcomes small model score deficit
    assert (
        rescore_candidates(
            ["नाही", "नहीं"],
            [-0.19, -0.21],
            {"नाही": 1e-6, "नहीं": 5e-3},
            alpha=0.9,
        )
        == "नहीं"
    )
    # No lexicon hits (or lexicon=None) -> unchanged model top-1
    assert rescore_candidates(["क", "ख"], [-0.1, -0.2], {"ग": 1e-2}, alpha=0.9) == "क"
    assert rescore_candidates(["क", "ख"], [-0.1, -0.2], None, alpha=0.9) == "क"
    # Exact tie breaks by original model order
    assert (
        rescore_candidates(
            ["पहरा", "दूसरा"],
            [-0.2, -0.2],
            {"पहरा": 1e-3, "दूसरा": 1e-3},
            alpha=0.9,
        )
        == "पहरा"
    )
    # alpha=1.0 reproduces model ranking among lexicon words
    assert (
        rescore_candidates(
            ["नाही", "नहीं"],
            [-0.1, -0.5],
            {"नाही": 1e-6, "नहीं": 5e-2},
            alpha=1.0,
        )
        == "नाही"
    )


@pytest.mark.skipif(not HAS_REAL_XLIT, reason="Converted CT2 artifacts not present")
def test_overrides_and_missing_lexicon_fallback(tmp_path: Path) -> None:
    xlit = IndicTransliterator(
        en2indic_dir=REAL_EN2IN_DIR,
        indic2en_dir=REAL_IN2EN_DIR,
        metadata_path=REAL_XLIT_META,
        beam_size=8,
    )
    out = xlit.transliterate(
        "acha main theek hoon",
        source_script="Latin",
        target_script="Devanagari",
        language="hi",
    )
    assert "अच्छा" in out.text
    assert "मैं" in out.text
    assert "ठीक" in out.text

    # Repeated-letter normalization hits override too (acchaaaa -> acchaa -> अच्छा)
    out_norm = xlit.transliterate(
        "acchaaaa",
        source_script="Latin",
        target_script="Devanagari",
        language="hi",
    )
    assert out_norm.text == "अच्छा"

    # Real model rescoring (no overrides): nahi -> नहीं with beam 8 + Hindi lexicon
    if Path("artifacts/xlit_lexicon/hi.tsv.gz").exists():
        res_nahi = xlit.transliterate(
            "nahi",
            source_script="Latin",
            target_script="Devanagari",
            language="hi",
            use_overrides=False,
        )
        assert res_nahi.text == "नहीं"

    # Missing lexicon dir falls back cleanly to exact same output as rescore=False
    xlit_missing = IndicTransliterator(
        en2indic_dir=REAL_EN2IN_DIR,
        indic2en_dir=REAL_IN2EN_DIR,
        metadata_path=REAL_XLIT_META,
        rescore=True,
        lexicon_dir=tmp_path / "no_lexicons",
        overrides_enabled=False,
    )
    xlit_no_rescore = IndicTransliterator(
        en2indic_dir=REAL_EN2IN_DIR,
        indic2en_dir=REAL_IN2EN_DIR,
        metadata_path=REAL_XLIT_META,
        rescore=False,
        overrides_enabled=False,
    )
    probe = "zindagi pareshan"
    assert (
        xlit_missing.transliterate(
            probe, source_script="Latin", target_script="Devanagari", language="hi"
        ).text
        == xlit_no_rescore.transliterate(
            probe, source_script="Latin", target_script="Devanagari", language="hi"
        ).text
    )
    assert xlit_missing.lexicon_languages_loaded == []
