"""Unit and API tests for Phase 1 Stage B (LID + /detect) and Stage C (normalization + cache)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from app.cache import SemanticCache
from app.config import Settings
from app.language.lid import LanguageDetector, prompt_script_label
from app.language.normalize import (
    normalize_for_cache,
    normalize_native_text,
    normalize_romanized_token,
)
from app.main import create_app
from app.text_utils import l2_normalize
from scripts.train_lid import export_lid_artifacts
from tests.conftest import FakeAsyncRedis


@pytest.fixture()
def synthetic_lid_artifacts(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Train a tiny deterministic char_wb TF-IDF + LR model and export NumPy artifacts."""
    samples = [
        ("aaj bahut accha laga yaar", "hi"),
        ("mujhe ghar jaana hai abhi", "hi"),
        ("yaar aaj office mein bahut kharab laga", "hi"),
        ("yaar aaj bahut thak gaya", "hi"),
        ("आज काम बहुत अच्छा रहा", "hi"),
        ("मैं आज बहुत खुश हूँ", "hi"),
        ("mala khup anand zala aaj", "mr"),
        ("aaj kamavar khup maza aali re", "mr"),
        ("आज मला कामावर खूप आनंद झाला", "mr"),
        ("मी आज खूप आनंदी आहे", "mr"),
        ("ami khub bhalo achi aaj", "bn"),
        ("aj office ta khub bhalo laglo", "bn"),
        ("naan romba happy irukken da", "ta"),
        ("intha padam semma nalla iruku", "ta"),
        ("nenu chala happy ga unnanu", "te"),
        ("ee roju office chala bagundi", "te"),
        ("today was a wonderful day at work", "en"),
        ("feeling happy and grateful for everything", "en"),
    ] * 4
    texts = [t for t, _ in samples]
    labels = [lbl for _, lbl in samples]

    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(1, 4),
        lowercase=True,
        sublinear_tf=True,
        min_df=1,
        dtype=np.float32,
    )
    x_mat = vec.fit_transform(texts)
    clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=500, random_state=42)
    clf.fit(x_mat, labels)

    model_path, vocab_path = export_lid_artifacts(vec, clf, tmp_path)
    meta_path = tmp_path / "lid_metadata.json"
    meta_path.write_text(json.dumps({"model_version": "test-lid-1.0"}), encoding="utf-8")
    return model_path, vocab_path, meta_path


def test_numpy_char_wb_tfidf_parity_with_sklearn(tmp_path: Path) -> None:
    """Verify NumPy LanguageDetector probabilities match sklearn to atol=1e-5."""
    train_texts = [
        "aaj kaam accha laga",
        "ami bhalo achi",
        "naan nalla iruken",
        "nenu bagunnanu",
        "mala anand zala",
        "good morning friends",
        "आज बहुत अच्छा लगा",
        "आज मला खूप आनंद झाला",
    ] * 3
    train_labels = ["hi", "bn", "ta", "te", "mr", "en", "hi", "mr"] * 3

    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(1, 4),
        lowercase=True,
        sublinear_tf=True,
        min_df=1,
        dtype=np.float32,
    )
    x_mat = vec.fit_transform(train_texts)
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, random_state=42)
    clf.fit(x_mat, train_labels)

    model_path, vocab_path = export_lid_artifacts(vec, clf, tmp_path)
    meta_path = tmp_path / "lid_metadata.json"
    meta_path.write_text(json.dumps({"model_version": "parity-test"}), encoding="utf-8")

    detector = LanguageDetector(
        model_path=model_path, vocab_path=vocab_path, metadata_path=meta_path
    )
    probe_texts = [
        "aaj bahut accha laga!",
        "आज  बहुत   अच्छा लगा",
        "x y z!",  # short tokens < 4 chars in char_wb
        "mujhe यह बहुत accha laga",
        "!!!???",  # no vocab hits -> intercept-only softmax parity
    ]
    sk_probs = clf.predict_proba(vec.transform(probe_texts)).astype(np.float32)
    cls_order = [str(c) for c in clf.classes_]
    for idx, text in enumerate(probe_texts):
        d = detector.predict_proba_dict(text)
        np_row = np.array([d[c] for c in cls_order], dtype=np.float32)
        assert np.allclose(sk_probs[idx], np_row, atol=1e-5), (text, sk_probs[idx], np_row)


def test_language_detector_script_and_lid_routing(
    synthetic_lid_artifacts: tuple[Path, Path, Path],
) -> None:
    model_path, vocab_path, meta_path = synthetic_lid_artifacts
    detector = LanguageDetector(
        model_path=model_path, vocab_path=vocab_path, metadata_path=meta_path
    )
    assert detector.is_loaded is True

    # Native non-Devanagari scripts decide language deterministically
    bn_res = detector.detect("আজকের দিনটা খুব ভালো")
    assert bn_res.script == "Bengali"
    assert bn_res.language == "bn"
    assert bn_res.confidence == 1.0
    assert bn_res.is_code_mixed is False

    ta_res = detector.detect("இன்று எனக்கு மிகவும் மகிழ்ச்சியாக உள்ளது")
    assert ta_res.script == "Tamil"
    assert ta_res.language == "ta"
    assert ta_res.confidence == 1.0

    te_res = detector.detect("ఈ రోజు చాలా బాగుంది")
    assert te_res.script == "Telugu"
    assert te_res.language == "te"
    assert te_res.confidence == 1.0

    # Devanagari restricts candidate space to hi vs mr
    hi_res = detector.detect("आज काम बहुत अच्छा रहा")
    assert hi_res.script == "Devanagari"
    assert hi_res.language == "hi"
    assert 0.5 <= hi_res.confidence <= 1.0

    mr_res = detector.detect("आज मला कामावर खूप आनंद झाला")
    assert mr_res.script == "Devanagari"
    assert mr_res.language == "mr"

    # Mixed Devanagari + Latin
    mixed_res = detector.detect("mujhe यह बहुत accha laga")
    assert mixed_res.is_code_mixed is True
    assert len(mixed_res.tokens) == 5

    # Prompt script mapping keeps Romanized-Indic backward compatibility
    assert prompt_script_label("hi", "Latin") == "Romanized-Indic"
    assert prompt_script_label("en", "Latin") == "Latin/English"
    assert prompt_script_label("hi", "Devanagari") == "Devanagari"


def test_stage_c_normalization_variants_and_native_nfkc() -> None:
    # Repeated 3+ ASCII letters collapsed, valid 2-letter doubles preserved
    assert normalize_romanized_token("bohooooot") == "bahut"
    assert normalize_romanized_token("BHOT") == "bahut"
    assert normalize_romanized_token("nahiiii") == "nahi"
    assert normalize_romanized_token("nahin!") == "nahi!"
    assert normalize_romanized_token("kia?") == "kya?"
    assert normalize_romanized_token("achhaaa") == "accha"
    assert normalize_romanized_token("good") == "good"
    assert normalize_romanized_token("office") == "office"

    # Native NFKC + zero-width space cleanup + mixed script normalization
    assert normalize_native_text("आज\u200b  काम\ufeff अच्छा   है") == "आज काम अच्छा है"
    assert normalize_for_cache("mujhe यह bohooooot achhaaa laga") == "mujhe यह bahut accha laga"


async def test_stage_c_cache_never_shares_accha_laga_vs_accha_nahi_laga() -> None:
    fake_redis = FakeAsyncRedis()
    cache = SemanticCache(
        redis_client=fake_redis,
        similarity_threshold=0.92,
        min_semantic_tokens=4,
    )
    await cache.initialize()

    # Identical / near-identical vector to force worst-case vector collision
    pos_vec = l2_normalize(np.array([1.0] + [0.0] * 767, dtype=np.float32))
    near_vec = l2_normalize(np.array([0.99, 0.05] + [0.0] * 766, dtype=np.float32))

    # 1. Exact key test on 2-word and 3-word "accha laga" vs "accha nahi laga"
    await cache.set_entry(
        text="accha laga",
        embedding=pos_vec,
        reply="Wah accha laga sunke!",
        sentiment="Positive",
        confidence=0.9,
        detected_language="hi",
        detected_script="Latin",
    )
    assert await cache.get_exact("accha nahi laga", "hi", "Latin") is None
    assert await cache.get_exact("accha nai laga", "hi", "Latin") is None
    assert await cache.get_semantic("accha nahi laga", near_vec, "Positive", "hi", "Latin") is None

    # 2. >=4 token semantic collision test: "aaj kaam accha laga" vs "aaj kaam accha nahi laga"
    await cache.set_entry(
        text="aaj kaam accha laga",
        embedding=pos_vec,
        reply="Bahut badhiya raha kaam!",
        sentiment="Positive",
        confidence=0.91,
        detected_language="hi",
        detected_script="Latin",
    )
    assert (
        await cache.get_semantic(
            text="aaj kaam accha nahi laga",
            embedding=near_vec,
            sentiment="Positive",
            detected_language="hi",
            detected_script="Latin",
        )
        is None
    )
    assert (
        await cache.get_semantic(
            text="aaj kaam accha nai laga",
            embedding=near_vec,
            sentiment="Positive",
            detected_language="hi",
            detected_script="Latin",
        )
        is None
    )

    # 3. Variant normalization DOES share exact cache cleanly (bohooooot achhaaa -> bahut accha)
    await cache.set_entry(
        text="bohooooot achhaaa laga yaar",
        embedding=pos_vec,
        reply="Mast!",
        sentiment="Positive",
        confidence=0.95,
        detected_language="hi",
        detected_script="Latin",
    )
    variant_exact = await cache.get_exact("bahut accha laga yaar", "hi", "Latin")
    assert variant_exact is not None
    assert variant_exact.reply == "Mast!"


def test_post_detect_endpoint_and_admin_language_monitor(
    test_onnx_artifacts: tuple[Path, Path],
    synthetic_lid_artifacts: tuple[Path, Path, Path],
) -> None:
    onnx_path, meta_path = test_onnx_artifacts
    lid_model, lid_vocab, lid_meta = synthetic_lid_artifacts
    cfg = Settings(
        _env_file=None,
        gemini_api_key="test-gemini-key",
        model_path=str(onnx_path),
        model_metadata_path=str(meta_path),
        lid_model_path=str(lid_model),
        lid_vocab_path=str(lid_vocab),
        lid_metadata_path=str(lid_meta),
        admin_username="admin",
        admin_password="secret-password",
    )
    app = create_app(cfg, redis_client=FakeAsyncRedis())
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["lid_loaded"] is True
        assert health["lid_version"] == "test-lid-1.0"

        r_mix = client.post("/detect", json={"text": "mujhe यह bohooooot achhaaa laga"})
        assert r_mix.status_code == 200
        body = r_mix.json()
        assert body["script"] in {"Devanagari", "Latin"}
        assert body["language"] in {"hi", "mr", "en", "bn", "ta", "te"}
        assert body["is_code_mixed"] is True
        assert 0.0 <= body["confidence"] <= 1.0
        assert body["normalized_text"] == "mujhe यह bahut accha laga"
        assert len(body["tokens"]) == 5

        r_empty = client.post("/detect", json={"text": "   "})
        assert r_empty.status_code == 422

        # Authenticated /admin exposes Language Layer (/detect) monitor while GET / stays clean
        client.post(
            "/admin/login",
            data={"username": "admin", "password": "secret-password"},
            follow_redirects=False,
        )
        admin_html = client.get("/admin").text
        assert "Language Layer (/detect)" in admin_html
        assert "Run /detect Only" in admin_html

        public_html = client.get("/").text
        assert "/admin" not in public_html
        assert "/detect" not in public_html
