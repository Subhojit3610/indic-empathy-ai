"""Unit and integration tests for Phase 3 local ONNX encoder, namespace cache, and /chat."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import respx
from fastapi.testclient import TestClient
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.linear_model import LogisticRegression

from app.cache import SemanticCache
from app.config import Settings
from app.local_embeddings import LocalOnnxEmbedder
from app.main import create_app
from app.text_utils import l2_normalize
from tests.conftest import FakeAsyncRedis

ENCODER_MODEL = Path("artifacts/encoder/model_int8.onnx")
ENCODER_TOKENIZER = Path("artifacts/encoder/tokenizer.json")
LOCAL_CLF_MODEL = Path("artifacts/sentiment_classifier_local.onnx")
LOCAL_CLF_META = Path("artifacts/local_model_metadata.json")
HAS_LOCAL_ENCODER = ENCODER_MODEL.exists() and ENCODER_TOKENIZER.exists()
HAS_LOCAL_CLF = LOCAL_CLF_MODEL.exists() and LOCAL_CLF_META.exists()


def test_local_embedder_unloaded_fails_gracefully(tmp_path: Path) -> None:
    embedder = LocalOnnxEmbedder(
        model_path=tmp_path / "missing.onnx",
        tokenizer_path=tmp_path / "missing_tok.json",
    )
    assert embedder.is_loaded is False
    with pytest.raises(RuntimeError, match="not loaded"):
        embedder.embed_sync("hello")


def _make_384_onnx_classifier(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(11)
    dim = 384
    x = rng.normal(scale=0.3, size=(40, dim)).astype(np.float32)
    y = np.array([0] * 20 + [1] * 20, dtype=int)
    x[:20, 0] -= 1.0
    x[20:, 0] += 1.0
    x = l2_normalize(x)
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, random_state=42)
    clf.fit(x, y)
    onnx_model = convert_sklearn(
        clf,
        initial_types=[("embedding", FloatTensorType([None, dim]))],
        options={type(clf): {"zipmap": False}},
        target_opset=17,
    )
    onnx_path = tmp_path / "local_384.onnx"
    meta_path = tmp_path / "local_384_meta.json"
    onnx_path.write_bytes(onnx_model.SerializeToString())
    meta_path.write_text(
        json.dumps(
            {
                "model_version": "test-local-384",
                "embedding_dim": 384,
                "positive_threshold": 0.5,
            }
        ),
        encoding="utf-8",
    )
    return onnx_path, meta_path


async def test_semantic_cache_namespace_isolates_384_vs_768_vectors() -> None:
    fake_redis = FakeAsyncRedis()
    cache_gem = SemanticCache(redis_client=fake_redis, namespace="", similarity_threshold=0.92)
    cache_e5 = SemanticCache(redis_client=fake_redis, namespace="e5s", similarity_threshold=0.92)
    await cache_gem.initialize()
    await cache_e5.initialize()

    v768 = l2_normalize(np.array([1.0] + [0.0] * 767, dtype=np.float32))
    v384 = l2_normalize(np.array([1.0] + [0.0] * 383, dtype=np.float32))

    await cache_gem.set_entry(
        text="aaj office mein bahut accha laga",
        embedding=v768,
        reply="Gemini reply",
        sentiment="Positive",
        confidence=0.9,
        detected_language="hi",
        detected_script="Latin",
    )
    await cache_e5.set_entry(
        text="aaj office mein kaafi maza aaya",
        embedding=v384,
        reply="E5 reply",
        sentiment="Positive",
        confidence=0.9,
        detected_language="hi",
        detected_script="Latin",
    )

    assert "sem:v2:hi:latin:entries" in fake_redis.hashes
    assert "sem:v2:e5s:hi:latin:entries" in fake_redis.hashes
    hit_e5 = await cache_e5.get_semantic(
        text="aaj office mein badhiya maza aaya",
        embedding=v384,
        sentiment="Positive",
        detected_language="hi",
        detected_script="Latin",
    )
    assert hit_e5 is not None
    assert hit_e5.reply == "E5 reply"


@pytest.mark.skipif(not HAS_LOCAL_ENCODER, reason="Local e5-small ONNX encoder not downloaded")
def test_local_embedder_real_inference_and_cross_lingual_similarity() -> None:
    embedder = LocalOnnxEmbedder(model_path=ENCODER_MODEL, tokenizer_path=ENCODER_TOKENIZER)
    assert embedder.is_loaded is True
    assert embedder.output_dim == 384

    texts = [
        "aaj bahut accha laga",
        "आज बहुत अच्छा लगा",
        "my database server crashed with memory error",
    ]
    batch = embedder.embed_batch(texts, batch_size=2)
    single = embedder.embed_sync(texts[0])
    assert batch.shape == (3, 384)
    assert np.allclose(np.linalg.norm(batch, axis=1), 1.0, atol=1e-4)
    # Dynamic int8 activation quantization across padded batches shifts values slightly (~0.01),
    # so verify high cosine fidelity (> 0.99) between batched and single-item inference.
    assert float(batch[0] @ single) > 0.99
    assert float(batch[0] @ batch[1]) > float(batch[0] @ batch[2])


@pytest.mark.skipif(
    not (HAS_LOCAL_ENCODER and HAS_LOCAL_CLF),
    reason="Local encoder or trained local classifier artifacts not present",
)
@respx.mock
def test_chat_with_local_encoder_makes_zero_gemini_embedding_calls(
    tmp_path: Path,
) -> None:
    # Deliberately do NOT mock Gemini embedContent -> any call fails immediately!
    llm_route = respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemma-4-26b-a4b-it:generateContent"
    ).mock(
        return_value=httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "Wah bahut badhiya yaar!"}]}}]},
        )
    )

    cfg = Settings(
        _env_file=None,
        embedding_backend="local",
        gemini_api_key="test-gemini-key",
        local_encoder_model_path=str(ENCODER_MODEL),
        local_encoder_tokenizer_path=str(ENCODER_TOKENIZER),
        local_model_path=str(LOCAL_CLF_MODEL),
        local_model_metadata_path=str(LOCAL_CLF_META),
        admin_username="admin",
        admin_password="secret-password",
    )
    with TestClient(create_app(cfg, redis_client=FakeAsyncRedis())) as client:
        health = client.get("/health").json()
        assert health["embedding_backend"] == "local"
        assert health["local_encoder_loaded"] is True
        assert health["classifier_loaded"] is True

        res = client.post("/chat", json={"text": "yaar aaj office mein bahut accha laga"})
        assert res.status_code == 200
        body = res.json()
        assert body["sentiment"] in {"Positive", "Negative"}
        assert body["provider"] == "gemini"
        assert body["degraded"] is False
        assert llm_route.call_count == 1

        # Authenticated /admin exposes Encoder badge while GET / stays untouched
        client.post(
            "/admin/login",
            data={"username": "admin", "password": "secret-password"},
            follow_redirects=False,
        )
        assert "hEncoder" in client.get("/admin").text
        assert "hEncoder" not in client.get("/").text
        assert "/admin" not in client.get("/").text

    # Sanity check 384-d synthetic helper works cleanly
    onnx_384, meta_384 = _make_384_onnx_classifier(tmp_path)
    assert onnx_384.exists() and meta_384.exists()
