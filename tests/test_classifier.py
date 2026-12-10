"""Unit tests for ONNX SentimentClassifier and GeminiEmbeddingClient."""

from __future__ import annotations

import time
from pathlib import Path

import httpx
import numpy as np
import pytest
import respx

from app.classifier import SentimentClassifier
from app.embeddings import EmbeddingError, GeminiEmbeddingClient, QuotaExceededError


def test_onnx_classifier_predictions_and_latency(
    test_onnx_artifacts: tuple[Path, Path],
) -> None:
    onnx_path, meta_path = test_onnx_artifacts
    clf = SentimentClassifier(onnx_path, meta_path)
    assert clf.is_loaded is True
    assert clf.model_version == "test-0.1.0"
    assert clf.embedding_dim == 768

    pos_vec = np.zeros(768, dtype=np.float32)
    pos_vec[0] = 5.0  # Unnormalized on purpose to verify internal L2-normalization
    neg_vec = np.zeros(768, dtype=np.float32)
    neg_vec[0] = -5.0

    pos_label, pos_conf = clf.predict(pos_vec)
    neg_label, neg_conf = clf.predict(neg_vec)

    assert pos_label == "Positive"
    assert neg_label == "Negative"
    assert 0.5 <= pos_conf <= 1.0
    assert 0.5 <= neg_conf <= 1.0

    # Verify sub-millisecond / low-ms CPU latency
    start = time.perf_counter()
    for _ in range(50):
        clf.predict(pos_vec)
    avg_ms = ((time.perf_counter() - start) * 1000.0) / 50.0
    assert avg_ms < 5.0


def test_onnx_classifier_rejects_wrong_dimension(
    test_onnx_artifacts: tuple[Path, Path],
) -> None:
    onnx_path, meta_path = test_onnx_artifacts
    clf = SentimentClassifier(onnx_path, meta_path)
    with pytest.raises(ValueError, match="Expected embedding dimension 768"):
        clf.predict(np.zeros(128, dtype=np.float32))


@respx.mock
async def test_gemini_embedding_client_success_and_l2_norm() -> None:
    route = respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"
    ).mock(
        return_value=httpx.Response(
            200,
            json={"embedding": {"values": [3.0, 4.0] + [0.0] * 766}},
        )
    )
    async with httpx.AsyncClient() as client:
        embedder = GeminiEmbeddingClient(client=client, api_key="test-key")
        vec = await embedder.embed("Aaj bahut accha din hai")

    assert route.called
    assert route.calls[0].request.headers["x-goog-api-key"] == "test-key"
    assert vec.shape == (768,)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)
    assert np.isclose(vec[0], 0.6, atol=1e-5)
    assert np.isclose(vec[1], 0.8, atol=1e-5)


@respx.mock
async def test_gemini_embedding_client_429_raises_quota_error() -> None:
    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"
    ).mock(return_value=httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED"}}))

    async with httpx.AsyncClient() as client:
        embedder = GeminiEmbeddingClient(client=client, api_key="test-key")
        with pytest.raises(QuotaExceededError):
            await embedder.embed("hello")


async def test_gemini_embedding_client_missing_key_raises_embedding_error() -> None:
    async with httpx.AsyncClient() as client:
        embedder = GeminiEmbeddingClient(client=client, api_key="")
        with pytest.raises(EmbeddingError, match="GEMINI_API_KEY"):
            await embedder.embed("hello")
