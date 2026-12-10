"""Async Google Gemini embedding client using plain httpx (zero heavy SDKs)."""

from __future__ import annotations

import asyncio

import httpx
import numpy as np

from app.text_utils import l2_normalize


class QuotaExceededError(Exception):
    """Raised when the upstream free-tier API returns HTTP 429 or RESOURCE_EXHAUSTED."""


class EmbeddingError(Exception):
    """Raised when an embedding cannot be obtained due to config or upstream errors."""


class GeminiEmbeddingClient:
    """Async REST client for Google Gemini gemini-embedding-001."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: str,
        model: str = "gemini-embedding-001",
        output_dim: int = 768,
        timeout_seconds: float = 12.0,
    ) -> None:
        self._client = client
        self._api_key = api_key.strip()
        self._model = model
        self._output_dim = output_dim
        self._timeout = timeout_seconds

    async def embed(self, text: str) -> np.ndarray:
        """Fetch and L2-normalize a single 768-dim embedding from Gemini REST API."""
        if not self._api_key:
            raise EmbeddingError("GEMINI_API_KEY is not configured")

        url = f"{self.BASE_URL}/models/{self._model}:embedContent"
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "model": f"models/{self._model}",
            "content": {"parts": [{"text": text[:2000]}]},
            "taskType": "SEMANTIC_SIMILARITY",
            "outputDimensionality": self._output_dim,
        }

        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = await self._client.post(
                    url, headers=headers, json=payload, timeout=self._timeout
                )
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                last_err = exc
                if attempt < 2:
                    await asyncio.sleep(0.35 * (2**attempt))
                    continue
                raise EmbeddingError(f"Embedding network error: {exc}") from exc

            if resp.status_code == 200:
                data = resp.json()
                values = data.get("embedding", {}).get("values")
                if not values:
                    raise EmbeddingError("Gemini embedding response missing 'embedding.values'")
                return l2_normalize(np.asarray(values, dtype=np.float32))

            if resp.status_code == 429 or "RESOURCE_EXHAUSTED" in resp.text:
                raise QuotaExceededError("Gemini embedding free-tier quota exceeded (429)")

            if resp.status_code >= 500 and attempt < 2:
                last_err = EmbeddingError(f"Gemini embedding 5xx: {resp.status_code}")
                await asyncio.sleep(0.35 * (2**attempt))
                continue

            raise EmbeddingError(
                f"Gemini embedding request failed ({resp.status_code}): {resp.text[:200]}"
            )

        raise EmbeddingError(f"Embedding failed after retries: {last_err}")
