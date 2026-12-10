"""FastAPI application entrypoint exposing UI, health, and sentiment companion APIs."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse

from app.cache import SemanticCache
from app.classifier import SentimentClassifier
from app.config import Settings, get_settings
from app.embeddings import GeminiEmbeddingClient
from app.llm import EmpatheticLLM
from app.logging_utils import configure_logging, log_event
from app.memory import read_memory_stats
from app.pipeline import CompanionPipeline
from app.schemas import ChatRequest, ChatResponse, HealthResponse

logger = logging.getLogger(__name__)
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def create_app(
    settings: Settings | None = None,
    *,
    pipeline_override: CompanionPipeline | None = None,
    redis_client: Any = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        cfg = settings or get_settings()
        configure_logging(cfg.log_level)

        http_client = httpx.AsyncClient(timeout=cfg.http_timeout_seconds)
        try:
            if pipeline_override is not None:
                pipeline = pipeline_override
                classifier = pipeline.classifier
                cache = pipeline.cache
            else:
                classifier = SentimentClassifier(
                    model_path=cfg.model_path,
                    metadata_path=cfg.model_metadata_path,
                )
                embedder = GeminiEmbeddingClient(
                    client=http_client,
                    api_key=cfg.gemini_api_key,
                    model=cfg.gemini_embedding_model,
                    output_dim=cfg.gemini_embedding_dim,
                    timeout_seconds=cfg.http_timeout_seconds,
                )
                cache = SemanticCache(
                    redis_url=cfg.upstash_redis_rest_url,
                    redis_token=cfg.upstash_redis_rest_token,
                    semantic_mode=cfg.semantic_cache_mode,
                    similarity_threshold=cfg.semantic_similarity_threshold,
                    ttl_seconds=cfg.cache_ttl_seconds,
                    max_semantic_entries=cfg.max_semantic_entries,
                    timeout_seconds=cfg.redis_timeout_seconds,
                    redis_client=redis_client,
                )
                await cache.initialize()
                llm = EmpatheticLLM(
                    client=http_client,
                    gemini_api_key=cfg.gemini_api_key,
                    gemini_model=cfg.gemini_chat_model,
                    groq_api_key=cfg.groq_api_key,
                    groq_model=cfg.groq_model,
                    timeout_seconds=cfg.http_timeout_seconds,
                )
                pipeline = CompanionPipeline(
                    settings=cfg,
                    classifier=classifier,
                    embedder=embedder,
                    cache=cache,
                    llm=llm,
                )

            fastapi_app.state.settings = cfg
            fastapi_app.state.classifier = classifier
            fastapi_app.state.cache = cache
            fastapi_app.state.pipeline = pipeline
            mem_stats = read_memory_stats()
            log_event(logger, logging.INFO, "startup_memory_stats", **mem_stats)
            yield
        finally:
            await http_client.aclose()

    fastapi_app = FastAPI(
        title="Indic Empathy AI",
        description=(
            "Multilingual Indic & Code-Mixed Sentiment Companion with "
            "ONNX Runtime classification and Cross-Lingual Upstash Redis Semantic Caching."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    @fastapi_app.get("/", include_in_schema=False, response_model=None)
    async def serve_ui() -> FileResponse | HTMLResponse:
        if STATIC_INDEX_PATH.exists():
            return FileResponse(STATIC_INDEX_PATH, media_type="text/html")
        return HTMLResponse(
            "<html><body><h1>Indic Empathy AI</h1><p>UI pending build.</p></body></html>"
        )

    @fastapi_app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        cfg: Settings = request.app.state.settings
        classifier: SentimentClassifier = request.app.state.classifier
        cache: SemanticCache = request.app.state.cache
        redis_reachable = await cache.ping()
        mem_stats = read_memory_stats()
        return HealthResponse(
            status="ok" if classifier.is_loaded else "degraded",
            classifier_loaded=classifier.is_loaded,
            model_version=classifier.model_version,
            redis_configured=cache.enabled,
            redis_reachable=redis_reachable,
            gemini_configured=cfg.gemini_configured,
            groq_configured=cfg.groq_configured,
            semantic_cache_mode=cfg.semantic_cache_mode,
            memory_rss_mb=mem_stats["memory_rss_mb"],
            memory_peak_mb=mem_stats["memory_peak_mb"],
            container_memory_mb=mem_stats["container_memory_mb"],
        )

    @fastapi_app.post("/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        pipeline: CompanionPipeline = request.app.state.pipeline
        return await pipeline.handle(payload.text)

    @fastapi_app.post("/predict", response_model=ChatResponse)
    async def predict(payload: ChatRequest, request: Request) -> ChatResponse:
        """Alias for /chat returning sentiment, cache telemetry, and empathetic reply."""
        pipeline: CompanionPipeline = request.app.state.pipeline
        return await pipeline.handle(payload.text)

    return fastapi_app


app = create_app()
