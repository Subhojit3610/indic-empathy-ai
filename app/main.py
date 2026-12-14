"""FastAPI application entrypoint exposing public UI, /admin workbench, health, and chat APIs."""

from __future__ import annotations

import html
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse

from app.auth import (
    ADMIN_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    create_session_token,
    get_signing_key,
    is_https_request,
    verify_credentials,
    verify_session_token,
)
from app.cache import SemanticCache
from app.classifier import SentimentClassifier
from app.config import Settings, get_settings
from app.embeddings import GeminiEmbeddingClient
from app.language.lid import LanguageDetector
from app.llm import EmpatheticLLM
from app.local_embeddings import LocalOnnxEmbedder
from app.logging_utils import configure_logging, log_event
from app.memory import read_memory_stats
from app.pipeline import CompanionPipeline
from app.schemas import (
    ChatRequest,
    ChatResponse,
    DetectRequest,
    DetectResponse,
    HealthResponse,
    TokenScriptItem,
    TransliterateRequest,
    TransliterateResponse,
)
from app.transliteration import IndicTransliterator, resolve_language_for_pair

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_INDEX_PATH = STATIC_DIR / "index.html"
STATIC_ADMIN_LOGIN_PATH = STATIC_DIR / "admin_login.html"
STATIC_ADMIN_PATH = STATIC_DIR / "admin.html"

ADMIN_DISABLED_MESSAGE = "Admin login disabled: set ADMIN_PASSWORD in environment variables"


def _render_admin_login_html(*, error_message: str | None = None, disabled: bool = False) -> str:
    """Render the server-side admin sign-in page with safe error and disabled state."""
    template = STATIC_ADMIN_LOGIN_PATH.read_text(encoding="utf-8")
    alert_html = ""
    if error_message:
        alert_html = (
            f'<div class="alert" role="alert"><span>{html.escape(error_message)}</span></div>'
        )
    rendered = template.replace("__LOGIN_ALERT__", alert_html)
    rendered = rendered.replace("__DISABLED_ATTR__", "disabled" if disabled else "")
    return rendered


def _wants_json_response(request: Request) -> bool:
    accept = request.headers.get("accept", "").lower()
    return "application/json" in accept and "text/html" not in accept


async def _parse_login_payload(request: Request) -> tuple[str, str]:
    """Parse application/json or x-www-form-urlencoded credentials via stdlib only."""
    raw_body = (await request.body()).decode("utf-8", errors="ignore")
    content_type = request.headers.get("content-type", "").lower()
    if "application/json" in content_type:
        try:
            data = json.loads(raw_body) if raw_body.strip() else {}
        except json.JSONDecodeError:
            return "", ""
        if not isinstance(data, dict):
            return "", ""
        return str(data.get("username", "")), str(data.get("password", ""))

    parsed = parse_qs(raw_body, keep_blank_values=True)
    username = parsed.get("username", [""])[0]
    password = parsed.get("password", [""])[0]
    return username, password


def _is_authenticated_admin(request: Request, cfg: Settings) -> bool:
    if not cfg.admin_enabled:
        return False
    token = request.cookies.get(ADMIN_COOKIE_NAME)
    signing_key = get_signing_key(cfg.admin_password, cfg.admin_session_secret)
    return verify_session_token(
        token=token,
        expected_username=cfg.admin_username,
        signing_key=signing_key,
    )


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
                language_detector = pipeline.language_detector
                transliterator = pipeline.transliterator or IndicTransliterator(enabled=False)
                llm = pipeline.llm
                active_backend = (
                    "local" if isinstance(pipeline.embedder, LocalOnnxEmbedder) else "gemini"
                )
                local_encoder_loaded = isinstance(pipeline.embedder, LocalOnnxEmbedder)
            else:
                default_model_path = Settings.model_fields["model_path"].default
                local_clf_ready = (
                    Path(cfg.local_model_path).exists()
                    and Path(cfg.local_model_metadata_path).exists()
                )
                should_try_local = cfg.embedding_backend == "local" or (
                    cfg.embedding_backend == "auto"
                    and cfg.model_path == default_model_path
                    and local_clf_ready
                )
                local_embedder = (
                    LocalOnnxEmbedder(
                        model_path=cfg.local_encoder_model_path,
                        tokenizer_path=cfg.local_encoder_tokenizer_path,
                        intra_threads=cfg.local_encoder_intra_threads,
                    )
                    if should_try_local
                    else None
                )
                local_encoder_loaded = bool(local_embedder is not None and local_embedder.is_loaded)
                use_local = local_encoder_loaded and local_clf_ready and should_try_local

                if use_local and local_embedder is not None:
                    active_backend = "local"
                    embedder: Any = local_embedder
                    classifier = SentimentClassifier(
                        model_path=cfg.local_model_path,
                        metadata_path=cfg.local_model_metadata_path,
                    )
                    cache_namespace = "e5s"
                else:
                    active_backend = "gemini"
                    embedder = GeminiEmbeddingClient(
                        client=http_client,
                        api_key=cfg.gemini_api_key,
                        model=cfg.gemini_embedding_model,
                        output_dim=cfg.gemini_embedding_dim,
                        timeout_seconds=cfg.http_timeout_seconds,
                    )
                    classifier = SentimentClassifier(
                        model_path=cfg.model_path,
                        metadata_path=cfg.model_metadata_path,
                    )
                    cache_namespace = ""

                language_detector = LanguageDetector(
                    model_path=cfg.lid_model_path,
                    vocab_path=cfg.lid_vocab_path,
                    metadata_path=cfg.lid_metadata_path,
                )
                rescore_langs = [
                    lang.strip() for lang in cfg.xlit_rescore_languages.split(",") if lang.strip()
                ]
                transliterator = IndicTransliterator(
                    en2indic_dir=cfg.xlit_en2indic_dir,
                    indic2en_dir=cfg.xlit_indic2en_dir,
                    metadata_path=cfg.xlit_metadata_path,
                    enabled=cfg.xlit_enabled,
                    beam_size=cfg.xlit_beam_size,
                    intra_threads=cfg.xlit_intra_threads,
                    rescore=cfg.xlit_rescore,
                    rescore_alpha=cfg.xlit_rescore_alpha,
                    rescore_languages=rescore_langs,
                    lexicon_dir=cfg.xlit_lexicon_dir,
                    overrides_dir=cfg.xlit_overrides_dir,
                )
                cache = SemanticCache(
                    redis_url=cfg.upstash_redis_rest_url,
                    redis_token=cfg.upstash_redis_rest_token,
                    semantic_mode=cfg.semantic_cache_mode,
                    similarity_threshold=cfg.semantic_similarity_threshold,
                    ttl_seconds=cfg.cache_ttl_seconds,
                    max_semantic_entries=cfg.max_semantic_entries,
                    timeout_seconds=cfg.redis_timeout_seconds,
                    namespace=cache_namespace,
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
                    language_detector=language_detector,
                    transliterator=transliterator,
                )

            fastapi_app.state.settings = cfg
            fastapi_app.state.classifier = classifier
            fastapi_app.state.language_detector = language_detector
            fastapi_app.state.transliterator = transliterator
            fastapi_app.state.embedding_backend = active_backend
            fastapi_app.state.local_encoder_loaded = local_encoder_loaded
            fastapi_app.state.llm = llm
            fastapi_app.state.cache = cache
            fastapi_app.state.pipeline = pipeline
            mem_stats = read_memory_stats()
            log_event(
                logger,
                logging.INFO,
                "startup_memory_stats",
                embedding_backend=active_backend,
                local_encoder_loaded=local_encoder_loaded,
                **mem_stats,
            )
            yield
        finally:
            await http_client.aclose()

    fastapi_app = FastAPI(
        title="Indic Empathy AI",
        description=(
            "Multilingual Indic & Code-Mixed Sentiment Companion with "
            "ONNX Runtime classification and Upstash Redis Semantic Caching."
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

    @fastapi_app.get("/admin", include_in_schema=False, response_model=None)
    async def serve_admin(request: Request) -> Response:
        cfg: Settings = request.app.state.settings
        if not cfg.admin_enabled:
            return HTMLResponse(
                _render_admin_login_html(
                    error_message=ADMIN_DISABLED_MESSAGE,
                    disabled=True,
                ),
                headers={"Cache-Control": "no-store"},
            )
        if _is_authenticated_admin(request, cfg):
            return FileResponse(
                STATIC_ADMIN_PATH,
                media_type="text/html",
                headers={"Cache-Control": "no-store"},
            )
        return HTMLResponse(
            _render_admin_login_html(),
            headers={"Cache-Control": "no-store"},
        )

    @fastapi_app.post("/admin/login", include_in_schema=False, response_model=None)
    async def admin_login(request: Request) -> Response:
        cfg: Settings = request.app.state.settings
        wants_json = _wants_json_response(request)

        if not cfg.admin_enabled:
            if wants_json:
                return JSONResponse({"detail": ADMIN_DISABLED_MESSAGE}, status_code=401)
            return HTMLResponse(
                _render_admin_login_html(
                    error_message=ADMIN_DISABLED_MESSAGE,
                    disabled=True,
                ),
                status_code=401,
                headers={"Cache-Control": "no-store"},
            )

        username, password = await _parse_login_payload(request)
        if not verify_credentials(username, password, cfg.admin_username, cfg.admin_password):
            if wants_json:
                return JSONResponse({"detail": "Invalid credentials"}, status_code=401)
            return HTMLResponse(
                _render_admin_login_html(error_message="Invalid username or password."),
                status_code=401,
                headers={"Cache-Control": "no-store"},
            )

        signing_key = get_signing_key(cfg.admin_password, cfg.admin_session_secret)
        token = create_session_token(cfg.admin_username, signing_key)
        response: Response = (
            JSONResponse({"authenticated": True, "username": cfg.admin_username}, status_code=200)
            if wants_json
            else RedirectResponse(url="/admin", status_code=303)
        )
        response.set_cookie(
            key=ADMIN_COOKIE_NAME,
            value=token,
            max_age=SESSION_TTL_SECONDS,
            httponly=True,
            samesite="lax",
            secure=is_https_request(request),
            path="/",
        )
        return response

    @fastapi_app.post("/admin/logout", include_in_schema=False, response_model=None)
    async def admin_logout() -> RedirectResponse:
        response = RedirectResponse(url="/admin", status_code=303)
        response.delete_cookie(
            key=ADMIN_COOKIE_NAME,
            path="/",
            httponly=True,
            samesite="lax",
        )
        return response

    @fastapi_app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        cfg: Settings = request.app.state.settings
        classifier: SentimentClassifier = request.app.state.classifier
        language_detector: LanguageDetector = request.app.state.language_detector
        transliterator: IndicTransliterator = request.app.state.transliterator
        cache: SemanticCache = request.app.state.cache
        redis_reachable = await cache.ping()
        mem_stats = read_memory_stats()
        return HealthResponse(
            status="ok" if classifier.is_loaded else "degraded",
            classifier_loaded=classifier.is_loaded,
            model_version=classifier.model_version,
            lid_loaded=language_detector.is_loaded,
            lid_version=language_detector.model_version,
            transliterator_loaded=transliterator.is_loaded,
            transliterator_version=transliterator.model_version,
            rescore=transliterator.rescore_enabled,
            lexicon_languages_loaded=transliterator.lexicon_languages_loaded,
            embedding_backend=request.app.state.embedding_backend,
            local_encoder_loaded=request.app.state.local_encoder_loaded,
            redis_configured=cache.enabled,
            redis_reachable=redis_reachable,
            gemini_configured=cfg.gemini_configured,
            groq_configured=cfg.groq_configured,
            semantic_cache_mode=cfg.semantic_cache_mode,
            memory_rss_mb=mem_stats["memory_rss_mb"],
            memory_peak_mb=mem_stats["memory_peak_mb"],
            container_memory_mb=mem_stats["container_memory_mb"],
        )

    @fastapi_app.post("/detect", response_model=DetectResponse)
    async def detect_language(payload: DetectRequest, request: Request) -> DetectResponse:
        """Detect Unicode script, ISO language, code-mixing, and normalized cache text."""
        language_detector: LanguageDetector = request.app.state.language_detector
        res = language_detector.detect(payload.text)
        return DetectResponse(
            language=res.language,
            script=res.script,
            is_code_mixed=res.is_code_mixed,
            confidence=res.confidence,
            normalized_text=res.normalized_text,
            tokens=[TokenScriptItem(token=t.token, script=t.script) for t in res.tokens],
            latency_ms=res.latency_ms,
        )

    @fastapi_app.post("/transliterate", response_model=TransliterateResponse)
    async def transliterate_text(
        payload: TransliterateRequest,
        request: Request,
    ) -> TransliterateResponse:
        """Transliterate Roman <-> Native Indic text via local CT2 int8 (or Gemma fallback)."""
        from time import perf_counter

        transliterator: IndicTransliterator = request.app.state.transliterator
        llm: EmpatheticLLM = request.app.state.llm
        try:
            resolved_lang = resolve_language_for_pair(
                payload.source_script, payload.target_script, payload.language
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if transliterator.is_loaded or payload.source_script == payload.target_script:
            res = transliterator.transliterate(
                payload.text,
                source_script=payload.source_script,
                target_script=payload.target_script,
                language=resolved_lang,
                beam_size=payload.beam_size,
            )
            return TransliterateResponse(
                text=res.text,
                source_script=res.source_script,
                target_script=res.target_script,
                language=res.language,
                words_transliterated=res.words_transliterated,
                provider=res.provider,
                latency_ms=res.latency_ms,
            )

        started = perf_counter()
        fallback_text = await llm.transliterate_fallback(
            payload.text,
            source_script=payload.source_script,
            target_script=payload.target_script,
            language=resolved_lang,
        )
        if fallback_text is not None:
            return TransliterateResponse(
                text=fallback_text,
                source_script=payload.source_script,
                target_script=payload.target_script,
                language=resolved_lang,
                words_transliterated=len(payload.text.split()),
                provider="gemini_fallback",
                latency_ms=round((perf_counter() - started) * 1000.0, 3),
            )
        raise HTTPException(status_code=503, detail="Transliteration engine unavailable")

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
