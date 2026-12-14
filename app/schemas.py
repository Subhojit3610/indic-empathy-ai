"""Pydantic v2 API request, response, and telemetry schemas."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """Incoming user message payload."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User message in any Indic, code-mixed, or English script.",
    )

    @field_validator("text")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text must not be empty or whitespace only")
        return cleaned


class DetectRequest(BaseModel):
    """Incoming text payload for Phase 1 script and language identification."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Input text to inspect for script, language, and code-mixing.",
    )

    @field_validator("text")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text must not be empty or whitespace only")
        return cleaned


class TokenScriptItem(BaseModel):
    """Single normalized token paired with its Unicode script."""

    token: str
    script: str


class DetectResponse(BaseModel):
    """Structured language identification response returned by POST /detect."""

    language: str
    script: str
    is_code_mixed: bool
    confidence: float = Field(ge=0.0, le=1.0)
    normalized_text: str
    tokens: list[TokenScriptItem]
    latency_ms: float = 0.0


class TransliterateRequest(BaseModel):
    """Incoming payload for Roman <-> Native Indic transliteration."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Input text to transliterate.",
    )
    source_script: Literal["Devanagari", "Bengali", "Tamil", "Telugu", "Latin"]
    target_script: Literal["Devanagari", "Bengali", "Tamil", "Telugu", "Latin"]
    language: Literal["hi", "bn", "ta", "te", "mr"] | None = None
    beam_size: int | None = Field(default=None, ge=1, le=8)

    @field_validator("text")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text must not be empty or whitespace only")
        return cleaned


class TransliterateResponse(BaseModel):
    """Structured response returned by POST /transliterate."""

    text: str
    source_script: str
    target_script: str
    language: str
    words_transliterated: int = 0
    provider: Literal["indicxlit_ct2", "noop", "gemini_fallback"]
    latency_ms: float = 0.0


class LatencyBreakdown(BaseModel):
    """Per-stage execution latency in milliseconds."""

    cache_lookup_ms: float = 0.0
    embedding_ms: float = 0.0
    classifier_ms: float = 0.0
    semantic_search_ms: float = 0.0
    llm_ms: float = 0.0
    transliteration_ms: float = 0.0
    cache_write_ms: float = 0.0
    total_ms: float = 0.0


class SemanticMatchInfo(BaseModel):
    """Metadata describing a semantic cache hit."""

    matched_query: str
    similarity: float
    matched_script: str
    cross_lingual_reuse: bool


class ChatResponse(BaseModel):
    """Structured response returned by POST /chat and POST /predict."""

    reply: str
    sentiment: Literal["Positive", "Negative", "Neutral"]
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_pct: float = Field(ge=0.0, le=100.0)
    detected_script: str
    detected_language: str | None = None
    cache_status: Literal["exact_hit", "semantic_hit", "fresh", "bypassed"]
    semantic_match: SemanticMatchInfo | None = None
    provider: Literal["cache", "gemini", "groq", "fallback"]
    degraded: bool = False
    degraded_reason: str | None = None
    transliteration_applied: bool = False
    latency_ms: LatencyBreakdown


class HealthResponse(BaseModel):
    """Service readiness and dependency configuration summary."""

    status: Literal["ok", "degraded"]
    classifier_loaded: bool
    model_version: str
    lid_loaded: bool = False
    lid_version: str | None = None
    transliterator_loaded: bool = False
    transliterator_version: str | None = None
    rescore: bool = False
    lexicon_languages_loaded: list[str] = Field(default_factory=list)
    embedding_backend: str = "gemini"
    local_encoder_loaded: bool = False
    redis_configured: bool
    redis_reachable: bool | None = None
    gemini_configured: bool
    groq_configured: bool
    semantic_cache_mode: str
    memory_rss_mb: float | None = None
    memory_peak_mb: float | None = None
    container_memory_mb: float | None = None
