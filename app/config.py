"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for indic-empathy-ai."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Google AI Studio (Free Tier) & Embedding Backend ("gemini" keeps Render Free <512 MB)
    embedding_backend: Literal["auto", "local", "gemini"] = "gemini"
    gemini_api_key: str = ""
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_embedding_dim: int = Field(default=768, ge=64, le=3072)
    gemini_chat_model: str = "gemma-4-26b-a4b-it"
    local_encoder_model_path: str = "artifacts/encoder/model_int8.onnx"
    local_encoder_tokenizer_path: str = "artifacts/encoder/tokenizer.json"
    local_encoder_intra_threads: int = Field(default=2, ge=1, le=8)

    # Optional Groq Backup LLM (Free Tier)
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"

    # Admin Workbench Session Auth (Fail-closed when admin_password is empty)
    admin_username: str = "admin"
    admin_password: str = ""
    admin_session_secret: str = ""

    # Upstash Redis (Free Tier)
    upstash_redis_rest_url: str = ""
    upstash_redis_rest_token: str = ""

    # Semantic Cache Controls
    semantic_cache_mode: Literal["cross_lingual", "script_partitioned"] = "script_partitioned"
    semantic_similarity_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    cache_ttl_seconds: int = Field(default=604800, ge=60)
    max_semantic_entries: int = Field(default=500, ge=1, le=5000)

    # Model Artifacts
    model_path: str = "artifacts/sentiment_classifier.onnx"
    model_metadata_path: str = "artifacts/model_metadata.json"
    local_model_path: str = "artifacts/sentiment_classifier_local.onnx"
    local_model_metadata_path: str = "artifacts/local_model_metadata.json"
    lid_model_path: str = "artifacts/lid_model.npz"
    lid_vocab_path: str = "artifacts/lid_vocab.json"
    lid_metadata_path: str = "artifacts/lid_metadata.json"
    xlit_enabled: bool = True
    xlit_en2indic_dir: str = "artifacts/xlit_en2indic_ct2"
    xlit_indic2en_dir: str = "artifacts/xlit_indic2en_ct2"
    xlit_metadata_path: str = "artifacts/xlit_metadata.json"
    xlit_beam_size: int = Field(default=8, ge=1, le=8)
    xlit_intra_threads: int = Field(default=2, ge=1, le=8)
    xlit_rescore: bool = True
    xlit_rescore_alpha: float = Field(default=0.95, ge=0.0, le=1.0)
    xlit_rescore_languages: str = "hi,bn,ta,te,mr"
    xlit_lexicon_dir: str = "artifacts/xlit_lexicon"
    xlit_overrides_dir: str = "artifacts/xlit_overrides"

    # Timeouts & Observability
    http_timeout_seconds: float = Field(default=20.0, gt=0.5, le=60.0)
    redis_timeout_seconds: float = Field(default=2.5, gt=0.1, le=15.0)
    log_level: str = "INFO"

    @property
    def redis_configured(self) -> bool:
        return bool(self.upstash_redis_rest_url.strip() and self.upstash_redis_rest_token.strip())

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key.strip())

    @property
    def groq_configured(self) -> bool:
        return bool(self.groq_api_key.strip())

    @property
    def admin_enabled(self) -> bool:
        return bool(self.admin_password.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
