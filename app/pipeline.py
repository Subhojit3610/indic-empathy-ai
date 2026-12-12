"""End-to-end orchestrator connecting cache, embeddings, ONNX classifier, and empathetic LLM."""

from __future__ import annotations

import logging
from time import perf_counter

from app.cache import SemanticCache
from app.classifier import SentimentClassifier
from app.config import Settings
from app.embeddings import EmbeddingError, GeminiEmbeddingClient, QuotaExceededError
from app.language.lid import LanguageDetector, prompt_script_label
from app.llm import EmpatheticLLM, get_static_fallback_reply
from app.logging_utils import log_event
from app.schemas import ChatResponse, LatencyBreakdown, SemanticMatchInfo
from app.text_utils import normalize_text

logger = logging.getLogger(__name__)

_EMBEDDING_DEGRADED_REASON = (
    "Free-tier AI embedding quota or key is unavailable; showing a supportive fallback reply "
    "until quota resets."
)


def _ms_since(start: float) -> float:
    return round((perf_counter() - start) * 1000.0, 2)


class CompanionPipeline:
    """Executes the full sentiment + cross-lingual semantic cache + empathetic reply pipeline."""

    def __init__(
        self,
        settings: Settings,
        classifier: SentimentClassifier,
        embedder: GeminiEmbeddingClient,
        cache: SemanticCache,
        llm: EmpatheticLLM,
        language_detector: LanguageDetector | None = None,
    ) -> None:
        self.settings = settings
        self.classifier = classifier
        self.embedder = embedder
        self.cache = cache
        self.llm = llm
        self.language_detector = language_detector or LanguageDetector(
            model_path=settings.lid_model_path,
            vocab_path=settings.lid_vocab_path,
            metadata_path=settings.lid_metadata_path,
        )

    async def handle(self, text: str) -> ChatResponse:
        total_start = perf_counter()
        user_text = normalize_text(text)
        lang_res = self.language_detector.detect(user_text)
        cache_text = lang_res.normalized_text or user_text
        detected_language = lang_res.language
        cache_script = lang_res.script
        detected_script = prompt_script_label(detected_language, cache_script)
        timings = LatencyBreakdown()

        # Stage 1: O(1) Exact Cache Lookup
        t0 = perf_counter()
        exact = await self.cache.get_exact(
            cache_text,
            detected_language=detected_language,
            detected_script=cache_script,
        )
        timings.cache_lookup_ms = _ms_since(t0)
        if exact is not None:
            timings.total_ms = _ms_since(total_start)
            resp = ChatResponse(
                reply=exact.reply,
                sentiment=exact.sentiment,
                confidence=round(exact.confidence, 4),
                confidence_pct=round(exact.confidence * 100.0, 1),
                detected_script=detected_script,
                detected_language=detected_language,
                cache_status="exact_hit",
                semantic_match=None,
                provider="cache",
                degraded=False,
                latency_ms=timings,
            )
            self._log_completion(resp)
            return resp

        # Stage 2: Gemini Embedding (768-dim, L2-normalized)
        t0 = perf_counter()
        try:
            embedding = await self.embedder.embed(user_text)
        except (QuotaExceededError, EmbeddingError) as exc:
            timings.embedding_ms = _ms_since(t0)
            timings.total_ms = _ms_since(total_start)
            log_event(logger, logging.WARNING, "embedding_degraded_fallback", error=str(exc))
            reason = (
                _EMBEDDING_DEGRADED_REASON
                if self.settings.gemini_configured
                else "No GEMINI_API_KEY configured; showing a script-matched fallback reply."
            )
            resp = ChatResponse(
                reply=get_static_fallback_reply(
                    detected_script=detected_script, sentiment="Neutral"
                ),
                sentiment="Neutral",
                confidence=0.0,
                confidence_pct=0.0,
                detected_script=detected_script,
                detected_language=detected_language,
                cache_status="bypassed",
                semantic_match=None,
                provider="fallback",
                degraded=True,
                degraded_reason=reason,
                latency_ms=timings,
            )
            self._log_completion(resp)
            return resp
        timings.embedding_ms = _ms_since(t0)

        # Stage 3: Local ONNX Runtime Sentiment Classification (<1 ms)
        t0 = perf_counter()
        sentiment, confidence = self.classifier.predict(embedding)
        timings.classifier_ms = _ms_since(t0)

        # Stage 4: Language/Script-Bucketed Semantic Cache Lookup
        t0 = perf_counter()
        sem_hit = await self.cache.get_semantic(
            text=cache_text,
            embedding=embedding,
            sentiment=sentiment,
            detected_language=detected_language,
            detected_script=cache_script,
        )
        timings.semantic_search_ms = _ms_since(t0)
        if sem_hit is not None:
            timings.total_ms = _ms_since(total_start)
            resp = ChatResponse(
                reply=sem_hit.reply,
                sentiment=sentiment,
                confidence=round(confidence, 4),
                confidence_pct=round(confidence * 100.0, 1),
                detected_script=detected_script,
                detected_language=detected_language,
                cache_status="semantic_hit",
                semantic_match=SemanticMatchInfo(
                    matched_query=sem_hit.matched_query,
                    similarity=sem_hit.similarity,
                    matched_script=sem_hit.matched_script,
                    cross_lingual_reuse=sem_hit.cross_lingual_reuse,
                ),
                provider="cache",
                degraded=False,
                latency_ms=timings,
            )
            self._log_completion(resp)
            return resp

        # Stage 5: Empathetic Reply Generation (Gemini -> Groq -> Script-Matched Fallback)
        t0 = perf_counter()
        llm_res = await self.llm.generate(
            user_text=user_text,
            sentiment=sentiment,
            confidence=confidence,
            detected_script=detected_script,
        )
        timings.llm_ms = _ms_since(t0)

        # Stage 6: Non-Poisoning Cache Write (NEVER cache degraded fallback replies)
        wrote_cache = False
        if not llm_res.degraded and self.cache.enabled:
            t0 = perf_counter()
            wrote_cache = await self.cache.set_entry(
                text=cache_text,
                embedding=embedding,
                reply=llm_res.reply,
                sentiment=sentiment,
                confidence=confidence,
                detected_language=detected_language,
                detected_script=cache_script,
            )
            timings.cache_write_ms = _ms_since(t0)

        cache_status = "fresh" if (not llm_res.degraded and wrote_cache) else "bypassed"
        timings.total_ms = _ms_since(total_start)
        resp = ChatResponse(
            reply=llm_res.reply,
            sentiment=sentiment,
            confidence=round(confidence, 4),
            confidence_pct=round(confidence * 100.0, 1),
            detected_script=detected_script,
            detected_language=detected_language,
            cache_status=cache_status,
            semantic_match=None,
            provider=llm_res.provider,
            degraded=llm_res.degraded,
            degraded_reason=llm_res.degraded_reason,
            latency_ms=timings,
        )
        self._log_completion(resp)
        return resp

    @staticmethod
    def _log_completion(resp: ChatResponse) -> None:
        log_event(
            logger,
            logging.INFO,
            "chat_completed",
            sentiment=resp.sentiment,
            confidence_pct=resp.confidence_pct,
            detected_script=resp.detected_script,
            cache_status=resp.cache_status,
            provider=resp.provider,
            degraded=resp.degraded,
            latency_ms=resp.latency_ms.model_dump(),
        )
