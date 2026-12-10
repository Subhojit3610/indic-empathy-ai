"""Unit tests for empathetic LLM generation, Groq failover, and static quota fallback."""

from __future__ import annotations

import json

import httpx
import respx

from app.llm import EmpatheticLLM, build_prompts, get_static_fallback_reply


@respx.mock
async def test_gemini_primary_success() -> None:
    route = respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemma-4-26b-a4b-it:generateContent"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "Internal thought"},
                                {"text": "Arre yaar, thoda relax karo, sab theek ho jayega!"},
                            ]
                        }
                    }
                ]
            },
        )
    )

    async with httpx.AsyncClient() as client:
        llm = EmpatheticLLM(client=client, gemini_api_key="gem-key", groq_api_key="groq-key")
        res = await llm.generate(
            "Yaar aaj bahut stress hai",
            sentiment="Negative",
            confidence=0.91,
            detected_script="Romanized-Indic",
        )

    assert route.called
    req_body = json.loads(route.calls[0].request.content)
    assert req_body["systemInstruction"]["role"] == "system"
    assert req_body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}
    assert "thinkingBudget" not in req_body["generationConfig"]
    assert res.provider == "gemini"
    assert res.degraded is False
    assert "Internal thought" not in res.reply
    assert "relax" in res.reply


@respx.mock
async def test_gemini_429_fails_over_to_groq() -> None:
    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemma-4-26b-a4b-it:generateContent"
    ).mock(return_value=httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED"}}))

    groq_route = respx.post("https://api.groq.com/openai/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Semma machan, unna nenachu romba happy!"}}]},
        )
    )

    async with httpx.AsyncClient() as client:
        llm = EmpatheticLLM(client=client, gemini_api_key="gem-key", groq_api_key="groq-key")
        res = await llm.generate(
            "Machan semma happy da!",
            sentiment="Positive",
            confidence=0.95,
            detected_script="Romanized-Indic",
        )

    assert groq_route.called
    req_body = json.loads(groq_route.calls[0].request.content)
    assert req_body["model"] == "openai/gpt-oss-20b"
    assert req_body["max_completion_tokens"] >= 512
    assert req_body["reasoning_effort"] == "low"
    assert res.provider == "groq"
    assert res.degraded is False
    assert "Semma" in res.reply


@respx.mock
async def test_dual_429_returns_script_matched_static_fallback() -> None:
    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemma-4-26b-a4b-it:generateContent"
    ).mock(return_value=httpx.Response(429, text="quota exceeded"))
    respx.post("https://api.groq.com/openai/v1/chat/completions").mock(
        return_value=httpx.Response(429, text="rate limit")
    )

    async with httpx.AsyncClient() as client:
        llm = EmpatheticLLM(client=client, gemini_api_key="gem-key", groq_api_key="groq-key")
        res = await llm.generate(
            "आज मेरा दिन बहुत खराब गया",
            sentiment="Negative",
            confidence=0.88,
            detected_script="Devanagari",
        )

    assert res.provider == "fallback"
    assert res.degraded is True
    assert res.degraded_reason is not None
    # Ensure static fallback reply is in Devanagari script
    assert any(0x0900 <= ord(ch) <= 0x097F for ch in res.reply)


async def test_missing_keys_returns_degraded_fallback_and_gentle_neutral_prompt() -> None:
    sys_prompt, _ = build_prompts(
        "Theek tha aaj ka din",
        sentiment="Positive",
        confidence=0.52,
        detected_script="Romanized-Indic",
    )
    assert "gentle_neutral" in sys_prompt

    async with httpx.AsyncClient() as client:
        llm = EmpatheticLLM(client=client)
        res = await llm.generate(
            "இன்று எனக்கு மிகவும் மகிழ்ச்சியான நாள்",
            sentiment="Positive",
            confidence=0.93,
            detected_script="Tamil",
        )

    assert res.provider == "fallback"
    assert res.degraded is True
    assert any(0x0B80 <= ord(ch) <= 0x0BFF for ch in res.reply)

    neg_hinglish_fallback = get_static_fallback_reply("Romanized-Indic", "Negative")
    assert "din kaafi heavy" not in neg_hinglish_fallback.lower()
    assert "umeed" in neg_hinglish_fallback.lower()
