"""Context-aware empathetic reply generator with Gemini -> Groq -> static fallback."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Literal

import httpx

from app.logging_utils import log_event

logger = logging.getLogger(__name__)

_QUOTA_FALLBACK_REASON = (
    "Free-tier AI quota temporarily reached; "
    "showing a supportive fallback reply until quota resets."
)
_NO_KEY_FALLBACK_REASON = (
    "No AI reply API key configured; showing a supportive script-matched fallback reply."
)


@dataclass(frozen=True)
class LLMResult:
    reply: str
    provider: Literal["gemini", "groq", "fallback"]
    degraded: bool = False
    degraded_reason: str | None = None


_STATIC_FALLBACKS: dict[str, dict[str, str]] = {
    "Devanagari": {
        "Positive": (
            "यह सुनकर बहुत अच्छा लगा! आपकी सकारात्मक ऊर्जा और खुशी सच में प्रेरणादायक है—ऐसे ही आगे बढ़ते रहिए।"
        ),
        "Negative": (
            "मैं समझ सकता हूँ कि अभी समय थोड़ा कठिन लग रहा है, लेकिन आप अकेले नहीं हैं। "
            "थोड़ा गहरी साँस लें—हर मुश्किल दौर के बाद नया सवेरा जरूर आता है।"
        ),
        "Neutral": (
            "अपनी बात साझा करने के लिए धन्यवाद। मैं यहाँ आपकी बात सुनने और आपका साथ देने के लिए हमेशा तैयार हूँ।"
        ),
    },
    "Tamil": {
        "Positive": (
            "இதைக் கேட்க மிகவும் மகிழ்ச்சியாக இருக்கிறது! உங்கள் உற்சாகமும் வெற்றியும் தொடர மனமார்ந்த வாழ்த்துகள்!"
        ),
        "Negative": (
            "இப்போது கொஞ்சம் கடினமாக இருந்தாலும் மனம் தளராதீர்கள். சிறிது ஓய்வெடுத்துக் "
            "கொள்ளுங்கள்—இந்த நிலை நிச்சயம் மாறும், நல்லது நடக்கும்."
        ),
        "Neutral": "உங்கள் எண்ணங்களைப் பகிர்ந்ததற்கு நன்றி. நான் எப்போதும் உங்களுக்கு ஆதரவாக இங்கே இருக்கிறேன்.",
    },
    "Bengali": {
        "Positive": "এটা শুনে ভীষণ ভালো লাগল! আপনার এই আনন্দ আর ইতিবাচকতা যেন সবসময় বজায় থাকে, এই কামনাই করি।",
        "Negative": (
            "বুঝতে পারছি সময়টা একটু কঠিন যাচ্ছে, তবে মন খারাপ করবেন না। "
            "একটু বিশ্রাম নিন—সব কিছু আবার ঠিক হয়ে যাবে।"
        ),
        "Neutral": "আপনার অনুভূতি শেয়ার করার জন্য ধন্যবাদ। আমি সবসময় আপনার পাশে আছি।",
    },
    "Telugu": {
        "Positive": "ఇది విని చాలా సంతోషంగా ఉంది! మీ ఆనందం మరియు విజయం ఇలాగే కొనసాగాలని మనస్ఫూర్తిగా కోరుకుంటున్నాను.",
        "Negative": "ఇప్పుడు కొంచెం కష్టంగా ఉన్నా ధైర్యం కోల్పోకండి. కాస్త విశ్రాంతి తీసుకోండి—త్వరలోనే అంతా మంచే జరుగుతుంది.",
        "Neutral": "మీ ఆలోచనలను పంచుకున్నందుకు ధన్యవాదాలు. మీకు తోడుగా నేను ఎల్లప్పుడూ ఇక్కడ ఉన్నాను.",
    },
    "Kannada": {
        "Positive": "ಇದನ್ನು ಕೇಳಿ ತುಂಬಾ ಸಂತೋಷವಾಯಿತು! ನಿಮ್ಮ ಈ ಸಂತಸ ಮತ್ತು ಉತ್ಸಾಹ ಹೀಗೆಯೇ ಮುಂದುವರಿಯಲಿ ಎಂದು ಹಾರೈಸುತ್ತೇನೆ.",
        "Negative": "ಈಗ ಸ್ವಲ್ಪ ಕಷ್ಟ ಎನಿಸಿದರೂ ಧೈರ್ಯ ಕಳೆದುಕೊಳ್ಳಬೇಡಿ. ಸ್ವಲ್ಪ ವಿಶ್ರಾಂತಿ ಪಡೆಯಿರಿ—ಎಲ್ಲವೂ ಶೀಘ್ರದಲ್ಲೇ ಸರಿಹೋಗುತ್ತದೆ.",
        "Neutral": "ನಿಮ್ಮ ಭಾವನೆಗಳನ್ನು ಹಂಚಿಕೊಂಡಿದ್ದಕ್ಕೆ ಧನ್ಯವಾದಗಳು. ನಿಮಗೆ ಬೆಂಬಲವಾಗಿ ನಾನು ಸದಾ ಇಲ್ಲಿದ್ದೇನೆ.",
    },
    "Malayalam": {
        "Positive": "ഇത് കേൾക്കുമ്പോൾ ഒരുപാട് സന്തോഷം തോന്നുന്നു! നിങ്ങളുടെ ഈ സന്തോഷവും വിജയവും എന്നും നിലനിൽക്കട്ടെ.",
        "Negative": "ഇപ്പോൾ അല്പം പ്രയാസമാണെങ്കിലും വിഷമിക്കരുത്. അല്പം വിശ്രമിക്കൂ—നല്ല ദിവസങ്ങൾ തീർച്ചയായും വരും.",
        "Neutral": "നിങ്ങളുടെ ചിന്തകൾ പങ്കുവെച്ചതിന് നന്ദി. പിന്തുണയുമായി ഞാൻ എപ്പോഴും ഇവിടെയുണ്ട്.",
    },
    "Gujarati": {
        "Positive": "આ સાંભળીને ખૂબ આનંદ થયો! તમારી ખુશી અને ઉત્સાહ આમ જ જળવાઈ રહે તેવી શુભેচ্ছা.",
        "Negative": (
            "સમય થોડો કઠિન લાગી રહ્યો છે એ સમજાય છે, પણ હિંમત ન હારશો. "
            "થોડો વિરામ લો—બધું ચોક્કસ સારું થઈ જશે."
        ),
        "Neutral": "તમારી વાત શેર કરવા બદલ આભાર. હું હંમેશા તમારી સાથે છું.",
    },
    "Gurmukhi": {
        "Positive": "ਇਹ ਸੁਣ ਕੇ ਬਹੁਤ ਖੁਸ਼ੀ ਹੋਈ! ਤੁਹਾਡੀ ਇਹ ਖੁਸ਼ੀ ਅਤੇ ਉਤਸ਼ਾਹ ਹਮੇਸ਼ਾ ਬਣੇ ਰਹਿਣ।",
        "Negative": (
            "ਸਮਝ ਸਕਦਾ ਹਾਂ ਕਿ ਸਮਾਂ ਥੋੜ੍ਹਾ ਔਖਾ ਲੱਗ ਰਿਹਾ ਹੈ, ਪਰ ਹੌਸਲਾ ਨਾ ਛੱਡੋ। "
            "ਥੋੜ੍ਹਾ ਆਰਾਮ ਕਰੋ—ਜਲਦੀ ਹੀ ਸਭ ਠੀਕ ਹੋ ਜਾਵੇਗਾ।"
        ),
        "Neutral": "ਆਪਣੇ ਵਿਚਾਰ ਸਾਂਝੇ ਕਰਨ ਲਈ ਧੰਨਵਾਦ। ਮੈਂ ਹਮੇਸ਼ਾ ਤੁਹਾਡੇ ਨਾਲ ਹਾਂ।",
    },
    "Urdu/Arabic": {
        "Positive": (
            "یہ سن کر بہت خوشی ہوئی! دعا ہے کہ آپ کی یہ خوشی اور مثبت توانائی ہمیشہ برقرار رہے۔"
        ),
        "Negative": (
            "میں سمجھ سکتا ہوں کہ وقت تھوڑا مشکل لگ رہا ہے، لیکن ہمت نہ ہاریں۔ "
            "تھوڑا آرام کریں، ان شاء اللہ جلد سب بہتر ہو جائے گا۔"
        ),
        "Neutral": "اپنے احساسات بانٹنے کا شکریہ۔ میں ہمیشہ آپ کا ساتھ دینے کے لیے یہاں موجود ہوں۔",
    },
    "Romanized-Indic": {
        "Positive": (
            "Wah, yeh sunke bahut accha laga! Aapki positive energy aur khushi kamaal "
            "hai—aise hi shine karte raho!"
        ),
        "Negative": (
            "Arre yaar, samajh sakta hoon—jab kuch umeed ke mutabik na ho toh mood kharab hona "
            "bilkul natural hai. Koi baat nahi, thoda chill karo—agli baar zaroor behtar hoga!"
        ),
        "Neutral": (
            "Apni baat share karne ke liye shukriya. "
            "Main yahin hoon aapke saath—batao aage kya chal raha hai!"
        ),
    },
    "Latin/English": {
        "Positive": (
            "That is wonderful to hear! Keep riding this positive momentum "
            "and celebrating every win along the way."
        ),
        "Negative": (
            "I hear how heavy things feel right now, and it is completely okay to pause "
            "and catch your breath. Take it one gentle step at a time—brighter moments are ahead."
        ),
        "Neutral": (
            "Thank you for sharing what is on your mind. "
            "I am right here with you whenever you want to talk more."
        ),
    },
}


def get_static_fallback_reply(
    detected_script: str,
    sentiment: Literal["Positive", "Negative", "Neutral"],
) -> str:
    """Return a warm, script-matched fallback reply without external API calls."""
    script_bucket = _STATIC_FALLBACKS.get(detected_script, _STATIC_FALLBACKS["Latin/English"])
    return script_bucket.get(sentiment, script_bucket["Neutral"])


def build_prompts(
    user_text: str,
    sentiment: Literal["Positive", "Negative", "Neutral"],
    confidence: float,
    detected_script: str,
) -> tuple[str, str]:
    """Construct system + user prompts enforcing empathetic tone and strict script mirroring."""
    if 0.40 <= confidence <= 0.60 or sentiment == "Neutral":
        tone_instruction = (
            "Tone hint: gentle_neutral. The user's emotion feels mixed or reflective. "
            "Respond warmly, validate their thought, and stay calm without overreacting."
        )
    elif sentiment == "Positive":
        tone_instruction = (
            "Tone hint: celebratory & reinforcing. The user is sharing something uplifting; "
            "warmly celebrate with them and encourage their momentum."
        )
    else:
        tone_instruction = (
            "Tone hint: deeply empathetic & encouraging. The user feels stress or sadness; "
            "acknowledge their situation warmly, comfort them, and gently cheer them up."
        )

    system_prompt = (
        "You are a warm, emotionally intelligent multilingual companion.\n"
        f"{tone_instruction}\n"
        "STRICT RULES:\n"
        f"1. Language & Script Mirroring: The user wrote in script '{detected_script}'. "
        "Reply in the EXACT same language AND script as the user's message. "
        "If the user wrote Romanized Hinglish or Romanized Tanglish (Indic words in Latin "
        "letters), reply ONLY in Romanized Hinglish/Tanglish matching their language—do NOT "
        "switch to Devanagari/Tamil script or pure English. "
        "If the user wrote Devanagari Hindi, reply ONLY in Devanagari Hindi, etc.\n"
        "2. Keep your reply concise (2 to 3 natural sentences) tailored to what they wrote.\n"
        "3. Never mention sentiment labels, scores, classifiers, or that you are an AI model."
    )
    user_prompt = f"User message: {user_text}"
    return system_prompt, user_prompt


class EmpatheticLLM:
    """Async empathetic response generator with Gemini primary, Groq backup, and static fallback."""

    GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
    GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(
        self,
        client: httpx.AsyncClient,
        gemini_api_key: str = "",
        gemini_model: str = "gemma-4-26b-a4b-it",
        groq_api_key: str = "",
        groq_model: str = "openai/gpt-oss-20b",
        timeout_seconds: float = 20.0,
    ) -> None:
        self._client = client
        self._gemini_key = gemini_api_key.strip()
        self._gemini_model = gemini_model
        self._groq_key = groq_api_key.strip()
        self._groq_model = groq_model
        self._timeout = timeout_seconds

    async def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        timeout: float | None = None,
        temperature: float = 0.7,
    ) -> str:
        url = f"{self.GEMINI_BASE_URL}/models/{self._gemini_model}:generateContent"
        headers = {"x-goog-api-key": self._gemini_key, "Content-Type": "application/json"}
        generation_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": 180,
        }
        if "gemma-4" in self._gemini_model.lower():
            generation_config["thinkingConfig"] = {"thinkingLevel": "MINIMAL"}

        payload = {
            "systemInstruction": {"role": "system", "parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        req_timeout = self._timeout if timeout is None else timeout
        for attempt in range(2):
            resp = await self._client.post(url, headers=headers, json=payload, timeout=req_timeout)
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates") or []
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts") or []
                    text = "".join(
                        str(p.get("text", "")) for p in parts if not p.get("thought")
                    ).strip()
                    if text:
                        return text
                raise RuntimeError("Gemini returned empty candidates")
            if resp.status_code == 429 or "RESOURCE_EXHAUSTED" in resp.text:
                raise RuntimeError("Gemini 429 quota exceeded")
            if resp.status_code >= 500 and attempt == 0:
                await asyncio.sleep(0.3)
                continue
            raise RuntimeError(f"Gemini error {resp.status_code}: {resp.text[:160]}")
        raise RuntimeError("Gemini failed after retry")

    async def _call_groq(
        self,
        system_prompt: str,
        user_prompt: str,
        timeout: float | None = None,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self._groq_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self._groq_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.7,
            "max_completion_tokens": 512,
        }
        if self._groq_model.lower().startswith("openai/gpt-oss-"):
            payload["reasoning_effort"] = "low"

        req_timeout = self._timeout if timeout is None else timeout
        for attempt in range(2):
            resp = await self._client.post(
                self.GROQ_CHAT_URL, headers=headers, json=payload, timeout=req_timeout
            )
            if resp.status_code == 200:
                data = resp.json()
                choices = data.get("choices") or []
                if choices:
                    text = str(choices[0].get("message", {}).get("content", "")).strip()
                    if text:
                        return text
                raise RuntimeError("Groq returned empty choices")
            if resp.status_code == 429:
                raise RuntimeError("Groq 429 quota exceeded")
            if resp.status_code >= 500 and attempt == 0:
                await asyncio.sleep(0.3)
                continue
            raise RuntimeError(f"Groq error {resp.status_code}: {resp.text[:160]}")
        raise RuntimeError("Groq failed after retry")

    async def generate(
        self,
        user_text: str,
        sentiment: Literal["Positive", "Negative", "Neutral"],
        confidence: float,
        detected_script: str,
    ) -> LLMResult:
        """Generate an empathetic script-mirrored reply; never raises on upstream failures."""
        system_prompt, user_prompt = build_prompts(
            user_text=user_text,
            sentiment=sentiment,
            confidence=confidence,
            detected_script=detected_script,
        )

        last_error: str | None = None
        started = perf_counter()
        dual_provider = bool(self._gemini_key and self._groq_key)

        if self._gemini_key:
            gemini_timeout = min(self._timeout * 0.55, 10.0) if dual_provider else self._timeout
            try:
                reply = await self._call_gemini(system_prompt, user_prompt, timeout=gemini_timeout)
                return LLMResult(reply=reply, provider="gemini", degraded=False)
            except Exception as exc:
                last_error = str(exc)
                log_event(logger, logging.WARNING, "gemini_reply_failed", error=last_error)

        if self._groq_key:
            elapsed = perf_counter() - started
            groq_timeout = (
                max(min(self._timeout - elapsed, self._timeout * 0.45), 4.0)
                if dual_provider
                else self._timeout
            )
            try:
                reply = await self._call_groq(system_prompt, user_prompt, timeout=groq_timeout)
                return LLMResult(reply=reply, provider="groq", degraded=False)
            except Exception as exc:
                last_error = str(exc)
                log_event(logger, logging.WARNING, "groq_reply_failed", error=last_error)

        reason = (
            _QUOTA_FALLBACK_REASON
            if (self._gemini_key or self._groq_key)
            else _NO_KEY_FALLBACK_REASON
        )
        return LLMResult(
            reply=get_static_fallback_reply(detected_script=detected_script, sentiment=sentiment),
            provider="fallback",
            degraded=True,
            degraded_reason=reason,
        )

    async def transliterate_fallback(
        self,
        text: str,
        *,
        source_script: str,
        target_script: str,
        language: str,
    ) -> str | None:
        """Best-effort Gemini/Gemma fallback transliteration when local CT2 is unavailable."""
        if not self._gemini_key:
            return None
        system_prompt = (
            f"You are a strict phonetic transliterator for language '{language}'. "
            f"Transliterate the input strictly from {source_script} script to {target_script} "
            "script without translating meaning, and return ONLY the transliterated text."
        )
        try:
            return await self._call_gemini(
                system_prompt,
                text,
                timeout=min(self._timeout, 10.0),
                temperature=0.0,
            )
        except Exception as exc:
            log_event(
                logger, logging.WARNING, "gemini_transliterate_fallback_failed", error=str(exc)
            )
            return None
