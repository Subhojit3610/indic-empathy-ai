"""Unit tests for Upstash Redis startup RW check, index rebuild, and hardened semantic cache."""

from __future__ import annotations

import numpy as np
import pytest

from app.cache import SemanticCache
from app.text_utils import l2_normalize, semantic_bucket_key
from tests.conftest import FakeAsyncRedis


def _make_unit_vec(
    primary_idx: int, secondary_idx: int = 1, secondary_w: float = 0.0
) -> np.ndarray:
    vec = np.zeros(768, dtype=np.float32)
    vec[primary_idx] = 1.0
    if secondary_w != 0.0:
        vec[secondary_idx] = secondary_w
    return l2_normalize(vec)


async def test_startup_rw_check_and_index_rebuild_from_redis() -> None:
    fake_redis = FakeAsyncRedis()
    writer = SemanticCache(redis_client=fake_redis, similarity_threshold=0.92)
    assert await writer.initialize() is True

    vec = _make_unit_vec(0)
    ok = await writer.set_entry(
        text="yaar aaj office mein bahut accha laga",
        embedding=vec,
        reply="Wah, yeh sunke bahut accha laga!",
        sentiment="Positive",
        confidence=0.93,
        detected_language="hi-en",
        detected_script="Romanized-Indic",
    )
    assert ok is True
    assert "startup:v1:rw_check" not in fake_redis.kv

    # New worker starts up and rebuilds in-memory index proactively before any lookup
    reader = SemanticCache(redis_client=fake_redis, similarity_threshold=0.92)
    assert reader._buckets == {}
    assert await reader.initialize() is True
    bucket = semantic_bucket_key("hi-en", "Romanized-Indic")
    assert bucket in reader._buckets
    assert len(reader._buckets[bucket].entries) == 1

    # Break Redis reads afterward -> in-memory version check fails open if Redis dies,
    # and before failure rebuild_index already populated entries.
    hit = await reader.get_semantic(
        text="yaar aaj office ka kaam badhiya laga",
        embedding=_make_unit_vec(0, secondary_idx=1, secondary_w=0.20),  # cosine ~ 0.98 > 0.92
        sentiment="Positive",
        detected_language="hi-en",
        detected_script="Romanized-Indic",
    )
    assert hit is not None
    assert hit.similarity >= 0.92
    assert hit.reply == "Wah, yeh sunke bahut accha laga!"


async def test_startup_rw_noperm_falls_back_to_no_cache() -> None:
    fake_redis = FakeAsyncRedis()
    fake_redis.fail_on_set = RuntimeError(
        "NOPERM this user has no permissions to run the 'set' command"
    )
    cache = SemanticCache(redis_client=fake_redis)

    assert cache.enabled is True
    assert await cache.initialize() is False
    assert cache.enabled is False
    assert await cache.ping() is None
    assert await cache.get_exact("hello", "en", "Latin/English") is None
    assert (
        await cache.get_semantic(
            "hello my good friend today",
            _make_unit_vec(0),
            "Positive",
            "en",
            "Latin/English",
        )
        is None
    )


async def test_language_script_bucketing_and_092_threshold() -> None:
    fake_redis = FakeAsyncRedis()
    cache = SemanticCache(redis_client=fake_redis, similarity_threshold=0.92)
    await cache.initialize()

    vec = _make_unit_vec(0)
    await cache.set_entry(
        text="yaar aaj office mein bahut maza aaya",
        embedding=vec,
        reply="Bahut badhiya yaar!",
        sentiment="Positive",
        confidence=0.91,
        detected_language="hi-en",
        detected_script="Romanized-Indic",
    )

    # Same vector but different language/script bucket -> MUST miss
    assert (
        await cache.get_semantic(
            text="I really enjoyed my day at the office",
            embedding=vec,
            sentiment="Positive",
            detected_language="en",
            detected_script="Latin/English",
        )
        is None
    )
    assert (
        await cache.get_semantic(
            text="machan semma happy da today at work",
            embedding=vec,
            sentiment="Positive",
            detected_language="ta-en",
            detected_script="Romanized-Indic",
        )
        is None
    )

    # Same bucket, cosine ~ 0.899 (< 0.92) -> MUST miss
    below_threshold = _make_unit_vec(0, secondary_idx=1, secondary_w=0.49)
    assert (
        await cache.get_semantic(
            text="yaar aaj kaam thik thak hi raha",
            embedding=below_threshold,
            sentiment="Positive",
            detected_language="hi-en",
            detected_script="Romanized-Indic",
        )
        is None
    )

    # Same bucket, cosine ~ 0.95 (>= 0.92) -> HIT
    above_threshold = _make_unit_vec(0, secondary_idx=1, secondary_w=0.31)
    hit = await cache.get_semantic(
        text="yaar aaj office mein kaafi accha laga",
        embedding=above_threshold,
        sentiment="Positive",
        detected_language="hi-en",
        detected_script="Romanized-Indic",
    )
    assert hit is not None
    assert hit.similarity >= 0.92


async def test_short_query_under_4_tokens_skips_semantic_lookup() -> None:
    fake_redis = FakeAsyncRedis()
    cache = SemanticCache(redis_client=fake_redis, similarity_threshold=0.92)
    await cache.initialize()

    vec = _make_unit_vec(0)
    await cache.set_entry(
        text="yaar aaj bahut accha laga",
        embedding=vec,
        reply="Wah mast!",
        sentiment="Positive",
        confidence=0.92,
        detected_language="hi-en",
        detected_script="Romanized-Indic",
    )

    # Exactly 3 tokens -> skipped even with identical vector (cosine = 1.0)
    assert (
        await cache.get_semantic(
            text="accha laga yaar",
            embedding=vec,
            sentiment="Positive",
            detected_language="hi-en",
            detected_script="Romanized-Indic",
        )
        is None
    )


async def test_negation_guard_and_opposite_sentiment_block() -> None:
    fake_redis = FakeAsyncRedis()
    cache = SemanticCache(redis_client=fake_redis, similarity_threshold=0.92)
    await cache.initialize()

    vec = _make_unit_vec(0)
    await cache.set_entry(
        text="aaj office mein kaam accha laga",
        embedding=vec,
        reply="Bahut accha laga sunke!",
        sentiment="Positive",
        confidence=0.90,
        detected_language="hi-en",
        detected_script="Romanized-Indic",
    )

    # Cosine ~ 0.999 and even same sentiment, but negation token ("nahi") differs -> MUST block!
    near_vec = _make_unit_vec(0, secondary_idx=1, secondary_w=0.04)
    assert (
        await cache.get_semantic(
            text="aaj office mein kaam accha nahi laga",
            embedding=near_vec,
            sentiment="Positive",
            detected_language="hi-en",
            detected_script="Romanized-Indic",
        )
        is None
    )

    # Opposite sentiment -> MUST block
    assert (
        await cache.get_semantic(
            text="aaj office mein kaam accha laga",
            embedding=near_vec,
            sentiment="Negative",
            detected_language="hi-en",
            detected_script="Romanized-Indic",
        )
        is None
    )

    # Store negated query and verify matching negation token ("nahi") hits cleanly
    await cache.set_entry(
        text="aaj office mein kaam bilkul accha nahi laga",
        embedding=_make_unit_vec(2),
        reply="Koi baat nahi, kal behtar hoga.",
        sentiment="Negative",
        confidence=0.92,
        detected_language="hi-en",
        detected_script="Romanized-Indic",
    )
    neg_hit = await cache.get_semantic(
        text="aaj kaam office mein accha nahi laga",
        embedding=_make_unit_vec(2, secondary_idx=3, secondary_w=0.1),
        sentiment="Negative",
        detected_language="hi-en",
        detected_script="Romanized-Indic",
    )
    assert neg_hit is not None
    assert neg_hit.reply == "Koi baat nahi, kal behtar hoga."


@pytest.mark.parametrize(
    ("lang", "script", "pos_query", "neg_query", "expected_neg_tok"),
    [
        (
            "hi",
            "Devanagari",
            "आज ऑफिस में काम बहुत अच्छा लगा",
            "आज ऑफिस में काम अच्छा नहीं लगा",
            "नहीं",
        ),
        (
            "mr",
            "Devanagari",
            "आज मला कामावर खूप आनंद झाला आहे",
            "आज मला कामावर अजिबात आनंद झाला नाही",
            "नाही",
        ),
        (
            "bn",
            "Bengali",
            "আজকের দিনটা আমার কাছে অনেক ভালো লেগেছে",
            "আজকের দিনটা আমার কাছে ভালো লাগে না",
            "না",
        ),
        (
            "ta",
            "Tamil",
            "இன்று எனக்கு வேலை மிகவும் மகிழ்ச்சியாக இருந்தது",
            "இன்று எனக்கு வேலை மகிழ்ச்சியாக இல்லை",
            "இல்லை",
        ),
        (
            "te",
            "Telugu",
            "ఈ రోజు నాకు పని చాలా బాగా నచ్చింది",
            "ఈ రోజు నాకు పని అస్సలు బాగా లేదు",
            "లేదు",
        ),
    ],
)
async def test_native_script_negation_blocks_semantic_hit_per_language(
    lang: str,
    script: str,
    pos_query: str,
    neg_query: str,
    expected_neg_tok: str,
) -> None:
    fake_redis = FakeAsyncRedis()
    cache = SemanticCache(redis_client=fake_redis, similarity_threshold=0.92)
    await cache.initialize()

    vec = _make_unit_vec(0)
    await cache.set_entry(
        text=pos_query,
        embedding=vec,
        reply="Cached reply",
        sentiment="Positive",
        confidence=0.91,
        detected_language=lang,
        detected_script=script,
    )

    near_vec = _make_unit_vec(0, secondary_idx=1, secondary_w=0.04)  # cosine ~ 0.999 >= 0.92
    hit = await cache.get_semantic(
        text=neg_query,
        embedding=near_vec,
        sentiment="Positive",
        detected_language=lang,
        detected_script=script,
    )
    assert hit is None, f"Expected negation token {expected_neg_tok!r} ({lang}) to block cache hit"


async def test_lru_eviction_and_fail_open_on_redis_errors() -> None:
    fake_redis = FakeAsyncRedis()
    cache = SemanticCache(
        redis_client=fake_redis,
        max_semantic_entries=2,
        similarity_threshold=0.92,
    )
    await cache.initialize()

    v0 = _make_unit_vec(0)
    v1 = _make_unit_vec(1)
    v2 = _make_unit_vec(2)
    await cache.set_entry(
        "first query with four words", v0, "r0", "Positive", 0.9, "en", "Latin/English"
    )
    await cache.set_entry(
        "second query with four words", v1, "r1", "Positive", 0.9, "en", "Latin/English"
    )
    await cache.set_entry(
        "third query with four words", v2, "r2", "Positive", 0.9, "en", "Latin/English"
    )

    assert len(fake_redis.hashes["sem:v2:en:latin-english:entries"]) == 2
    assert (
        await cache.get_semantic(
            "first query variant four words", v0, "Positive", "en", "Latin/English"
        )
        is None
    )
    hit_q2 = await cache.get_semantic(
        "third query variant four words", v2, "Positive", "en", "Latin/English"
    )
    assert hit_q2 is not None
    assert hit_q2.reply == "r2"

    # Fail open on unexpected runtime timeouts
    fake_redis.fail_on_call = TimeoutError("simulated timeout")
    assert await cache.ping() is False
    assert await cache.get_exact("hello", "en", "Latin/English") is None
    assert (
        await cache.get_semantic(
            "third query variant four words", v2, "Positive", "en", "Latin/English"
        )
        is None
    )
    assert (
        await cache.set_entry(
            "fourth query with four words", v2, "r3", "Positive", 0.9, "en", "Latin/English"
        )
        is False
    )
