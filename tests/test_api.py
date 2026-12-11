"""API & training integration tests for /health, /chat, /predict, cache guards, and LR CV."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import respx
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.memory import read_memory_stats
from app.text_utils import l2_normalize
from scripts import train_classifier
from tests.conftest import FakeAsyncRedis


def _make_settings(
    artifacts: tuple[Path, Path],
    *,
    admin_username: str = "admin",
    admin_password: str = "",
    admin_session_secret: str = "",
) -> Settings:
    onnx_path, meta_path = artifacts
    return Settings(
        _env_file=None,
        gemini_api_key="test-gemini-key",
        groq_api_key="",
        upstash_redis_rest_url="",
        upstash_redis_rest_token="",
        model_path=str(onnx_path),
        model_metadata_path=str(meta_path),
        semantic_cache_mode="script_partitioned",
        semantic_similarity_threshold=0.92,
        admin_username=admin_username,
        admin_password=admin_password,
        admin_session_secret=admin_session_secret,
    )


def test_health_and_root_ui(test_onnx_artifacts: tuple[Path, Path]) -> None:
    fake_redis = FakeAsyncRedis()
    app = create_app(_make_settings(test_onnx_artifacts), redis_client=fake_redis)
    with TestClient(app) as client:
        root_res = client.get("/")
        assert root_res.status_code == 200
        assert "text/html" in root_res.headers["content-type"]
        assert "Indic Empathy AI" in root_res.text
        assert "Every feeling deserves to be understood." in root_res.text
        assert "Share your thoughts" in root_res.text
        for lang_label in ("Hinglish", "हिंदी", "বাংলা", "தமிழ்", "తెలుగు", "मराठी"):
            assert lang_label in root_res.text
        for forbidden in (
            "More Details / Show Score",
            "/admin",
            "cache_status",
            "latency_ms",
            "bubble-row",
        ):
            assert forbidden not in root_res.text

        health_res = client.get("/health")
        assert health_res.status_code == 200
        body = health_res.json()
        assert body["status"] == "ok"
        assert body["classifier_loaded"] is True
        assert body["redis_configured"] is True
        assert body["redis_reachable"] is True
        assert body["semantic_cache_mode"] == "script_partitioned"
        for key in ("memory_rss_mb", "memory_peak_mb", "container_memory_mb"):
            assert key in body
            assert body[key] is None or isinstance(body[key], float)


@respx.mock
def test_startup_noperm_falls_back_to_no_cache_and_still_serves_200(
    test_onnx_artifacts: tuple[Path, Path],
) -> None:
    fake_redis = FakeAsyncRedis()
    fake_redis.fail_on_set = RuntimeError("NOPERM read-only token")
    pos_vec = l2_normalize([1.0] + [0.0] * 767).tolist()

    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"
    ).mock(return_value=httpx.Response(200, json={"embedding": {"values": pos_vec}}))
    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemma-4-26b-a4b-it:generateContent"
    ).mock(
        return_value=httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "Wah bahut badhiya yaar!"}]}}]},
        )
    )

    app = create_app(_make_settings(test_onnx_artifacts), redis_client=fake_redis)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["redis_configured"] is False
        assert health["redis_reachable"] is None

        res = client.post("/chat", json={"text": "yaar aaj office mein bahut accha laga"})
        assert res.status_code == 200
        body = res.json()
        assert body["cache_status"] == "bypassed"
        assert body["provider"] == "gemini"
        assert body["degraded"] is False


@respx.mock
def test_chat_exact_hit_semantic_hit_negation_guard_and_short_skip(
    test_onnx_artifacts: tuple[Path, Path],
) -> None:
    fake_redis = FakeAsyncRedis()
    neg_vec_1 = [-1.0] + [0.0] * 767
    neg_vec_2 = l2_normalize([-0.98, 0.19] + [0.0] * 766).tolist()  # cosine ~ 0.98 >= 0.92

    def embed_side_effect(request: httpx.Request) -> httpx.Response:
        req_json = json.loads(request.content)
        text = req_json["content"]["parts"][0]["text"]
        vec = neg_vec_1 if "kharab" in text else neg_vec_2
        return httpx.Response(200, json={"embedding": {"values": vec}})

    embed_route = respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"
    ).mock(side_effect=embed_side_effect)

    llm_route = respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemma-4-26b-a4b-it:generateContent"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "Koi baat nahi yaar, kal sab theek ho jayega!"}]
                        }
                    }
                ]
            },
        )
    )

    app = create_app(_make_settings(test_onnx_artifacts), redis_client=fake_redis)
    with TestClient(app) as client:
        # 1. Fresh Hinglish query (>= 4 tokens)
        r1 = client.post("/chat", json={"text": "yaar aaj office mein bahut kharab laga"})
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["sentiment"] == "Negative"
        assert b1["detected_script"] == "Romanized-Indic"
        assert b1["cache_status"] == "fresh"
        assert b1["provider"] == "gemini"
        assert embed_route.call_count == 1
        assert llm_route.call_count == 1

        # 2. Exact repeat via /predict alias -> 0 embed calls, 0 LLM calls
        r2 = client.post("/predict", json={"text": "  yaar aaj office mein bahut kharab laga "})
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["cache_status"] == "exact_hit"
        assert b2["provider"] == "cache"
        assert embed_route.call_count == 1
        assert llm_route.call_count == 1

        # 3. Same (language, script) paraphrase >= 4 tokens, cosine ~ 0.98 >= 0.92 -> semantic_hit!
        r3 = client.post("/chat", json={"text": "yaar aaj office mein bahut bura laga"})
        assert r3.status_code == 200
        b3 = r3.json()
        assert b3["cache_status"] == "semantic_hit"
        assert b3["provider"] == "cache"
        assert b3["semantic_match"] is not None
        assert b3["semantic_match"]["similarity"] >= 0.92
        assert embed_route.call_count == 2
        assert llm_route.call_count == 1

        # 4. Negation token ("nahi") differs -> blocked! Calls LLM cleanly
        r4 = client.post("/chat", json={"text": "yaar aaj office mein maza nahi aaya"})
        assert r4.status_code == 200
        b4 = r4.json()
        assert b4["cache_status"] == "fresh"
        assert b4["provider"] == "gemini"
        assert llm_route.call_count == 2

        # 5. Short query (< 4 tokens) -> skips semantic lookup and calls LLM
        r5 = client.post("/chat", json={"text": "yaar bura laga"})
        assert r5.status_code == 200
        assert r5.json()["cache_status"] == "fresh"
        assert llm_route.call_count == 3


@respx.mock
def test_quota_429_degrades_gracefully_and_does_not_poison_cache(
    test_onnx_artifacts: tuple[Path, Path],
) -> None:
    fake_redis = FakeAsyncRedis()
    pos_vec = l2_normalize([1.0] + [0.0] * 767).tolist()

    # Case A: Embedding 429 -> HTTP 200 degraded fallback, nothing written to cache
    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"
    ).mock(return_value=httpx.Response(429, text="RESOURCE_EXHAUSTED"))

    app = create_app(_make_settings(test_onnx_artifacts), redis_client=fake_redis)
    with TestClient(app) as client:
        r_emb_429 = client.post("/chat", json={"text": "Yaar aaj bahut thak gaya"})
        assert r_emb_429.status_code == 200
        b_emb = r_emb_429.json()
        assert b_emb["degraded"] is True
        assert b_emb["provider"] == "fallback"
        assert b_emb["cache_status"] == "bypassed"
        assert b_emb["detected_script"] == "Romanized-Indic"
        assert "exact:v2:" not in "".join(fake_redis.kv.keys())

    # Case B: Embedding succeeds, LLM 429 -> HTTP 200 degraded fallback, still NOT cached
    respx.clear()
    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"
    ).mock(return_value=httpx.Response(200, json={"embedding": {"values": pos_vec}}))
    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemma-4-26b-a4b-it:generateContent"
    ).mock(return_value=httpx.Response(429, text="quota exceeded"))

    with TestClient(app) as client:
        r_llm_429 = client.post("/chat", json={"text": "Machan semma happy da!"})
        assert r_llm_429.status_code == 200
        b_llm = r_llm_429.json()
        assert b_llm["sentiment"] == "Positive"
        assert b_llm["degraded"] is True
        assert b_llm["provider"] == "fallback"
        assert b_llm["cache_status"] == "bypassed"
        assert len(fake_redis.sets.get("sem:v2:buckets", set())) == 0


def test_train_and_export_balanced_lr_per_source_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify train_and_export trains balanced LR via grouped 5-fold CV & writes per-source F1."""
    monkeypatch.setattr(train_classifier, "ARTIFACTS_DIR", tmp_path)
    orig_bootstrap = train_classifier._bootstrap_ci
    monkeypatch.setattr(
        train_classifier,
        "_bootstrap_ci",
        lambda y_true, y_prob, metric_fn, n_boot=200, seed=42, **kwargs: orig_bootstrap(
            y_true, y_prob, metric_fn, n_boot=min(n_boot, 200), seed=seed, **kwargs
        ),
    )
    rng = np.random.default_rng(7)
    dim = 768
    n_total = 160
    sources = ["indic_native"] * 80 + ["hinglish"] * 80
    languages = (["hi", "bn", "ta", "te", "mr"] * 16) + (["hi-en"] * 80)
    labels = np.tile([0, 1], n_total // 2).astype(int)
    pos_dir = l2_normalize(rng.normal(size=dim).astype(np.float32))
    embeddings = rng.normal(scale=0.35, size=(n_total, dim)).astype(np.float32)
    for i in range(n_total):
        embeddings[i] += (0.5 if labels[i] == 1 else -0.5) * pos_dir
    embeddings = l2_normalize(embeddings)
    group_ids = [f"grp_{i}" for i in range(n_total)]

    train_classifier.train_and_export(
        embeddings=embeddings,
        labels=labels,
        sources=sources,
        languages=languages,
        group_ids=group_ids,
        dim=dim,
        is_smoke_artifact=False,
        dataset_summary={"indic_native": 80, "hinglish": 80},
    )

    meta = json.loads((tmp_path / "model_metadata.json").read_text(encoding="utf-8"))
    assert (tmp_path / "sentiment_classifier.onnx").exists()
    assert meta["class_weight"] == "balanced"
    assert "LogisticRegression" in meta["architecture"]
    assert "cv_5fold_oof_metrics" in meta
    assert set(meta["cv_5fold_oof_metrics"]["per_source"]) == {"hinglish", "indic_native"}
    assert set(meta["test_metrics"]["per_source"]) == {"hinglish", "indic_native"}
    assert set(meta["test_metrics"]["per_language"]) == {"bn", "hi", "mr", "ta", "te"}
    assert len(meta["test_metrics"]["macro_f1_ci95"]) == 2
    assert len(meta["test_metrics"]["accuracy_ci95"]) == 2
    assert len(meta["test_metrics"]["per_source"]["hinglish"]["macro_f1_ci95"]) == 2


def test_wilson_boundary_ci_never_1_to_1_and_indic_round_robin_400() -> None:
    # Even at 100% accuracy/F1 (n=20), CI lower bound must be < 1.0 (no [1.0, 1.0])
    y = np.array([0, 1] * 10, dtype=int)
    probs = np.array([0.05, 0.95] * 10, dtype=np.float32)
    sources = ["indic_native"] * 20
    langs = ["hi", "bn", "ta", "te", "mr"] * 4
    m = train_classifier._evaluate_probs(probs, y, sources, languages=langs, include_ci=True)
    assert m["macro_f1"] == 1.0
    assert m["macro_f1_ci95"][0] < 1.0
    assert m["roc_auc_ci95"][0] < 1.0
    assert m["accuracy_ci95"][0] < 1.0
    assert m["per_language"]["hi"]["macro_f1_ci95"][0] < 1.0

    # Verify _prioritize_uncached_rows across indic_native selects 80 per language (40 pos + 40 neg)
    rows = []
    for lang in ("hi", "bn", "ta", "te", "mr"):
        for i in range(100):
            rows.append(
                train_classifier.SampleRow(
                    text=f"{lang}_{i}",
                    label=i % 2,
                    source="indic_native",
                    language=lang,
                    group_id=f"g_{i}",
                )
            )
    picked = train_classifier._prioritize_uncached_rows(rows)[:400]
    assert len(picked) == 400
    for lang in ("hi", "bn", "ta", "te", "mr"):
        lang_rows = [r for r in picked if r.language == lang]
        assert len(lang_rows) == 80
        assert sum(r.label == 1 for r in lang_rows) == 40
        assert sum(r.label == 0 for r in lang_rows) == 40


def test_read_memory_stats_proc_and_cgroups(tmp_path: Path) -> None:
    proc_file = tmp_path / "status"
    proc_file.write_text(
        "Name:\tuvicorn\nVmPeak:\t  210000 kB\nVmRSS:\t  153600 kB\nVmHWM:\t  168960 kB\n",
        encoding="utf-8",
    )
    v2_file = tmp_path / "memory.current"
    v2_file.write_text(str(200 * 1024 * 1024 + 524288), encoding="utf-8")  # 200.5 MiB
    v1_file = tmp_path / "memory.usage_in_bytes"
    v1_file.write_text(str(128 * 1024 * 1024), encoding="utf-8")

    stats_v2 = read_memory_stats(
        proc_status_path=proc_file,
        cgroup_v2_path=v2_file,
        cgroup_v1_path=v1_file,
    )
    assert stats_v2 == {
        "memory_rss_mb": 150.0,
        "memory_peak_mb": 165.0,
        "container_memory_mb": 200.5,
    }

    # Cgroup v2 missing or non-numeric ('max') falls back cleanly to cgroup v1
    v2_file.write_text("max\n", encoding="utf-8")
    stats_v1 = read_memory_stats(
        proc_status_path=proc_file,
        cgroup_v2_path=v2_file,
        cgroup_v1_path=v1_file,
    )
    assert stats_v1["container_memory_mb"] == 128.0

    # Non-Linux / missing files safely return None across all fields
    missing = read_memory_stats(
        proc_status_path=tmp_path / "missing_proc",
        cgroup_v2_path=tmp_path / "missing_v2",
        cgroup_v1_path=tmp_path / "missing_v1",
    )
    assert missing == {
        "memory_rss_mb": None,
        "memory_peak_mb": None,
        "container_memory_mb": None,
    }


def test_admin_auth_fail_closed_when_password_empty(test_onnx_artifacts: tuple[Path, Path]) -> None:
    fake_redis = FakeAsyncRedis()
    app = create_app(
        _make_settings(test_onnx_artifacts, admin_password=""),
        redis_client=fake_redis,
    )
    with TestClient(app) as client:
        res = client.get("/admin")
        assert res.status_code == 200
        assert "Admin login disabled: set ADMIN_PASSWORD in environment variables" in res.text
        assert "Pipeline Inspector" not in res.text

        login_form = client.post(
            "/admin/login",
            data={"username": "admin", "password": ""},
            follow_redirects=False,
        )
        assert login_form.status_code == 401
        assert "admin_session" not in client.cookies

        login_json = client.post(
            "/admin/login",
            json={"username": "admin", "password": "anything"},
            headers={"Accept": "application/json"},
        )
        assert login_json.status_code == 401


def test_admin_login_cookie_workbench_and_logout(test_onnx_artifacts: tuple[Path, Path]) -> None:
    fake_redis = FakeAsyncRedis()
    app = create_app(
        _make_settings(
            test_onnx_artifacts,
            admin_username="admin",
            admin_password="super-secret-pass",
            admin_session_secret="extra-hmac-secret",
        ),
        redis_client=fake_redis,
    )
    with TestClient(app) as client:
        # 1. Unauthenticated GET /admin shows login gate, not workbench
        gate_res = client.get("/admin")
        assert gate_res.status_code == 200
        assert "Model Workbench Sign In" in gate_res.text
        assert "Pipeline Inspector" not in gate_res.text

        # 2. Invalid credentials rejected with 401
        bad_res = client.post(
            "/admin/login",
            data={"username": "admin", "password": "wrong"},
            follow_redirects=False,
        )
        assert bad_res.status_code == 401
        assert "Invalid username or password." in bad_res.text
        assert "admin_session" not in client.cookies

        # 3. Behind HTTPS proxy, Secure attribute is set on the cookie
        https_res = client.post(
            "/admin/login",
            data={"username": "admin", "password": "super-secret-pass"},
            headers={"x-forwarded-proto": "https"},
            follow_redirects=False,
        )
        assert https_res.status_code == 303
        https_cookie = https_res.headers.get("set-cookie", "")
        assert "Secure" in https_cookie

        # 4. Standard login sets HttpOnly SameSite=Lax cookie & unlocks /admin workbench
        ok_res = client.post(
            "/admin/login",
            data={"username": "admin", "password": "super-secret-pass"},
            follow_redirects=False,
        )
        assert ok_res.status_code == 303
        assert ok_res.headers["location"] == "/admin"
        set_cookie = ok_res.headers.get("set-cookie", "")
        assert "admin_session=" in set_cookie
        assert "HttpOnly" in set_cookie
        assert "SameSite=lax" in set_cookie.replace("Lax", "lax")

        workbench_res = client.get("/admin")
        assert workbench_res.status_code == 200
        assert "Pipeline Inspector" in workbench_res.text
        assert "Re-send Exact" in workbench_res.text

        # 5. Logout clears cookie and revokes workbench access
        logout_res = client.post("/admin/logout", follow_redirects=False)
        assert logout_res.status_code == 303
        assert logout_res.headers["location"] == "/admin"

        after_logout = client.get("/admin")
        assert after_logout.status_code == 200
        assert "Model Workbench Sign In" in after_logout.text
        assert "Pipeline Inspector" not in after_logout.text
