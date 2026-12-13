# Phase 0 Status Report — Indic Empathy AI

**Baseline:** Git commit `61e7ac9` on branch `main` (verified `2026-12-11`). No application code changed while authoring this report.

## 1. Goal and Scope

Indic Empathy AI accepts a user message in natural everyday text, classifies Positive vs. Negative sentiment locally, reuses prior replies via exact and semantic caching when safe, and returns a warm empathetic reply matching the user's language and script (`README.md`, `app/pipeline.py`). Phase 0 (`--profile v1_major`) scopes model training and UI support to **6 user languages**: Hindi (`hi`), Bengali (`bn`), Tamil (`ta`), Telugu (`te`), Marathi (`mr`), and Romanized Hinglish (`hi-en`) (`scripts/train_classifier.py`, `app/static/index.html`). Expanding `ai4bharat/IndicSentiment` to all 13 languages and adding Dravidian code-mix datasets remain gated behind `--profile all` for later phases (`scripts/train_classifier.py`).

## 2. Architecture

Request flow per `POST /chat` or `POST /predict` (`README.md`, `app/pipeline.py`):
`input text` → `NFKC normalize + detect (language, script) + extract negation tokens` → `Upstash Redis Exact Cache` → *(miss)* → `Gemini Embedding (768-d)` → `ONNX Runtime LR Classifier (< 1 ms CPU)` → `In-memory / Redis Semantic Cache` → *(miss)* → `Empathetic Reply LLM (Gemini/Gemma 4 → Groq backup → static script-matched fallback)` → `Cache write (only if degraded=False)` → `JSON reply`.

- **Stack (`pyproject.toml`, `Dockerfile`):** Python 3.11-slim runtime, FastAPI, Pydantic v2, `httpx`, `numpy`, `onnxruntime`, `upstash-redis`, plain HTML/CSS/JS frontend (zero Node/React build step).
- **Endpoints (`app/main.py`, `app/auth.py`, `app/memory.py`):**
  - `GET /`: single-screen UI (`app/static/index.html`) showing no technical telemetry (`cache_status`, scores, `/admin` links absent).
  - `POST /chat` and `POST /predict`: sentiment + cache + empathetic reply JSON (`ChatResponse`).
  - `GET /health`: classifier status, Redis reachability, config flags, plus stdlib Linux `/proc/self/status` (`VmRSS`/`VmHWM`) and cgroup memory stats (`memory_rss_mb`, `memory_peak_mb`, `container_memory_mb`).
  - `GET /admin`, `POST /admin/login`, `POST /admin/logout`: fail-closed developer Model Workbench gated by 24-hour stdlib HMAC-SHA256 `HttpOnly` cookies (when `ADMIN_PASSWORD` is non-empty).

## 3. Data

- **Sources in `v1_major` (`scripts/train_classifier.py`, local audit log):**
  - `ai4bharat/IndicSentiment` (`hi, bn, ta, te, mr` Parquet `test`+`validation` splits): **5,760** clean binary rows (**2,900** Positive / **2,860** Negative across **1,152** shared `group_id`s).
  - `shae2977/hinglish-youtube-sentiments-dataset`: **2,414** clean binary rows (**992** Pos / **1,422** Neg, **2,414** `group_id`s).
  - `Abhishek4896/hindi-english-code-mixed-tweets-sentiment`: **20** clean binary rows (**10** Pos / **10** Neg, **20** `group_id`s).
  - **Combined clean v1 pool:** **8,194** rows (**3,902** Pos / **4,292** Neg, **3,586** unique `group_id`s) after URL/@/RT cleanup and exact deduplication (`scripts/train_classifier.py`).
- **Leak-free splitting & deduplication (`scripts/train_classifier.py`, `artifacts/model_metadata.json`):** Translations of the same review share an English-review SHA-256 `group_id`. Before splitting, **29** near-duplicate pairs ($\cos \ge 0.95$) were merged into unified groups, followed by an 80/20 `StratifiedGroupKFold` split yielding **Train = 1,220** (`hinglish`: **840**, `indic_native`: **380**) and **Held-Out Test = 306** (`hinglish`: **210**, `indic_native`: **96**) from **1,526** cached `v1_major` rows with zero train/test group overlap (`README.md`, `artifacts/model_metadata.json`).
- **Cached embeddings (`data/embeddings_cache.npz`):** Holds **2,230** precomputed `768`-dim L2-normalized vectors (**6,472,912 bytes** / **6.17 MB**, `< 20 MB` Git tracking limit; covers **1,526** `v1_major` rows plus **704** earlier v2/Dravidian rows; `README.md`, `.gitignore`).

## 4. Models and Decisions

- **Embeddings (`app/embeddings.py`, `app/config.py`):** Google `gemini-embedding-001` truncated to **768** dimensions (L2-normalized). Free tier: `100 RPM / 30K TPM / 1,000 RPD` (`README.md`).
- **Chosen Classifier (`artifacts/model_metadata.json`):** Single `LogisticRegression(C=1.0, class_weight="balanced")` trained on all **1,220** train rows (`C=1.0` chosen from `[0.05..10.0]` via grouped 5-fold CV, scoring `0.8910` OOF Macro-F1). Exported to `artifacts/sentiment_classifier.onnx` (**8,065 bytes**) with ONNX Runtime parity verified at `atol=1e-5`.
- **Why simplest classifier was kept:** An earlier grouped 5-fold CV comparison on the **276**-row cached v1 subset (`scripts/compare_classifiers.py`, session transcript log) showed raw `LogisticRegression` within `0.0038` F1 of `PCA(64) + LR` (`0.8475` vs. `0.8513`) while producing the smallest artifact (**7.9 KB** vs. **196.1–662.7 KB**) and fastest CPU latency (**0.032 ms** vs. **0.043–0.221 ms**):

| Candidate (`n=276` early CV) | OOF Macro-F1 | ROC-AUC | Brier | ONNX (KB) | CPU (ms) | Source |
| :--- | :---: | :---: | :---: | ---: | ---: | :--- |
| `PCA(64) + HistGradientBoosting` | 0.8584 | 0.9133 | 0.1196 | `ValueError` | — | transcript / `compare_classifiers.py` |
| `PCA(64) + LogisticRegression` | 0.8513 | 0.9407 | 0.1197 | 196.1 | 0.043 | transcript / `compare_classifiers.py` |
| `PCA(128) + SVC(rbf, prob=True)` | 0.8478 | 0.9290 | 0.1093 | 510.5 | 0.085 | transcript / `compare_classifiers.py` |
| `LogisticRegression (tuned C=0.5)` | 0.8475 | 0.9234 | 0.1467 | 7.9 | 0.032 | transcript / `compare_classifiers.py` |
| `SVC(rbf, prob=True)` | 0.8369 | 0.9286 | 0.1089 | 620.1 | 0.221 | transcript / `compare_classifiers.py` |
| `CalibratedClassifierCV(LinearSVC)` | 0.8333 | 0.9357 | 0.1056 | 25.3 | 0.146 | transcript / `compare_classifiers.py` |

- **Reply LLM & Fallback Chain (`app/llm.py`, `app/config.py`, `README.md`):** Primary `gemma-4-26b-a4b-it` (`30 RPM / 14.4K RPD`, `thinkingLevel="MINIMAL"`, `maxOutputTokens=180`) → Backup Groq `openai/gpt-oss-20b` (`max_completion_tokens=512`, `reasoning_effort="low"`, bounded failover timeout inside `HTTP_TIMEOUT_SECONDS=20.0`) → Tier-3 static script-matched fallback (`degraded=True`, HTTP 200, never cached).

## 5. Results (`v1_major`, `README.md` & `artifacts/model_metadata.json`)

95% intervals use 2,000-sample bootstrap with Wilson 95% score bounds on `1.0` boundary slices (`bootstrap_2000_with_wilson_95_at_boundary`). Live production accuracy and latency on user conversations are **not measured**.

| Split | Subset | Rows | Macro-F1 (95% CI) | Accuracy (95% CI) | ROC-AUC (95% CI) | Brier Score (95% CI) |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| **5-Fold CV (OOF)** | **Overall** | **1,220** | **0.8910** `[0.8729, 0.9074]` | **0.8910** `[0.8723, 0.9073]` | **0.9527** `[0.9414, 0.9625]` | **0.0974** `[0.0903, 0.1054]` |
| 5-Fold CV (OOF) | `hinglish` | 840 | 0.8535 `[0.8296, 0.8762]` | 0.8536 `[0.8281, 0.8759]` | 0.9222 `[0.9041, 0.9380]` | 0.1195 `[0.1098, 0.1298]` |
| 5-Fold CV (OOF) | `indic_native` | 380 | 0.9737 `[0.9553, 0.9894]` | 0.9737 `[0.9522, 0.9856]` | 0.9974 `[0.9945, 0.9993]` | 0.0486 `[0.0420, 0.0561]` |
| 5-Fold CV (OOF) | `indic_native: hi` | 77 | 0.9609 `[0.9085, 1.0000]` | 0.9610 `[0.8916, 0.9867]` | 0.9946 `[0.9819, 1.0000]` | 0.0416 `[0.0258, 0.0601]` |
| 5-Fold CV (OOF) | `indic_native: bn` | 82 | 0.9756 `[0.9383, 1.0000]` | 0.9756 `[0.9154, 0.9933]` | 0.9952 `[0.9838, 1.0000]` | 0.0510 `[0.0360, 0.0700]` |
| 5-Fold CV (OOF) | `indic_native: ta` | 72 | 0.9581 `[0.9026, 1.0000]` | 0.9583 `[0.8845, 0.9857]` | 0.9969 `[0.9884, 1.0000]` | 0.0568 `[0.0417, 0.0750]` |
| 5-Fold CV (OOF) | `indic_native: te` | 74 | 1.0000 `[0.9507, 1.0000]` | 1.0000 `[0.9507, 1.0000]` | 1.0000 `[0.9507, 1.0000]` | 0.0397 `[0.0302, 0.0500]` |
| 5-Fold CV (OOF) | `indic_native: mr` | 75 | 0.9733 `[0.9326, 1.0000]` | 0.9733 `[0.9079, 0.9927]` | 0.9993 `[0.9957, 1.0000]` | 0.0543 `[0.0415, 0.0687]` |
| **Held-Out Test (20%)** | **Overall** | **306** | **0.9183** `[0.8879, 0.9477]` | **0.9183** `[0.8822, 0.9441]` | **0.9625** `[0.9417, 0.9810]` | **0.0902** `[0.0759, 0.1051]` |
| Held-Out Test (20%) | `hinglish` | 210 | 0.8857 `[0.8380, 0.9274]` | 0.8857 `[0.8356, 0.9220]` | 0.9361 `[0.9014, 0.9663]` | 0.1132 `[0.0937, 0.1330]` |
| Held-Out Test (20%) | `indic_native` | 96 | 0.9896 `[0.9682, 1.0000]` | 0.9896 `[0.9433, 0.9982]` | 0.9996 `[0.9974, 1.0000]` | 0.0399 `[0.0294, 0.0523]` |
| Held-Out Test (20%) | `indic_native: hi` | 19 | 1.0000 `[0.8318, 1.0000]` | 1.0000 `[0.8318, 1.0000]` | 1.0000 `[0.8318, 1.0000]` | 0.0352 `[0.0158, 0.0604]` |
| Held-Out Test (20%) | `indic_native: bn` | 14 | 1.0000 `[0.7847, 1.0000]` | 1.0000 `[0.7847, 1.0000]` | 1.0000 `[0.7847, 1.0000]` | 0.0441 `[0.0208, 0.0710]` |
| Held-Out Test (20%) | `indic_native: ta` | 22 | 1.0000 `[0.8513, 1.0000]` | 1.0000 `[0.8513, 1.0000]` | 1.0000 `[0.8513, 1.0000]` | 0.0276 `[0.0126, 0.0465]` |
| Held-Out Test (20%) | `indic_native: te` | 20 | 1.0000 `[0.8389, 1.0000]` | 1.0000 `[0.8389, 1.0000]` | 1.0000 `[0.8389, 1.0000]` | 0.0290 `[0.0148, 0.0484]` |
| Held-Out Test (20%) | `indic_native: mr` | 21 | 0.9524 `[0.8444, 1.0000]` | 0.9524 `[0.7733, 0.9915]` | 1.0000 `[0.8454, 1.0000]` | 0.0649 `[0.0312, 0.1074]` |

- **Limits and caveats:** Training/test data only comes from `IndicSentiment` product reviews and Hinglish YouTube/tweet comments (`scripts/train_classifier.py`); held-out native slices have **14–22** rows per language with wide CIs; only **1,526** of **8,194** v1 rows are embedded due to the Gemini `1,000` RPD cap; no dedicated conversational, empathetic-reply quality, or 3-class (Pos/Neg/Neutral) evaluation set exists yet (`train_classifier.py` drops Neutral labels).

## 6. Cache Design

- **Keying & Hardening (`app/cache.py`, `app/text_utils.py`):** Exact lookup uses `exact:v2:{lang}:{script}:{sha256}`. Semantic lookup partitions entries into `sem:v2:{lang}:{script}` buckets (default `SEMANTIC_CACHE_MODE=script_partitioned`, `500` LRU cap, `7`-day TTL), requires cosine similarity $\ge 0.92$, skips queries with `< 4` tokens, requires identical classifier sentiment, and blocks hits if NFKC-normalized negation tokens differ (`nahi, nai, na, mat, not, illa, kaadu, nahin` + native `नहीं, नही, ना, मत, नाही, না, নেই, இல்லை, வேண்டாம், లేదు, వద్దు`).
- **Startup & Fail-Open (`app/cache.py`):** Startup probes `SET`/`GET`/`DELETE` on Upstash Redis (`startup:v1:rw_check`), disabling cache cleanly (`cache_status="bypassed"`) on `NOPERM`/errors, and rebuilds the in-memory index from `sem:v2:buckets`.
- **Offline Mock Benchmark (`README.md`, `scripts/benchmark.py --offline-mock` — NOT real LLM latency):** Simulated ~45 ms embed + ~180 ms LLM delays + in-memory Redis mock (12 queries total, 4 LLM calls, 66.7% saved); live Render latency p50/p95 is **not measured**.

| Phase (Offline Mock) | Queries | Cache Hit Rate | Mean Total (ms) | p50 (ms) | p95 (ms) | Mean LLM (ms) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| Cold (Fresh LLM) | 4 | 0% | 261.23 | 264.57 | 282.14 | 192.44 |
| Exact Cache Hit | 4 | 100% | 0.58 | 0.61 | 0.67 | 0.00 |
| Semantic Cache Hit | 4 | 100% | 58.83 | 58.93 | 62.41 | 0.00 |

## 7. Deployment

- **GitHub & CI (`.github/workflows/ci.yml`):** Repo on `main` (`61e7ac9`). GitHub Actions runs two jobs on push/PR: `lint-and-test` (`ruff check`, `ruff format --check`, `python -m pytest -v`, `scripts/benchmark.py --offline-mock`) and `docker-build` (`Dockerfile`).
- **Docker & Render (`Dockerfile`, `render.yaml`, `.dockerignore`):** Two-stage `python:3.11-slim` container binding `0.0.0.0:$PORT`, excluding `data/`, `tests/`, `.env`, `.agents/`, `.venv/`. Configured for Render Free (`512 MB` RAM limit, `healthCheckPath: /health`). Render cold-start latency is **not measured**.
- **Environment Variables (`app/config.py`, `.env.example`, `render.yaml`):** `GEMINI_API_KEY`, `GEMINI_EMBEDDING_MODEL`, `GEMINI_EMBEDDING_DIM`, `GEMINI_CHAT_MODEL`, `GROQ_API_KEY`, `GROQ_MODEL`, `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN`, `SEMANTIC_CACHE_MODE`, `SEMANTIC_SIMILARITY_THRESHOLD`, `CACHE_TTL_SECONDS`, `MAX_SEMANTIC_ENTRIES`, `MODEL_PATH`, `MODEL_METADATA_PATH`, `HTTP_TIMEOUT_SECONDS`, `REDIS_TIMEOUT_SECONDS`, `LOG_LEVEL`, `ADMIN_USERNAME`, `ADMIN_PASSWORD`, `ADMIN_SESSION_SECRET`.
- **Upstash & Gemini Quotas (`README.md`, `app/pipeline.py`):** HTTP 429 on `gemini-embedding-001` (`1,000` RPD) degrades to a Neutral Tier-3 script-matched fallback (`cache_status="bypassed"`, uncached); HTTP 429 on Gemma 4 fails over to Groq then Tier-3 static fallback.
- **Measured RAM:** `docker stats` RAM is **not measured** (Docker Desktop absent locally) and Render container RAM (`container_memory_mb` in `/health`) is **not measured** here. Local Windows Python `uvicorn` worker RSS was measured via PowerShell (`WorkingSet64`, transcript line 568): **148.71 MB** idle and **148.94 MB** after 20 requests (`child_count=2`).

## 8. Testing

- **Pytest (`pytest -v` on `61e7ac9`):** **34 passed**, `0` failed, `0` skipped, `1` Starlette `httpx` deprecation warning (`320.86s`):
  - `tests/test_api.py` (9): `/`, `/health`, `/chat`, fail-closed `/admin` cookie login/logout, memory `/proc` & cgroup parsing, LR CV export, Wilson CI bounds.
  - `tests/test_cache.py` (11): Redis RW probe, index rebuild, `0.92` threshold, `< 4` token skip, Roman & 5 native negation guards, LRU eviction, fail-open.
  - `tests/test_classifier.py` (5): ONNX latency & dimension check, Gemini embed normalization & 429 handling.
  - `tests/test_llm_fallback.py` (4): Gemini primary, Groq `openai/gpt-oss-20b` failover, dual-429 fallback, missing-key gentle-neutral prompt.
  - `tests/test_text_utils.py` (5): normalization, cache keys, cleaning boilerplate, script detection, negation extraction.
- **Ruff (`61e7ac9`):** `ruff check .` → `All checks passed!`; `ruff format --check .` → `23 files already formatted`.

## 9. Comparison Table Templates (Later Phases)

### Embeddings: Gemini API vs. Self-Hosted Encoder
*(Phase 0 1,526-row split in `artifacts/encoder_benchmark.json`; live Windows `uvicorn` `WorkingSet64` RSS measured across 15 requests.)*

| Encoder | Overall F1 | Hinglish F1 | Native F1 | CPU Single p95 (ms) | Windows `uvicorn` RSS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `gemini-embedding-001` (Phase 0 baseline, `README.md`) | **0.9183** | **0.8857** | **0.9896** | External API | `199.53` idle → `213.39` active |
| `intfloat/multilingual-e5-small` (`int8` ONNX, `1,526` split) | 0.7612 | 0.6951 | 0.9060 | 310.07 | `554.84` idle → `570.83` active |
| `intfloat/multilingual-e5-small` (`13,446` real-text split) | 0.8257 | 0.7940 | 0.9117 | 310.07 | `554.84` idle → `570.83` active |
| `google/muril-base-cased` (`fp32` CPU, `1,526` split) | 0.6875 | 0.6520 | 0.7625 | 354.00 | not deployed (`953.5 MB` weights) |

### Classifier Candidates (Full Dataset Benchmark)
| Classifier | Overall Macro-F1 | Hinglish F1 | Native F1 | ONNX Size (KB) | CPU p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LogisticRegression` (Phase 0, `artifacts/model_metadata.json`) | 0.9183 | 0.8857 | 0.9896 | 8.07 | not measured |
| `PCA(64) + LogisticRegression` | pending | pending | pending | pending | pending |
| `CalibratedClassifierCV(LinearSVC)` | pending | pending | pending | pending | pending |
| `SVC(rbf, probability=True)` | pending | pending | pending | pending | pending |

### Language ID (Per Language — Phase 1, `artifacts/lid_metadata.json`)
| Language | LID F1 (`Char TF-IDF + LR`, 95% CI) | Support (`n`) | IndicLID Baseline F1 | LID CPU Latency (ms) |
| :--- | :--- | ---: | :---: | :---: |
| **Overall** | **0.9560** `[0.9514, 0.9604]` | 7,859 | pending | `p50 0.862 / p95 3.715` |
| `hi` | 0.9479 `[0.9405, 0.9547]` | 1,988 | pending | `p50 0.862 / p95 3.715` |
| `bn` | 0.9533 `[0.9439, 0.9625]` | 998 | pending | `p50 0.862 / p95 3.715` |
| `ta` | 0.9653 `[0.9566, 0.9730]` | 993 | pending | `p50 0.862 / p95 3.715` |
| `te` | 0.9400 `[0.9293, 0.9509]` | 994 | pending | `p50 0.862 / p95 3.715` |
| `mr` | 0.9461 `[0.9393, 0.9527]` | 1,986 | pending | `p50 0.862 / p95 3.715` |
| `en` | 0.9830 `[0.9766, 0.9885]` | 900 | pending | `p50 0.862 / p95 3.715` |

### Transliteration (Aksharantar `n=2,000`/lang — Phase 2, `artifacts/xlit_metadata.json`)
| Language | `en2indic` Top-1 Acc / CER | `indic2en` Top-1 Acc / CER | Windows `uvicorn` RSS (MB) | Uncached Single-Word p95 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `hi` | 0.5780 / 0.0988 | 0.6250 / 0.0820 | `199.53` idle → `213.39` active | `39.33` (`en2in`) / `40.96` (`in2en`) |
| `bn` | 0.5575 / 0.1126 | 0.5070 / 0.1342 | `199.53` idle → `213.39` active | `39.33` (`en2in`) / `40.96` (`in2en`) |
| `ta` | 0.6620 / 0.0733 | 0.5375 / 0.0872 | `199.53` idle → `213.39` active | `39.33` (`en2in`) / `40.96` (`in2en`) |
| `te` | 0.7250 / 0.0530 | 0.6490 / 0.0575 | `199.53` idle → `213.39` active | `39.33` (`en2in`) / `40.96` (`in2en`) |
| `mr` | 0.6140 / 0.0874 | 0.6255 / 0.0860 | `199.53` idle → `213.39` active | `39.33` (`en2in`) / `40.96` (`in2en`) |

## 10. Known Issues and Next Steps

- **Completed Phases (`0–3`):** Phase 0 (`61e7ac9`), Phase 1 Language/Script ID + Normalization (`c6c85fc`), Phase 2 Self-Hosted IndicXlit `CTranslate2 int8` (`ead6e4c`), and Phase 3 Local Encoder Benchmark & Memory Study (`artifacts/encoder_benchmark.json`, `artifacts/local_model_metadata.json`, `67` tests passing) are complete.
- **Phase 3 Conclusion:** `gemini-embedding-001` (`0.9183` F1, `~213 MB` RSS) remains the default backend on `512 MB` Render Free because `multilingual-e5-small` (`250k`-vocab XLM-R tokenizer `+249.96 MB`) pushed Windows `uvicorn` RSS to `554.84–570.83 MB` and scored lower on Hinglish even after SentiMix scaling (`0.7940` vs `0.8857`); `EMBEDDING_BACKEND=local` remains opt-in for `>= 1 GB` RAM hosts.
- **Remaining Known Issues & Next Step (Optional Phase 4):** Classifier still lacks a 3-class Neutral/abstain band and dedicated conversational evaluation set; live Linux Render container RAM and Locust load p50/p95 can be captured whenever deployed.
