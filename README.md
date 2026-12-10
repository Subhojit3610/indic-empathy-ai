# Indic Empathy AI

A lightweight, 100% free-tier **Multilingual Indic & Code-Mixed Sentiment Companion** deployed with **ONNX Runtime** CPU inference, **Google `gemini-embedding-001`** (768-dim MRL), hardened **Upstash Redis** exact + semantic caching, and **context-aware script-mirrored empathetic replies**.

---

## Architecture

```text
POST /chat or /predict
  │
  ├─► 1. Normalize (NFKC) + Detect (language, script) + Negation Tokens (Romanized & Native Indic)
  │
  ├─► 2. Upstash Redis Exact Cache (exact:v2:{lang}:{script}:{sha256}) ──[HIT]──► HTTP 200 (0 embed, 0 LLM)
  │
  ├─► 3. Gemini Embedding API (gemini-embedding-001, 768-dim, L2-normalized)
  │        └─[429 / No Key]──► Graceful HTTP 200 Script-Matched Fallback (not cached)
  │
  ├─► 4. Local ONNX Runtime Classifier (<1 ms CPU, zipmap=False) ──► Positive / Negative + %
  │
  ├─► 5. Hardened Semantic Cache (same (lang, script) bucket, >= 4 tokens, cosine >= 0.92,
  │      same sentiment, matching negation tokens, startup index rebuilt from Redis)
  │        └─[HIT]──► HTTP 200 (0 LLM calls, matched query + cosine similarity returned)
  │
  └─► 6. Empathetic Reply LLM (Gemma 4 / Gemini -> Groq Backup -> Tier-3 Static Fallback)
           └─► Write Exact + Semantic Cache (skipped when degraded=True)
```

---

## 100% Free-Tier & Zero-Billing Guarantee

Every external dependency works without a credit card or billing account:

| Component | Service / Model | Free-Tier Allowance |
| :--- | :--- | :--- |
| **Embeddings** | Google AI Studio `gemini-embedding-001` (`768`-dim) | 100 RPM / 30K TPM / 1,000 RPD |
| **Local Classifier** | `LogisticRegression(C=5.0, class_weight="balanced")` exported to ONNX Runtime | Unlimited local CPU (<1 ms) |
| **Primary Reply LLM** | Google AI Studio `gemma-4-26b-a4b-it` (fallback: `gemini-3.5-flash-lite`) | 30 RPM / 14.4K RPD |
| **Optional Backup LLM** | Groq Free Tier (`GROQ_MODEL`, e.g. `llama-3.1-8b-instant`) | 30 RPM / 1,000–14,400 RPD |
| **Semantic Cache** | Upstash Redis Free Tier (Standard Read-Write REST token) | 250 MB / 500K commands/mo |
| **Cloud Host** | Render Free Web Service (512 MB RAM) | Lean container |

On startup, `SemanticCache.initialize()` verifies `SET`/`GET`/`DELETE` permissions on Redis and rebuilds the in-memory semantic index from `sem:v2:buckets`. If Redis is unconfigured or lacks write permissions (`NOPERM`), the service falls back cleanly to no-cache mode (`cache_status="bypassed"`).

---

## Phase 0 Evaluation Metrics (`v1_major`: `indic_native` + `hinglish`)

- **Rows used:** **1,526** cached `v1_major` rows (`hinglish`: 1,050, `indic_native` across `hi, bn, ta, te, mr`: 476; 29 near-duplicate pairs merged at $\cos \ge 0.95$).
- **Leak-free split:** **Train = 1,220** (`hinglish`: 840, `indic_native`: 380) | **Held-Out Test (20%) = 306** (`hinglish`: 210, `indic_native`: 96), grouped by `group_id` with zero train/test group overlap (all translations of a review remain in the same split).
- **Model:** `LogisticRegression(C=1.0, class_weight="balanced")` (`C` selected via grouped 5-fold `StratifiedGroupKFold` CV; ONNX Runtime parity verified at `atol=1e-5`).
- **95% Confidence Intervals:** Computed via 2,000-sample non-parametric bootstrap with Wilson 95% score intervals on `1.0` boundary slices (`bootstrap_2000_with_wilson_95_at_boundary`).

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

---

## Cache Latency Benchmark (**offline mock, not real LLM latency**)

> [!NOTE]
> The numbers below were measured via `.venv\Scripts\python.exe scripts/benchmark.py --offline-mock` using simulated embedding (~45 ms) and simulated LLM (~180 ms) `httpx.MockTransport` delays and an in-memory Redis mock (**offline mock, not real LLM latency**).

| Phase | Queries | Cache Hit Rate | Mean Total (ms) | p50 (ms) | p95 (ms) | Mean LLM (ms) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| Cold (Fresh LLM) | 4 | 0% | 261.23 | 264.57 | 282.14 | 192.44 |
| Exact Cache Hit | 4 | 100% | 0.58 | 0.61 | 0.67 | 0.00 |
| Semantic Cache Hit | 4 | 100% | 58.83 | 58.93 | 62.41 | 0.00 |

- **Total queries:** 12 | **LLM calls made:** 4 | **LLM calls saved:** 66.7%

---

## Local Setup (Dedicated `.venv`)

```powershell
# 1. Create local venv & install dependencies (Windows PowerShell)
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[train,dev]"

# 2. Configure free-tier keys (use Upstash Standard Read-Write REST token)
Copy-Item .env.example .env

# 3. Start the server
.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000/` for the demo UI or `http://127.0.0.1:8000/docs` for OpenAPI Swagger docs.

---

## Training, Rebuilding Cache, Linting & Tests

`artifacts/sentiment_classifier.onnx` (`8,065 bytes`), `artifacts/model_metadata.json` (`8,269 bytes`), and `data/embeddings_cache.npz` (`6.17 MB`, `< 20 MB`, `2,230` cached vectors) are tracked in Git. To rebuild or expand `data/embeddings_cache.npz` and retrain:

```powershell
# Verify clean v1 dataset pool & cache coverage (0 API calls)
.venv\Scripts\python.exe scripts/train_classifier.py --profile v1_major --audit-only

# Incrementally embed up to 850 new rows (Hinglish first, then hi/bn/ta/te/mr) & retrain
.venv\Scripts\python.exe scripts/train_classifier.py --profile v1_major --max-new-embeddings 850

# Retrain locally on cached embeddings only (0 API calls)
.venv\Scripts\python.exe scripts/train_classifier.py --profile v1_major --cached-only

# Lint, test, and offline benchmark
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe scripts/benchmark.py --offline-mock
```

---

## Docker & Free-Tier Deployment (Render)

A [render.yaml](render.yaml) Docker Blueprint is included for zero-card Render Free deployment:

```bash
docker build -t indic-empathy-ai .
docker run -d --name indic-empathy-ai -p 8000:8000 --env-file .env indic-empathy-ai
docker stats --no-stream indic-empathy-ai
```

To deploy on **Render Free**:
1. Push this repository to GitHub (`main` branch).
2. In Render Dashboard, click **New → Blueprint** (or **New Web Service → Docker**) and connect this repo (`Free` instance type).
3. Add your secrets in Render Environment Variables (`GEMINI_API_KEY`, `UPSTASH_REDIS_REST_URL`, Standard Read-Write `UPSTASH_REDIS_REST_TOKEN`, and optional `GROQ_API_KEY`).
4. Render automatically injects `$PORT` and checks `/health`.
