# Indic Empathy AI

A lightweight, 100% free-tier **Multilingual Indic Language Layer & Code-Mixed Sentiment Companion** deployed under Render's `512 MB` budget with a self-hosted **Indic Script/Language ID** (`app/language/`), self-hosted **AI4Bharat IndicXlit v1.0 (`CTranslate2 int8`) transliteration** (`app/transliteration/`), **ONNX Runtime** CPU sentiment inference, hardened **Upstash Redis** exact + semantic caching, and **context-aware script-mirrored empathetic replies**.

---

## Architecture

```text
POST /detect          -> Script ID + Char n-gram LID (hi/bn/ta/te/mr/en) + Normalization
POST /transliterate   -> Bidirectional Roman <-> Native Indic (IndicXlit CTranslate2 int8)

POST /chat or /predict
  │
  ├─► 1. Language Layer (Phase 1): Unicode Script ID + Dakshina LID + Variant/NFKC Normalization
  │
  ├─► 2. Upstash Redis Exact Cache (exact:v2:{lang}:{script}:{sha256}) ──[HIT]──► (5) Script Guard
  │
  ├─► 3. Gemini Embedding API (gemini-embedding-001, 768-dim, L2-normalized)
  │        └─[429 / No Key]──► Graceful HTTP 200 Script-Matched Fallback (not cached)
  │
  ├─► 4. Local ONNX Runtime Classifier (<1 ms CPU, zipmap=False) ──► Positive / Negative + %
  │
  ├─► 5. Hardened Semantic Cache (same (lang, script) bucket, >= 4 tokens, cosine >= 0.92,
  │      same sentiment, matching negation tokens, startup index rebuilt from Redis)
  │        └─[HIT]──► (6) Script Guard (0 LLM calls)
  │
  └─► 6. Empathetic Reply LLM (Gemma 4 / Gemini -> Groq Backup -> Tier-3 Static Fallback)
           ├─► Script-Mismatch Guard (Phase 2): IndicXlit CT2 int8 converts mismatched reply script
           └─► Write Exact + Semantic Cache (skipped when degraded=True)
```

- `GET /`: clean, single-screen public companion UI (telemetry-free).
- `GET /admin`: cookie-authenticated **Model Workbench** (`ADMIN_PASSWORD`) exposing live `/health` RAM, `/detect`, `/transliterate` Playground, and `/chat` stage-by-stage telemetry.
- `GET /health` & `GET /docs`: dependency/model readiness, Linux `/proc` + cgroup RSS telemetry, and OpenAPI Swagger docs.

---

## 100% Free-Tier & Zero-Billing Guarantee

Every external dependency works without a credit card or billing account:

| Component | Service / Model | Free-Tier Allowance |
| :--- | :--- | :--- |
| **Embeddings** | Google AI Studio `gemini-embedding-001` (`768`-dim) | 100 RPM / 30K TPM / 1,000 RPD |
| **Language & Script ID** | Unicode script blocks + NumPy char `1–4`-gram TF-IDF + LR (`lid_model.npz`) | Unlimited local CPU (`p95 3.71 ms`) |
| **Transliteration** | AI4Bharat `IndicXlit v1.0` converted to `CTranslate2 int8` (zero PyTorch) | Unlimited local CPU (`25.52 MB` total) |
| **Local Classifier** | `LogisticRegression(C=1.0, class_weight="balanced")` exported to ONNX Runtime | Unlimited local CPU (<1 ms) |
| **Primary Reply LLM** | Google AI Studio `gemma-4-26b-a4b-it` (fallback: `gemini-3.5-flash-lite`) | 30 RPM / 14.4K RPD |
| **Optional Backup LLM** | Groq Free Tier (`GROQ_MODEL`, e.g. `openai/gpt-oss-20b`) | 30 RPM / 1,000–14,400 RPD |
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

## Phase 1 Evaluation Metrics — Script & Language ID (`POST /detect`)

- **Training / Test Data (`39,283` deduplicated rows, zero group leakage across parallel sentences):** `cidcodes/dakshina-romanized-bitext` (`34,783` Romanized `hi/bn/ta/te/mr` + Devanagari `hi/mr`), `ai4bharat/IndicSentiment` (`1,131` `ENGLISH REVIEW`), and `airzipm/sentiment-dataset-en-hi-hinglish-v2` (`3,369` clean ASCII English rows).
- **Split:** **Train = 31,424** | **Held-Out Test (20%) = 7,859**.
- **Model & Export (`artifacts/lid_metadata.json`):** `TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), max_features=40000, sublinear_tf=True)` + `LogisticRegression(C=2.0, class_weight="balanced")`. Because `skl2onnx` lacks `char_wb` support, float32 weights were exported to `artifacts/lid_model.npz` (`952,930 B`) + `artifacts/lid_vocab.json` (`646,272 B`) and served with pure NumPy (`max_abs_diff = 2.38e-07 < 1e-5` vs. scikit-learn; single-sample CPU latency **`p50 = 0.862 ms`**, **`p95 = 3.715 ms`**).

| Slice / Language | Rows (`n`) | Accuracy | Macro-F1 / Per-Lang F1 (95% CI) |
| :--- | ---: | :---: | :--- |
| 5-Fold Grouped CV OOF (`C=2.0`) | 31,424 | 0.9504 | **0.9527** `[0.9503, 0.9550]` |
| **Held-Out Test (Overall)** | **7,859** | **0.9534** | **0.9560** `[0.9514, 0.9604]` |
| Held-Out Test (Latin Script) | 5,872 | 0.9511 | **0.9515** `[0.9457, 0.9568]` |
| Held-Out Test (Devanagari `hi` vs `mr`) | 1,987 | 0.9602 | **0.9602** `[0.9517, 0.9688]` |
| Held-Out Test (Short `< 4` tokens) | 933 | 0.6924 | **0.6632** `[0.6110, 0.7057]` |
| Per-Lang Held-Out: `bn` | 998 | — | **0.9533** `[0.9439, 0.9625]` |
| Per-Lang Held-Out: `en` | 900 | — | **0.9830** `[0.9766, 0.9885]` |
| Per-Lang Held-Out: `hi` | 1,988 | — | **0.9479** `[0.9405, 0.9547]` |
| Per-Lang Held-Out: `mr` | 1,986 | — | **0.9461** `[0.9393, 0.9527]` |
| Per-Lang Held-Out: `ta` | 993 | — | **0.9653** `[0.9566, 0.9730]` |
| Per-Lang Held-Out: `te` | 994 | — | **0.9400** `[0.9293, 0.9509]` |

- **`hi`-vs-`mr` Confusion (Held-Out Test):** Latin (`hi→hi=908`, `hi→mr=37`, `mr→hi=18`, `mr→mr=919`); Devanagari (`hi→hi=948`, `hi→mr=46`, `mr→hi=33`, `mr→mr=960`).

---

## Phase 2 Evaluation Metrics — Self-Hosted Transliteration (`POST /transliterate`)

- **Model & Zero-PyTorch Runtime (`artifacts/xlit_metadata.json`):** Official AI4Bharat `IndicXlit v1.0` (`en2indic` + `indic2en`) converted directly from Fairseq `.pt` checkpoints into quantized **CTranslate2 `int8`** (`12.86 MB` + `12.66 MB` = **`25.52 MB`** total) using the official `lang_list.txt` ordering (`en` first).
- **Gold Dataset:** `2,000` unique words per language per direction (`20,000` word evaluations total, `beam_size=4`) from official `ai4bharat/Aksharantar` `*_test.json` splits.
- **Measured CPU Latency (Uncached, `200` runs each):** `en2indic` single-word **p50 `25.15 ms` / p95 `39.33 ms`**; `indic2en` single-word **p50 `26.74 ms` / p95 `40.96 ms`**; `en2indic` 6-word sentence **p50 `67.75 ms` / p95 `102.47 ms`**.
- **Measured Local Windows `uvicorn` RSS (`Win32_Process.WorkingSetSize`, 3-process tree):** **`199.53 MB` idle** → **`213.39 MB`** after 20 live `/transliterate` calls across all 5 languages (well under the `512 MB` Render limit).

| Direction | Lang | Words | Top-1 Acc (95% Bootstrap CI) | CER | Vowel/Matra | Schwa/Halant | Nasal/Nukta | Other |
| :--- | :---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `en2indic` | `hi` | 2000 | 0.5780 `[0.5570, 0.5995]` | 0.0988 | 325 | 39 | 81 | 399 |
| `en2indic` | `bn` | 2000 | 0.5575 `[0.5360, 0.5795]` | 0.1126 | 371 | 27 | 7 | 480 |
| `en2indic` | `ta` | 2000 | 0.6620 `[0.6415, 0.6830]` | 0.0733 | 266 | 3 | 7 | 400 |
| `en2indic` | `te` | 2000 | 0.7250 `[0.7050, 0.7455]` | 0.0530 | 274 | 13 | 1 | 262 |
| `en2indic` | `mr` | 2000 | 0.6140 `[0.5935, 0.6355]` | 0.0874 | 303 | 27 | 23 | 419 |
| `indic2en` | `hi` | 2000 | 0.6250 `[0.6045, 0.6465]` | 0.0820 | 182 | 243 | 6 | 319 |
| `indic2en` | `bn` | 2000 | 0.5070 `[0.4840, 0.5290]` | 0.1342 | 336 | 174 | 5 | 471 |
| `indic2en` | `ta` | 2000 | 0.5375 `[0.5160, 0.5600]` | 0.0872 | 106 | 96 | 4 | 719 |
| `indic2en` | `te` | 2000 | 0.6490 `[0.6280, 0.6695]` | 0.0575 | 169 | 171 | 16 | 346 |
| `indic2en` | `mr` | 2000 | 0.6255 `[0.6040, 0.6465]` | 0.0860 | 223 | 221 | 10 | 295 |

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

`artifacts/sentiment_classifier.onnx` (`8,065 B`), `artifacts/lid_model.npz` + `artifacts/lid_vocab.json` (`1.60 MB`), `artifacts/xlit_en2indic_ct2/` + `artifacts/xlit_indic2en_ct2/` (`25.52 MB`), and `data/embeddings_cache.npz` (`6.17 MB`, `< 20 MB`) are tracked in Git. To rebuild, evaluate, lint, or test:

```powershell
# Phase 0 sentiment pool & classifier
.venv\Scripts\python.exe scripts/train_classifier.py --profile v1_major --audit-only
.venv\Scripts\python.exe scripts/train_classifier.py --profile v1_major --cached-only

# Phase 1 LID training & Phase 2 CTranslate2 IndicXlit conversion + Aksharantar eval
.venv\Scripts\python.exe scripts/train_lid.py
.venv\Scripts\python.exe scripts/convert_indicxlit_ct2.py
.venv\Scripts\python.exe scripts/evaluate_transliteration.py --max-words 2000

# Lint, full 63-test suite, and offline benchmark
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
3. Add your secrets in Render Environment Variables (`GEMINI_API_KEY`, `UPSTASH_REDIS_REST_URL`, Standard Read-Write `UPSTASH_REDIS_REST_TOKEN`, `ADMIN_PASSWORD`, `ADMIN_SESSION_SECRET`, and optional `GROQ_API_KEY`).
4. Render automatically injects `$PORT` and checks `/health`.
