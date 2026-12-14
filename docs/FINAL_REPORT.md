# Indic Empathy AI — Final Engineering & Evaluation Report

**Repository:** `indic-empathy-ai` (`main` @ `dce014a`, updated `2026-12-13`)
**Deployment Target:** Render Free (`512 MB` RAM cap, zero credit-card / zero-billing stack)

---

## 1. Executive Summary

Indic Empathy AI is a multilingual, script-aware **Indic & Code-Mixed Sentiment Companion** serving **6 user languages**: Hindi (`hi`), Bengali (`bn`), Tamil (`ta`), Telugu (`te`), Marathi (`mr`), and Romanized Hinglish (`hi-en`).

Across Phases 0–3, the project evolved from an LLM-prompt-only classifier into a modular NLP pipeline with:
1. **Self-hosted Unicode script & n-gram Language Identification (`POST /detect`)** achieving **`0.9560`** held-out Macro-F1 across `7,859` evaluation rows (`p95 = 3.715 ms` pure NumPy CPU inference).
2. **Self-hosted bidirectional Roman ↔ Indic transliteration (`POST /transliterate`)** using official AI4Bharat `IndicXlit v1.0` converted to **CTranslate2 `int8`** (`25.52 MB` total, zero PyTorch at runtime), protecting `/chat` against wrong-script LLM replies.
3. **Sub-millisecond ONNX Runtime sentiment classification** trained with leak-free, group-clustered `StratifiedGroupKFold` splits (**`0.9183`** Macro-F1 using `768`-d Gemini embeddings).
4. **Hardened Upstash Redis exact + semantic caching**, partitioning by `(detected_language, detected_script)`, gating semantic reuse at $\cos \ge 0.92$ and `>= 4` tokens, blocking mismatched Roman + native negation tokens, verifying `SET`/`GET`/`DELETE` permissions on startup, and rebuilding the in-memory semantic index on restart.
5. **Empirical Phase 3 Encoder & Memory Trade-off Study**, demonstrating why keeping `EMBEDDING_BACKEND=gemini` (`~213 MB` Windows RSS, `0.9183` F1) outperforms hosting `multilingual-e5-small int8` (`554.84–570.83 MB` RSS, exceeding Render Free's `512 MB` ceiling) in production.

---

## 2. Production System Architecture

```text
GET  /              -> Single-viewport telemetry-free companion UI (app/static/index.html)
GET  /admin         -> Cookie-authenticated Model Workbench (HMAC-SHA256 HttpOnly cookie)
GET  /health        -> Model readiness, Redis RW state, Linux /proc & cgroup RSS stats
POST /detect        -> Script detector + Dakshina char 1–4-gram LID + NFKC/variant normalizer
POST /transliterate -> IndicXlit CTranslate2 int8 (en <-> hi, bn, ta, te, mr)

POST /chat (or /predict)
  ├─ 1. Language Layer (app/language/): Script + LID (hi/bn/ta/te/mr/en) + normalization
  ├─ 2. Exact Redis Cache: exact:v2:{lang}:{script}:{sha256} ──[HIT]──► Step 6
  ├─ 3. Embedding Backend: Gemini `gemini-embedding-001` (768-d, default)
  │                        or opt-in `multilingual-e5-small` int8 ONNX (384-d)
  │                        └─[429 / No Key]──► HTTP 200 static script-matched fallback
  ├─ 4. ONNX Classifier (app/classifier.py): LogisticRegression ONNX (<1 ms CPU, zipmap=False)
  ├─ 5. Hardened Semantic Cache (app/cache.py):
  │     same (lang, script) bucket, >= 4 tokens, cosine >= 0.92, same sentiment,
  │     matching Roman & native negation tokens ──[HIT]──► Step 6 (0 LLM calls)
  └─ 6. Reply LLM Chain (app/llm.py):
        Gemma 4 `gemma-4-26b-a4b-it` (thinkingLevel="MINIMAL", 14.4K RPD)
        -> Groq `openai/gpt-oss-20b` (failover on 429/5xx)
        -> Tier-3 static script-matched fallback (`degraded=True`, never cached)
        -> Script-Mismatch Guard (app/transliteration/): converts mismatched reply script
```

**Runtime Stack (`pyproject.toml`, `Dockerfile`):** Python `3.11-slim`, FastAPI, Pydantic v2, `httpx`, `numpy`, `onnxruntime`, `ctranslate2`, `tokenizers`, `upstash-redis`, vanilla HTML/CSS/JS frontend (zero PyTorch, zero Node build step).

---

## 3. Summary of Completed Phases

| Phase | Milestone Commit | Key Deliverables | Key Measured Result |
| :--- | :---: | :--- | :--- |
| **Phase 0** | `61e7ac9` | Leak-free ONNX classifier (`v1_major`), hardened Redis cache, `/health` Linux memory stats, `/admin` HMAC-SHA256 workbench, Groq failover, single-screen UI `GET /` | **`0.9183`** Held-Out Macro-F1 (`n=306`); **`148.94 MB`** Windows `uvicorn` RSS |
| **Phase 1** | `c6c85fc` | `app/language/` (`script.py`, `lid.py`, `normalize.py`), `POST /detect`, Dakshina char `1–4`-gram TF-IDF + LR NumPy export, stage C normalization wired into cache keys, `/admin` monitor | **`0.9560`** Held-Out Macro-F1 (`n=7,859`); CPU `p95 = 3.715 ms`; **`165.71 MB`** RSS |
| **Phase 2** | `ead6e4c` | Zero-`fairseq` converter `scripts/convert_indicxlit_ct2.py`, `app/transliteration/`, `POST /transliterate`, `/chat` script-mismatch guard, Aksharantar 20k-word eval, `/admin` playground | **`25.52 MB`** CTranslate2 `int8` total; `39.3–41.0 ms` p95 word latency; **`213.39 MB`** RSS |
| **Phase 3** | `8571957` / `dce014a` | 3-encoder apples-to-apples benchmark (`artifacts/encoder_benchmark.json`), SentiMix + back-transliteration scaling experiment, ONNX/XLM-R RSS profiling, opt-in local encoder (`e5s` cache namespace), dataset credits | Local `e5-small` reached **`0.8257`** clean F1 (`n=2,689`), but RSS hit **`554.84 → 570.83 MB`** (>512 MB cap); kept `gemini` default |

---

## 4. Detailed Evaluation Metrics

### 4.1 Sentiment Classification — Phase 0 Production Model (`artifacts/model_metadata.json`)

- **Clean Pool (`--profile v1_major`):** `8,194` deduplicated rows (`ai4bharat/IndicSentiment` `5,760` + Hinglish YouTube/Tweets `2,434`).
- **Cached Split:** `1,526` embedded rows (`29` near-duplicate pairs merged at $\cos \ge 0.95$); leak-free `StratifiedGroupKFold` (`Train = 1,220`, `Held-Out Test = 306`, zero `group_id` overlap across translations).
- **Classifier:** `LogisticRegression(C=1.0, class_weight="balanced")` exported to `artifacts/sentiment_classifier.onnx` (`8,065 B`, ONNX parity `atol=1e-5`). 95% CIs via 2,000-sample bootstrap with Wilson bounds on `1.0` slices.

| Split | Subset | Rows | Macro-F1 (95% CI) | Accuracy (95% CI) | ROC-AUC (95% CI) | Brier Score (95% CI) |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| **5-Fold CV (OOF)** | **Overall** | **1,220** | **0.8910** `[0.8729, 0.9074]` | **0.8910** `[0.8723, 0.9073]` | **0.9527** `[0.9414, 0.9625]` | **0.0974** `[0.0903, 0.1054]` |
| 5-Fold CV (OOF) | `hinglish` | 840 | 0.8535 `[0.8296, 0.8762]` | 0.8536 `[0.8281, 0.8759]` | 0.9222 `[0.9041, 0.9380]` | 0.1195 `[0.1098, 0.1298]` |
| 5-Fold CV (OOF) | `indic_native` (`hi, bn, ta, te, mr`) | 380 | 0.9737 `[0.9553, 0.9894]` | 0.9737 `[0.9522, 0.9856]` | 0.9974 `[0.9945, 0.9993]` | 0.0486 `[0.0420, 0.0561]` |
| **Held-Out Test** | **Overall** | **306** | **0.9183** `[0.8879, 0.9477]` | **0.9183** `[0.8822, 0.9441]` | **0.9625** `[0.9417, 0.9810]` | **0.0902** `[0.0759, 0.1051]` |
| Held-Out Test | `hinglish` | 210 | 0.8857 `[0.8380, 0.9274]` | 0.8857 `[0.8356, 0.9220]` | 0.9361 `[0.9014, 0.9663]` | 0.1132 `[0.0937, 0.1330]` |
| Held-Out Test | `indic_native` | 96 | 0.9896 `[0.9682, 1.0000]` | 0.9896 `[0.9433, 0.9982]` | 0.9996 `[0.9974, 1.0000]` | 0.0399 `[0.0294, 0.0523]` |
| Held-Out Test | `hi / bn / ta / te / mr` | 14–22 ea. | `1.0000 / 1.0000 / 1.0000 / 1.0000 / 0.9524` | `0.9524–1.0000` | `1.0000` | `0.0276–0.0649` |

*(Per-language Wilson 95% lower bounds on `n=14..22` slices range from `0.7847` to `0.8513`.)*

---

### 4.2 Script & Language ID — Phase 1 (`artifacts/lid_metadata.json`)

- **Dataset (`39,283` rows):** `cidcodes/dakshina-romanized-bitext` (`34,783`), `ai4bharat/IndicSentiment` (`1,131` English), `airzipm/sentiment-dataset-en-hi-hinglish-v2` (`3,369` clean English). Split: `Train = 31,424` | `Held-Out Test = 7,859`.
- **Model:** `TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), max_features=40000)` + `LogisticRegression(C=2.0, class_weight="balanced")` exported to `lid_model.npz` (`952,930 B`) + `lid_vocab.json` (`646,272 B`), pure NumPy parity `2.38e-07 < 1e-5`, single-sample CPU **`p50 = 0.862 ms`**, **`p95 = 3.715 ms`**.

| Slice / Language | Test Rows (`n`) | Accuracy | Macro-F1 / F1 (95% CI) |
| :--- | ---: | :---: | :--- |
| **Held-Out Overall** | **7,859** | **0.9534** | **0.9560** `[0.9514, 0.9604]` |
| Latin Script (`hi, bn, ta, te, mr, en`) | 5,872 | 0.9511 | **0.9515** `[0.9457, 0.9568]` |
| Devanagari (`hi` vs `mr`) | 1,987 | 0.9602 | **0.9602** `[0.9517, 0.9688]` |
| Short `< 4` tokens (honest limit) | 933 | 0.6924 | **0.6632** `[0.6110, 0.7057]` |
| Per-Lang (`bn / en / hi / mr / ta / te`) | 900–1,988 | — | `0.9533 / 0.9830 / 0.9479 / 0.9461 / 0.9653 / 0.9400` |

---

### 4.3 Transliteration — Phase 2 (`artifacts/xlit_metadata.json`)

- **Model:** Official `AI4Bharat/IndicXlit v1.0` converted via `scripts/convert_indicxlit_ct2.py` to CTranslate2 `int8` (`en2indic`: `12.86 MB`, `indic2en`: `12.66 MB` = **`25.52 MB`**).
- **Gold Evaluation (`ai4bharat/Aksharantar`, `n = 2,000` unique words/lang/dir, `beam_size = 4`):**
  - Uncached CPU latency (`200` runs): `en2indic` word `p50 = 25.15 ms` / `p95 = 39.33 ms`; `indic2en` word `p50 = 26.74 ms` / `p95 = 40.96 ms`; 6-word sentence `p50 = 67.75 ms` / `p95 = 102.47 ms`.

| Language | `en2indic` Top-1 Acc (95% CI) | `en2indic` CER | `indic2en` Top-1 Acc (95% CI) | `indic2en` CER |
| :---: | :--- | ---: | :--- | ---: |
| `hi` | 0.5780 `[0.5570, 0.5995]` | 0.0988 | 0.6250 `[0.6045, 0.6465]` | 0.0820 |
| `bn` | 0.5575 `[0.5360, 0.5795]` | 0.1126 | 0.5070 `[0.4840, 0.5290]` | 0.1342 |
| `ta` | 0.6620 `[0.6415, 0.6830]` | 0.0733 | 0.5375 `[0.5160, 0.5600]` | 0.0872 |
| `te` | 0.7250 `[0.7050, 0.7455]` | 0.0530 | 0.6490 `[0.6280, 0.6695]` | 0.0575 |
| `mr` | 0.6140 `[0.5935, 0.6355]` | 0.0874 | 0.6255 `[0.6040, 0.6465]` | 0.0860 |

---

### 4.4 Self-Hosted Encoder Benchmark & Memory Study — Phase 3

- **Apples-to-apples comparison on identical `1,526`-row Phase 0 split (`Train = 1,220`, `Test = 306`):**

| Encoder | Dim | Overall Test F1 | Hinglish Test F1 | Native Test F1 | Size (MB) | Single CPU p95 (ms) | Windows `uvicorn` RSS |
| :--- | :---: | :---: | :---: | :---: | ---: | :---: | :---: |
| **`gemini-embedding-001`** | **768** | **0.9183** | **0.8857** | **0.9896** | **0.0** | External API | **`199.53 → 213.39 MB`** |
| `multilingual-e5-small` (`int8` ONNX) | 384 | 0.7612 | 0.6951 | 0.9060 | 118.05 | 310.07 (`p50 165.13`) | `554.84 → 570.83 MB` |
| `google/muril-base-cased` (`fp32` CPU) | 768 | 0.6875 | 0.6520 | 0.7625 | 953.50 | 354.00 (`p50 250.19`) | not deployed |

- **Data scaling & negative-result ablation (`multilingual-e5-small int8`, `artifacts/local_model_metadata.json`):**
  - *With synthetic `romanized_indic` (`16,384` cached rows, `Test = 5,553`):* Hinglish rose to `0.7923` `[0.7734, 0.8105]`, but noisy word-by-word Romanized Indic scored **`0.5572`** `[0.5340, 0.5812]` (`n=1,709`) and degraded `indic_native` from `0.9060` → **`0.8484`** (`Overall = 0.7426`).
  - *Without synthetic `romanized_indic` (`13,446` real rows, `Train = 10,757`, `Test = 2,689`):* Clean export (`artifacts/sentiment_classifier_local.onnx`, `4,225 B`, `C=5.0`) reached **`0.8257`** `[0.8111, 0.8403]` Overall F1, **`0.7940`** `[0.7767, 0.8133]` Hinglish F1 (`n=1,966`), and **`0.9117`** `[0.8895, 0.9318]` Indic Native F1 (`n=723`).
- **RAM Profiling & Architectural Conclusion:** Loading XLM-R's `250,002`-vocab `tokenizer.json` alone adds **`+249.96 MB`** (`75.10 → 325.06 MB`), and `model_int8.onnx` adds `+131.80 MB` (`456.86 MB`) even with prepacking disabled, pushing `uvicorn` (`554.84 → 570.83 MB`) past Render Free's `512 MB` ceiling while fresh `/chat` display speed remains bounded by the Reply LLM. Therefore, **`EMBEDDING_BACKEND=gemini` is kept as the production default**, with `EMBEDDING_BACKEND=local` retained as opt-in for `>= 1 GB` hosts.

---

### 4.5 Offline Mock Cache Benchmark (`scripts/benchmark.py --offline-mock`)

*(Simulated ~45 ms embed + ~180 ms LLM delays + in-memory Redis mock — not live network LLM latency.)*

| Phase (`EMBEDDING_BACKEND=gemini`) | Queries | Cache Hit Rate | Mean Total (ms) | p50 (ms) | p95 (ms) | Mean LLM (ms) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| Cold (Fresh LLM) | 4 | 0% | 387.58 | 388.74 | 654.20 | 190.32 |
| Exact Cache Hit | 4 | 100% | 2.20 | 2.57 | 2.73 | 0.00 |
| Semantic Cache Hit | 4 | 100% | 60.72 | 60.02 | 67.32 | 0.00 |

---

### 4.6 Phase 4: Lexicon Rescoring & Hinglish Overrides (`artifacts/xlit_metadata.json`)

- **Validation Tuning (`1,000` Aksharantar `*_valid.json` words/lang, no overrides):** Swept `beam ∈ {4, 8}`, `alpha ∈ {0.5, 0.7, 0.8, 0.9, 0.95}`, `top_k ∈ {50k, 100k, 200k}` (`30` configs total).
  - Best `beam=4`: `alpha=0.9, top_k=200k` → **`0.7564`** mean valid accuracy (vs `0.6772` no-rescore).
  - Best `beam=8`: `alpha=0.95, top_k=200k` → **`0.7666`** mean valid accuracy (`+1.02` pts over `beam=4`, meeting the `>= 1.0` pt criterion; vs `0.6762` no-rescore).
  - Per-language validation check enabled rescoring for all 5 languages (`hi`, `bn`, `ta`, `te`, `mr`).
- **Held-Out Test (`2,000` Aksharantar `*_test.json` words/lang, overrides excluded):**

| Language | Baseline (`beam=4`, no rescore) | Beam-Only (`beam=8`, no rescore) | Final (`beam=8` + rescore, 95% CI) | Baseline CER | Final CER | `indic2en` (unchanged) |
| :---: | :---: | :---: | :--- | ---: | ---: | :---: |
| `hi` | 0.5775 | 0.5795 | **0.6695** `[0.6500, 0.6905]` | 0.0990 | **0.0793** | 0.6250 |
| `bn` | 0.5575 | 0.5525 | **0.6910** `[0.6710, 0.7120]` | 0.1126 | **0.0825** | 0.5070 |
| `ta` | 0.6620 | 0.6615 | **0.7380** `[0.7185, 0.7575]` | 0.0733 | **0.0641** | 0.5375 |
| `te` | 0.7250 | 0.7250 | **0.8205** `[0.8035, 0.8375]` | 0.0530 | **0.0361** | 0.6490 |
| `mr` | 0.6140 | 0.6170 | **0.7135** `[0.6940, 0.7335]` | 0.0874 | **0.0696** | 0.6255 |

- **Latency & Lazy Lexicon Memory:** Uncached `en2indic` CPU latency: single-word `p50 37.721 ms / p95 64.715 ms`, 6-word sentence `p50 120.233 ms / p95 175.493 ms` (`indic2en` `p50 37.945 ms / p95 55.213 ms`). Local Windows `uvicorn` RSS after `/health` + 5 `/transliterate` calls (one per language): **`183.48 → 195.30 MB`** before Phase 4 vs. **`184.10 → 343.88 MB`** after lazily loading all five 200k lexicons (`+148.58 MB` worst-case; well within `512 MB`).

---

## 5. Verification, Security & Limitations

- **Quality Gates (verified on `dce014a`):** `ruff check .` (`All checks passed!`), `ruff format --check .` (`41 files already formatted`), and `pytest -v` (**`67 passed`**, `0` failed, `0` skipped in `5m 07s`) covering UI isolation, `/admin` auth fail-closed cookie flow, Redis RW probes & native/Roman negation guards across all 5 languages, pure-NumPy LID parity, CT2 IndicXlit end-to-end tests, and 384-d/768-d dual-backend isolation.
- **Known Limitations:** Product-review/social-tweet domain (not calibrated on open-ended therapy dialogues yet); binary Pos/Neg sentiment with no Neutral abstain class; short `< 4`-token Romanized text LID drops to `0.6632` F1; live Linux Render container RAM and live load-test p50/p95 are not measured locally.

---

## 6. Dataset & Model Attribution

No raw dataset texts are redistributed in this repository; all datasets and pretrained weights remain under their respective licenses (`CC0-1.0` for `IndicSentiment`; `CC0-1.0 / CC-BY-4.0` for `Aksharantar`; `CC-BY-SA-4.0` for `Dakshina` and derived `lid_model.npz`; `CC-BY-4.0` for `shae2977/hinglish-youtube-sentiments-dataset`; `MIT` for `IndicXlit v1.0`, `Abhishek4896/hindi-english-code-mixed-tweets-sentiment`, and `multilingual-e5-small`; `OpenRAIL` for `RTT1/SentiMix`; `Apache-2.0` for `google/muril-base-cased`).
