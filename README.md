# Indic Empathy AI

**A deployed multilingual language layer for Indian languages: script detection, language ID, Roman ↔ Indic transliteration, and code-mixed sentiment, running on a 512 MB free-tier container.**

### 🔗 [Live demo: indic-empathy-ai.onrender.com](https://indic-empathy-ai.onrender.com) · [API docs](https://indic-empathy-ai.onrender.com/docs) · [Full engineering report](docs/FINAL_REPORT.md)

[![CI](https://github.com/Subhojit3610/indic-empathy-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Subhojit3610/indic-empathy-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CPU-005CED?logo=onnx&logoColor=white)
![CTranslate2](https://img.shields.io/badge/CTranslate2-int8-orange)
![Redis](https://img.shields.io/badge/Upstash_Redis-cache-DC382D?logo=redis&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Render_Free-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/tests-70_passing-brightgreen)

> The free Render instance sleeps when idle. The first request can take about a minute to wake it up.

![Indic Empathy AI home screen](docs/screenshots/home.png)

---

## What it does

Type in Hindi, Bengali, Tamil, Telugu, Marathi, or Romanized Hinglish (for example *"aaj mood bahut kharab hai"*). The service:

1. **Detects the script and language** of the input, including Romanized and code-mixed text.
2. **Classifies sentiment** (positive / negative) with a small ONNX model.
3. **Replies empathetically in the same language and script** the user wrote in. If the LLM answers in the wrong script, a self-hosted transliteration model converts it back.
4. **Caches answers** by language and script, so repeated or near-identical questions skip the LLM.

The language layer (`/detect`, `/transliterate`) is also exposed as standalone APIs.

## Why it's interesting

- **Self-hosted Indic NLP on a tiny budget.** Language ID and transliteration run locally on CPU with zero PyTorch at runtime. AI4Bharat IndicXlit was converted from Fairseq checkpoints to CTranslate2 `int8` (25.5 MB total).
- **Honest evaluation.** Leak-free grouped splits (translations of the same review never cross train/test), bootstrap 95% confidence intervals, and reported weak spots, not just the best number.
- **Measured engineering trade-offs.** A three-encoder benchmark showed a self-hosted encoder would cost more memory than the free tier allows and score lower, so production stays on Gemini embeddings (see [Phase 3](#design-decision-api-embeddings-vs-self-hosted-encoder)).
- **Production hygiene.** Dockerized, CI on every push (lint, 67 tests, Docker build), LLM failover chain, graceful degraded mode, health and memory telemetry, password-protected admin workbench.

---

## Key results

All numbers are on held-out test sets. Details and confidence intervals are in [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md).

| Component | What was measured | Result |
| :--- | :--- | :--- |
| **Language ID** (`/detect`) | Macro-F1, 6 languages, n = 7,859 | **0.956** (95% CI 0.951–0.960) |
| | CPU latency per request | p50 0.86 ms · p95 3.7 ms |
| **Transliteration** (`/transliterate`) | Top-1 word accuracy, Roman → Indic, Aksharantar, 2,000 words per language | **0.67–0.82** (character error rate 0.04–0.08) |
| | Model size / latency per word | 25.5 MB `int8` + 7.3 MB lexicons · p95 ≈ 65 ms |
| **Sentiment** (`/chat`) | Macro-F1, n = 306 | **0.918** overall · 0.886 Hinglish · 0.990 native script |
| **Memory** | Live on Render (`/health`, Gemini backend) | **147.9 MB RSS** · 160.8 MB container (limit 512 MB) |
| **Cache** | Response time, offline mock | Exact hit ≈ 2 ms · semantic hit ≈ 61 ms · cold ≈ 388 ms |

### Transliteration: lexicon rescoring (Phase 4)

N-best CT2 beam candidates (`beam=8`) are re-ranked via normalized model log-probability and pruned AI4Bharat unigram frequency lexicons (`alpha=0.95`, `top_k=200k` per language), loaded lazily per language on first use; curated Hinglish chat overrides (`artifacts/xlit_overrides/hi.json`) are **excluded** from all Aksharantar benchmarks below.

| Language | Baseline (`beam=4`, no rescore) | Final (`beam=8` + rescore, 95% CI) | Baseline CER | Final CER |
| :---: | :---: | :--- | ---: | ---: |
| `hi` | 0.5775 | **0.6695** `[0.6500, 0.6905]` | 0.0990 | **0.0793** |
| `bn` | 0.5575 | **0.6910** `[0.6710, 0.7120]` | 0.1126 | **0.0825** |
| `ta` | 0.6620 | **0.7380** `[0.7185, 0.7575]` | 0.0733 | **0.0641** |
| `te` | 0.7250 | **0.8205** `[0.8035, 0.8375]` | 0.0530 | **0.0361** |
| `mr` | 0.6140 | **0.7135** `[0.6940, 0.7335]` | 0.0874 | **0.0696** |

- **Cost:** Uncached `en2indic` CPU latency shifted from `p50 25.15 / p95 39.33 ms` to `p50 37.72 / p95 64.72 ms` per word (`p95 175.49 ms` per 6-word sentence); local Windows `uvicorn` RSS moved from `183.48 → 195.30 MB` to `184.10 MB` idle / `343.88 MB` after lazily loading all five 200k lexicons (`~30 MB` per language).

---

## Screenshots

**Pipeline inspector (admin workbench).** Each `/chat` request shows the detected language and script, per-token script breakdown, normalized cache key, classifier confidence, and per-stage latency.

| Negative Hinglish input | Positive Hinglish input |
| :---: | :---: |
| ![Pipeline inspector, negative Hinglish](docs/screenshots/pipeline-negative.png) | ![Pipeline inspector, positive Hinglish](docs/screenshots/pipeline-positive.png) |

**Transliteration playground** (`POST /transliterate`, IndicXlit CTranslate2 int8):

![Transliteration playground](docs/screenshots/transliterate.png)

**Live `/health` on Render:** all models loaded, Gemini embedding backend, local encoder off, 147.9 MB RSS.

<img src="docs/screenshots/health.png" alt="/health response on Render" width="480">

---

## Architecture

```mermaid
flowchart TD
    U[User text<br/>hi · bn · ta · te · mr · Hinglish] --> L

    subgraph L[Language layer · self-hosted]
        S[Unicode script detection] --> ID[Char n-gram language ID<br/>NumPy, &lt;4 ms]
        ID --> N[Normalization]
    end

    L --> EC{Exact cache<br/>Redis}
    EC -- hit --> G
    EC -- miss --> E[Gemini embeddings<br/>768-d]
    E --> C[ONNX sentiment classifier<br/>&lt;1 ms]
    C --> SC{Semantic cache<br/>same language + script,<br/>cosine ≥ 0.92, negation check}
    SC -- hit --> G
    SC -- miss --> R[Reply LLM<br/>Gemma → Groq → static fallback]
    R --> G[Script-mismatch guard<br/>IndicXlit CTranslate2 int8]
    G --> OUT[Reply in the user's script]
```

| Endpoint | Purpose |
| :--- | :--- |
| `GET /` | Public chat UI |
| `POST /detect` | Script + language ID + normalized text |
| `POST /transliterate` | Roman ↔ Devanagari / Bengali / Tamil / Telugu |
| `POST /chat` | Full pipeline: detect → sentiment → reply |
| `GET /health` | Model readiness, Redis status, memory usage |
| `GET /admin` | Password-protected model workbench |
| `GET /docs` | OpenAPI / Swagger |

---

## Tech stack

| Layer | Tools |
| :--- | :--- |
| API | Python 3.11, FastAPI, Pydantic v2, httpx |
| Language ID | scikit-learn char 1–4-gram TF-IDF + Logistic Regression, exported to pure NumPy |
| Transliteration | AI4Bharat IndicXlit v1.0 → CTranslate2 `int8` |
| Sentiment | `gemini-embedding-001` + Logistic Regression → ONNX Runtime |
| Reply LLM | Gemma (Google AI Studio), Groq failover, static fallback |
| Cache | Upstash Redis (exact + semantic), partitioned by language and script |
| Infra | Docker (multi-stage, non-root), Render, GitHub Actions |
| Quality | pytest (67 tests), ruff |

---

## Design decision: API embeddings vs self-hosted encoder

Phase 3 tested whether a self-hosted encoder could replace the Gemini embedding API (to remove its daily rate limit). All three encoders were compared on the same split.

| Encoder | Sentiment F1 | Hinglish F1 | Size | Server memory |
| :--- | :---: | :---: | ---: | ---: |
| **`gemini-embedding-001`** (API) | **0.918** | **0.886** | 0 MB | **≈ 213 MB** local · **148 MB** live on Render |
| `multilingual-e5-small` (`int8` ONNX) | 0.761 | 0.695 | 118 MB | ≈ 555–571 MB |
| `muril-base-cased` (`fp32`) | 0.688 | 0.652 | 954 MB | not deployed |

- With more training data (13.4k rows), e5-small improved to **0.826** F1, still below Gemini.
- Its XLM-R tokenizer alone added about 250 MB of RAM, pushing the server past Render Free's 512 MB limit.
- Reply time is dominated by the LLM, so a local encoder would not have made responses faster.

**Decision:** production uses Gemini embeddings. The local encoder stays in the code as an opt-in backend (`EMBEDDING_BACKEND=local`) for hosts with 1 GB+ RAM.

---

## Quickstart

```bash
git clone https://github.com/Subhojit3610/indic-empathy-ai.git
cd indic-empathy-ai
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env    # add GEMINI_API_KEY; Redis and Groq keys are optional
uvicorn app.main:app --reload --port 8000
```

Open http://127.0.0.1:8000 for the UI or http://127.0.0.1:8000/docs for the API.

```bash
curl -X POST http://127.0.0.1:8000/detect \
  -H "Content-Type: application/json" \
  -d '{"text": "aaj mood bahut kharab hai"}'

curl -X POST http://127.0.0.1:8000/transliterate \
  -H "Content-Type: application/json" \
  -d '{"text": "namaste", "source_script": "Latin", "target_script": "Devanagari", "language": "hi"}'
```

**Docker:**

```bash
docker build -t indic-empathy-ai .
docker run -p 8000:8000 --env-file .env indic-empathy-ai
```

**Tests and lint:**

```bash
pip install -e ".[train,dev]"
ruff check . && ruff format --check .
pytest -v
```

**Deploy to Render:** the included [`render.yaml`](render.yaml) is a Render Blueprint. Connect the repo, choose the Free plan, and set `GEMINI_API_KEY`, `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN`, `ADMIN_PASSWORD`, `ADMIN_SESSION_SECRET` (and optionally `GROQ_API_KEY`).

<details>
<summary>Retraining the models</summary>

```bash
python scripts/train_classifier.py --profile v1_major --cached-only   # sentiment
python scripts/train_lid.py                                           # language ID
python scripts/convert_indicxlit_ct2.py                               # IndicXlit → CTranslate2
python scripts/evaluate_transliteration.py --max-words 2000           # Aksharantar eval
python scripts/benchmark_encoders.py                                  # Phase 3 encoder study
python scripts/benchmark.py --offline-mock                            # cache benchmark
```
</details>

---

## Project structure

```text
app/
  main.py              FastAPI app and routes
  pipeline.py          /chat orchestration
  language/            script detection, language ID, normalization
  transliteration/     IndicXlit CTranslate2 engine
  classifier.py        ONNX sentiment classifier
  cache.py             exact + semantic Redis cache
  llm.py               reply LLM chain with failover
  static/              UI and admin workbench
artifacts/             trained models and evaluation metadata (JSON)
scripts/               training, conversion, evaluation, benchmarks
tests/                 70 pytest tests
docs/FINAL_REPORT.md   full engineering and evaluation report
```

---

## Limitations

- **Sentiment is binary** (positive / negative), with no neutral class.
- **Small sentiment test set.** 306 held-out rows overall, and only 14–22 per native language, so per-language scores have wide confidence intervals.
- **Domain.** Trained on product reviews and social media text, not on real support or therapy conversations. This is a demo, not a mental-health tool.
- **Short inputs.** Language ID drops to 0.66 F1 on inputs under 4 words.
- **Transliteration accuracy** is that of the pretrained IndicXlit model with pruned frequency rescoring (**top-1 0.67–0.82** Roman → Indic after Phase 4; `indic2en` is unchanged at **0.51–0.65**). This project contributes the conversion, lexicon rescoring, serving, and evaluation, not a new neural model.
- **Memory under load.** Idle RSS on Render is measured (147.9 MB), but live load tests and p50/p95 latency on the Render container have not been run yet. The encoder comparison memory numbers were measured locally on Windows.
- Depends on free-tier API quotas (Gemini, Groq). When they are exhausted, the service returns a static reply in the user's script instead of failing.

---

## Credits

Built on public research datasets and open models. No raw dataset text is redistributed in this repository.

| Resource | Source | License | Used for |
| :--- | :--- | :---: | :--- |
| [IndicSentiment](https://huggingface.co/datasets/ai4bharat/IndicSentiment) | AI4Bharat (Doddapaneni et al., ACL 2023) | CC0-1.0 | Native-script sentiment, English LID data |
| [Aksharantar](https://huggingface.co/datasets/ai4bharat/Aksharantar) | AI4Bharat (Madhani et al., 2023) | CC0-1.0 / CC-BY-4.0 | Transliteration evaluation |
| [IndicXlit v1.0](https://github.com/AI4Bharat/IndicXlit) | AI4Bharat (Madhani et al., 2023) | MIT | Transliteration model |
| [IndicXlit `word_prob_dicts`](https://github.com/AI4Bharat/IndicXlit/releases/tag/v1.0) | AI4Bharat (Madhani et al., 2023) | MIT | Pruned frequency lexicons (`artifacts/xlit_lexicon/`) |
| [Dakshina](https://github.com/google-research-datasets/dakshina) ([HF mirror](https://huggingface.co/datasets/cidcodes/dakshina-romanized-bitext)) | Google Research (Roark et al., LREC 2020) | CC-BY-SA-4.0 | Language ID training (derived `lid_model.npz` shared under CC-BY-SA-4.0) |
| [hinglish-youtube-sentiments](https://huggingface.co/datasets/shae2977/hinglish-youtube-sentiments-dataset) | Hugging Face community | CC-BY-4.0 | Hinglish sentiment |
| [hindi-english-code-mixed-tweets](https://huggingface.co/datasets/Abhishek4896/hindi-english-code-mixed-tweets-sentiment) | Hugging Face community | MIT | Hinglish sentiment |
| [sentiment-dataset-en-hi-hinglish-v2](https://huggingface.co/datasets/airzipm/sentiment-dataset-en-hi-hinglish-v2) | Hugging Face community | Unspecified | English LID calibration (offline only) |
| [SentiMix](https://huggingface.co/datasets/RTT1/SentiMix) | SemEval-2020 Task 9 (Patwa et al.) | OpenRAIL | Phase 3 Hinglish scaling study |
| [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) ([ONNX](https://huggingface.co/Xenova/multilingual-e5-small)) | Wang et al. / Microsoft | MIT | Phase 3 encoder benchmark, opt-in backend |
| [muril-base-cased](https://huggingface.co/google/muril-base-cased) | Google Research India (Khanuja et al., 2021) | Apache-2.0 | Phase 3 encoder benchmark |

---

## License

Code is released under the [MIT License](LICENSE). Model weights derived from Dakshina (`artifacts/lid_model.npz`, `artifacts/lid_vocab.json`) are shared under CC-BY-SA-4.0. Third-party datasets and models keep their own licenses (see Credits).

---

**Author:** Subhojit · [GitHub](https://github.com/Subhojit3610)
