# Evidentara Backend

FastAPI backend application for **Evidentara** – A Domain-Routed Retrieval-Augmented Generation Framework with Domain-Specific Evidence Verification for Reliable Medical and Biomedical Question Answering Using a Shared Large Language Model.

---

## 1. Directory Structure

```text
backend/
├── app/
│   ├── api/routes/          # health.py, chat.py, models.py, status.py
│   ├── core/                # config.py, logger.py
│   ├── schemas/             # chat.py, response.py, common.py
│   ├── services/
│   │   ├── llm/             # provider_manager.py, generation_service.py, answer_generator.py
│   │   └── domain/          # domain_classifier.py
│   ├── ingestion/           # medical_loader.py, biomedical_loader.py (Planned Phase 2)
│   ├── retrieval/           # bm25.py, dense_retrieval.py, hybrid_retrieval.py (Planned Phase 2)
│   ├── pipelines/           # medical_pipeline.py, biomedical_pipeline.py (Planned Phase 2)
│   ├── verification/        # claim_extractor.py, medical_verifier.py, biomedical_verifier.py (Planned Phase 3)
│   ├── evaluation/          # retrieval_metrics.py, answer_metrics.py (Planned Phase 4)
│   ├── utils/               # exceptions.py
│   └── main.py              # FastAPI application entry point
├── data/
│   ├── raw/                 # medical/, biomedical/
│   └── processed/           # medical/, biomedical/
├── storage/
│   └── indexes/             # medical/, biomedical/ (Planned Phase 2)
├── research/
│   ├── experiments/         # baseline/, ablation/, results/
│   ├── literature_review/
│   └── documentation/
├── scripts/                 # Management and dev run scripts
├── tests/                   # Automated pytest suite
├── logs/                    # Rotating runtime log files
├── legacy/                  # Archived prototype backups
├── requirements.txt         # Backend Python dependencies
├── pyproject.toml           # Pytest & Ruff configuration
├── .env                     # Local environment variables
├── .env.example             # Configuration template
└── README.md
```

---

## 2. API Endpoints

- `GET /` - Root service metadata
- `GET /docs` - Swagger interactive API documentation
- `GET /api/v1/health` - Backend operational health
- `GET /api/v1/models` - Configured external LLM provider models and readiness descriptors
- `GET /api/v1/status` - Comprehensive system diagnostic status (including sanitized `llm_generation` status)
- `GET /api/v1/llm/providers` - Read-only sanitized multi-provider LLM status and circuit-breaker state
- `POST /api/v1/chat` - Domain-routed question answering inference

### Example Chat Request:
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are symptoms of hypertension?", "domain": "medical"}'
```

---

## 3. Local Startup

From the project root:
```powershell
.\backend\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Or from inside the `backend/` directory:
```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

---

## 4. Running Automated Tests

From the `backend/` directory:
```powershell
cd backend
.\.venv\Scripts\pytest.exe -v
```

Code quality check with Ruff:
```powershell
.\.venv\Scripts\ruff.exe check .
```

---

## 5. Dataset Downloader & Management

A dedicated script is available for downloading public starter datasets and importing registered training data:
- Script: `backend/scripts/download_datasets.py`
- Documentation: [DATASET_DOWNLOADER.md](research/documentation/DATASET_DOWNLOADER.md)

Quick commands:
```bash
# Download MedQuAD XML corpus
python scripts/download_datasets.py --medquad

# Download public BioASQ sample
python scripts/download_datasets.py --bioasq-sample

# Fetch PubMed literature sample (100 abstracts)
python scripts/download_datasets.py --pubmed --pubmed-retmax 100

# Import manually downloaded BioASQ 14b training file
python scripts/download_datasets.py --bioasq14-file "PATH_TO_DOWNLOADED_JSON"
```

---

## 6. Deployment Guidelines

1. Set `BACKEND_HOST=0.0.0.0` in `.env` or container environment.
2. Configure `CORS_ORIGINS` to allow only authorized frontend domain origins.
3. Mount persistent volumes for `backend/data/` and `backend/storage/indexes/`.
4. Configure external LLM API credentials securely via environment variables (never commit `backend/.env`).

---

## 7. Multi-Provider LLM API Integration

### Local Retrieval & Local NLI Architecture Guarantee

External LLM APIs are used **strictly for grounded answer generation** over passages selected by Evidentara's local retrieval pipelines:

```text
User Question
   ├──▶ Local Medical / Biomedical RAG (BM25 + FAISS + RRF + Cross-Encoder)
   ├──▶ Context Budgeting & [S1]/[S2] Citation Preparation
   ├──▶ ProviderManager (Primary Provider -> Sequential Ordered Fallback)
   ├──▶ Local Claim Extraction, Citation Binding & Evidence-Meta Screening
   └──▶ Local NLI Verifiers (ModernBERT-MedNLI [CPU] / BioNLI-BiomedBERT [CPU])
```

- External providers never search the web, modify source provenance, or verify factual claims.
- All verification outputs preserve `calibrated=false`, `calibration_status="not_calibrated"`, and `confidence=null`.

### Supported Providers & Official Credential Dashboards

| Provider ID | Service | Auth Header / Transport | Official Dashboard | Default Model Env (`backend/.env.example`) |
| :--- | :--- | :--- | :--- | :--- |
| `gemini` | Google Gemini API | `x-goog-api-key` (`generateContent`) | [Google AI Studio](https://aistudio.google.com/apikey) | `GEMINI_MODEL=gemini-2.5-flash` |
| `groq` | GroqCloud | `Authorization: Bearer` | [Groq Console](https://console.groq.com/keys) | `GROQ_MODEL=llama-3.3-70b-versatile` |
| `openrouter` | OpenRouter | `Authorization: Bearer` + `HTTP-Referer` / `X-Title` | [OpenRouter Keys](https://openrouter.ai/keys) | `OPENROUTER_MODEL=meta-llama/llama-3.3-70b-instruct` |
| `zai` | Z.ai GLM API | `Authorization: Bearer` (`/api/paas/v4/chat/completions`) | [Z.ai API Keys](https://z.ai/manage-apikey/apikey-list) | `ZAI_MODEL=glm-4.7` |
| `cohere` | Cohere API v2 | `Authorization: Bearer` (`/v2/chat`) | [Cohere Dashboard](https://dashboard.cohere.com/api-keys) | `COHERE_MODEL=command-a-03-2025` |
| `cloudflare` | Cloudflare Workers AI | `Authorization: Bearer` + `CLOUDFLARE_ACCOUNT_ID` (`/ai/run/{model}`) | [Cloudflare Dashboard](https://dash.cloudflare.com/) | `CLOUDFLARE_MODEL=@cf/meta/llama-3.1-8b-instruct` |
| `nvidia` | NVIDIA NIM | `Authorization: Bearer` (`integrate.api.nvidia.com/v1`) | [NVIDIA Build](https://build.nvidia.com/) | `NVIDIA_NIM_MODEL=meta/llama-3.3-70b-instruct` |

### Configuration & Changing Models Without Code Edits

All credentials and model identifiers live strictly in backend environment variables (`backend/.env`, ignored by Git — see `backend/.env.example`):

- **Primary provider:** `LLM_PRIMARY_PROVIDER=gemini`
- **Sequential fallback order:** `LLM_FALLBACK_ENABLED=true`, `LLM_FALLBACK_ORDER=groq,openrouter,zai,cohere,cloudflare,nvidia`
- **Disable individual provider:** Set `<PROVIDER>_ENABLED=false` (e.g., `ZAI_ENABLED=false`)
- **Change model without code edits:** Set `<PROVIDER>_MODEL=<new-model-id>` in `backend/.env` and restart the backend
- **Disable all external providers (sensitive-data mode):** Set `LLM_EXTERNAL_GENERATION_ENABLED=false`

### Rate Limits, Retries & Circuit Breakers

- **HTTP 429:** Parses `Retry-After` and rate-limit reset headers (`x-ratelimit-reset-requests`, `x-ratelimit-reset-tokens`), distinguishes temporary throttling from quota exhaustion, retries only if wait fits within `LLM_TOTAL_DEADLINE_SECONDS`, otherwise sets provider cooldown and falls back.
- **Circuit breakers:** In-memory per-provider `CLOSED -> OPEN -> HALF_OPEN` breakers controlled by `LLM_CIRCUIT_BREAKER_FAILURE_THRESHOLD` and `LLM_CIRCUIT_BREAKER_COOLDOWN_SECONDS` *(single-instance memory scope; store interface is extensible to Redis for multi-worker deployments)*.
- **Auth errors (`401`/`403`):** Fail fast without hiding misconfiguration behind endless fallback (`LLM_FALLBACK_ON_AUTH_ERROR=false` by default).
- **Status inspection:** `GET /api/v1/llm/providers` or `GET /api/v1/status` returns safe `configured` / `disabled` / `unavailable` / `rate_limited` / `circuit_open` metadata with zero secrets.

### Privacy & Sensitive Data Notice

- Submitted user questions and retrieved medical/biomedical passages sent to external providers are processed under each provider's respective terms and privacy policies.
- Evidentara is an academic research prototype and **does not claim HIPAA compliance or suitability for protected health information (PHI)** across third-party APIs. Never send patient-identifiable records.
- Full prompts and retrieved medical content are not logged by default (`LLM_LOG_PROMPTS=false`). Set `LLM_EXTERNAL_GENERATION_ENABLED=false` in sensitive-data environments.

### Testing & Optional Live Provider Validation

- **Pinned HTTP transport dependency:** `httpx>=0.28,<1.0` (`0.28.1` verified) powers all async external REST adapters alongside `pydantic-settings>=2.7,<3.0`.
- **Automated mocked suite (no paid API calls):**
  ```powershell
  e:\MedBioRAG\.venv\Scripts\python.exe -m pytest backend/tests -q
  e:\MedBioRAG\.venv\Scripts\python.exe -m ruff check backend
  ```
- **Optional controlled live provider validation (non-sensitive test query, only for keys configured in `backend/.env`):**
  1. Inspect `GET http://127.0.0.1:8000/api/v1/llm/providers` and confirm `"configured": true` for your configured provider (verify zero credentials in output).
  2. Submit one neutral non-clinical/non-PHI test query via `POST http://127.0.0.1:8000/api/v1/chat` with `{"question": "What role does TP53 play in apoptosis?", "domain": "biomedical", "enable_rag": true, "enable_verification": true}`.
  3. Confirm `generation_metadata.provider` matches the serving provider, `sources` preserve local IDs, `claims` are evaluated by local NLI, and `calibrated=false`.
