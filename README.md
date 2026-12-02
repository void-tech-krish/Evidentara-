# Evidentara

**A Domain-Routed Retrieval-Augmented Generation Framework with Domain-Specific Evidence Verification for Reliable Medical and Biomedical Question Answering Using a Shared Large Language Model.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18.3-61DAFB.svg)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.6-3178C6.svg)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite-6.0-646CFF.svg)](https://vite.dev/)
[![Tailwind CSS](https://img.shields.io/badge/TailwindCSS-3.4-38B2AC.svg)](https://tailwindcss.com/)
[![Multi-Provider LLM](https://img.shields.io/badge/LLM-7%20External%20APIs-green.svg)](#6-multi-provider-llm-generation-architecture)

---

## 1. Project Overview

Evidentara is an academic research prototype designed to investigate domain routing, evidence-grounded retrieval, and post-generation claim verification across two interconnected scientific domains:

1. **Medical AI (Clinical Medicine):** Focuses on clinical concepts, diagnostic guidelines, symptoms, patient education, and safe therapeutic overviews with strict abstention against diagnostic claims.
2. **Biomedical AI (Biological Sciences):** Focuses on molecular biology, cellular pathways, genetics, biochemistry, and pharmacological mechanisms with peer-level academic scientific rigor.

### Two-Folder Architecture
Evidentara follows a strict two-folder application architecture:
- `frontend/` – React 18 + TypeScript + Vite + Tailwind CSS + Axios + Lucide React.
- `backend/` – Python 3.12 + FastAPI + Pydantic + Uvicorn + Requests + Loguru.

The application leverages **seven configurable external LLM API providers** (Google Gemini, GroqCloud, OpenRouter, Z.ai GLM, Cohere, Cloudflare Workers AI, and NVIDIA NIM) with automatic circuit-breaker failover, while keeping all hybrid retrieval and NLI claim-verification models running locally on CPU/GPU.

> **ACADEMIC NOTICE:** Evidentara enforces strict local evidence grounding (BM25 + FAISS + RRF + Cross-Encoder) and post-generation claim-level verification via local `ModernBERT-MedNLI` and `BioNLI-BiomedBERT` models. Verification scores remain uncalibrated (`calibrated=false`).

---

## 2. Directory Structure

```text
Evidentara/
├── frontend/                        # Frontend Application Root
│   ├── public/                      # Static assets
│   ├── src/
│   │   ├── assets/                  # Icons & images
│   │   ├── components/
│   │   │   ├── layout/              # Sidebar, Header, MainLayout
│   │   │   ├── chat/                # ChatWindow, ChatInput, MessageBubble, DomainSelector, SourcePanel
│   │   │   ├── dashboard/           # StatusCard, DomainCard, ResearchOverview
│   │   │   └── common/              # Button, Loader, ErrorMessage
│   │   ├── pages/                   # Dashboard, AIChat, MedicalAI, BiomedicalAI, ResearchAnalytics, SystemStatus
│   │   ├── services/                # api.ts (Typed Axios client)
│   │   ├── hooks/                   # useChat.ts, useSystemStatus.ts
│   │   ├── context/                 # AppContext.tsx
│   │   ├── types/                   # chat.ts, system.ts
│   │   ├── App.tsx                  # React Router configuration
│   │   ├── main.tsx                 # Application entry point
│   │   ├── index.css                # Tailwind CSS styles
│   │   └── vite-env.d.ts            # Vite environment typings
│   ├── legacy/                      # Archived frontend migration notes
│   ├── package.json                 # NPM dependencies and scripts
│   ├── package-lock.json
│   ├── tsconfig.json                # TypeScript configuration
│   ├── vite.config.ts               # Vite configuration (port 5173, host 127.0.0.1)
│   ├── tailwind.config.js
│   ├── postcss.config.js
│   ├── .env.example
│   └── README.md
│
├── backend/                         # Backend Application Root
│   ├── app/
│   │   ├── main.py                  # FastAPI application entry point (/api/v1 router & CORS)
│   │   ├── api/routes/              # health.py, chat.py, models.py, status.py
│   │   ├── core/                    # config.py (Pydantic Settings), logger.py (Loguru)
│   │   ├── schemas/                 # chat.py, response.py, common.py
│   │   ├── services/
│   │   │   ├── llm/                 # provider_manager.py, generation_service.py, answer_generator.py
│   │   │   └── domain/              # domain_classifier.py
│   │   ├── ingestion/               # medical_loader.py, biomedical_loader.py (Planned Phase 2)
│   │   ├── retrieval/               # bm25.py, dense_retrieval.py, hybrid_retrieval.py (Planned Phase 2)
│   │   ├── pipelines/               # medical_pipeline.py, biomedical_pipeline.py (Planned Phase 2)
│   │   ├── verification/            # claim_extractor.py, medical_verifier.py, biomedical_verifier.py (Planned Phase 3)
│   │   ├── evaluation/              # retrieval_metrics.py, answer_metrics.py (Planned Phase 4)
│   │   └── utils/                   # exceptions.py
│   ├── data/
│   │   ├── raw/                     # medical/, biomedical/
│   │   └── processed/               # medical/, biomedical/
│   ├── storage/
│   │   └── indexes/                 # medical/, biomedical/ (Planned Phase 2)
│   ├── research/
│   │   ├── experiments/             # baseline/, ablation/, results/
│   │   ├── literature_review/
│   │   └── documentation/
│   ├── scripts/                     # run_dev.py and operational utilities
│   ├── tests/                       # Automated pytest suite (6 tests modules)
│   ├── logs/                        # Rotating runtime log files
│   ├── legacy/                      # Archived prototype backups (e.g. streamlit_app.py)
│   ├── requirements.txt             # Python backend dependencies
│   ├── pyproject.toml               # Pytest and Ruff configuration
│   ├── .env.example
│   └── README.md
│
├── .gitignore                       # Git ignore rules
└── README.md                        # Master project documentation
```

---

## 3. Quickstart & Execution

### Step 1: Configure Backend External LLM API Keys
Copy `backend/.env.example` to `backend/.env` and set credentials for at least one of the 7 supported external LLM API providers (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `ZAI_API_KEY`, `COHERE_API_KEY`, `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID`, or `NVIDIA_NIM_API_KEY`).

### Step 2: Launch the FastAPI Backend
From the project root:
```powershell
.\backend\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```
Or from the `backend/` directory:
```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
- Interactive Swagger Documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Health Check: [http://127.0.0.1:8000/api/v1/health](http://127.0.0.1:8000/api/v1/health)

### Step 3: Launch the React Frontend
In a separate terminal, navigate to `frontend/`:
```powershell
cd frontend
npm run dev
```
Open [http://localhost:5173](http://localhost:5173) in your browser.

---

## 4. Automated Tests & Code Quality

### Backend Unit Tests & Linting
Run from the `backend/` directory:
```powershell
cd backend
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\ruff.exe check .
```

### Frontend Production Build
Run from the `frontend/` directory:
```powershell
cd frontend
npm run build
```

---

## 5. Deployment Guidelines

For containerized or cloud deployment:
1. **Frontend:** Deployed from `frontend/` using static hosting (e.g. Nginx, Cloudflare Pages, S3). Set `VITE_API_BASE_URL` to the public FastAPI URL.
2. **Backend:** Deployed from `backend/` using Docker or Uvicorn container. Set `BACKEND_HOST=0.0.0.0` and configure `CORS_ORIGINS`.
3. **Storage:** Mount persistent volumes to `backend/data/` and `backend/storage/indexes/`.

---

## 6. Multi-Provider LLM Generation Architecture

Evidentara supports seven external LLM API providers (`gemini`, `groq`, `openrouter`, `zai`, `cohere`, `cloudflare`, `nvidia`), while keeping **retrieval** (BM25 + FAISS + RRF + Cross-Encoder reranking) and **claim-level NLI verification** (`ModernBERT-MedNLI` and `BioNLI-BiomedBERT` on CPU) **100% local and unchanged**.

```text
User Question -> Domain Routing -> Local BM25 + FAISS + RRF + Cross-Encoder
    -> Local Evidence Selection -> Primary LLM Provider (with ordered fallback)
    -> Local Claim Extractor & Citation Binding -> Local Evidence-Meta Filter
    -> Local ModernBERT-MedNLI / BioNLI-BiomedBERT -> ChatResponse (calibrated=false)
```

See [backend/README.md](backend/README.md) for all environment variables, credential setup, rate-limit/circuit-breaker policy, privacy guidelines, and optional live validation instructions.

---

## 7. Academic Safety Disclaimer

> **DISCLAIMER:** Evidentara is an experimental academic research prototype developed strictly for scientific study in domain-routed generative AI and claim verification. It is **not** a certified medical diagnostic device or clinical decision support system. It must **not** be used for patient diagnosis, treatment planning, or prescribing medications. Consult qualified healthcare professionals for medical advice.
