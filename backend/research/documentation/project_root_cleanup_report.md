# Evidentara — Project Root Cleanup & Deployment Structure Report

**Generated:** `2026-12-01`  
**Project Root:** `E:\MedBioRAG`  
**Pre-Modification Audit:** [root_cleanup_audit.md](file:///E:/MedBioRAG/backend/research/documentation/root_cleanup_audit.md)

---

## 1. Before & After Directory Structure

### Before Cleanup (9 Root Entries)
```text
E:\MedBioRAG/
├── .gitignore
├── .pytest_cache/             (temporary cache)
├── .ruff_cache/               (temporary cache)
├── .venv/                     (root Python 3.12 virtual environment)
├── BioASQ-SampleDataB.json    (duplicate of backend/data/raw/biomedical/bioasq/ copies)
├── MedQuAD-master/            (11,277 duplicate files + 4 extracted LiveQA files)
├── README.md
├── backend/
└── frontend/
```

### After Cleanup (Exact Target Root: 2 App Directories + 2 Root Config/Doc Files)
```text
E:\MedBioRAG/
├── backend/                   (includes backend/.venv/ and preserved backend/.venv-bionli/)
├── frontend/                  (includes VITE_API_BASE_URL config and production dist/)
├── .gitignore
└── README.md
```
- **Hidden Git Metadata:** Not present (`git status` confirmed no `.git/` directory exists at `E:\MedBioRAG`).

---

## 2. Directories Deleted (All Safely Verified Before Removal)

| Deleted Path | Category | Pre-Deletion Verification |
| :--- | :--- | :--- |
| `E:\MedBioRAG\.pytest_cache/` | Temporary Cache | Regenerable Pytest cache |
| `E:\MedBioRAG\.ruff_cache/` | Temporary Cache | Regenerable Ruff lint cache (kept out of root using `--no-cache` or `backend/` paths) |
| `E:\MedBioRAG\.venv/` | Replaced Root Venv | Replaced first by fresh `backend/.venv/`; deleted only after `348 passed` pytest, `All checks passed!` ruff, NLI/index load, and live `uvicorn` restart from `backend/.venv/` succeeded |
| `E:\MedBioRAG\BioASQ-SampleDataB.json` | Redundant Dataset Copy | SHA-256 `b40020e8...` matched `backend/data/raw/biomedical/bioasq/bioasq_sample.json` and `bioasq_task8b_public_sample.json` byte-for-byte |
| `E:\MedBioRAG\MedQuAD-master/` | Redundant Dataset Copy | `11,277` files matched `backend/data/raw/medical/medquad/repository/MedQuAD-master/` byte-for-byte; remaining `4` extracted LiveQA files were copied & hash-verified into `backend/data/raw/medical/medquad/` prior to removal |

---

## 3. Files Copied/Preserved & Dataset SHA-256 Verification

1. **BioASQ Public Task 8B Sample:**
   - Root `BioASQ-SampleDataB.json` (`69,952` bytes) SHA-256:  
     `b40020e87342f3162c647b63197f4222d65b262a3fcc89a102619cc742c90b41`
   - Existing `backend/data/raw/biomedical/bioasq/bioasq_sample.json` & `bioasq_task8b_public_sample.json` SHA-256:  
     `b40020e87342f3162c647b63197f4222d65b262a3fcc89a102619cc742c90b41` (**100% match**)
2. **MedQuAD Repository & Extracted LiveQA Evaluation Files:**
   - `11,277 / 11,281` files in `MedQuAD-master/` matched `backend/data/raw/medical/medquad/repository/MedQuAD-master/` (including `LICENSE.txt`, `readme.txt`, and all 12 NIH XML directories) with `0` hash mismatches; `QA-TestSet-LiveQA-Med-Qrels-2479-Answers.zip` matched `backend/data/raw/medical/medquad/QA-TestSet-LiveQA-Med-Qrels-2479-Answers.zip` byte-for-byte.
   - Copied & verified the 4 extracted LiveQA files into `backend/data/raw/medical/medquad/QA-TestSet-LiveQA-Med-Qrels-2479-Answers/`:
     - `QA-TestSet-LiveQA-Med-Qrels-2479-Answers/All-2479-Answers-retrieved-from-MedQuAD.csv` — SHA-256 `0dad0f96fba17eea7592d5f592aa31f2f809bb96eae45a2663422958060a0929` (`hash_match: True`)
     - `QA-TestSet-LiveQA-Med-Qrels-2479-Answers/All-qrels_LiveQAMed2017-TestQuestions_2479_Judged-Answers.txt` — SHA-256 `565fcbca824f25497d0951417e3e8f8fa6d2c37acae02cd2422e1d7f7981bf9d` (`hash_match: True`)
     - `__MACOSX/QA-TestSet-LiveQA-Med-Qrels-2479-Answers/._All-2479-Answers-retrieved-from-MedQuAD.csv` — SHA-256 `2dbfff0f0bcbcabcdc79e7bfc0ff6f0e4bb2788c849e39a7e6f5209cfb138d7a` (`hash_match: True`)
     - `__MACOSX/QA-TestSet-LiveQA-Med-Qrels-2479-Answers/._All-qrels_LiveQAMed2017-TestQuestions_2479_Judged-Answers.txt` — SHA-256 `7855f5b634475912987553502f8acf43c7806065cb9064a4311b8be474592034` (`hash_match: True`)

---

## 4. Python Virtual Environment Migration (`backend/.venv/`)

- **New Environment:** Created cleanly from `C:\Users\Krishna Nariya\AppData\Local\Programs\Python\Python312\python.exe -m venv E:\MedBioRAG\backend\.venv` (Python `3.12.3`).
- **Research Environment Preserved:** `E:\MedBioRAG\backend\.venv-bionli\` left untouched.
- **`backend/requirements.txt` Compatibility Fix Discovered & Applied:**
  - Initial install of `sentence-transformers>=3.0,<4.0` installed `transformers==4.57.6`, which triggered `ValueError: Tokenizer class TokenizersBackend does not exist or is not currently imported` on the local `ModernBERT-MedNLI` checkpoint (`tokenizer_config.json` uses `"tokenizer_class": "TokenizersBackend"`).
  - Updated [`backend/requirements.txt`](file:///E:/MedBioRAG/backend/requirements.txt) to `sentence-transformers>=3.0,<7.0`, `transformers>=5.0.0`, `huggingface-hub>=0.20.0,<3.0` and installed `transformers==5.24.0`, `sentence-transformers==6.3.0`, `huggingface-hub==2.4.0`, `tokenizers==0.23.3`, `httpx==0.28.1`, `python-multipart==0.0.34` into `backend/.venv/`, resolving all 7 `ModernBERT-MedNLI` test failures immediately.
- **Documentation Updated:** Updated venv quickstart paths in [`README.md`](file:///E:/MedBioRAG/README.md) and [`backend/README.md`](file:///E:/MedBioRAG/backend/README.md) to `.\backend\.venv\Scripts\...` / `.\.venv\Scripts\...`.

---

## 5. `.gitignore` & Secret Hygiene Updates

Updated [`E:\MedBioRAG\.gitignore`](file:///E:/MedBioRAG/.gitignore) to exclude:
- Virtual environments: `**/.venv/`, `**/.venv-bionli/`, `.venv/`, `.venv-bionli/`, `venv/`, `ENV/`, `env/`
- Caches & byte-code: `**/__pycache__/`, `**/.pytest_cache/`, `**/.ruff_cache/`, `.pytest_cache/`, `.ruff_cache/`
- Environment & secret files: `.env`, `.env.*` (`!.env.example`, `!**/.env.example`), `backend/.env`, `frontend/.env`, `*.pem`, `*.key`
- Frontend artifacts: `node_modules/`, `frontend/node_modules/`, `frontend/dist/`, `dist/`, `build/`, `*.tsbuildinfo`
- Logs, scratch, and large binary datasets/indexes/models: `*.log`, `backend/logs/*.log`, `backend/scratch/`, `backend/storage/indexes_v1_baseline/`, `backend/storage/models/**/*.safetensors`, `*.bin`, `*.pt` while preserving `.gitkeep`, `index_manifest.json`, `requirements.txt`, `package.json`, `package-lock.json`, model JSON configs, source code, and research docs.

---

## 6. Deployment Configuration Audit & Fixes

- **Backend (`backend/app/main.py` & `backend/app/core/config.py`):**
  - Entry point: `app.main:app` (inside `backend/`) or `backend.app.main:app` (from root).
  - Paths (`DATA_DIR`, `STORAGE_DIR`, `INDEX_DIR`, `LOG_DIR`, `RESEARCH_DIR`, `MODELS_DIR`, `MEDICAL_NLI_MODEL_PATH`, `BIOMEDICAL_NLI_MODEL_PATH`) resolve dynamically relative to `BACKEND_ROOT` — zero hardcoded `E:\MedBioRAG` paths required at runtime.
  - All 7 external LLM providers configured exclusively via backend environment variables (`backend/.env` / deployment secrets). Zero Ollama references exist.
- **Frontend (`frontend/src/services/api.ts` & `frontend/src/pages/SystemStatus.tsx`):**
  - `api.ts` reads `import.meta.env.VITE_API_BASE_URL` cleanly (`frontend/.env.example` documented).
  - Replaced hardcoded UI strings (`Client Host: http://localhost:5173` and `Server Host: http://127.0.0.1:8000`) in [`SystemStatus.tsx`](file:///E:/MedBioRAG/frontend/src/pages/SystemStatus.tsx) with runtime `window.location.origin` and `import.meta.env.VITE_API_BASE_URL || '/api/v1'`.
  - Audited `frontend/dist/` after build: `FRONTEND_DIST_SECRET_HITS = []` (zero API keys in client bundle).

---

## 7. Full Verification Results (Executed After All Cleanup Edits)

| Verification Check | Command / Target | Exact Result |
| :--- | :--- | :--- |
| **Backend Pytest Suite** | `E:\MedBioRAG\backend\.venv\Scripts\python.exe -m pytest -o cache_dir=E:\MedBioRAG\backend\.pytest_cache E:\MedBioRAG\backend\tests -q` | **`348 passed in 36.43s`** (`0` failed, `0` skipped) |
| **Backend Ruff Lint** | `E:\MedBioRAG\backend\.venv\Scripts\python.exe -m ruff check --no-cache E:\MedBioRAG\backend` | **`All checks passed!`** (`0` errors) |
| **Frontend Production Build** | `npm.cmd --prefix E:\MedBioRAG\frontend run build` | **`tsc -b && vite build` succeeded** (`✓ 1669 modules transformed`, built in `4.64s`) |
| **Root Filesystem Audit** | Direct `iterdir()` on `E:\MedBioRAG` | **Exact match:** `[('.gitignore', 'FILE'), ('backend', 'DIR'), ('frontend', 'DIR'), ('README.md', 'FILE')]` |
| **Live Server & Model Probe** | Restarted Uvicorn (`backend/.venv`) on `127.0.0.1:8000` + Vite on `127.0.0.1:5173` ([live_verification_results.json](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/live_verification_results.json)) | `GET /` `200`, `/api/v1/health` `200`, `/api/v1/retrieval/status` (`27,859` Medical / `1,302` Biomedical chunks, `manifest_valid=True`), live Medical comparative + Biomedical `BioNLI-BiomedBERT` + abstention trap all `200 OK` with `calibrated=[False]` and `confidence=[None]` |
| **Direct Model Load Verification** | `backend/.venv` loading Medical/Biomedical indexes + NLI checkpoints | `ModernBERT-MedNLI`, `BioNLI-BiomedBERT`, `MedicalPipeline`, `BiomedicalPipeline`, and all 7 LLM provider configs verified loaded |

---

## 8. Remaining Deployment Limitations

1. **Large Local Storage Footprint (~1.6 GB Total):** `backend/storage/` (`992 MB` local transformer NLI models + `100 MB` `v2_clean` indexes + `82 MB` `indexes_v1_baseline/` backup) and `backend/data/` (`419 MB` raw + processed corpora) exceed free-tier serverless container/function image limits; deploy `backend/` on a container/VM with persistent disk/volume mounts or external artifact hydration at startup (`MODELS_DIR`, `INDEX_DIR`).
2. **CPU Memory & Request Latency:** Running `all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`, `ncbi/MedCPT-Cross-Encoder`, `ModernBERT-MedNLI`, and `BioNLI-BiomedBERT` simultaneously in memory requires multi-GB RAM and 30–120s cold-load / CPU verification headroom.
3. **External LLM Provider Account Availability:** Currently `openrouter` and `cohere` succeed live (`gemini` free-tier 20 RPD quota exhausted, `groq` model inaccessible, `zai` insufficient balance, `nvidia` configured model EOL); update keys/quotas/model IDs via deployment secrets.
4. **No Git Repository Initialized:** `E:\MedBioRAG` has `.gitignore` configured cleanly but currently contains no `.git/` repository history.
