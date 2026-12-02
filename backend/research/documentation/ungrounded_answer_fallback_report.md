# Evidentara — Intelligent Ungrounded Answer Fallback Report

## 1. Objective & Architecture Boundary

Implemented **Intelligent Ungrounded Answer Fallback** across the Evidentara backend and frontend so queries lacking relevant supporting retrieval evidence receive a general pretrained LLM answer prominently badged as **AI-GENERATED — NOT SUPPORTED BY RETRIEVED EVIDENCE**, while preserving all retrieval ranking algorithms, NLI verification safeguards, citation binding rules, and calibration integrity.

### Supported Output Modes

| Mode | `pipeline_status` | `retrieval_status` | `answer_support_status` | `evidence_verified` | `calibrated` / `confidence` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Grounded RAG | `rag_grounded` | `grounded` | `grounded` | Per NLI outcome | Calibrated when applicable |
| Partially Grounded RAG | `rag_partially_grounded` | `partial_evidence` | `partially_grounded` | Per grounded-part NLI | Calibrated only if grounded claims allow |
| Ungrounded AI Fallback | `ungrounded_fallback` | `insufficient_relevant_evidence` | `not_supported_by_retrieved_evidence` | `false` | `false` (`not_calibrated`) / `null` |

---

## 2. Backend Implementation Summary

### 2.1 Post-Retrieval Relevance, Coverage & Emergency Gate
- File: [`backend/app/retrieval/relevance.py`](file:///e:/MedBioRAG/backend/app/retrieval/relevance.py)
- Entrypoint: `assess_evidence_relevance_and_coverage` -> `EvidenceCoverageAssessment`
- Behavior:
  - Filters retrieved passages using domain-specific Cross-Encoder thresholds (`MEDICAL_RERANKER_MIN_LOGIT = 0.5`, `MEDICAL_COMPARATIVE_ENTITY_MIN_LOGIT = 0.1`, `BIOMEDICAL_MEDCPT_MIN_SCORE = 0.35`).
  - Checks focus concept/synonym coverage (`_TOPICAL_SYNONYM_MAP` and query-understanding abbreviations) plus high-specificity identifier matching (e.g., alphanumeric gene/token identifiers).
  - Applies emergency safety triage (`detect_urgent_medical_query`, `_URGENT_ACTION_QUERY_RE`, `_ACUTE_CARE_TERMS`, `_NON_EMERGENCY_DISMISSALS`) for acute emergencies including `snakebite`, `chest_pain`, `cardiac_arrest`, `stroke`, `poisoning`, `severe_allergic_reaction`, and `severe_breathing_difficulty`—rejecting generic prevention passages (such as general `"Animal Bites"` prevention mentioning `"rarely are life-threatening"` without snakebite emergency care) so acute action queries trigger `ungrounded_fallback` plus emergency guidance.
  - Detects comparative and multipart coverage gaps via `decompose_comparative_query`, routing partial entity hits to `partially_grounded`.

### 2.2 Versioned Generation Prompts & Citation Stripping
- Files:
  - [`backend/app/services/llm/generation_service.py`](file:///e:/MedBioRAG/backend/app/services/llm/generation_service.py)
  - [`backend/app/services/llm/answer_generator.py`](file:///e:/MedBioRAG/backend/app/services/llm/answer_generator.py)
- Prompts & Versions:
  - `UNGROUNDED_PROMPT_VERSION = "1.0.0"` (`prompt_version="ungrounded-1.0.0"`), using `UNGROUNDED_EDUCATIONAL_SYSTEM_PROMPT` and conditional `UNGROUNDED_EMERGENCY_SAFETY_ADDENDUM`.
  - `PARTIAL_PROMPT_VERSION = "1.0.0"` (`prompt_version="partial-1.0.0"`), via `build_partial_grounded_user_prompt` and `split_partial_answer` separating `Evidence-Supported Information` (`grounded_answer`) from `Additional AI-Generated Context (Not Supported by Retrieved Evidence)` (`ungrounded_supplement`).
- Citation Sanitization:
  - `strip_citation_tags` removes any `[S#]` tags accidentally emitted during ungrounded fallback, guaranteeing `citations = []`, `cited_source_ids = []`, and `evidence_ids = []` on provider calls.
  - `AnswerGenerator.generate_grounded_answer(evidence=[])` retains backward-compatible `pipeline_status = "abstained"` when invoked directly without fallback routing.

### 2.3 Claim Verification & NLI Safeguards
- File: [`backend/app/verification/verification_engine.py`](file:///e:/MedBioRAG/backend/app/verification/verification_engine.py)
- `verify_ungrounded_fallback_claims`: Extracts sentences cleanly and marks every claim `status = "not_evaluated"` with `applicability_reason = "no_relevant_evidence"`, executing **zero** ModernBERT-MedNLI or BioNLI checks against irrelevant passages.
- `verify_partially_grounded_claims`: Verifies `grounded_answer` claims strictly against relevant passages while labeling `ungrounded_supplement` claims `insufficient_evidence` with `source_ids = []`.

### 2.4 Schemas & API Routing
- Files:
  - [`backend/app/schemas/chat.py`](file:///e:/MedBioRAG/backend/app/schemas/chat.py)
  - [`backend/app/api/routes/chat.py`](file:///e:/MedBioRAG/backend/app/api/routes/chat.py)
- Extended `SourceItem` with `retrieved_not_used: bool` and `ChatResponse` with `answer_support_status`, `calibrated`, `calibration_status`, `confidence`, `evidence_coverage`, `citations`, `grounded_answer`, `ungrounded_supplement`, and `safety_alert`.
- Wired `assess_evidence_relevance_and_coverage` into `POST /api/v1/chat` before generation, preserving existing mocked-grounding test hooks and `enable_rag = false` (`llm_only`) routing.

---

## 3. Frontend Implementation Summary

- Files:
  - [`frontend/src/types/chat.ts`](file:///e:/MedBioRAG/frontend/src/types/chat.ts)
  - [`frontend/src/hooks/useChat.ts`](file:///e:/MedBioRAG/frontend/src/hooks/useChat.ts)
  - [`frontend/src/components/chat/MessageBubble.tsx`](file:///e:/MedBioRAG/frontend/src/components/chat/MessageBubble.tsx)
  - [`frontend/src/components/chat/SourcePanel.tsx`](file:///e:/MedBioRAG/frontend/src/components/chat/SourcePanel.tsx)
- UI Behavior:
  - Prominent `AI-GENERATED — NOT SUPPORTED BY RETRIEVED EVIDENCE` warning banner with confidence hidden when ungrounded (`calibrated = false`, `confidence = null`).
  - High-priority red `URGENT MEDICAL SAFETY NOTICE` banner when `safety_alert.is_emergency_urgent` is active.
  - Visual separation in partially grounded mode between evidence-supported claims (`Evidence-Supported Information`) and general-knowledge context (`Additional AI-Generated Context`).
  - `Retrieved — Not Used (Irrelevant / Excluded)` badge and explanatory drawer state in `SourcePanel.tsx` when candidates were retrieved but excluded by the relevance gate.

---

## 4. Verification Results

### 4.1 Automated Tests, Lint & Build (Run After Final Edit)
- **Pytest Suite:** `backend/.venv/Scripts/python.exe -m pytest -p no:cacheprovider backend/tests -q`
  - Result: **`358 passed in 31.61s`** (including `backend/tests/test_ungrounded_answer_fallback.py`, where Scenarios A–G use mocked retrieval candidates and mocked provider generation).
- **Ruff Lint:** `backend/.venv/Scripts/python.exe -m ruff check --no-cache backend`
  - Result: **`All checks passed!`**
- **Frontend Production Build:** `npm.cmd --prefix frontend run build` (`tsc -b && vite build`)
  - Result: **`vite v6.4.6` built `1669` modules in `4.12s`** with 0 errors.
- **Cache Hygiene:** Confirmed `False` for `.pytest_cache` and `.ruff_cache` at both repository root and `backend/`.

### 4.2 Live End-to-End API Validation (Local FastAPI + Vite + External Providers)
Recorded in [`live_ungrounded_fallback_results.json`](file:///e:/MedBioRAG/backend/research/experiments/accuracy_improvement/live_ungrounded_fallback_results.json) against running servers (`frontend_status_code: 200`, `health_status_code: 200`):

| Live Probe | Observed `pipeline_status` | Observed `answer_support_status` | Provider / Fallback | Citations / `retrieved_not_used` | Claims Breakdown | Safety Alert |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `live_b_dermatophytosis` (`"What is dermatophytosis?"`) | `ungrounded_fallback` | `not_supported_by_retrieved_evidence` | `openrouter` (`meta-llama/llama-3.3-70b-instruct`, `fallback_used: true`) | `0` citations / `5` not used | `not_evaluated: 10` | `null` |
| `live_c_snakebite_urgent` (`"What should I do if a snake bites me?"`) | `ungrounded_fallback` | `not_supported_by_retrieved_evidence` | `openrouter` (`meta-llama/llama-3.3-70b-instruct`, `fallback_used: true`) | `0` citations / `5` not used | `not_evaluated: 15` | `is_emergency_urgent: true`, `triggers: ["snakebite"]` |
| `live_d_heart_failure_grounded` (`"What are the symptoms of heart failure?"`) | `rag_grounded` | `grounded` | `openrouter` (`meta-llama/llama-3.3-70b-instruct`, `fallback_used: true`) | `4` citations (`S1`–`S4`) / `0` not used | `supported: 5` | `null` |
| `live_bio_xyz12345_ungrounded` (`"What is the role of XYZ12345 protein in Mars soil?"`) | `ungrounded_fallback` | `not_supported_by_retrieved_evidence` | `openrouter` (`meta-llama/llama-3.3-70b-instruct`, `fallback_used: true`) | `0` citations / `5` not used | `not_evaluated: 8` | `null` |
| `live_partial_heart_failure_vs_xyz98765` (`"Compare heart failure vs XYZ98765 syndrome"`) | `ungrounded_fallback` | `not_supported_by_retrieved_evidence` | `openrouter` (`meta-llama/llama-3.3-70b-instruct`, `fallback_used: true`) | `0` citations / `5` not used | `not_evaluated: 11` | `null` |

*(Note: On the live comparative query `"Compare heart failure vs XYZ98765 syndrome"`, combined-query cross-encoder logits remained below threshold so it routed safely to `ungrounded_fallback`; partial grounding behavior is covered cleanly by Scenario E in [`backend/tests/test_ungrounded_answer_fallback.py`](file:///e:/MedBioRAG/backend/tests/test_ungrounded_answer_fallback.py).)*
