# Evidentara — Six-Step Accuracy Improvement Final Technical Report

**Generated:** `2026-12-01`  
**Project Root:** `E:\MedBioRAG`  
**Checkpoints Preserved:** `ygivenx/modernbert-base-mednli` (`sha256: 865233d4f74e5039c91b07e17d685384671c11b031d1174a03b1a184791b384f`) and `BioNLI-BiomedBERT` (`sha256: 4a9fdcc81e70428e3919f9d25c2b19f27246cea1418b717658214a28dab67bd4`) remain untouched and unmodified (`calibrated=False`, `calibration_status="not_calibrated"`, `confidence=None`).  
**Human Annotations & Calibration Policy:** Phase 5.3 human annotation remains at `0 / 400` (`pending_human_annotation`), Phase 5.4 IAA remains `BLOCKED_PREFLIGHT`, and Phase 5.5 calibration remains strictly fail-closed (`CALIBRATION_NOT_READY`).

---

## 1. Executive Summary & Measured Outcomes

Across Steps 0–6, Evidentara's corpus integrity, comparative/abbreviated retrieval grounding, prompt completeness, citation metrics parser, and claim boundary extractor were systematically audited, improved where empirical errors existed, and evaluated on strictly disjoint held-out benchmarks:

- **Step 1 (`v1_baseline` -> `v2_clean` Corpus & Indexes):** Audited `16,407` medical documents and `588` biomedical documents across 15 quality checks while archiving `indexes_v1_baseline/` and leaving all raw files unmodified. Repaired `4,091` colliding MedQuAD `record_id`s, quarantined `619` medical rows (`598` duplicate content rows, `15` zero-answer question echoes, `6` URL/PDQ referral stubs) and `6` biomedical rows (`5` duplicates, `1` URL stub), and filtered `2,246` >3x GARD/Orphanet boilerplate chunks. Rebuilt Medical (`27,859` chunks across `15,788` unique docs, `0` orphans) and Biomedical (`1,302` chunks across `582` unique docs, `0` orphans) BM25 + FAISS indexes with verified SHA-256 manifests.
- **Step 2 (Retrieval Optimization):** On the MedQuAD validation set including recovered colliding-ID queries (`N=28`), `v2_clean` raised known-item origin `Recall@10` from `0.7143` -> `1.0000` (`+0.2857`) and `MRR` from `0.6964` -> `0.8929` (`+0.1965`). Added non-destructive clinical/biomedical abbreviation & synonym expansion (`query_understanding.py`), extended comparative entity decomposition to `BiomedicalPipeline`, and expanded `is_stub_link_chunk` (`www.` + PDQ referral filtering), lifting Step 2 comparative both-entities coverage from `10/12` (`1` stub) to **`12/12` (`0` stubs)**.
- **Step 3 (Prompt v2.0 & Multi-Provider Audit):** Upgraded `generation_service.py` to `PROMPT_VERSION = "2.0.0"` with clinical diagnostic/treatment/contraindication separation, molecular directionality rules, and dynamic comparative/multi-part structuring. Controlled live runs succeeded `4/4` on `cohere` (`command-a-03-2025`, improving `Dimension Completeness` `0.8333 -> 1.0000`) and `4/4` on `openrouter` (`meta-llama/llama-3.3-70b-instruct`), while transparently logging errors on `gemini` (`429` free-tier 20 RPD exhausted), `groq` (`404` model not accessible), `zai` (`429` insufficient balance), and `nvidia` (`410` model EOL).
- **Step 4 (Verification Error Analysis & Deterministic Fixes):** Fixed comma-separated citation parsing (`[S1, S2]`) in `answer_metrics.py`, protected `"et al."`, clinical route abbreviations (`p.o.`, `i.v.`, `i.m.`), numbered lists (`1.`), and markdown headings/bullets in `claim_extractor.py`, and enforced `truncation="only_first"` in both NLI wrappers. Evaluated `ModernBERT-MedNLI` (`13/15` unit probes pass) and `BioNLI-BiomedBERT` (`6/9` diagnostic probes; out-of-scope composition/factoid queries cleanly route to `NOT_EVALUATED`).
- **Step 5 & Step 6 (Disjoint Held-Out Evaluation):**
  - Constructed `medical_benchmark_v1.jsonl` (`42` queries, `0` overlap with Step 2), `biomedical_qa_benchmark_v1.jsonl` (`18` queries), and strictly train/dev-disjoint **`bionli_heldout_disjoint_test_v1.jsonl` (`4,918` rows across `1,000` unseen PMIDs; `112` dev-overlapping PMIDs removed from official `test.csv`)**.
  - On `N=4,918` disjoint BioNLI held-out rows, `BioNLI-BiomedBERT` achieved **`Accuracy = 0.8591`** (`95% CI [0.8488, 0.8695]`), **`Macro-F1 = 0.8130`** (`[0.8011, 0.8250]`), **`Balanced Acc = 0.8713`** (`[0.8611, 0.8818]`), **`MCC = 0.6521`**, and **`ROC-AUC = 0.9433`**, outperforming the Majority-Class Baseline (`Macro-F1 = 0.4434`) and Rule-Based Heuristic Baseline (`Macro-F1 = 0.5076`).

---

## 2. Step 0 — Baseline System Audit Summary

| Component | Baseline Value / Architecture | Audit Source |
| :--- | :--- | :--- |
| Medical Retrieval | `MedicalPipeline`: BM25 + FAISS (`all-MiniLM-L6-v2`) + RRF (`k=60`) + `ms-marco-MiniLM-L-6-v2` (`retrieve_k=20`, `top_k=5`) | [baseline_report.json](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/baseline_report.json) |
| Biomedical Retrieval | `BiomedicalPipeline`: BM25 + FAISS (`all-MiniLM-L6-v2`) + RRF (`k=60`) + `ncbi/MedCPT-Cross-Encoder` | [baseline_report.md](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/baseline_report.md) |
| LLM Providers | 7 supported (`gemini`, `groq`, `openrouter`, `zai`, `cohere`, `cloudflare`, `nvidia`), 6 configured (`primary=gemini`, `fallback_enabled=True`) | [evaluation_manifest.json](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/evaluation_manifest.json) |
| Medical & Biomedical NLI | `ModernBERT-MedNLI` (CPU, 3-class, `calibrated=False`), `BioNLI-BiomedBERT` (CPU, binary `INCONSISTENT/CONSISTENT`, `calibrated=False`) | [baseline_report.md](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/baseline_report.md) |
| Corpus Baseline (`v1`) | Medical: `16,407` rows (`11,721` unique, `22,661` chunks); Biomedical: `588` rows (`583` unique, `1,303` chunks) | [dataset_quality_metrics.json](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/dataset_quality_metrics.json) |
| BioNLI Dev Split (`N=12,806`) | `Macro-F1 = 0.8365`, `Balanced Acc = 0.8859`, `MCC = 0.6933`, `ROC-AUC = 0.9487` | [baseline_report.json](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/baseline_report.json) |

---

## 3. Step 1 — Corpus Quality Audit & `v2_clean` Derivation

Implemented in [`corpus_quality.py`](file:///E:/MedBioRAG/backend/app/ingestion/corpus_quality.py) and executed by [`run_step1_corpus_improvement.py`](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/run_step1_corpus_improvement.py) with original `v1` indexes preserved at `backend/storage/indexes_v1_baseline/`:

| Domain | Raw Rows | Quarantined | Colliding IDs Repaired | Kept Docs (`v2_clean`) | Mean Quality (`v1` -> `v2`) | Final Chunks (`v1` -> `v2`) | Orphans | Manifest Valid |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Medical** | `16,407` | `619` (`598` dup + `15` echo + `6` stub) | `4,091` | `15,788` | `0.9103 -> 1.0000` | `22,661 -> 27,859` (`2,246` boilerplate removed) | `0` | `True` |
| **Biomedical** | `588` | `6` (`5` dup + `1` stub) | `0` | `582` | `0.9458 -> 1.0000` | `1,303 -> 1,302` | `0` | `True` |

Reports & manifests: [medical_corpus_quality_report.md](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/medical_corpus_quality_report.md), [biomedical_corpus_quality_report.md](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/biomedical_corpus_quality_report.md), [corpus_version_manifest.json](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/corpus_version_manifest.json).

---

## 4. Step 2 — Retrieval Optimization & Pipeline Upgrades

Code changes implemented without modifying NLI models or provider contracts:
- Created [`query_understanding.py`](file:///E:/MedBioRAG/backend/app/retrieval/query_understanding.py): clinical & biomedical abbreviation/synonym expansion (`HF`, `SCA`, `T1DM`, `T2DM`, `MI`, `TP53`/`p53`, `HER2`/`ERBB2`, etc.) used **strictly** for candidate pool retrieval while preserving verbatim queries for Cross-Encoder reranking, LLM generation, and NLI.
- Updated [`comparative.py`](file:///E:/MedBioRAG/backend/app/retrieval/comparative.py), [`medical_pipeline.py`](file:///E:/MedBioRAG/backend/app/pipelines/medical_pipeline.py), and [`biomedical_pipeline.py`](file:///E:/MedBioRAG/backend/app/pipelines/biomedical_pipeline.py): added `www.` / PDQ stub filtering in `is_stub_link_chunk`, comparative decomposition in Biomedical retrieval, and entity-balanced selection.

Empirical retrieval results ([retrieval_optimization_report.md](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/retrieval_optimization_report.md), [retrieval_comparison.json](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/retrieval_comparison.json)):
- **Biomedical BioASQ (`N=8` queries, full corpus with snippets):** `MedCPT retrieve_k=20` improved `Recall@10` from `0.5866` (`retrieve_k=10` / Hybrid baseline) to **`0.6010`** (`nDCG@10 = 0.9093`); `retrieve_k=30` gave zero extra gain (`0.6010`).
- **Biomedical Independent PubMed-Only Track (`N=8` queries):** **`Recall@10 = 0.0000` (`0 / 116` BioASQ ground-truth PMIDs present in local `495` PubMed abstracts)** — reported separately and never conflated with snippet self-retrieval.
- **Step 2 MedQuAD Known-Item Validation (`N=28` with recovered colliding IDs):** `v1_baseline` (`Hybrid k=60 + CE ret=20`) `Recall@10 = 0.7143`, `MRR = 0.6964`, `nDCG@10 = 0.7011` -> **`v2_clean` `Recall@10 = 1.0000`, `MRR = 0.8929`, `nDCG@10 = 0.9196`**.
- **Step 2 Comparative Benchmark (`N=12`):** `v1` both-entities covered `10/12` (`1` stub) -> `v2 + query expansion + comparative decomp` **`12/12` (`0` stubs)**.
- **Step 5 Disjoint Held-Out Medical Benchmark (`medical_benchmark_v1`, `N=36` known-item + `N=6` comparative):** Known-item `Recall@10 = 0.9722` (`95% CI [0.9167, 1.0]`) on both `v1` and `v2`, `MRR` `0.9375` (`v1`) vs `0.9190` (`v2`); Comparative (`N=6`): `6/6` both entities covered on both, **`1` stub contamination in `v1` vs `0` stubs in `v2`**.
- **Exhaustive Multi-Document Medical Qrels:** **`NOT EVALUATED`** (NIH MedQuAD has no exhaustive cross-corpus qrels).

---

## 5. Step 3 — Prompt Engineering v2.0 & Multi-Provider Evaluation

Upgraded [`generation_service.py`](file:///E:/MedBioRAG/backend/app/services/llm/generation_service.py) to `PROMPT_VERSION = "2.0.0"` ([generation_prompt_version_manifest.json](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/generation_prompt_version_manifest.json)) and evaluated identically retrieved `v2_clean` evidence across 4 diagnostic probes (`comp_clinical_hf_ca`, `multipart_clinical_htn`, `bio_mech_tp53`, `abstention_trap_zyx`) in [answer_quality_comparison.json](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/answer_quality_comparison.json):

| Provider | Model | Calls OK | Cit. Prec. (`v1 -> v2`, comma-aware) | Dim. Completeness (`v1 -> v2`) | Trap Abstain | Unsupp. Claim Rate (`v1 -> v2`) | Mean Latency (`v2`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cohere`** | `command-a-03-2025` | `4/4` | `0.7500 -> 0.7500` (`0` tags on pure trap) | `0.8333 -> 1.0000` | `True` | `0.0833 -> 0.1357` | `3491.35 ms` |
| **`openrouter`** | `meta-llama/llama-3.3-70b-instruct` | `4/4` | `0.7500 -> 1.0000` | `0.8333 -> 0.8333` | `True` | `0.0000 -> 0.0500` | `2614.02 ms` |
| **`gemini`** | `gemini-2.5-flash` | `0/4` | — | — | — | — | `HTTP 429` free-tier 20 RPD quota |
| **`groq`** | `llama-3.3-70b-versatile` | `0/4` | — | — | — | — | `HTTP 404` model inaccessible |
| **`zai`** | `glm-4.7` | `0/4` | — | — | — | — | `HTTP 429` insufficient balance |
| **`nvidia`** | `meta/llama-3.3-70b-instruct` | `0/4` | — | — | — | — | `HTTP 410` EOL `2026-08-26` |

- Note: Recomputing Step 3 `openrouter` `abstention_trap_zyx` (`[S1, S2, S3]`) with the fixed comma-aware parser raised `openrouter` `prompt_v2` mean citation precision from `0.7500 -> 1.0000` (pooled active providers `0.7500 -> 0.8750`). End-to-end clinical **Answer Correctness** remains **`NOT EVALUATED`** (`0/400` human annotations).

---

## 6. Step 4 — Verification Error Analysis & Fixes

Implemented deterministic verification infrastructure improvements (preserving pretrained NLI weights and `calibrated=False`):
1. Fixed comma-grouped bracket parsing (`[S1, S2]`) in [`answer_metrics.py`](file:///E:/MedBioRAG/backend/app/evaluation/answer_metrics.py).
2. Protected `"et al."`, clinical route abbreviations (`p.o.`, `i.v.`, `i.m.`, `est.`, `ca.`), numbered list markers (`1.`), and markdown bullets/headers in [`claim_extractor.py`](file:///E:/MedBioRAG/backend/app/verification/claim_extractor.py).
3. Enforced `truncation="only_first"` with safe fallback in [`medical_nli_model.py`](file:///E:/MedBioRAG/backend/app/verification/models/medical_nli_model.py) and [`biomedical_nli_model.py`](file:///E:/MedBioRAG/backend/app/verification/models/biomedical_nli_model.py).

Diagnostic error audits ([medical_nli_error_analysis.md](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/medical_nli_error_analysis.md), [biomedical_nli_error_analysis.md](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/biomedical_nli_error_analysis.md), [claim_verification_quality_report.md](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/claim_verification_quality_report.md)):
- **`ModernBERT-MedNLI` Curated Unit Probes:** `13 / 15` passed (`86.7%`); observed limitations on numeric range inference (`130–139` vs `180 mmHg`, `med_num_1`) and entity mismatch edge cases (`med_ent_sub_1`).
- **`BioNLI-BiomedBERT` Curated Diagnostic Probes:** `6 / 9` passed; short 1-sentence positive summaries (`bio_cons_1`, `bio_cons_2`) predicted `INCONSISTENT`, while out-of-scope composition/factoid claims properly routed to `NOT_EVALUATED` and insufficient context skipped NLI (`insufficient_evidence`).

---

## 7. Step 5 & Step 6 — Strictly Disjoint BioNLI Held-Out Evaluation & Baselines

Leakage audit ([benchmark_leakage_audit.md](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/benchmark_leakage_audit.md), [nli_performance_comparison.json](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/nli_performance_comparison.json)):
- Official `BioNLI/balanced/test.csv` (`6,308` rows, `1,112` PMIDs) contained **`112` dev-overlapping PMIDs (`1,390` rows)**, which were strictly removed, yielding **`bionli_heldout_disjoint_test_v1.jsonl`** (`N = 4,918` rows across **`1,000` unseen PMIDs**: `3,918` `INCONSISTENT`, `1,000` `CONSISTENT`; `0` train PMID overlap, `0` dev PMID overlap).

| Model / Baseline (`N=4,918`, `1,000` Unseen PMIDs) | Accuracy [95% PMID CI] | Balanced Acc [95% CI] | Macro-F1 [95% CI] | MCC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Majority-Class (`INCONSISTENT`)** | `0.7967` | `0.5000` | `0.4434` | `0.0000` | `0.5000` |
| **Rule-Based Heuristic (`BiomedicalVerifier`)** | `0.6289` `[0.6161, 0.6417]` | `0.5161` `[0.5105, 0.5226]` | `0.5076` `[0.5030, 0.5125]` | `0.0283` | `0.4970` |
| **`BioNLI-BiomedBERT` (CPU, Uncalibrated)** | **`0.8591`** `[0.8488, 0.8695]` | **`0.8713`** `[0.8611, 0.8818]` | **`0.8130`** `[0.8011, 0.8250]` | **`0.6521`** | **`0.9433`** |

- **Confusion Matrix (`BioNLI-BiomedBERT`):** `TN=3,333`, `FP=585`, `FN=108`, `TP=892` (`INCONSISTENT F1=0.9058`, `CONSISTENT F1=0.7202`).
- **Held-Out Subgroups:** `pos`: `0.8920` (`N=1,000`); `SEP`: `0.9150` (`N=1,000`); `SEN`: `0.8970` (`N=1,000`); `SREO`: `0.9226` (`N=891`); `LPR`: `0.7247` (`N=287`); `posToNeg`: `0.7285` (`N=442`); `swap_number`: `0.6090` (`N=266`); `negToPos`: `0.1667` (`N=30`); `SRE`: `1.0000` (`N=2`).
- **`ModernBERT-MedNLI` Held-Out Official Test (`PhysioNet mli_test_v1.jsonl`):** **`NOT EVALUATED`** (credentialed dataset absent locally; human clinical annotations `0/400`).

---

## 8. Complete Step 6F Comparison Table

See also [final_accuracy_improvement_report.md](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/final_accuracy_improvement_report.md) and [accuracy_comparison.json](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/accuracy_comparison.json):

| Metric | Baseline | Improved | Change | Sample Counts | Limitations |
| :--- | :---: | :---: | :---: | :--- | :--- |
| Medical Recall@10 (Multi-Doc Qrels) | `NOT EVALUATED` | `NOT EVALUATED` | `NOT EVALUATED` | `22,661` v1 / `27,859` v2 chunks | MedQuAD lacks exhaustive multi-doc qrels |
| Medical Known-Item Origin Recall@10 (Bench v1) | `0.9722` | `0.9722` | `0.0000` | `N=36` unseen non-comparative queries | Origin lookup only; colliding-ID gains (`0.7143 -> 1.0000`) observed on Step 2 `N=28` |
| Biomedical Recall@10 (Independent PubMed-Only) | `0.0000` | `0.0000` | `0.0000` | `N=8` BioASQ queries (`0/116` GT PMIDs) | Local PubMed sample (`495` abstracts) lacks BioASQ GT PMIDs |
| Biomedical Recall@10 (BioASQ w/ Snippets) | `0.5866` | `0.6010` | `+0.0144` | `N=8` BioASQ (`MedCPT ret=20`) | Self-referential (`93` snippets in index) |
| Comparative Both-Entities Coverage | `6/6` (Bench), `10/12` (Step2) | `6/6` (Bench), `12/12` (Step2) | `+2/12` & `0` stubs (`v1` had `1` stub on each) | `N=6` Bench + `N=12` Step2 | Measures evidence coverage, not human answer grading |
| Answer Correctness (Human Clinical Eval) | `NOT EVALUATED` | `NOT EVALUATED` | `NOT EVALUATED` | `0 / 400` pending Reviewer A/B rows | Physician/domain human labels pending |
| Citation Precision (Comma-Aware Parser) | `0.7500` | `Cohere 0.7500; OpenRouter 1.0000 (Pooled 0.8750)` | `+0.1250` pooled | `N=4` probes x `2` active providers | Small diagnostic probe set; `4/6` APIs unavailable |
| Unsupported Claim Rate (Lower Is Better) | `0.0833` | `Cohere 0.1357; OpenRouter 0.0500 (Pooled 0.0929)` | `Cohere +0.0524` | `N=4` probes x `2` active providers | Uncalibrated NLI; excludes `evidence_meta` |
| Medical Macro-F1 (PhysioNet MedNLI) | `NOT EVALUATED` | `NOT EVALUATED` | `NOT EVALUATED` | `0` PhysioNet rows (`13/15` unit probes pass) | Credentialed PhysioNet files absent locally |
| Biomedical Macro-F1 (Disjoint Held-Out BioNLI) | `Majority 0.4434; Heuristic 0.5076` | **`0.8130`** | **`+0.3054` vs Heuristic** | `N=4,918` (`1,000` unseen PMIDs) | `calibrated=False`; `negToPos` (`16.7%`) / `swap_number` (`60.9%`) remain challenging |

---

## 9. Calibration Readiness & Epistemic Governance

Per [calibration_readiness_report.md](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/calibration_readiness_report.md) and Phase 5.5 ([phase5_5_calibration_readiness_report.json](file:///E:/MedBioRAG/backend/research/experiments/phase5_5_calibration/phase5_5_calibration_readiness_report.json)):
- `calibration_readiness = "CALIBRATION_NOT_READY"`, `calibrated = False`, `calibration_status = "not_calibrated"`, `confidence = None`.
- Both `medical_nli` (3-class) and `biomedical_nli` (binary) remain `BLOCKED_NO_GOLD_LABELS` (`0` eligible human-adjudicated rows). Zero synthetic calibration or test-set probability tuning was performed.

---

## 10. Automated Verification & Live System Verification

1. **Full Backend Test Suite (`pytest E:\MedBioRAG\backend\tests -q`):** **`348 passed in 46.17s`** (including 11 new tests in [test_accuracy_improvements.py](file:///E:/MedBioRAG/backend/tests/test_accuracy_improvements.py) with mocked `BiomedicalPipeline.retrieve` / `rerank_biomedical` for decomposition isolation).
2. **Backend Linter (`ruff check E:\MedBioRAG\backend`):** **`All checks passed!`** (0 errors).
3. **Frontend Build (`npm.cmd --prefix E:\MedBioRAG\frontend run build`):** **`tsc -b && vite build` exited 0** (`✓ 1669 modules transformed`, built in `6.78s`).
4. **Live Server Verification (Restarted Uvicorn `127.0.0.1:8000` + Vite `127.0.0.1:5173`, [live_verification_results.json](file:///E:/MedBioRAG/backend/research/experiments/accuracy_improvement/live_verification_results.json)):**
   - `GET /` (`127.0.0.1:5173`): `200 OK`.
   - `GET /api/v1/health`: `200 OK` (`healthy`).
   - `GET /api/v1/retrieval/status`: `200 OK`, loaded `v2_clean` manifest-verified counts (`27,859` Medical chunks / `15,788` docs; `1,302` Biomedical chunks / `582` docs).
   - Live `POST /api/v1/chat` (`Heart failure vs cardiac arrest`, `medical`): Automatic fallback from unavailable primary (`gemini` `429`) -> `openrouter` (`meta-llama/llama-3.3-70b-instruct`), `5` sources bound (`S1..S5`), `6` claims verified (`5 supported`, `1 not_evaluated` via `evidence_meta` — **zero false `CONTRADICTED` alerts**), `calibrated=[False]`, `confidence=[None]`.
   - Live `POST /api/v1/chat` (`How does TP53 regulate apoptosis?`, `biomedical`): Succeeded (`200 OK`), `BioNLI-BiomedBERT` (`has_bionli_research_model=True`), `5` sources, `5` claims (`3 supported`, `1 insufficient_evidence`, `1 not_evaluated`), `calibrated=[False]`, `confidence=[None]`.
   - Live `POST /api/v1/chat` (`Synthetic compound ZYX-999`, `medical`): Succeeded (`200 OK`), abstained from inventing a clinical dosage, `calibrated=[False]`, `confidence=[None]`.

---

## 11. Next Recommended Actions (Out of Scope of Automated Code Changes)

1. Collect human expert annotations from qualified reviewers across the 400 pending Phase 5.3 templates to unlock Phase 5.4 IAA and Phase 5.5 domain-isolated temperature scaling (`Medical` 3-class vs `Biomedical` binary).
2. Expand the local `PubMed-NCBI` corpus beyond the 495-abstract sample to include BioASQ ground-truth PMIDs so independent PubMed retrieval (`currently 0.0000`) can be evaluated rigorously.
3. Obtain credentialed PhysioNet MedNLI (`mli_test_v1.jsonl`) to replace `NOT EVALUATED` on Medical NLI Macro-F1.
4. Refresh expired/exhausted external LLM API keys/quotas/model IDs for `gemini`, `groq`, `zai`, and `nvidia`.
