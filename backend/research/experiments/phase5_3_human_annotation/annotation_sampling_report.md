# Evidentara Phase 5.3 — Annotation Sampling Report

**Phase:** 5.3 — Human Expert Annotation Dataset & Protocol  
**Generator Script:** `backend/scripts/prepare_phase5_3_annotation.py`  
**Sampling Seed:** `42`  
**Annotator Shuffling Seeds:** `101` (Annotator A), `202` (Annotator B)  
**Human Annotation Status:** `pending_human_annotation` (Human annotation status: PENDING — no human labels fabricated or inferred.)

---

## 1. Sampling Design & Eligibility Criteria

To test real-world RAG retrieval verification alongside known challenging biomedical NLI cases, **200 eligible `(evidence_text, atomic_claim)` pairs** across **180 unique PMIDs** were sampled deterministically (`seed=42`) from two complementary pools:

### Pool A — Independent Evidentara Biomedical RAG Corpus (`80 pairs`)
- **Source:** Claims extracted via `ClaimExtractor` from curated BioASQ answers in `backend/data/processed/biomedical/biomedical_qa.jsonl`, paired with top-12 hybrid+MedCPT reranked chunks retrieved via `BiomedicalPipeline` from `backend/storage/indexes/biomedical` (sourced from `BioASQ-14b` and `PubMed-NCBI` documents in `backend/data/processed/biomedical/biomedical_documents.jsonl`).
- **Candidate Pool Audited:** `300` unique `(evidence_id, claim_id)` candidate pairs.
- **Anti-Leakage & Eligibility Filtering:**
  - Excluded missing PMID or empty text: `0`
  - Excluded BioNLI train/dev PMID overlap: `0` (verified `0` overlap with both `train_balanced.csv` and `dev_balanced.csv`)
  - Excluded duplicates: `0`
- **Per-PMID Cap:** Strictly capped at `<= 2` selected pairs per PMID during round-robin stratum selection to preserve document diversity.

### Pool B — Phase 5.2D BioNLI Development Audit Sample (`120 pairs`)
- **Source:** Official BioNLI development evaluation records from `backend/research/experiments/phase5_2d_evaluation/prediction_results.jsonl` joined with full-text abstracts/conclusions from `backend/data/raw/verification/biomedical/bionli/official_data/balanced/dev_balanced.csv`.
- **Anti-Leakage & Eligibility Filtering:**
  - Excluded `train_balanced.csv` PMID overlap: `0` (`bionli_train_overlap_pairs = 0`)
  - Excluded empty records: `0`
  - Excluded `test.csv`: Not used anywhere in sampling (`test.csv` remains permanently excluded due to duplicate/dev-overlap contamination audited in Phase 5.2A).
- **Per-PMID Cap:** `1` pair per unique PMID across the Pool B sample, covering **four audit outcomes** across true labels, predicted errors, and lexical overlap regimes.

---

## 2. Realized Stratum Counts (`N = 200`)

### Pool Breakdown

| Pool | Count | Percentage | BioNLI Train Overlap | BioNLI Dev Overlap |
|---|---:|---:|---:|---:|
| `independent_rag_corpus` (Pool A) | 80 | 40.0% | 0 | 0 |
| `phase5_2d_dev_audit` (Pool B) | 120 | 60.0% | 0 | 120 |
| **Total Eligible Pairs** | **200** | **100.0%** | **0** | **120** |

### Exact Stratum Distribution (`annotation_manifest.json`)

| Sampling Stratum | Pool | Count |
|---|---|---:|
| `audit_correct_consistent` | Pool B | 25 |
| `audit_correct_inconsistent` | Pool B | 35 |
| `audit_false_negative` | Pool B | 25 |
| `audit_false_positive` | Pool B | 35 |
| `rag_factoid_high_overlap_ge_0.35` | Pool A | 9 |
| `rag_factoid_low_overlap_lt_0.35` | Pool A | 6 |
| `rag_list_high_overlap_ge_0.35` | Pool A | 13 |
| `rag_list_low_overlap_lt_0.35` | Pool A | 9 |
| `rag_summary_high_overlap_ge_0.35` | Pool A | 11 |
| `rag_summary_low_overlap_lt_0.35` | Pool A | 25 |
| `rag_yesno_high_overlap_ge_0.35` | Pool A | 5 |
| `rag_yesno_low_overlap_lt_0.35` | Pool A | 2 |
| **Total** | **A + B** | **200** |

### Lexical Overlap Stratification (`compute_lexical_overlap`)

| Overlap Bucket | Count | Share |
|---|---:|---:|
| `high_overlap_ge_0.35` | 150 | 75.0% |
| `low_overlap_lt_0.35` | 50 | 25.0% |

---

## 3. Sidecar-Only Model Prediction Distribution (Isolated From Annotators)

Offline `BioNLIModel` (`biomedbert-bionli`) predictions, probabilities, logits, heuristic outputs, and Phase 5.2D error flags were written **strictly** to `restricted_evaluation_sidecar.jsonl` (matched only by `pair_id`) so downstream Phase 5.4/5.5 error & calibration analyses remain covered without exposing any model signal to human annotators.

| Restricted Sidecar Dimension | Bucket | Count |
|---|---|---:|
| BioNLI Predicted Label | `CONSISTENT` | 98 |
| BioNLI Predicted Label | `INCONSISTENT` | 102 |
| BioNLI Positive Score Bucket (`P(consistent)`) | `high_score_gt_0.7` | 49 |
| BioNLI Positive Score Bucket (`P(consistent)`) | `borderline_0.3_to_0.7` | 111 |
| BioNLI Positive Score Bucket (`P(consistent)`) | `low_score_lt_0.3` | 40 |

---

## 4. Blinding & Independence Checks

- `annotator_A_template.csv` (`seed=101`) and `annotator_B_template.csv` (`seed=202`) contain the exact same 200 `pair_id`s in independently randomized `presentation_order` sequences (`ids_a != ids_b`).
- Zero `PROHIBITED_ANNOTATOR_FIELDS` (`bionli_label`, `bionli_probabilities`, `bionli_raw_logits`, `heuristic_label`, `model_prediction`, `model_confidence`, `phase5_2d_is_correct`, `bionli_true_label`, `perturbation_category`, `label_cat`, `ori_conclusion`) exist in `eligible_pairs_catalog.jsonl`, `annotator_A_template.*`, `annotator_B_template.*`, or `adjudication_template.*`.
