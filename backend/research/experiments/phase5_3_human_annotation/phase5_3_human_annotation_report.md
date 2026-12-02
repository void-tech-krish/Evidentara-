# Evidentara Phase 5.3 — Human Expert Annotation Dataset and Protocol Report

**Date:** 2026-11-25  
**Phase:** 5.3 — Human Expert Annotation Dataset & Protocol  
**Guideline Version:** `1.0.0`  
**Human Annotation Status:** PENDING — no human labels fabricated or inferred.  
**Qualified Experts Assigned:** `false` (credentials remain `null` in `annotator_registry_template.json` pending real human expert assignment)

---

## 1. Scope Compliance & Integrity Attestation

This phase implemented **Phase 5.3 only** under strict non-fabrication guarantees:
- **Zero fabricated labels:** Neither Annotator A nor Annotator B labels, expert identities, agreement scores (Phase 5.4), nor adjudication decisions were fabricated or inferred from LLMs, heuristics, or pretrained NLI models.
- **Frozen upstream components:** `ModernBERT-MedNLI`, `BioNLI-BiomedBERT` (`backend/storage/models/biomedical/bionli/biomedbert-bionli/`), inference/verification policies (`medical_verifier.py`, `biomedical_verifier.py`), calibration logic (reserved for Phase 5.5), retrieval indexes, and Phase 5.2B–5.2E artifacts were left untouched.
- **Pending State Preserved:** Every annotator template row has `review_status = "pending"`, empty `primary_label`, empty `evidence_support`, empty `rationale`, and `dataset_status = "pending_human_annotation"`.

---

## 2. Dataset Provenance & Stratified Sampling Summary

Generated deterministically via `backend/scripts/prepare_phase5_3_annotation.py` (`sampling_seed = 42`):

| Dimension | Value |
|---|---:|
| Total Eligible `(evidence_text, atomic_claim)` Pairs | **200** |
| Unique PMIDs | **180** |
| Pool A (`independent_rag_corpus`: BioASQ QA claims + `BiomedicalPipeline` top-12 hybrid+MedCPT chunks over `BioASQ-14b` / `PubMed-NCBI`) | **80** |
| Pool B (`phase5_2d_dev_audit`: Phase 5.2D predictions joined with official BioNLI `dev_balanced.csv`) | **120** |
| BioNLI `train_balanced.csv` PMID Overlap | **0** |
| BioNLI `dev_balanced.csv` PMID Overlap (Pool A / Pool B) | **0 / 120** |
| Lexical Overlap `>= 0.35` (`high_overlap_ge_0.35`) | **150** |
| Lexical Overlap `< 0.35` (`low_overlap_lt_0.35`) | **50** |

### Exact Stratified Quotas

- **Pool B (`phase5_2d_dev_audit`, 120 pairs, 1/PMID):**
  - `audit_correct_consistent`: **25**
  - `audit_correct_inconsistent`: **35**
  - `audit_false_negative`: **25**
  - `audit_false_positive`: **35**
- **Pool A (`independent_rag_corpus`, 80 pairs, <=2/PMID from 300-candidate pool):**
  - `rag_factoid_high_overlap_ge_0.35`: **9**, `rag_factoid_low_overlap_lt_0.35`: **6**
  - `rag_list_high_overlap_ge_0.35`: **13**, `rag_list_low_overlap_lt_0.35`: **9**
  - `rag_summary_high_overlap_ge_0.35`: **11**, `rag_summary_low_overlap_lt_0.35`: **25**
  - `rag_yesno_high_overlap_ge_0.35`: **5**, `rag_yesno_low_overlap_lt_0.35`: **2**

Full pool statistics and exclusions are documented in [annotation_sampling_report.md](../experiments/phase5_3_human_annotation/annotation_sampling_report.md).

---

## 3. Guidelines & Two-Dimensional Annotation Schema

Documented in [annotation_guidelines.md](../experiments/phase5_3_human_annotation/annotation_guidelines.md) and enforced by `backend/app/verification/human_annotation.py` and [annotation_schema.json](../experiments/phase5_3_human_annotation/annotation_schema.json):

1. **Compatibility / Consistency (`primary_label`):**
   - `CONSISTENT` -> maps to binary `"CONSISTENT"` for Phase 5.5
   - `INCONSISTENT` -> maps to binary `"INCONSISTENT"` for Phase 5.5
   - `INSUFFICIENT` -> retained separately (`None` / excluded from binary confusion matrix)
   - `MIXED` -> retained separately (`None` / excluded from binary confusion matrix)
   - `UNASSESSABLE` -> retained separately (`None` / excluded from binary confusion matrix)
2. **Direct Evidence Support (`evidence_support`, annotated independently):**
   - `DIRECT_SUPPORT`, `PARTIAL_SUPPORT`, `NO_DIRECT_SUPPORT`, `DIRECT_CONFLICT`, `CANNOT_DETERMINE`
3. **Traceability & Rationale Rules:**
   - Requires expert `rationale` (`>= 10` characters), ISO-8601 `annotated_at`, verbatim `supporting_quote` / `conflicting_quote` traceable to `evidence_text` (supporting BioNLI `<el>`/`<le>`/`<re>`/`<er>` tag handling), `conflicting_quote` for `INCONSISTENT`/`DIRECT_CONFLICT`, both quotes for `MIXED`, and `uncertainty_reason` for `INSUFFICIENT`/`MIXED`/`UNASSESSABLE`/`CANNOT_DETERMINE`.

---

## 4. Dual-Annotation Blinding & Restricted Sidecar Isolation

- **Annotator Packages:** `annotator_A_template.{csv,jsonl}` (`shuffle_seed = 101`) and `annotator_B_template.{csv,jsonl}` (`shuffle_seed = 202`) present all 200 `pair_id`s in independently randomized `presentation_order` sequences (`ids_a != ids_b`).
- **Model Leakage Prevention:** `PROHIBITED_ANNOTATOR_FIELDS` blocks `bionli_label`, `bionli_probabilities`, `bionli_raw_logits`, `heuristic_label`, `model_prediction`, `model_confidence`, `phase5_2d_is_correct`, `bionli_true_label`, `perturbation_category`, `label_cat`, and `ori_conclusion` from entering `eligible_pairs_catalog.jsonl`, `annotator_A_template.*`, `annotator_B_template.*`, or `adjudication_template.*`.
- **Restricted Sidecar (`restricted_evaluation_sidecar.jsonl`):** Stores offline `BioNLIModel` scores (`98 CONSISTENT`, `102 INCONSISTENT`; score buckets `>0.7`: 49, `0.3–0.7`: 111, `<0.3`: 40), heuristic baselines, and Phase 5.2D error flags strictly outside annotator packages.

---

## 5. Implementation Artifacts

| Component | Path | Purpose |
|---|---|---|
| Core Schema & Validation Module | `backend/app/verification/human_annotation.py` | Validation rules, quote traceability, AI/leakage rejection, blind package builder, canonical dataset assembler |
| Dataset Sampling CLI | `backend/scripts/prepare_phase5_3_annotation.py` | Stratified Pool A + Pool B sampler (`seed=42`) + sidecar & template generator |
| CLI Submission Validator | `backend/research/experiments/phase5_3_human_annotation/annotation_validation.py` | Validates CSV/JSONL packages and outputs `canonical_annotation_dataset.jsonl` |
| Unit & Integrity Tests | `backend/tests/test_phase5_3_human_annotation.py` | Verifies schema validation, rejection rules, quote checks, blinding, non-binary mapping, and workspace integrity |
| Guidelines & Docs | `backend/research/experiments/phase5_3_human_annotation/{README,annotation_guidelines,annotation_sampling_report,annotation_quality_report,phase5_3_human_annotation_report}.md` | Protocol documentation and reproducible manifests |

---

## 6. Current Annotation Metrics (`annotation_manifest.json`)

- **Human annotation status:** `PENDING` (`pending_human_annotation`) — no human labels fabricated or inferred.
- **`annotations_received_count`:** `0`
- **`independently_annotated_pairs`:** `0`
- **`missing_annotations`:** `200`
- **`disagreements`:** `0`
- **`adjudicated_pairs`:** `0`
- **`qualified_experts_assigned`:** `false`

---

## 7. Next Steps for Real Human Execution (Before Phase 5.4 / 5.5)

1. Recruit two qualified human biomedical annotators (`ANNOTATOR_A`, `ANNOTATOR_B`) and one senior adjudicator (`ADJUDICATOR_1`), verifying credentials in `annotator_registry_template.json`.
2. Distribute blind CSV/JSONL packages and `annotation_guidelines.md` separately to Annotator A and Annotator B.
3. Validate completed submissions using `annotation_validation.py` and resolve disagreements in `adjudication_template.csv`.
4. Only after `dataset_status == "completed"`, execute **Phase 5.4** (inter-annotator agreement & model-vs-human comparison) and **Phase 5.5** (confidence calibration on binary-mapped labels).
