# Evidentara Phase 5.4 — Inter-Annotator Agreement, Disagreement Analysis, and Adjudication Report

**Date:** `2026-11-25`  
**Status:** **`BLOCKED_PREFLIGHT`** (`phase5_4_complete: false`)  
**Agreement Status:** `not_estimable`  
**Phase 5.5 Calibration Ready:** `false`

---

## 1. Executive Summary

Phase 5.4 pre-flight validation inspected all Phase 5.3 artifacts (`phase5_3_final_completion_audit.md`, `reviewer_assignment_register.csv`, `annotation_collection_status.json`, `annotation_schema.json`, `annotation_manifest.json`, and validation reports) and **halted empirical agreement computation** at the mandatory pre-flight gate:
- **Human annotations available:** `0 / 400` (`0` for Reviewer A, `0` for Reviewer B; `0` files in `raw_submissions/`).
- **Reviewer qualification verification:** `0 / 2` verified (`qualification_verified = false` for `BIO_REVIEWER_A` and `BIO_REVIEWER_B`, despite face-to-face participation confirmation).
- **Original reviewer templates & Phase 5.1/5.2 artifacts:** Preserved completely unmodified (`annotator_A_template.csv` SHA-256 `a40ef414...`, `annotator_B_template.csv` SHA-256 `af457ff7...`).

In strict compliance with research-integrity requirements, **zero Cohen's Kappa scores, raw agreement percentages, confusion counts, disagreement items, or adjudicator decisions were fabricated**.

---

## 2. Implemented Phase 5.4 Software Architecture & Outputs

Although real agreement metrics remain `not_estimable` until genuine annotations arrive, the full reusable Phase 5.4 pipeline (`backend/app/verification/inter_annotator_agreement.py` and `run_phase5_4_iaa.py`) has been implemented and software-verified on synthetic fixtures in unit tests only:

1. **Pre-Flight Gate (`run_preflight_validation`):** Blocks execution automatically whenever `< 400` completed annotations, unarchived raw files, invalid schema rows, duplicate/missing `pair_id`s, or unverified reviewer qualifications exist.
2. **Primary 5-Class Nominal IAA (`primary_label_agreement.json`, `primary_label_confusion_matrix.csv`):** Fixed ordering `["CONSISTENT", "INCONSISTENT", "INSUFFICIENT", "MIXED", "UNASSESSABLE"]` with unweighted nominal Cohen's Kappa, raw percentage agreement, 5x5 confusion matrix (rows = Reviewer A, cols = Reviewer B), per-class support/agreement, and sparsity warnings—never converting `INSUFFICIENT` to `INCONSISTENT` or `UNASSESSABLE` to neutral. Current artifact value: `not_estimable_blocked_preflight` (`NA` matrix cells).
3. **Secondary Evidence-Support IAA (`secondary_label_agreement.json`, `secondary_label_confusion_matrix.csv`):** Fixed ordering `["DIRECT_SUPPORT", "PARTIAL_SUPPORT", "NO_DIRECT_SUPPORT", "DIRECT_CONFLICT", "CANNOT_DETERMINE"]`, tracked separately from primary agreement. Current artifact value: `not_estimable_blocked_preflight`.
4. **Statistical Uncertainty (`agreement_confidence_intervals.json`):** Supports fixed-seed (`seed = 42`) pair-level and source-grouped (`pmid` cluster, `180` unique PMIDs) percentile bootstrap 95% CIs (`n_bootstrap = 1000`). Current artifact value: `not_estimable_blocked_preflight`.
5. **Pool-Specific Reporting (`pool_specific_agreement.json`):** Reports Pool A (`independent_rag_corpus`, 80 pairs), Pool B (`phase5_2d_dev_audit`, 120 pairs), and Combined (`200` pairs) separately, flagging that Pool B derives from BioNLI dev evaluation and cannot establish independent generalization or calibration.
6. **Disagreement Queue & Adjudication Workflow (`reviewer_disagreement_queue.csv`, `adjudication_template.csv`):** Pseudonymizes reviewers (`REVIEWER_A_PSEUDO`, `REVIEWER_B_PSEUDO`), preserves original A/B labels/rationales/quotes immutably, tags disagreement themes (`negation`, `molecular_directionality`, `gene_or_protein_entity`, `numerical_or_dosage`, `missing_contextual_information`, `partial_evidence_support`, `mixed_evidence`, `unassessable_evidence`), defaults `adjudication_status = PENDING_ADJUDICATION`, and emits `0` data rows while `n = 0`.
7. **Versioned Manifest (`phase5_4_dataset_manifest.json`):** Records exact SHA-256 input checksums and lifecycle separation (`independently_annotated_pairs: 0`, `agreement_calculated: false`, `disagreement_unresolved: 0`, `human_adjudicated: 0`, `final_consensus_label: 0`).

---

## 3. Acceptance Checklist

| Acceptance Criterion | Status |
|---|---|
| Pre-flight inspection executed across all Phase 5.3 inputs | **Done (`BLOCKED_PREFLIGHT`)** |
| Original Reviewer A & B submissions/templates preserved unmodified | **Done** |
| All 400 real annotations validated | **Blocked (`0 / 400` present)** |
| Primary & Secondary Cohen's Kappa calculated on real data | **Blocked (`not_estimable`)** |
| Confusion matrices, CIs, Pool A/B breakdown, & Disagreement/Adjudication schemas generated | **Done (`NA` / `0` rows while blocked)** |
| Calibration Readiness Report generated ([phase5_4_calibration_readiness_report.md](phase5_4_calibration_readiness_report.md)) | **Done (`CALIBRATION_NOT_READY`)** |
| Software tests (`test_phase5_4_iaa.py`, `pytest backend/tests -q`, `ruff check backend`) | **Verified** |

**No clinical validation claimed. Phase 5.5 must NOT start.**
