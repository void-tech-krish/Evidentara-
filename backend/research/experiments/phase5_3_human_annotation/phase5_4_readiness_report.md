# Evidentara — Phase 5.4 Inter-Annotator Agreement Readiness Report

**Current Status:** `NOT READY` (`phase5_4_ready = false`)  
**Blocking Phase:** Phase 5.3 Human Annotation Collection (`0 / 400` submissions received; `0 / 2` qualified reviewers confirmed)  
**Phase 5.4 Status:** **Not started.** No IAA scores, confusion matrices, or adjudications have been calculated on empty templates.

---

## 1. Mandatory Entry Gate Before Phase 5.4 May Start

Phase 5.4 cannot begin until all of the following conditions are verified in `reviewer_collection/annotation_collection_status.json`:
1. `qualified_experts_assigned == true` (both `BIO_REVIEWER_A` and `BIO_REVIEWER_B` manually screened and confirmed in `reviewer_assignment_register.csv` with COI & confidentiality records).
2. `reviewer_A_received == 200` and `reviewer_B_received == 200` (`total_received == 400`).
3. `fully_annotated_pairs == 200` and `invalid_annotation_rows == 0`.
4. `human_annotation_status == "completed"`.
5. Original submitted files preserved immutably under `reviewer_collection/raw_submissions/`.

---

## 2. Planned Deliverables & Analytical Scope for Phase 5.4

Once the entry gate passes, Phase 5.4 will execute:
1. **Two Validated Independent Submission Files:** Raw CSV/JSONL files from `BIO_REVIEWER_A` and `BIO_REVIEWER_B` validated with zero schema or traceability errors.
2. **Pair-Wise Agreement-Ready Dataset:** Built from `canonical_annotation_dataset.jsonl`, retaining raw Reviewer A and Reviewer B annotations side by side alongside internal Pool A (`independent_rag_corpus`, 80 pairs) and Pool B (`phase5_2d_dev_audit`, 120 pairs) provenance tags.
3. **Primary-Label Agreement Analysis:** Overall and stratified agreement across all 5 `primary_label` classes (`CONSISTENT`, `INCONSISTENT`, `INSUFFICIENT`, `MIXED`, `UNASSESSABLE`), reported overall and separately for Pool A vs. Pool B.
4. **Secondary Evidence-Support Agreement Analysis:** Pairwise agreement across all 5 `evidence_support` classes (`DIRECT_SUPPORT`, `PARTIAL_SUPPORT`, `NO_DIRECT_SUPPORT`, `DIRECT_CONFLICT`, `CANNOT_DETERMINE`).
5. **Agreement Statistics:** Unweighted Cohen's Kappa ($\kappa$) on categorical labels plus an additional chance-corrected / prevalence-adjusted agreement statistic (e.g., Gwet's AC1 or Krippendorff's alpha) where skewed label prevalence makes raw $\kappa$ sensitive.
6. **Label Prevalence & Confusion Matrix Analysis:** Marginal prevalence tables for Reviewer A vs. Reviewer B and 5x5 confusion matrices (identifying systematic boundary shifts such as `INCONSISTENT` vs. `INSUFFICIENT` or `MIXED`).
7. **Missing-Data & Non-Binary Exclusion Report:** Explicit accounting of any `flagged`/`needs_adjudication` items and exact counts of `INSUFFICIENT`, `MIXED`, and `UNASSESSABLE` items excluded from downstream binary evaluation.
8. **Pre-Adjudication Disagreement Report:** Structured queue of exact `pair_id` disagreements exported into `adjudication_template.csv` for independent senior adjudication prior to Phase 5.5 evaluation/calibration.

---

## 3. Methodological Guardrail on Pool A & Pool B

- Phase 5.4 will report agreement and error analyses separately by `corpus_pool` (`Pool A` = 80 independent RAG pairs vs. `Pool B` = 120 Phase 5.2D BioNLI dev-audit pairs).
- Because Pool B derives from BioNLI development evaluation, **it must not be reported as an independent final test set or independent calibration dataset** in Phase 5.4 or Phase 5.5.
- No sample-size claim is made that `200` pairs suffice statistically for final calibration.
