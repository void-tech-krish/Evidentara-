# Evidentara Phase 5.3 — Missing Annotation Report

**Generated:** `2026-11-25T05:30:57Z` (`2026-11-25T11:00:57+05:30`)  
**Human Annotation Status:** `pending_human_annotation`  
**Phase 5.4 Ready:** `false`

---

## 1. Missing Submission Counts

| Metric | Expected | Received | Missing |
|---|---:|---:|---:|
| Reviewer A (`BIO_REVIEWER_A` / `ANNOTATOR_A`) | 200 | 0 | **200** |
| Reviewer B (`BIO_REVIEWER_B` / `ANNOTATOR_B`) | 200 | 0 | **200** |
| **Total Independent Submissions** | **400** | **0** | **400** |
| **Fully Dual-Annotated Pairs** | **200** | **0** | **200** |

---

## 2. Internal Corpus Pool Breakdown of Missing Pairs

| Corpus Pool (Internal Provenance) | Total Pairs | Fully Annotated | Partially Annotated | Unannotated |
|---|---:|---:|---:|---:|
| Pool A (`independent_rag_corpus`) | 80 | 0 | 0 | **80** |
| Pool B (`phase5_2d_dev_audit`) | 120 | 0 | 0 | **120** |
| **Total** | **200** | **0** | **0** | **200** |

---

## 3. Exact Missing Scope

- **Missing for `BIO_REVIEWER_A`:** All **200** `pair_id`s tracked as `reviewer_A_status = pending` in `reviewer_collection_tracker.csv` (`raw_submissions/reviewer_A/` has `0` returned files; `reviewer_A/annotator_A_template.csv` has `200` `review_status = pending` rows).
- **Missing for `BIO_REVIEWER_B`:** All **200** `pair_id`s tracked as `reviewer_B_status = pending` in `reviewer_collection_tracker.csv` (`raw_submissions/reviewer_B/` has `0` returned files; `reviewer_B/annotator_B_template.csv` has `200` `review_status = pending` rows).
- **Missing Qualification Verifications (`reviewer_assignment_register.csv`):**
  1. `BIO_REVIEWER_A` — missing `reviewer_name`, `academic_qualification`, `relevant_biomedical_experience`, `institution_or_affiliation`, `onboarding_date`, `qualification_verified = true`, `conflict_of_interest_declared = true`, `confidentiality_acknowledged = true`, `assignment_status = confirmed`.
  2. `BIO_REVIEWER_B` — missing `reviewer_name`, `academic_qualification`, `relevant_biomedical_experience`, `institution_or_affiliation`, `onboarding_date`, `qualification_verified = true`, `conflict_of_interest_declared = true`, `confidentiality_acknowledged = true`, `assignment_status = confirmed`.

---

## 4. Required Remediation Before Re-Running Validation

1. Onboard and verify two real qualified biomedical reviewers in `reviewer_assignment_register.csv`.
2. Collect their completed files (`annotator_A_template.csv` / `.jsonl` and `annotator_B_template.csv` / `.jsonl`) plus signed `DECLARATION_OF_INDEPENDENCE.md` documents.
3. Re-run `validate_reviewer_submissions.py --reviewer-a <path_to_A> --reviewer-b <path_to_B>` (without `--no-archive` so raw files are preserved immutably in `raw_submissions/`).
