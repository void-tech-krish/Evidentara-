# Evidentara Phase 5.3 — Biomedical Reviewer Onboarding & 400-Annotation Collection

**Status:** `pending_human_annotation`  
**Human Annotation Status:** PENDING — no human labels fabricated or inferred.  
**Qualified Reviewers Confirmed:** `0 / 2` (`qualified_experts_assigned: false`)  
**Submissions Received:** `0 / 400` (`400` remaining)

---

## 1. Collection Design

Each of two independent, qualified biomedical reviewers (`BIO_REVIEWER_A`, `BIO_REVIEWER_B`) evaluates all **200 eligible `(evidence_text, atomic_claim)` pairs** independently, yielding **400 expected independent human submissions**:

| Slot | Placeholder ID | Assigned Pairs | Expected Annotations | Package Folder | Current Status |
|---|---|---:|---:|---|---|
| Reviewer A | `BIO_REVIEWER_A` (`ANNOTATOR_A`) | 200 | 200 | [reviewer_A/](reviewer_A/) | `pending_confirmation` (`0 / 200`) |
| Reviewer B | `BIO_REVIEWER_B` (`ANNOTATOR_B`) | 200 | 200 | [reviewer_B/](reviewer_B/) | `pending_confirmation` (`0 / 200`) |
| **Total** | **2 Independent Reviewers** | **200 unique pairs** | **400 submissions** | `reviewer_collection/` | **`0 / 400` received** |

---

## 2. Directory Contents

| Artifact | Purpose |
|---|---|
| [reviewer_A/](reviewer_A/) | Isolated distribution package for Reviewer A (`annotator_A_template.{csv,jsonl}`, guidelines, schema, instructions, declaration). |
| [reviewer_B/](reviewer_B/) | Isolated distribution package for Reviewer B (`annotator_B_template.{csv,jsonl}` independently shuffled, guidelines, schema, instructions, declaration). |
| [reviewer_assignment_register.csv](reviewer_assignment_register.csv) | Manual qualification & assignment register (`qualification_verified = false`, `assignment_status = pending_confirmation`). |
| [reviewer_collection_tracker.csv](reviewer_collection_tracker.csv) | Per-pair tracker across all 200 pairs (`reviewer_A_status`, `reviewer_B_status`, `pair_completion_status`). |
| [annotation_collection_status.json](annotation_collection_status.json) | Machine-readable 400-submission counters (`annotations_received_count = 0`, `missing_annotation_submissions = 400`, `phase5_4_ready = false`). |
| [reviewer_onboarding_checklist.md](reviewer_onboarding_checklist.md) | 5-point biomedical qualification screening checklist. |
| [reviewer_invitation_email.md](reviewer_invitation_email.md) | Formal reviewer invitation email draft (not sent). |
| [reviewer_annotation_instructions.md](reviewer_annotation_instructions.md) | Practical step-by-step instructions and anti-AI rules. |
| `raw_submissions/` | Immutable raw files archived upon return (`reviewer_A/`, `reviewer_B/`). |
| `validation_reports/` | Separate JSON validation reports emitted by [../validate_reviewer_submissions.py](../validate_reviewer_submissions.py). |

---

## 3. Running Submission Validation & Updating Tracker

Once a qualified reviewer returns their file (never modify raw returned files in place):

```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe backend/research/experiments/phase5_3_human_annotation/validate_reviewer_submissions.py `
  --reviewer-a path/to/returned_A.csv `
  --reviewer-b path/to/returned_B.csv
```

What this enforces:
- Verifies reviewer slot consistency (no cross-reviewer mixup, no AI/model IDs).
- Verifies exact 200-pair coverage (zero missing, unexpected, or duplicate `pair_id`s).
- Validates every row against Phase 5.3 taxonomy, minimum rationale length, ISO-8601 timestamp, and verbatim `evidence_text` quote traceability.
- Rejects prohibited model prediction columns (`PROHIBITED_ANNOTATOR_FIELDS`) without silently modifying or fabricating rows.
- Copies raw files immutably into `raw_submissions/` and saves standalone reports to `validation_reports/`.
- Updates `annotation_collection_status.json` to `"completed"` **only when** both reviewers are manually confirmed/verified in `reviewer_assignment_register.csv` **and** `400 / 400` valid annotations are received (`fully_annotated_pairs = 200`, `invalid_annotation_rows = 0`).
