# Evidentara Phase 5.3 — Biomedical Reviewer Onboarding & Qualification Checklist

**Study:** Evidentara Phase 5.3 (`BIO_REVIEWER_A` and `BIO_REVIEWER_B`)  
**Current Verification State:** Pending Confirmation (`qualification_verified = false` for both slots)

---

## 1. Mandatory Qualification Screening Criteria

Before confirming either `BIO_REVIEWER_A` or `BIO_REVIEWER_B` in `reviewer_assignment_register.csv`, the Study Coordinator must manually verify **all five** criteria using documentary evidence (CV, institutional bio, degree/publication record, COI declaration):

- [ ] **Academic Background:** Confirmed graduate/advanced degree or formal training in Biomedical Science, Biotechnology, Biology, Biochemistry, Medicine, Life Sciences, or a closely related scientific discipline.
- [ ] **Literature Interpretation Experience:** Demonstrable experience reading primary PubMed/biomedical research articles, extracting experimental findings, and distinguishing mechanistic claims from supporting/conflicting evidence.
- [ ] **Evidence–Claim Assessment Capability:** Demonstrated ability to evaluate whether a specific biomedical claim is directly supported, contradicted, mixed, or unsupported strictly by a supplied passage (without relying on prior assumptions).
- [ ] **English Scientific Proficiency:** Sufficient technical English comprehension to parse dense biomedical abstracts, gene/protein symbols, statistical caveats, and directional regulatory language.
- [ ] **Conflict-of-Interest & Independence Clearance:** No financial, authorship, supervisory, or research conflict of interest that could compromise independent judgment, and explicit commitment not to collaborate with the paired reviewer.

---

## 2. Coordinator Onboarding Workflow

1. Receive reviewer application / CV and complete manual screening against Section 1.
2. Obtain signed COI disclosure (`conflict_of_interest_declared = true`) and confidentiality acknowledgment (`confidentiality_acknowledged = true`).
3. Update `reviewer_assignment_register.csv` manually with authentic verified details (`reviewer_name`, `academic_qualification`, `relevant_biomedical_experience`, `institution_or_affiliation`, `onboarding_date`, `qualification_verified = true`, `assignment_status = confirmed`). **Never mark verified prior to manual evidence review.**
4. Deliver **only** the corresponding isolated folder (`reviewer_A/` to `BIO_REVIEWER_A`, `reviewer_B/` to `BIO_REVIEWER_B`). Never expose `restricted_evaluation_sidecar.jsonl`, `eligible_pairs_catalog.jsonl` pool/stratum fields, or the paired reviewer's materials.
5. Run a 5–10 item dry-run format check (without supplying labels) only to verify timestamp/CSV formatting before full annotation completion if needed.
6. Upon return, validate using `validate_reviewer_submissions.py`, archiving raw files immutably under `raw_submissions/`.
