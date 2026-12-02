# Reviewer B — Package Instructions & Submission Protocol (`BIO_REVIEWER_B`)

**Assigned Slot:** `BIO_REVIEWER_B` (Template `annotator_id`: `ANNOTATOR_B`)  
**Assigned Pairs:** `200` independent `(evidence_text, atomic_claim)` pairs  
**Guideline Version:** `1.0.0`

---

## 1. Included Package Files
1. `annotator_B_template.csv` / `annotator_B_template.jsonl` — Your independently shuffled 200-pair annotation sheet. Annotate in either CSV or JSONL (prefer CSV unless JSONL is explicitly requested).
2. `annotation_guidelines.md` — Official Phase 5.3 biomedical annotation rules, taxonomy definitions, and calibration examples.
3. `annotation_schema.json` — Formal schema and permitted enumeration values.
4. `REVIEWER_INSTRUCTIONS.md` — This instruction file.
5. `DECLARATION_OF_INDEPENDENCE.md` — Mandatory signed declaration accompanying your completed submission.

---

## 2. How to Complete All 200 Pairs
1. Read `annotation_guidelines.md` in full before annotating row 1.
2. Work sequentially from `presentation_order = 1` to `200`. Do **not** skip rows, reorder rows, add/delete `pair_id`s, or alter `evidence_text` or `atomic_claim`.
3. Keep `annotator_id` set to `ANNOTATOR_B` (or `BIO_REVIEWER_B`) consistently across all 200 rows, and keep `annotation_guideline_version = 1.0.0`.
4. For each pair, complete:
   - `primary_label`: `CONSISTENT`, `INCONSISTENT`, `INSUFFICIENT`, `MIXED`, or `UNASSESSABLE`
   - `evidence_support`: `DIRECT_SUPPORT`, `PARTIAL_SUPPORT`, `NO_DIRECT_SUPPORT`, `DIRECT_CONFLICT`, or `CANNOT_DETERMINE`
   - `rationale`: Clear 1–3 sentence justification (`>= 10` characters) grounded strictly in `evidence_text`
   - `supporting_quote`: Verbatim substring from `evidence_text` (required for `MIXED`; recommended for `CONSISTENT`/`PARTIAL_SUPPORT`)
   - `conflicting_quote`: Verbatim substring from `evidence_text` (**required** for `INCONSISTENT`, `DIRECT_CONFLICT`, and `MIXED`)
   - `uncertainty_reason`: Brief explanation (**required** for `INSUFFICIENT`, `MIXED`, `UNASSESSABLE`, and `CANNOT_DETERMINE`)
   - `annotated_at`: ISO-8601 timestamp (e.g., `2026-11-26T14:30:00Z`)
   - `review_status`: Set to `completed` (or `needs_adjudication` / `flagged` if escalating a borderline case)

---

## 3. Strict Prohibitions
- **No ChatGPT, LLMs, or automated NLP tools:** You may not paste pairs into any LLM, NLI model, or verification API.
- **No external collaboration:** Do not discuss individual items or label tendencies with Reviewer A (`BIO_REVIEWER_A`) prior to study completion.
- **Evidence-only rule:** Do not use outside clinical/biological knowledge to supply missing proof when `evidence_text` is incomplete.

---

## 4. Returning Your Completed Package
Return:
1. Your completed `annotator_B_template.csv` (or `.jsonl`) unchanged in column names and `pair_id` set.
2. Your completed and signed `DECLARATION_OF_INDEPENDENCE.md`.

Submit both files directly to the Evidentara Study Coordinator without altering file encoding (UTF-8) or adding extra columns.
