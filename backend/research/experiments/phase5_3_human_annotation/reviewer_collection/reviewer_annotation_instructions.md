# Evidentara Phase 5.3 — Practical Biomedical Reviewer Annotation Instructions

**Guideline Version:** `1.0.0`  
**Applies To:** `BIO_REVIEWER_A` and `BIO_REVIEWER_B`

---

## Step-by-Step Decision Protocol

1. **Read the Complete `evidence_text` First:** Read the entire biomedical abstract or passage before reading or judging the claim so framing, limitations, negations, and control conditions are not missed.
2. **Read the `atomic_claim` Carefully:** Identify every biomedical entity (gene, protein, drug, cell line, species), direction of effect (upregulates vs. downregulates, inhibits vs. promotes), quantitative value, and causal or associative qualifier.
3. **Judge the Evidence–Claim Relationship:** Determine strictly whether the passage supports, contradicts, partially supports/contradicts, or leaves the claim unestablished.
4. **Use Only the Supplied Evidence:** Base your judgment exclusively on the text inside `evidence_text`. Do not use memorized textbook knowledge or external literature lookups to fill missing gaps.
5. **Do Not Confuse Plausibility with Support:** A claim that sounds biologically plausible or well-known in general science must **not** be labeled `CONSISTENT` unless the *supplied* passage actually provides compatible/supporting evidence for it.
6. **Use `INSUFFICIENT` or `UNASSESSABLE` Properly:**
   - Assign **`INSUFFICIENT`** (paired appropriately with `NO_DIRECT_SUPPORT` or `PARTIAL_SUPPORT`) when the evidence neither proves nor refutes the claim (e.g., key entities, outcomes, species, or clinical endpoints are missing).
   - Assign **`UNASSESSABLE`** (`CANNOT_DETERMINE`) only when corrupted, truncated, or incoherent text prevents reliable evaluation.
7. **Use `MIXED` Strictly Per Guidelines:** Assign **`MIXED`** when the *same passage* provides direct support for one part of the claim while directly conflicting with another part (supply **both** `supporting_quote` and `conflicting_quote` plus `uncertainty_reason`).
8. **Write Substantive Rationales & Verbatim Quotations:**
   - Every completed row requires a clear `rationale` (`>= 10` characters).
   - `INCONSISTENT` or `DIRECT_CONFLICT` rows **must** contain a verbatim `conflicting_quote` present in `evidence_text`.
   - `CONSISTENT` rows should cite the supporting span in `supporting_quote`.
   - `INSUFFICIENT`, `MIXED`, `UNASSESSABLE`, and `CANNOT_DETERMINE` **must** populate `uncertainty_reason`.
   - Retain inline `<el>`, `<le>`, `<re>`, `<er>` tags as structural sentence/clause markers only—do not treat them as label hints.
9. **Zero Cross-Reviewer Communication:** Never discuss items, edge cases, or label frequencies with the other reviewer. Escalate questions solely to the Study Coordinator or mark `review_status = "needs_adjudication"`.
10. **Zero Access to Model Outputs or Restricted Data:** Do not inspect or seek out model scores, heuristic predictions, Phase 5.2D error logs, or restricted evaluation files.
11. **Zero LLM or Automated Assistance:** Do **not** submit any study passages or claims to ChatGPT, Claude, Gemini, Qwen, local models, or automated NLI classifiers.
