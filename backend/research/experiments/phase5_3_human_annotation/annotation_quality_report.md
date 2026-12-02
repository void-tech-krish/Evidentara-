# Evidentara Phase 5.3 — Annotation Quality & Integrity Report

**Phase:** 5.3 — Human Expert Annotation Dataset & Protocol  
**Guideline Version:** `1.0.0`  
**Validator Executed:** `backend/research/experiments/phase5_3_human_annotation/annotation_validation.py`  
**Current Dataset Status:** `pending_human_annotation`  
**Human Annotation Status:** PENDING — no human labels fabricated or inferred.

---

## 1. Current Validation Snapshot

Executed directly against the generated Phase 5.3 artifacts (`canonical_annotation_dataset.jsonl` SHA-256: `e0a9a8f6d79a6b2ca6dfc8b65fa6912d5b0aaed80091c55a74073d9c8337b605`):

| Metric | Annotator A (`ANNOTATOR_A`) | Annotator B (`ANNOTATOR_B`) | Adjudication / Canonical |
|---|---:|---:|---:|
| Total Eligible Pairs | 200 | 200 | 200 |
| Completed Human Annotations | 0 | 0 | 0 |
| Untouched Pending Template Rows | 200 | 200 | 200 |
| Missing `pair_id` Rows | 0 | 0 | 0 |
| Independently Dual-Annotated Pairs | — | — | 0 |
| Disagreement Pairs Detected | — | — | 0 |
| Adjudicated Pairs | — | — | 0 |
| Qualified Experts Assigned | `false` | `false` | `false` |

---

## 2. Schema, Anti-Leakage & Integrity Enforcement (`human_annotation.py`)

`validate_annotation_record()` and `validate_annotation_file()` enforce the following hard checks before any record enters `canonical_annotation_dataset.jsonl`:

1. **Strict Taxonomy Enforcement:**
   - `primary_label` restricted to `{CONSISTENT, INCONSISTENT, INSUFFICIENT, MIXED, UNASSESSABLE}`.
   - `evidence_support` restricted to `{DIRECT_SUPPORT, PARTIAL_SUPPORT, NO_DIRECT_SUPPORT, DIRECT_CONFLICT, CANNOT_DETERMINE}`.
   - `review_status` restricted to `{pending, completed, needs_adjudication, flagged}`.
   - `annotation_guideline_version` must equal `"1.0.0"`.
2. **Pending-Row Cleanliness:**
   - Any row marked `review_status = "pending"` fails validation immediately if partial `primary_label`, `evidence_support`, `rationale`, or `annotated_at` fields are present.
3. **Completed-Row Substantiation & Quote Traceability:**
   - Requires non-empty `rationale` (`len >= 10`) and valid ISO-8601 `annotated_at`.
   - `supporting_quote` and `conflicting_quote` must match verbatim substrings of `evidence_text` (with explicit normalization support for BioNLI inline `<el>`, `<le>`, `<re>`, `<er>` boundary markers via `verify_quote_traceable()`).
   - `INCONSISTENT` or `DIRECT_CONFLICT` requires non-empty `conflicting_quote`.
   - `MIXED` requires both non-empty `supporting_quote` and non-empty `conflicting_quote`.
   - `INSUFFICIENT`, `MIXED`, `UNASSESSABLE`, and `CANNOT_DETERMINE` require non-empty `uncertainty_reason`.
4. **Anti-AI & Anti-Leakage Guards:**
   - Rejects any `annotator_id` containing AI/model markers (`llm`, `qwen`, `gpt`, `claude`, `gemini`, `biomedbert`, `modernbert`, `heuristic`, `auto_label`, `synthetic_annotator`).
   - Rejects any template or submission containing columns in `PROHIBITED_ANNOTATOR_FIELDS` (`bionli_label`, `bionli_probabilities`, `bionli_raw_logits`, `heuristic_label`, `model_prediction`, `model_confidence`, `phase5_2d_is_correct`, `bionli_true_label`, `perturbation_category`, `label_cat`, `ori_conclusion`).
5. **Duplicate & Identity Guards:**
   - Rejects duplicate `(pair_id, annotator_id)` rows and mismatched `expected_annotator_id` packages.
6. **Non-Binary Preservation:**
   - `BINARY_EVAL_MAPPING` explicitly maps `INSUFFICIENT`, `MIXED`, and `UNASSESSABLE` to `None` (`EXCLUDED_FROM_BINARY_CALIBRATION`) so Phase 5.4/5.5 never collapse unresolved biomedical judgments into binary positive/negative counts.

---

## 3. Artifact Integrity Manifest (SHA-256)

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `eligible_pairs_catalog.jsonl` | 401,965 | `66fd88fbcce31795a18c4d6b1f80c5d0f1247c803fc90cca3cf9c42a2d93964b` |
| `restricted_evaluation_sidecar.jsonl` | 88,286 | `ff250fa1342eeffa8a550dab581d4a0308a0002e111e95179f9c4b72142c136e` |
| `annotator_A_template.csv` | 246,575 | `a40ef414cf4675e37f68f998b99120f1b3833e3ebe8e929c79401b9dd44ed4e4` |
| `annotator_A_template.jsonl` | 312,355 | `bf0e5a2649a71d6c9ccf38869bada5859f56392fd32bd44b1b8bf9a04f200f00` |
| `annotator_B_template.csv` | 246,575 | `af457ff7a926cd3432dc036e8e48263909c3d28c957368fd9a21abf1882d1585` |
| `annotator_B_template.jsonl` | 312,355 | `14e8334269c00c55d935b273b9b7c053d7a6b026e17863a5a45c767c0f94900b` |
| `adjudication_template.csv` | 248,029 | `79d4c3c192a383138ed8a41667685193e0fe4db92b0dac8352c0654c1b3aba62` |
| `adjudication_template.jsonl` | 337,703 | `acfd4cc632adf75a4987bb9d25befbca4250dc18debcbfc7cec23d4537608075` |
| `canonical_annotation_dataset.jsonl` | 374,051 | `e0a9a8f6d79a6b2ca6dfc8b65fa6912d5b0aaed80091c55a74073d9c8337b605` |

---

## 4. Blocking Gate Before Phase 5.4

Phase 5.4 inter-annotator agreement (`Cohen's Kappa`, confusion matrices, human vs. BioNLI comparison) **cannot start** until:
1. Two qualified human biomedical experts (`ANNOTATOR_A`, `ANNOTATOR_B`) complete independent annotations (`completed == 200` for both packages).
2. Disagreements (`disagreement_pairs > 0`) are resolved by an independent senior adjudicator in `adjudication_template.csv`.
3. `annotation_validation.py` confirms `dataset_status == "completed"` with zero validation errors.
