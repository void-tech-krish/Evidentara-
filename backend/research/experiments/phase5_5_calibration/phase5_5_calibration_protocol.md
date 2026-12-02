# Evidentara Phase 5.5 — Confidence Calibration Protocol

**Protocol Version:** `1.0.0`  
**Implementation Module:** `backend/app/verification/calibration.py`  
**Status:** Infrastructure Implemented (`real_calibration_performed: false`, `calibration_status: "not_calibrated"`)

---

## 1. Strict Task Isolation

Calibration pipelines, schemas, parameter namespaces, and readiness reports are strictly separated between the two NLI tasks:

| Task Identifier | Model Backend | Label Space | Parameter Namespace | Compatible Gold Data |
|---|---|---|---|---|
| `medical_nli` | `modernbert_mednli` (`ygivenx/modernbert-base-mednli`) | 3-class: `0=entailment`, `1=neutral`, `2=contradiction` | `medical_modernbert_mednli` | Independent human-adjudicated Medical NLI examples only (never Phase 5.3 biomedical pairs). |
| `biomedical_nli` | `bionli_biomedbert` (`BioNLI-BiomedBERT`) | Binary: `0=INCONSISTENT`, `1=CONSISTENT` | `biomedical_bionli_biomedbert` | Independent human-adjudicated Biomedical pairs compatible with binary schema via reviewed `LabelMappingContract`. |

---

## 2. Fail-Closed Data Contract & Quarantine Rules (`CalibrationRecord`)

Every candidate calibration record must declare sample/pair/claim/evidence/group IDs, model identity, exact `checkpoint_sha256`, finite `raw_logits` / normalized `predicted_probabilities`, gold label + schema version + human source, dual-annotation & adjudication status, pool provenance, and target partition (`calibration_fit` vs `calibration_eval`).

Records are quarantined without silent repair on any of:
1. Cross-task or cross-backend contamination, or checkpoint SHA-256 mismatch.
2. Synthetic fixtures (`synthetic_fixture=True`) or AI/model/heuristic gold sources.
3. Missing/duplicate `sample_id` or `pair_id`, or unverified duplicate/overlap audit flags.
4. Forbidden pools (`phase5_2d_dev_audit` / Pool B, `bionli_train`, `bionli_dev`, `bionli_public_test`, `mednli_train`, `mednli_dev`).
5. Forbidden partitions (`train`, `dev`, `test`) or PMID/source-group overlap with forbidden splits or across `calibration_fit` vs `calibration_eval`.
6. Unresolved disagreements (`PENDING_ADJUDICATION`, `unresolved`, etc.) or incomplete independent human review.
7. Unmapped 5-class Phase 5.3 labels (`INSUFFICIENT`, `MIXED`, `UNASSESSABLE`, secondary labels) lacking an approved `LabelMappingContract`.
8. Missing or malformed probability/logit vectors.

---

## 3. Temperature Scaling & Artifact Integrity Rules

- **Method:** Bounded scalar temperature scaling (`T in [0.05, 20.0]`) minimizing NLL over `calibration_fit` logits, delegating softmax normalization to `uncertainty.apply_temperature_scaling()`.
- **No Production Fitting in Phase 5.5:** Zero real parameters were fit; no artifact file exists under `backend/storage/calibration/`.
- **Minimum Policy Defaults:** `min_fit_samples = 50`, `min_eval_samples = 50`, `min_per_class_fit = 15`, `min_per_class_eval = 15`, `num_ece_bins = 10` (explicitly configurable software defaults—not claimed as universal empirical sufficiency).
- **Runtime Fail-Closed Check:** `inspect_calibration_artifact_status()` verifies file presence, SHA-256 envelope (`artifact_sha256`), `production_eligible=True`, `synthetic_fixture=False`, `task_name`, and `checkpoint_sha256`; on any failure it returns `calibrated=False`, `calibration_status="not_calibrated"`, `confidence=None`.
