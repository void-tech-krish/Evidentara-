# Evidentara Phase 5.5 — Dual-Model Calibration Readiness Report

**Generated Timestamp:** `2026-11-25T06:38:04.219026+00:00`  
**Phase 5.5 Implementation Status:** `COMPLETED`  
**Overall Calibration Readiness:** **`CALIBRATION_NOT_READY`**  
**Runtime Calibration State:** `calibration_status = not_calibrated` | `calibrated = false` | `confidence = null`  
**Real Calibration Performed:** `false`

---

## 1. Medical NLI (`modernbert_mednli`) Readiness

- **Model:** `ygivenx/modernbert-base-mednli` (`3`-class: `entailment`, `neutral`, `contradiction`)
- **Preserved Checkpoint (`model.safetensors` SHA-256):** `865233d4f74e5039c91b07e17d685384671c11b031d1174a03b1a184791b384f`
- **Readiness Status:** **`BLOCKED_NO_GOLD_LABELS`** (`calibration_ready: false`)
- **Dataset Eligibility:** `0` eligible records (`calibration_fit = 0`, `calibration_eval = 0`)
- **Runtime Artifact Check (`backend/storage/calibration/medical_modernbert_mednli/calibration_params.json`):** `calibration_artifact_missing` -> `calibrated = false`, `calibration_status = "not_calibrated"`, `confidence = null`.
- **Blocker:** Zero eligible human-adjudicated 3-class Medical NLI calibration records exist on disk. Phase 5.3 biomedical annotation pairs are domain- and schema-incompatible with Medical ModernBERT calibration.

---

## 2. Biomedical NLI (`bionli_biomedbert`) Readiness

- **Model:** `BioNLI-BiomedBERT` (`binary`: `INCONSISTENT`, `CONSISTENT`)
- **Preserved Checkpoint (`model.safetensors` SHA-256):** `4a9fdcc81e70428e3919f9d25c2b19f27246cea1418b717658214a28dab67bd4`
- **Readiness Status:** **`BLOCKED_NO_GOLD_LABELS`** (`calibration_ready: false`)
- **Dataset Eligibility:** `0` eligible records (`calibration_fit = 0`, `calibration_eval = 0`)
- **Runtime Artifact Check (`backend/storage/calibration/biomedical_bionli_biomedbert/calibration_params.json`):** `calibration_artifact_missing` -> `calibrated = false`, `calibration_status = "not_calibrated"`, `confidence = null`.
- **Blockers:**
  1. Phase 5.3 `human_annotation_status = 'pending_human_annotation'` (`0 / 400` annotations received; `0 / 200` fully dual-annotated pairs).
  2. Phase 5.3 `qualified_experts_assigned = false` (reviewer credentials unverified).
  3. Phase 5.4 IAA & adjudication status = `'BLOCKED_PREFLIGHT'`.
  4. Zero eligible human-adjudicated gold records with an approved human-to-BioNLI binary mapping contract.

---

## 3. Data Leakage & Pool Provenance Audit

- **Forbidden Biomedical Split PMIDs Enforced (`forbidden_pmid_audit`):**
  - `train_balanced.csv`: `5,544` unique PMIDs
  - `dev_balanced.csv`: `2,820` unique PMIDs
  - `test.csv`: `1,112` unique PMIDs (public BioNLI test excluded)
  - `phase5_3_pool_b_pmids`: `120` unique PMIDs (`phase5_2d_dev_audit` derived from dev evaluation)
- **Pool A vs. Pool B Policy:**
  - **Pool A (`80` pairs):** Unannotated; currently yields `0` eligible calibration labels. Notice also that even after future annotation and non-binary exclusions (`INSUFFICIENT`, `MIXED`, `UNASSESSABLE`), splitting `<= 80` pairs by PMID across fit and evaluation partitions may fall below minimum sample thresholds unless supplemented with additional independent gold pairs.
  - **Pool B (`120` pairs):** Explicitly blocked (`BLOCKED_DATA_LEAKAGE` if submitted) from calibration fitting and independent calibration evaluation.

---

## 4. Required Prerequisites Before Real Calibration Phase

1. Verify and record qualified biomedical experts and collect `400 / 400` genuine Phase 5.3 human annotations.
2. Complete Phase 5.4 primary/secondary IAA and human adjudication for all disagreements.
3. Author and approve an explicit versioned `LabelMappingContract` for mapping dual-reviewed `CONSISTENT` / `INCONSISTENT` outcomes while excluding non-binary `INSUFFICIENT` / `MIXED` / `UNASSESSABLE` items.
4. Prepare independent PMID-disjoint `calibration_fit` and `calibration_eval` splits (plus separate Medical NLI independent 3-class gold splits for ModernBERT) passing minimum sample thresholds.
