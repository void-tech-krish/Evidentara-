# Evidentara Phase 5.4 — Biomedical Confidence Calibration Readiness Report

**Date:** `2026-11-25`  
**Assessment Verdict:** **`CALIBRATION_NOT_READY`**  
**Target Future Scope:** Phase 5.5 — Biomedical (`BioNLI-BiomedBERT`) Confidence Calibration  
**Medical Calibration Exclusion:** Do **not** use this Biomedical human annotation set to calibrate `ModernBERT-MedNLI` (`medical_verifier.py`).

---

## 1. Readiness Assessment Matrix

| Criterion | Required for Phase 5.5 | Current Observed State | Verdict |
|---|---|---|---|
| **Completed Dual Annotations** | `400` valid submissions across `200` pairs | `0 / 400` received (`pending_human_annotation`) | **NOT READY** |
| **Independent Pool A Availability** | Sufficient non-overlapping pairs from `independent_rag_corpus` | `80` Pool A pairs exist with `0` BioNLI train/dev PMID overlap, but `0 / 80` annotated | **NOT READY** |
| **Examples per Binary Class (`CONSISTENT` / `INCONSISTENT`)** | Adequate positive & negative support after excluding `INSUFFICIENT`, `MIXED`, `UNASSESSABLE` | Unknown (`0` labeled examples; non-binary rate unknown; `80` Pool A pairs max before non-binary exclusions may be small for robust temperature scaling + held-out ECE evaluation) | **NOT READY** |
| **Source-Document Independence** | Strictly independent from BioNLI train & dev selection splits | **Critical Split Constraint:** Only **Pool A (`80` pairs)** is independent (`0` BioNLI train/dev PMID overlap). **Pool B (`120` pairs)** originates from `dev_balanced.csv` already evaluated in Phase 5.2D and **must not be used as independent calibration or final test evidence**. | **CONDITIONAL (Pool A Only)** |
| **Adjudication Completeness** | Unresolved reviewer disagreements resolved by qualified human adjudicator | `0` disagreements detected (`0 / 200` dual annotated), `0` adjudicated | **NOT READY** |
| **Calibration / Evaluation Split Isolation** | Separate fit fold (temperature tuning) and held-out evaluation fold grouped by PMID | No labels exist yet; fitting and evaluating on the same Pool A subset or mixing Pool B would cause optimistic bias/leakage. With `<= 80` Pool A binary pairs (even fewer after excluding `INSUFFICIENT`/`MIXED`), cross-validation or expanding Pool A will likely be required before claiming statistical reliability. | **NOT READY** |

---

## 2. Explicit Scientific Guardrails for Future Phase 5.5

1. **No Temperature Scaling Run in Phase 5.4:** Zero calibration parameters (`T`) were fit or modified. Existing Phase 5.1 (`ModernBERT-MedNLI`) and Phase 5.2 (`BioNLI-BiomedBERT`) inference outputs remain strictly uncalibrated (`calibration_status: uncalibrated`).
2. **High Agreement != Calibration Sufficiency:** Even if future Phase 5.4 agreement ($\kappa$) on the 200 pairs proves high, high annotator consistency does not guarantee sufficient Pool A binary sample size or statistical power for fitting and validating a calibrated probability curve.
3. **Domain Separation:** These Biomedical annotations evaluate only `BiomedicalVerifier` / `BioNLIModel`; never apply them to calibrate `MedicalVerifier` / `MedicalNLIModel`.
4. **Blocking Gate:** Phase 5.5 may only be reconsidered after: (a) all `400` genuine Phase 5.3 human labels pass validation, (b) Phase 5.4 IAA & human adjudication complete, and (c) sample-size/power adequacy on independent Pool A (or expanded independent RAG pairs) is explicitly verified.
