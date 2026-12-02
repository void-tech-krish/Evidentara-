# Evidentara — Step 6 Calibration Readiness Report

**Generated:** `2026-12-01T10:37:12.535836+00:00`  
**Overall Calibration Status:** `CALIBRATION_NOT_READY`  
**Runtime Verification Policy:** `calibrated=False`, `calibration_status="not_calibrated"`, `confidence=None`

## 1. Strict Fail-Closed Verification Status
- **Phase 5.3 Human Annotations:** `0 / 400` (`pending_human_annotation`, `qualified_experts_assigned=False`)
- **Phase 5.4 IAA & Adjudication:** `BLOCKED_PREFLIGHT`
- **Medical NLI (`ModernBERT-MedNLI`, 3-class):** `BLOCKED_NO_GOLD_LABELS` (`eligible=0`)
  - Blockers: `Zero eligible human-adjudicated gold calibration records available for medical_nli.`
- **Biomedical NLI (`BioNLI-BiomedBERT`, binary):** `BLOCKED_NO_GOLD_LABELS` (`eligible=0`)
  - Blockers: `Phase 5.3 human_annotation_status='pending_human_annotation' (annotations_received_count=0/400).; Phase 5.3 qualified_experts_assigned=false (reviewer credentials unverified).; Phase 5.4 IAA & adjudication status='BLOCKED_PREFLIGHT' (must be completed before calibration).; Zero eligible human-adjudicated gold calibration records available for biomedical_nli.`
  - Held-Out Disjoint Test Set Protection: `bionli_heldout_disjoint_test_v1.jsonl` (`1,000` unseen PMIDs) must NEVER be used to fit temperature scaling.

## 2. Calibration Governance Rules Enforced
1. **Zero Fabricated Calibration:** No synthetic probability scaling, post-hoc threshold tuning on test sets, or heuristic confidence scores are emitted.
2. **Domain & Label-Space Separation:** Medical NLI (3-class `ENTAILMENT/NEUTRAL/CONTRADICTION`) and Biomedical NLI (binary `CONSISTENT/INCONSISTENT`) remain strictly isolated if calibration data is later collected.
3. **PMID & Patient Grouping:** Future temperature-scaling splits require strict PMID/record-group separation from `bionli_heldout_disjoint_test_v1.jsonl`.
