# Evidentara — Step 4 Claim Extraction & Verification Quality Report

**Generated:** `2026-12-01T09:46:47.747223+00:00`  
**Execution Duration:** `2.99s`

## 1. Summary of Verified Safeguards & Improvements
- **Medical Diagnostic Probes Passed:** `13 / 15` (`86.7%`)
- **Biomedical Diagnostic Probes Passed:** `6 / 9` (`66.7%`)
- **ClaimExtractor Abbreviation & Bullet Integrity Check:** Extracted `3` clean atomic claims with intact `[S1, S2]`, `[S3]`, and `[S4]` citations.
- **Comma-Separated Citation Metric Fix (`answer_metrics.py`):** Precision on `'HIV causes AIDS [S1, S2]. See also [S3].'` = **`1.0`** (`cited_tags=['[S1]', '[S2]', '[S3]']`).

## 2. Preserved Epistemic & Calibration Guarantees
- `calibrated=False`, `calibration_status='not_calibrated'`, `confidence=None` remain enforced across every NLI prediction.
- `evidence_meta` statements route strictly to `NOT_EVALUATED` without false contradiction alerts.
- Pretrained model weights (`ModernBERT-MedNLI` and `BioNLI-BiomedBERT`) and native label mappings remain unmodified.
