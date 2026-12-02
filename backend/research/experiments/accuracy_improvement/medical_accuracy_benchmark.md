# Evidentara — Step 5 Medical Accuracy Benchmark (`v1.0.0`)

**Generated:** `2026-12-01T09:49:14.428814+00:00`  
**Questions:** `42` deterministic questions (zero overlap with Step 2 validation split).

## Category Coverage
- `comparative_clinical`: `6` questions
- `diagnosis`: `6` questions
- `disease_definition`: `6` questions
- `emergency_conditions`: `6` questions
- `risk_factors`: `6` questions
- `symptoms`: `6` questions
- `treatment`: `6` questions

## Epistemic & Label Policy
- Known-item clinical origin answers preserve verbatim MedQuAD provenance (`CC BY 4.0`).
- Claim-level Medical NLI (`entailment`/`neutral`/`contradiction`) human review remains **`pending_human_annotation` (`0 / 400` received)**; held-out official MedNLI (`PhysioNet`) remains **`NOT EVALUATED`** locally due to credentialed access restrictions.
- Zero model-generated labels are represented as human annotations.
