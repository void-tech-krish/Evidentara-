# Evidentara — Step 5 Biomedical Accuracy Benchmark (`v1.0.0`)

**Generated:** `2026-12-01T09:49:14.428814+00:00`  
**BioASQ + Literature QA Benchmark:** `18` questions across all 6 biomedical categories.  
**Strictly Disjoint Held-Out BioNLI Mechanistic Test Split:** `4918` examples across `1000` unseen PMIDs (derived from official `BioNLI/balanced/test.csv`).

## Semantic Label Separation
- Biomedical mechanistic NLI labels (`CONSISTENT=1`, `INCONSISTENT=0`) are kept strictly separate from 3-class Medical NLI (`SUPPORTED`/`CONTRADICTED`/`INSUFFICIENT_EVIDENCE`).
- Out-of-scope biomedical factoid/composition claims route to `NOT_EVALUATED`.
