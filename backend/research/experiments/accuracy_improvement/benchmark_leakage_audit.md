# Evidentara — Step 5 Benchmark Leakage Audit

**Generated:** `2026-12-01T09:49:14.428814+00:00`

## 1. BioNLI Official Split Disjointness Audit
- Raw `test.csv` rows: `6308` (`1112` unique PMIDs).
- Detected & Removed **112 dev-overlapping PMIDs** (`1390` rows) + `0` text-pair matches + `0` internal duplicates.
- Final Strictly Disjoint Held-Out Test Split: **`4918` rows** (`1000` unique PMIDs).
- Verified Train PMID Overlap: **`0`**
- Verified Dev PMID Overlap: **`0`**
- Metadata leakage (`ori_conclusion`, `label_cat` as input): **Excluded from inputs.**

## 2. Medical Validation vs Benchmark Disjointness
- Overlap with Step 2 MedQuAD validation questions: **`0`**
