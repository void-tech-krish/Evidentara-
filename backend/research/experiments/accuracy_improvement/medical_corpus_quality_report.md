# Evidentara — Step 1 Medical Corpus Quality Report

**Generated:** `2026-12-01T09:22:52.617310+00:00`  
**Corpus Version:** `v2_clean` (raw datasets untouched; v1 indexes backed up to `backend/storage/indexes_v1_baseline/`)

## 1. 15-Check Baseline Audit Findings
| Audit Check | Baseline Count | Action Taken in `v2_clean` |
| :--- | :---: | :--- |
| Total scanned records | 16407 | Audited and scored (`quality_score` in `[0,1]`) |
| Empty documents | 0 | Quarantined if present |
| Duplicate content rows | 598 | Exact normalized duplicates moved to audit quarantine |
| Duplicate source/record IDs | 4274 | Repaired `4091` colliding IDs without dropping distinct docs |
| Missing titles | 0 | Preserved / verified |
| Missing or invalid source URLs | 0 | Flagged transparently in `quality_flags` |
| Broken / question-echo records | 15 | Zero-answer question echoes quarantined with full audit trail |
| Missing/restricted license | 0 | Provenance & licenses preserved verbatim |
| Malformed markup / encoding normalized | 0 | HTML entities & control whitespace safely normalized |
| Missing PMIDs | 0 | Checked across biomedical records |
| Missing section metadata | 16407 | Enriched `metadata.section` on all kept records |
| URL-only / PDQ referral stubs | 6 | Quarantined zero-content referral stubs |
| Incomplete abstracts | 0 | Audited separately (informative short snippets retained) |
| Incorrect domain assignments | 0 | Domain isolation enforced |
| Duplicate passages (baseline chunks) | 2622 | Removed `2246` >3x Orphanet boilerplate chunks |

## 2. Derived Dataset & Index Reconciliation
- **Kept Valid Documents (`v2_clean`):** `15788` (unique IDs: `15788`)
- **Quarantined Documents (Audited, Not Silently Deleted):** `619`
- **Mean Quality Score (Baseline -> v2 Kept):** `0.9103` -> `1.0`
- **Final Chunks (`v1` -> `v2`):** `22661` -> `27859` (`unique_parent_doc_ids=15788`)
- **Orphan Parent Doc IDs in Rebuilt Index:** `0`
- **FAISS Vectors Indexed:** `27859`
- **Index Manifest SHA-256 Verified:** `True`
