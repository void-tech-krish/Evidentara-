# Evidentara — Step 1 Biomedical Corpus Quality Report

**Generated:** `2026-12-01T09:22:52.617310+00:00`  
**Corpus Version:** `v2_clean` (raw datasets untouched; v1 indexes backed up to `backend/storage/indexes_v1_baseline/`)

## 1. 15-Check Baseline Audit Findings
| Audit Check | Baseline Count | Action Taken in `v2_clean` |
| :--- | :---: | :--- |
| Total scanned records | 588 | Audited and scored (`quality_score` in `[0,1]`) |
| Empty documents | 0 | Quarantined if present |
| Duplicate content rows | 5 | Exact normalized duplicates moved to audit quarantine |
| Duplicate source/record IDs | 0 | Repaired `0` colliding IDs without dropping distinct docs |
| Missing titles | 0 | Preserved / verified |
| Missing or invalid source URLs | 0 | Flagged transparently in `quality_flags` |
| Broken / question-echo records | 0 | Zero-answer question echoes quarantined with full audit trail |
| Missing/restricted license | 0 | Provenance & licenses preserved verbatim |
| Malformed markup / encoding normalized | 0 | HTML entities & control whitespace safely normalized |
| Missing PMIDs | 0 | Checked across biomedical records |
| Missing section metadata | 588 | Enriched `metadata.section` on all kept records |
| URL-only / PDQ referral stubs | 1 | Quarantined zero-content referral stubs |
| Incomplete abstracts | 0 | Audited separately (informative short snippets retained) |
| Incorrect domain assignments | 0 | Domain isolation enforced |
| Duplicate passages (baseline chunks) | 0 | Removed `0` >3x Orphanet boilerplate chunks |

## 2. Derived Dataset & Index Reconciliation
- **Kept Valid Documents (`v2_clean`):** `582` (unique IDs: `582`)
- **Quarantined Documents (Audited, Not Silently Deleted):** `6`
- **Mean Quality Score (Baseline -> v2 Kept):** `0.9458` -> `1.0`
- **Final Chunks (`v1` -> `v2`):** `1303` -> `1302` (`unique_parent_doc_ids=582`)
- **Orphan Parent Doc IDs in Rebuilt Index:** `0`
- **FAISS Vectors Indexed:** `1302`
- **Index Manifest SHA-256 Verified:** `True`
