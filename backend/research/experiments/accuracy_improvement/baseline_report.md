# Evidentara — Step 0 Initial System Audit & Reproducible Baseline

**Generated:** `2026-12-01T08:54:51.458099+00:00`  
**Runtime Audit Duration:** `110.87s`  
**Checkpoints/Datasets Modified:** None (strict read-only baseline)

## 1. Architecture & Configuration Inventory
- **Medical Retrieval Pipeline:** MedicalPipeline (BM25 + FAISS MiniLM-L6-v2 + RRF k=60 + ms-marco-MiniLM-L-6-v2 + comparative decomposition + evidence selector)
- **Biomedical Retrieval Pipeline:** BiomedicalPipeline (BM25 + FAISS MiniLM-L6-v2 + RRF k=60 + ncbi/MedCPT-Cross-Encoder + evidence selector)
- **Mixed-Domain Orchestration:** MixedPipeline (parallel domain-isolated pipelines + interleaved evidence + dual verification routing)
- **External LLM Providers Supported (7):** `gemini, groq, openrouter, zai, cohere, cloudflare, nvidia`
- **Providers Currently Configured (6/7):** `gemini, groq, openrouter, zai, cohere, nvidia`
- **Primary Provider & Model:** `gemini` (`gemini-2.5-flash`)
- **Fallback Chain:** `groq -> openrouter -> zai -> cohere -> cloudflare -> nvidia` (`fallback_enabled=True`)
- **Medical NLI:** `ygivenx/modernbert-base-mednli` (`backend=modernbert_mednli`, `device=cpu`, `calibrated=False`)
- **Biomedical NLI:** `BioNLI-BiomedBERT` (`backend=bionli_biomedbert`, `device=cpu`, `calibrated=False`)

## 2. Corpus & Index Baseline
- **Medical Processed Documents:** `16407` rows (`11721` unique, `22661` chunks)
- **Biomedical Processed Documents:** `588` rows (`583` unique, `1303` chunks: 93 BioASQ-14b snippets + 495 PubMed-NCBI abstracts)
- **Chunking Config:** `chunk_size=220`, `chunk_overlap=40`

## 3. Baseline Retrieval Metrics
### A. Biomedical Retrieval — Self-Referential Full Corpus (INCLUDES BioASQ Snippets, N=8 queries)
> [!WARNING]
> Because the 93 BioASQ snippet chunks already reside in the index, scores below reflect snippet self-retrieval rather than independent literature retrieval.

| Method | Recall@5 | Recall@10 | Precision@5 | MRR | nDCG@5 | nDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 0.4697 | 0.5853 | 0.8000 | 1.0000 | 1.0000 | 0.8914 |
| `dense` | 0.4697 | 0.5931 | 0.8000 | 1.0000 | 1.0000 | 0.9013 |
| `hybrid` | 0.4697 | 0.5866 | 0.8000 | 1.0000 | 1.0000 | 0.8926 |
| `hybrid + MedCPT` | 0.4697 | 0.6010 | 0.8000 | 1.0000 | 1.0000 | 0.9093 |

### B. Biomedical Retrieval — Independent PubMed-Only Track (BioASQ Snippets Excluded, N=8 queries)
- Ground-truth BioASQ PMIDs present in `PubMed-NCBI` abstracts: **0 / 116**

| Method | Recall@5 | Recall@10 | Precision@5 | MRR | nDCG@5 | nDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hybrid (PubMed-only)` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `hybrid + MedCPT (PubMed-only)` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### C. Medical Retrieval Status & Comparative Probes
- **Medical Multi-Document Retrieval Benchmark Status:** `NOT EVALUATED` — MedQuAD QA pairs lack multi-document relevance annotations across the 22,661 clinical corpus chunks. While each question maps to its origin document, exhaustive relevance judgments (qrels) across all other medical documents do not exist in the original NIH MedQuAD release. Reporting synthetic or self-retrieved relevance scores would violate research integrity.

| Comparative Probe Query | Decomposed | Entities Covered (E1 / E2) | Stub Chunks |
| :--- | :---: | :---: | :---: |
| What is the difference between heart failure and cardiac arrest? | `True` | 2 / 3 | 0 |
| Compare type 1 diabetes and type 2 diabetes | `True` | 4 / 3 | 0 |
| How does stroke differ from transient ischemic attack? | `True` | 5 / 3 | 0 |

## 4. Verification, Human Annotation & Calibration Baseline
- **BioNLI-BiomedBERT (Balanced Dev N=12,806, model-selection split):** Macro-F1 `0.8365`, Balanced Acc `0.8859`, MCC `0.6933`, ROC-AUC `0.9487`.
- **BioNLI Known Weak Subgroups (<75% accuracy):** `LPR` (67.49%, N=403), `SRE` (42.31%, N=26), `generation` (44.74%, N=38), `generation_nd` (74.07%, N=27), `generation_nd_SEN` (74.32%, N=74), `negToPos` (17.78%, N=90), `posToNeg` (70.15%, N=985), `swap_number` (58.31%, N=355)
- **ModernBERT-MedNLI Held-Out Eval:** `NOT EVALUATED` (Credentialed PhysioNet MedNLI raw files are absent locally (access-restricted).)
- **Human Annotations:** `0 / 400` (`pending_human_annotation`)
- **Calibration Readiness:** `CALIBRATION_NOT_READY` (`calibrated=False`, `confidence=None`)

## 5. Measurable Problems Identified for Steps 1–6
1. Corpus audit: 16,407 Medical docs (only 11,721 unique) indicate ~4,686 duplicate/repeated records and MedQuAD URL-only referral stubs entering chunks.
2. Independent PubMed-only Biomedical Retrieval Recall@10 is 0.0000 because none of the 116 BioASQ ground-truth PMIDs are present in PubMed-NCBI abstracts (only self-referential BioASQ snippets exist).
3. BiomedicalPipeline lacks comparative/multi-part query decomposition, biomedical abbreviation/synonym normalization, and entity-balanced evidence selection.
4. MedQuAD has no multi-document qrels; need an independent clinical & biomedical retrieval/answer benchmark with verifiable relevance judgments without fabricating labels.
5. Generation prompts and comparative synthesis need structured multi-passage comparative checks without altering provider chain or citation rules.
6. Claim-level verification needs explicit error analysis on sentence boundaries, citation inheritance, numeric/negation sensitivity, and parent-document truncation.
