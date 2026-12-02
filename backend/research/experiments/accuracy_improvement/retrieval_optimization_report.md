# Evidentara — Step 2 Retrieval Optimization Report

**Corpus:** `v2_clean` vs `indexes_v1_baseline/`  
**Pipeline Preserved:** BM25 Okapi + Dense FAISS (`sentence-transformers/all-MiniLM-L6-v2`) + Reciprocal Rank Fusion (`k=60`) + Domain-Specific Cross-Encoders (`ms-marco-MiniLM-L-6-v2` / `ncbi/MedCPT-Cross-Encoder`).

---

## 1. Biomedical Retrieval Optimization (`BioASQ 8B`, N=8 queries)

### A. Self-Referential Full Corpus (Includes BioASQ Snippets — Non-Independent)
- **v1 vs v2 Hybrid (`rrf_k=60`):** `Recall@5 = 0.4697`, `Recall@10 = 0.5866`, `Precision@5 = 0.8000`, `MRR = 1.0000`, `nDCG@5 = 1.0000`, `nDCG@10 = 0.8926` (identical across `rrf_k in {20, 40, 60}` and `candidate_multiplier in {2, 4, 6}`).
- **Cross-Encoder `retrieve_k` Ablation (`MedCPT-Cross-Encoder`, `v2_clean`):**
  - `retrieve_k=10`: `Recall@10 = 0.5866`, `Precision@10 = 0.6125`, `nDCG@10 = 0.8926`
  - `retrieve_k=20`: **`Recall@10 = 0.6010`** (`+0.0144`), **`Precision@10 = 0.6375`** (`+0.0250`), **`nDCG@10 = 0.9093`** (`+0.0167`)
  - `retrieve_k=30`: `Recall@10 = 0.6010`, `Precision@10 = 0.6375`, `nDCG@10 = 0.9093` (no gain past 20 -> confirmed optimal `retrieve_k=20`).

### B. Independent PubMed-Only Track (BioASQ Snippets Excluded)
- **Overlap with Local PubMed-NCBI Sample (`495` abstracts):** `0 / 116` BioASQ ground-truth PMIDs.
- **PubMed-Only Recall@10 / MRR:** `0.0000` (honestly reported; BioASQ snippets are never misrepresented as independent PubMed retrieval).

---

## 2. Medical Retrieval Validation & Known-Item Lookup

- **Exhaustive Multi-Document Medical Qrels Status:** `NOT EVALUATED` (MedQuAD lacks exhaustive multi-document relevance judgments across all 27,859 chunks; synthetic qrels are strictly prohibited).
- **MedQuAD Known-Item Origin Lookup (`N=28` deterministic clinical questions, 20 standard + 8 colliding-ID records recovered in `v2_clean`):**

| Configuration | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v1_baseline` (`Hybrid k=60 + CE ret=20`) | 0.7143 | 0.7143 | 0.6964 | 0.7011 | 0.7011 |
| `v2_clean` (`BM25 only`) | 0.8929 | 0.9286 | 0.6696 | 0.7220 | 0.7347 |
| `v2_clean` (`Dense FAISS only`) | 1.0000 | 1.0000 | 0.7869 | 0.8405 | 0.8405 |
| `v2_clean` (`Hybrid RRF k=60`) | 1.0000 | 1.0000 | 0.8006 | 0.8517 | 0.8517 |
| `v2_clean` (`Hybrid k=60 + CE ret=20`) | **0.9643** | **1.0000** | **0.8929** | **0.9069** | **0.9196** |

Key takeaways:
- Recovering colliding-ID MedQuAD documents in Step 1 raised Medical Known-Item `Recall@10` from **0.7143 -> 1.0000 (+0.2857)** and `MRR` from **0.6964 -> 0.8929 (+0.1965)**.
- Cross-Encoder reranking on top of Hybrid RRF added **+0.0923 MRR** (`0.8006 -> 0.8929`) and **+0.0679 nDCG@10** (`0.8517 -> 0.9196`).

---

## 3. Comparative & Query Understanding Improvements (`N=12` Queries)

- **Added Modules & Pipeline Integration:**
  - Created [`query_understanding.py`](file:///e:/MedBioRAG/backend/app/retrieval/query_understanding.py) with unambiguous clinical/biomedical abbreviation & synonym expansion (`HF`, `SCA`, `T1DM`, `T2DM`, `MI`, `TP53`/`p53`, `HER2`/`ERBB2`, etc.) and multi-part decomposition — used **solely** for retrieval candidate recall, keeping verbatim queries intact for Cross-Encoder/LLM/NLI.
  - Updated [`comparative.py`](file:///e:/MedBioRAG/backend/app/retrieval/comparative.py) (`is_stub_link_chunk` now excludes `www.` and PDQ referral stubs; entity matching recognizes abbreviation expansions).
  - Updated [`medical_pipeline.py`](file:///e:/MedBioRAG/backend/app/pipelines/medical_pipeline.py) and [`biomedical_pipeline.py`](file:///e:/MedBioRAG/backend/app/pipelines/biomedical_pipeline.py) to integrate query expansion, comparative decomposition (newly extended to Biomedical), and stub filtering.

| Track (N=12 Comparative Queries) | Both Entities Covered | URL/Stub Contaminations |
| :--- | :---: | :---: |
| `v1_baseline` | 10 / 12 (83.3%) | 1 |
| `v2_clean` (without query expansion) | 11 / 12 (91.7%) | 0 |
| **`v2_clean` + Query Expansion + Comparative Decomp** | **12 / 12 (100.0%)** | **0** |
