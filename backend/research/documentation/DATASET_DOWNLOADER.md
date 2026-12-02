# Evidentara Dataset Downloader Guide

This documentation specifies the operational usage, licensing parameters, storage topology, and compliance requirements for the Evidentara Dataset Downloader kit (`download_datasets.py`).

The script provides a reproducible, Windows-compatible utility for retrieving and importing raw public starter datasets for the Medical and Biomedical research pipelines.

---

## 1. Installation & Environment Configuration

The downloader script is integrated directly inside the backend scripts directory:
```text
E:\MedBioRAG\backend\scripts\download_datasets.py
```

### Prerequisites
- Python 3.12 (managed via the project virtual environment `.venv`)
- Network access for initial retrieval (optional NCBI API key for higher rate limits)
- Required dependency: `requests>=2.32` (installed in `.venv`)

### Activation
From PowerShell or CMD:
```bash
cd /d E:\MedBioRAG\backend
..\.venv\Scripts\activate
```

---

## 2. Dataset Sources & Supported Formats

| Dataset | Domain | Official Source | License / Terms | File Format |
|---|---|---|---|---|
| **MedQuAD** | Medical | [abachaa/MedQuAD GitHub](https://github.com/abachaa/MedQuAD) | **CC BY 4.0** (Dataset repository) | XML tree (QAPairs & Document nodes) |
| **BioASQ Sample (Task 8B)** | Biomedical | [BioASQ Public Sample](https://participants-area.bioasq.org/download/sampleData/task1b/) | **CC BY 2.5** (Attribution required) | JSON (`{"questions": [...]}`) |
| **PubMed Abstracts** | Biomedical | [NCBI Entrez E-utilities](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/) | **NLM Terms & Publisher Copyright** | XML (`efetch`) & JSONL records |
| **BioASQ 2026 (Task 14b)** | Biomedical | [BioASQ Participants Area](https://participants-area.bioasq.org/datasets/) | **Challenge Registration Required** | JSON (`{"questions": [...]}`) |

---

## 3. Storage Locations

All raw downloads and intermediate archives resolve strictly inside `backend/data/raw/` relative to the backend project root:

- **MedQuAD Medical Data:**
  - Archive: `backend/data/raw/medical/medquad/MedQuAD-master.zip`
  - Extracted XML Repository: `backend/data/raw/medical/medquad/repository/`
- **BioASQ Biomedical Data:**
  - Public Sample: `backend/data/raw/biomedical/bioasq/bioasq_task8b_public_sample.json`
  - Registered 14b Training: `backend/data/raw/biomedical/bioasq/bioasq14_training.json`
- **PubMed Literature Data:**
  - JSONL Output: `backend/data/raw/biomedical/pubmed/pubmed_starter_sample.jsonl`
  - Raw NCBI XML: `backend/data/raw/biomedical/pubmed/pubmed_starter_sample.xml`
- **Download Run Manifests:**
  - Audited JSON Manifest: `backend/research/dataset_reports/dataset_download_manifest_<TIMESTAMP>.json`

---

## 4. Execution Commands

### A. Download MedQuAD Repository
Retrieves the official GitHub archive and safely unpacks XML files with path-traversal guards:
```bash
python scripts/download_datasets.py --medquad
```

### B. Download BioASQ Public Sample (Task 8B)
Retrieves the unauthenticated starter sample:
```bash
python scripts/download_datasets.py --bioasq-sample
```
> [!NOTE]
> The public sample is an older Task 8B sample intended for loader development. It is **not** a substitute for the official BioASQ 2026 Task 14b benchmark.

### C. Fetch PubMed Literature Sample
Queries NCBI E-utilities for recent molecular biology and biomedical literature:
```bash
python scripts/download_datasets.py --pubmed --pubmed-retmax 100
```
Optional configuration:
```bash
python scripts/download_datasets.py --pubmed --pubmed-retmax 250 --email "researcher@example.com" --api-key "YOUR_NCBI_KEY"
```

### D. Import Registered BioASQ Task 14b Training File
Validates and safely imports the official file downloaded after logging into the BioASQ portal:
```bash
python scripts/download_datasets.py --bioasq14-file "C:\Users\Username\Downloads\BioASQ-training14b.json"
```

### E. Composite Download Run
Download all public starter datasets in a single execution:
```bash
python scripts/download_datasets.py --medquad --bioasq-sample --pubmed --pubmed-retmax 100
```

### F. Force Overwrite of Existing Raw Datasets
By default, the script protects existing raw files against accidental deletion or silent overwrite. To explicitly force re-download:
```bash
python scripts/download_datasets.py --medquad --overwrite
```

---

## 5. Important Data Rights & Compliance Constraints

1. **MedQuAD Removed Answers:**
   MedQuAD intentionally removes answer text from three MedlinePlus subsets (*A.D.A.M. Medical Encyclopedia*, *MedlinePlus Drug Information*, and *MedlinePlus Herbal Medicine/Supplements*) to comply with commercial copyright. **Do not scrape or reconstruct removed answers.**
2. **BioASQ Challenge License:**
   BioASQ datasets require attribution and citations of official BioASQ overview papers. The 2026 Task 14b training set is gated behind user registration and must never be redistributed publicly.
3. **PubMed Copyright Limitations:**
   Abstracts obtained via NCBI E-utilities may carry individual publisher copyrights. The downloader retrieves a small research sample for local indexing and evaluation. Do not download unrestricted bulk database dumps.

---

## 6. Troubleshooting

- **NCBI 429 Rate Limit:**
  NCBI restricts unauthenticated clients to a maximum of 3 requests per second. The downloader automatically spaces calls and retries with backoff. Supply an `--api-key` to increase the limit to 10 requests/sec.
- **Unsafe ZIP Member Path:**
  If a ZIP archive contains relative traversal paths (`../`), the extraction is blocked with `ValueError: Unsafe ZIP member path`.
- **Invalid BioASQ JSON:**
  If `--bioasq14-file` points to an incompatible JSON structure lacking a top-level `"questions"` array, the script aborts before copying to protect raw storage integrity.
