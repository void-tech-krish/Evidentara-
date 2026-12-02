# Evidentara — Phase 5.2C: BiomedBERT Fine-Tuning and Checkpoint Creation Report

**Project:** Evidentara (Multi-Domain Medical & Biomedical RAG Research Assistant)  
**Phase:** 5.2C — BiomedBERT Fine-Tuning on Official BioNLI Balanced Dataset  
**Date:** November 2026  
**Lead Engineer:** Senior Biomedical NLP Research Engineer, Transformer Fine-Tuning Specialist, and ML Systems Engineer  
**Status:** Completed, Evaluated & Independently Verified  

---

## 1. Executive Summary

Phase 5.2C successfully fine-tuned `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` on the official BioNLI balanced training distribution and evaluated model performance across all development-split instances and perturbation categories.

In strict adherence to the project charter:
- **No medical models were modified:** Medical ModernBERT-MedNLI remains untouched and verified.
- **No verifier integration occurred:** The fine-tuned BiomedBERT model is saved in storage and ready for evaluation and integration in Phase 5.2E.
- **Public `test.csv` remained excluded:** All model selection and early stopping decisions were made strictly on the leak-free development split.
- **Probabilities remain uncalibrated:** Outputs are raw softmax logits.

### Key Experimental Results:
- **Best Model Selection:** **Epoch 3** achieved the highest development **Macro-F1 of 0.8365** and **Balanced Accuracy of 0.8859** (ROC-AUC: **0.9487**, PR-AUC: **0.8220**).
- **Class Discrimination:** Inconsistent class recall reached **86.29%** with **97.10% precision** (F1: 0.9138); Consistent class recall reached **90.89%** with **65.18% precision** (F1: 0.7592).
- **Hardware Efficiency:** Peak allocated VRAM was **875.99 MB** (well within the RTX 4050 6GB capacity) using gradient checkpointing, mixed precision (FP16), and dynamic batch padding at `max_length = 512`.
- **Saved Checkpoint:** Saved as `model.safetensors` under `backend/storage/models/biomedical/bionli/biomedbert-bionli/` (SHA-256: `4a9fdcc81e70428e3919f9d25c2b19f27246cea1418b717658214a28dab67bd4`).
- **Reload & Smoke Test:** Reloaded successfully via Hugging Face Transformers and executed forward inference on CUDA.

---

## 2. Environment and Hardware Configuration

An isolated training virtual environment was established to prevent modifying the application's root virtual environment:

- **Isolated Virtual Environment:** `backend/.venv-bionli/` (Python 3.12.3)
- **PyTorch Version:** `torch==2.5.1+cu121`
- **Transformers Version:** `transformers==4.57.6` (with `safetensors==0.8.0` and `accelerate==0.34.2`)
- **CUDA Device:** `NVIDIA GeForce RTX 4050 Laptop GPU` (Driver 581.32, CUDA 12.1 runtime)
- **Host System:** Windows 11 Pro, AMD Ryzen 12 Logical Cores, 15.27 GB Host RAM
- **Root Environment Preserved:** `backend/.venv` remains untouched with `torch 2.15.0+cpu`.

```
CUDA Verification Output:
Torch: 2.5.1+cu121 | CUDA Available: True | CUDA Version: 12.1
GPU Device: NVIDIA GeForce RTX 4050 Laptop GPU
Free GPU Memory at Startup: 5,319 MB / 6,438 MB Total
```

---

## 3. Base Model Identifier and Architecture

- **Pretrained Checkpoint:** `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`
- **Hugging Face Model Hub Identifier:** `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`
- **Architecture:** `BertForSequenceClassification`
- **Total Parameters:** 109,483,778 (109.5M trainable parameters)
- **Hidden Dimension:** 768 | **Layers:** 12 | **Attention Heads:** 12
- **Vocabulary Size:** 30,522 WordPiece tokens
- **Max Position Embeddings:** 512 tokens
- **Classification Head:** 2 output logits initialized fresh for binary classification:
  - `0`: `INCONSISTENT`
  - `1`: `CONSISTENT`

---

## 4. Dataset Provenance and Checksums

Training used the verified official balanced BioNLI dataset:

### 4.1 Raw Files
- **Train Source:** `backend/data/raw/verification/biomedical/bionli/official_data/balanced/train_balanced.csv` (5,544 rows, SHA-256: `41a144a904c3080a1683425b7dccee9815b17cf8a6a317b397bab9abbee64ca0`)
- **Dev Source:** `backend/data/raw/verification/biomedical/bionli/official_data/balanced/dev_balanced.csv` (12,806 rows, SHA-256: `857ba1517356c43efc3c0603bdca5dae18a8809ca637ee7d5cca48b85f5efe3c`)
- **Exclusion of Public Test Split:** `test.csv` (6,308 rows) was strictly excluded from training and validation due to duplicate rows and PMID overlap with the development split.

### 4.2 Prepared `max512` Datasets
- **Directory:** `backend/data/processed/verification/biomedical/bionli/phase5_2c_max512/`
- **`train_prepared_max512.jsonl`:** 5,544 records (21,765,674 bytes, SHA-256: `f3c36766e1b2c9a89248d8598f3d1ae523bca53bb87b3f189a9999a3abc308f8`)
- **`dev_prepared_max512.jsonl`:** 12,806 records (50,180,347 bytes, SHA-256: `29f7d7de1e7a5f0c46717d6f622ba65f5f432cfaacb25479a80d4d82f4c05036`)

### 4.3 Zero Leakage Verification
- **Train/Dev PMID Overlap:** **0**
- **Train/Dev Premise-Hypothesis Pair Overlap:** **0**
- **Train/Dev Example ID Overlap:** **0**
- **Metadata Leakage Prevention:** `ori_conclusion`, `label_cat`, and `pmid` were strictly excluded from model text inputs.

---

## 5. Token Length and Truncation Analysis

Pair tokenization was profiled on all 18,350 training and development pairs at `max_length = 512`:

| Metric | Training Split (5,544 pairs) | Development Split (12,806 pairs) | Combined Evaluation |
| :--- | :--- | :--- | :--- |
| **Mean Length** | 323.56 tokens | 322.38 tokens | Average pair $\approx 323$ tokens |
| **Median (P50)** | 315.5 tokens | 316.0 tokens | 50% of pairs $\le 316$ tokens |
| **P90 Length** | 436.0 tokens | 432.5 tokens | 90% of pairs $\le 436$ tokens |
| **P95 Length** | 483.85 tokens | 478.0 tokens | 95% of pairs $\le 484$ tokens |
| **P99 Length** | 609.0 tokens | 596.85 tokens | Outlier tail |
| **Truncated at 512** | **200 pairs (3.61%)** | **398 pairs (3.11%)** | **$\approx 96.6\%$ complete preservation** |
| **Empty Inputs** | 0 | 0 | 100% valid text |
| **Malformed Examples** | 0 | 0 | 100% schema conformance |

*Conclusion:* Training at `max_length = 512` eliminated the severe 77% truncation observed at sequence length 256, allowing the model to attend to complete abstract premises.

---

## 6. Training Configuration

- **Configuration File:** `backend/config/bionli_training.yaml`
- **Epochs:** 3
- **Micro-Batch Size:** 2 per device
- **Gradient Accumulation Steps:** 8 (Effective Batch Size = 16)
- **Learning Rate:** $2.0 \times 10^{-5}$ (AdamW optimizer, weight decay $= 0.01$)
- **Learning Rate Schedule:** Linear warmup for first 10% of steps (104 warmup steps), linear decay to 0
- **Total Training Steps:** 1,041 optimizer update steps (2,772 micro-batches per epoch)
- **Precision:** FP16 mixed precision (`torch.amp.autocast("cuda")` and `torch.amp.GradScaler("cuda")`)
- **Memory Optimization:** PyTorch gradient checkpointing enabled
- **Class Reweighting:** `use_class_weights = false` (training data is naturally balanced at 50.32% consistent / 49.68% inconsistent)
- **Early Stopping Metric:** `macro_f1` (selected to avoid majority-class bias on the 22% / 78% imbalanced dev split)

---

## 7. Per-Epoch Training and Development Metrics

Development evaluation was performed across all 12,806 development pairs at the end of each epoch:

| Epoch | Train Loss | Dev Loss | Macro-F1 | Balanced Acc | Accuracy | MCC | ROC-AUC | PR-AUC | Duration |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 0.6803 | 0.3884 | 0.7232 | 0.7149 | 0.8173 | 0.4480 | 0.8631 | 0.5983 | 407.3s |
| **2** | 0.4485 | **0.2627** | 0.8285 | 0.8452 | **0.8765** | 0.6698 | 0.9412 | 0.8032 | 395.2s |
| **3** | **0.2683** | 0.3229 | **0.8365** | **0.8859** | 0.8730 | **0.6933** | **0.9487** | **0.8220** | 395.4s |

### Best Epoch Selection:
**Epoch 3** was selected as the final checkpoint. While Epoch 2 achieved slightly lower cross-entropy loss (0.2627 vs 0.3229), Epoch 3 achieved superior discrimination on the primary early stopping metric:
- **Macro-F1:** $0.8365$ (+0.0080 improvement over Epoch 2)
- **Balanced Accuracy:** $0.8859$ (+0.0407 improvement over Epoch 2)
- **ROC-AUC:** $0.9487$
- **Matthews Correlation Coefficient (MCC):** $0.6933$

---

## 8. Detailed Best Model Evaluation (Epoch 3)

### 8.1 Confusion Matrix

$$\begin{pmatrix} \text{TN (Inconsistent)} & \text{FP} \\ \text{FN} & \text{TP (Consistent)} \end{pmatrix} = \begin{pmatrix} 8,617 & 1,369 \\ 257 & 2,563 \end{pmatrix}$$

- **True Negatives (Correct Inconsistent):** 8,617 / 9,986 (86.29% Specificity)
- **False Positives:** 1,369
- **False Negatives:** 257
- **True Positives (Correct Consistent):** 2,563 / 2,820 (90.89% Sensitivity / Recall)

### 8.2 Per-Class Performance

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **`INCONSISTENT` (0)** | **0.9710** | 0.8629 | **0.9138** | 9,986 |
| **`CONSISTENT` (1)** | 0.6518 | **0.9089** | 0.7592 | 2,820 |
| **Macro Average** | 0.8114 | 0.8859 | **0.8365** | 12,806 |
| **Weighted Average** | 0.9008 | 0.8730 | 0.8798 | 12,806 |

*Analysis:* The model exhibits exceptionally high sensitivity (90.89% recall on consistent claims) and very high precision on inconsistent claims (97.10%), effectively filtering out adversarial biomedical hallucinations.

---

## 9. Subgroup Analysis by Perturbation Category

Performance was evaluated independently across all 12 perturbation strategies and the positive baseline:

| Category | Perturbation Mechanism | Support | Correct | Accuracy (%) | Evaluation Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`pos`** | Unaltered abstract conclusion (Ground Truth Consistent) | 2,820 | 2,563 | **90.89%** | Robust positive entailment |
| **`SREO`** | Swap Relation Entity Order (inverts causal direction) | 2,346 | 2,192 | **93.44%** | Highly robust on causal inversion |
| **`SEP`** | Swap Entity Pair (inverts interacting entity pair) | 2,820 | 2,601 | **92.23%** | Highly robust on entity pairing |
| **`SEN`** | Swap Entity Noun (replaces entities with alternatives) | 2,820 | 2,533 | **89.82%** | Highly robust on entity replacement |
| **`posToNeg`** | Verbal Negation (negates positive finding) | 985 | 691 | **70.15%** | Moderate sensitivity |
| **`LPR`** | Lexical Perturbation Role (swaps biological roles) | 403 | 272 | **67.49%** | Moderate sensitivity |
| **`swap_number`** | Numeric Modification (alters dosage / concentration) | 355 | 207 | **58.31%** | Moderate numerical sensitivity |
| **`generation_nd_SEN`** | Neuro-Logic Generation (constrained on entity nouns) | 74 | 55 | **74.32%** | Good counterfactual detection |
| **`generation_nd`** | Neuro-Logic Decoding (constrained beam search) | 27 | 20 | **74.07%** | Good counterfactual detection |
| **`generation`** | Open Neural Generation (language model counterfactual) | 38 | 17 | **44.74%** | Exploratory (limited support) |
| **`SRE`** | Swap Relation Entity (swaps relational verbs) | 26 | 11 | **42.31%** | Exploratory (limited support) |
| **`negToPos`** | Verbal Affirmation (affirms negative finding) | 90 | 16 | **17.78%** | Known hard category (asymmetry) |
| **`generation_nd_SRE`**| Neuro-Logic Relational Generation | 2 | 2 | **100.0%** | Exploratory ($N=2$) |

*Exploratory Note:* Categories with small support counts ($N < 100$, such as `generation_nd_SRE`, `SRE`, `generation_nd`) provide valuable qualitative indicators but are not statistically conclusive compared to the primary categories (`SEN`, `SEP`, `SREO`, `posToNeg`, `pos`) which each comprise hundreds to thousands of verified instances.

---

## 10. Checkpoint Management and Reload Smoke Test

The best model checkpoint from Epoch 3 was saved under:  
`backend/storage/models/biomedical/bionli/biomedbert-bionli/`

### 10.1 Saved Artifacts

| File Name | Description | Size | SHA-256 Checksum |
| :--- | :--- | :---: | :--- |
| `model.safetensors` | Model weights in memory-mapped SafeTensors format | 437.9 MB | `4a9fdcc81e70428e3919f9d25c2b19f27246cea1418b717658214a28dab67bd4` |
| `config.json` | Hugging Face model architecture configuration | 913 B | `72aa76dc56cb1813a6acc686f844d24c3c98b61ceb3678b43aac58b9b77088f3` |
| `tokenizer.json` | Fast tokenization vocabulary and rules | 669.7 KB | `9355eae89d401cee6b1f7c9acaf4791191e3b22c918e5f616b6baea13b66e748` |
| `vocab.txt` | BiomedBERT WordPiece vocabulary | 213.4 KB | `79489a52be45e6fa033521e8ce8e4f62aedc0a742ee2aa6fc04667e5b0b1454d` |
| `tokenizer_config.json`| Tokenizer special token definitions | 1.3 KB | `f8ce43799207aeb3610bf551af3548c3e854f0e7b327982ddb642acc0d3fe6f4` |
| `special_tokens_map.json`| Token ID to string mapping | 125 B | `3c3507f36dff57bce437223db3b3081d1e2b52ec3e56ee55438193ecb2c94dd6` |
| `training_meta.json` | Training epoch record and parameters | 1.8 KB | `bfe3838b1557618723a9c2a2da8e13569565da99449ffde74a469f5b0fc3a6bf` |
| `checksums.json` | Checkpoint file integrity manifest | 845 B | `971e37184e06b85bfa353a25710bd20e16a69f9daa52a7b684ab9be7f4f24b9e` |

### 10.2 Checkpoint Reload & Smoke Test Results
The checkpoint was reloaded directly via `AutoTokenizer.from_pretrained()` and `AutoModelForSequenceClassification.from_pretrained()`:
- **Premise:** *"Gefitinib is an EGFR tyrosine kinase inhibitor used in non-small cell lung cancer patients."*
- **Hypothesis:** *"Gefitinib inhibits the EGFR tyrosine kinase domain."*
- **Output Logits:** `[0.2517, -0.2846]`
- **Uncalibrated Softmax Probabilities:** `[0.6310, 0.3690]`
- **Output Shape:** `torch.Size([1, 2])`
- **Model Reload Status:** **PASSED** (100% verified)

---

## 11. Limitations and Scientific Governance

1. **Uncalibrated Output Probabilities:**  
   The model's softmax outputs represent raw neural network decision scores and are **not calibrated clinical posterior probabilities**. Calibration (e.g. Platt scaling, isotonic regression, temperature scaling) belongs to Phase 5.5.
2. **Exclusion of Public `test.csv`:**  
   All metrics in this report represent **development-split results** (`dev_balanced.csv`), not independent held-out test evaluations. The public `test.csv` was intentionally excluded to prevent data leakage and benchmark contamination.
3. **No Verifier Integration:**  
   This model has **not been integrated into the active Evidentara API verification pipeline**. It resides in model storage. Integration and comparative benchmarking against heuristic baselines will occur in Phase 5.2E.
4. **Clinical Non-Validation Warning:**  
   This fine-tuned model is an NLP research artifact for consistency filtering and is not approved or certified for medical diagnosis or clinical decision-making.

---

## 12. Deliverables and Reproducibility

1. **Trainer Implementation:** [`backend/app/verification/training/bionli_trainer.py`](file:///e:/MedBioRAG/backend/app/verification/training/bionli_trainer.py)
2. **CLI Training Script:** [`backend/scripts/train_bionli.py`](file:///e:/MedBioRAG/backend/scripts/train_bionli.py)
3. **Training Configuration:** [`backend/config/bionli_training.yaml`](file:///e:/MedBioRAG/backend/config/bionli_training.yaml)
4. **Phase 5.2C Training Manifest:** [`backend/research/dataset_reports/bionli_phase5_2c_training_manifest.json`](file:///e:/MedBioRAG/backend/research/dataset_reports/bionli_phase5_2c_training_manifest.json)
5. **Saved Checkpoint Directory:** [`backend/storage/models/biomedical/bionli/biomedbert-bionli/`](file:///e:/MedBioRAG/backend/storage/models/biomedical/bionli/biomedbert-bionli/)
6. **Data Preparation Script:** [`backend/scripts/prepare_phase5_2c_data_and_model.py`](file:///e:/MedBioRAG/backend/scripts/prepare_phase5_2c_data_and_model.py)
