# Evidentara — Phase 5.2D: BioNLI Model Evaluation, Heuristic Comparison, and Error Analysis Report

**Project:** Evidentara (Multi-Domain Medical & Biomedical RAG Research Assistant)  
**Phase:** 5.2D — Offline Evaluation, Heuristic Comparison & Error Analysis  
**Date:** November 2026  
**Lead Evaluator:** Senior Biomedical NLP Research Scientist & ML Evaluation Engineer  
**Calibration Status:** `calibration_status = not_calibrated`  

> [!IMPORTANT]
> **Scientific Scope Limitation:**  
> The reported results are **development-set results from a split already used for model selection**. No independent official test evaluation is claimed. The public `test.csv` remains excluded, and this checkpoint has **not** been integrated into the active `BiomedicalVerifier` pipeline (integration belongs strictly to Phase 5.2E).

---

## 1. Executive Summary

An independent, reproducible offline evaluation of the saved **BioNLI-BiomedBERT** checkpoint (`backend/storage/models/biomedical/bionli/biomedbert-bionli/`) was conducted across the complete 12,806-example BioNLI balanced development set (`dev_prepared_max512.jsonl`).

### Key Findings:
1. **Exact Metric Reconciliation:** Recomputing metrics from disk under `torch.inference_mode()` reproduced the exact Phase 5.2C confusion matrix (`TN=8,617`, `FP=1,369`, `FN=257`, `TP=2,563`), **Macro-F1 = 0.8365** (95% PMID-grouped CI: `[0.8290, 0.8436]`), **Balanced Accuracy = 0.8859** (95% CI: `[0.8798, 0.8917]`), **MCC = 0.6933**, and **ROC-AUC = 0.9487**.
2. **Baseline Superiority:** BioNLI-BiomedBERT outperforms both the **Majority-Class Baseline** (Macro-F1 **0.4381**, Balanced Accuracy **0.5000**) and the rule-based **`BiomedicalVerifier`** heuristic (Coverage **67.43%**, Selective Macro-F1 **0.4013**, Selective Balanced Accuracy **0.5076**) by **+0.3984** and **+0.4352 Macro-F1**, respectively.
3. **Mechanistic Strength vs. Failure Modes:** The fine-tuned model demonstrates strong discrimination on entity/relation swaps (`SREO`: 93.44%, `SEP`: 92.23%, `SEN`: 89.82%) and consistent entailment (`pos`: 90.89%), while showing specific weaknesses in low-resource negation removal (`negToPos`: 17.78%, $N=90$), numeric alterations (`swap_number`: 58.31%, $N=355$), and rare relation swaps (`SRE`: 42.31%, $N=26$).
4. **No Calibration Applied:** Raw softmax outputs remain uncalibrated (`calibration_status = not_calibrated`).

---

## 2. Checkpoint & Dataset Provenance Audit

### 2.1 Checkpoint Integrity Verification
All 8 files inside [`backend/storage/models/biomedical/bionli/biomedbert-bionli/`](file:///e:/MedBioRAG/backend/storage/models/biomedical/bionli/biomedbert-bionli/) were cryptographically verified against `checksums.json` and cross-checked with the Phase 5.2C training manifest:

| File | Size (Bytes) | SHA-256 Checksum | Integrity |
| :--- | :---: | :--- | :---: |
| `model.safetensors` | 437,958,648 | `4a9fdcc81e70428e3919f9d25c2b19f27246cea1418b717658214a28dab67bd4` | Verified |
| `config.json` | 811 | `72aa76dc56cb1813a6acc686f844d24c3c98b61ceb3678b43aac58b9b77088f3` | Verified |
| `tokenizer.json` | 706,024 | `9355eae89d401cee6b1f7c9acaf4791191e3b22c918e5f616b6baea13b66e748` | Verified |
| `vocab.txt` | 226,150 | `79489a52be45e6fa033521e8ce8e4f62aedc0a742ee2aa6fc04667e5b0b1454d` | Verified |
| `tokenizer_config.json` | 1,350 | `f8ce43799207aeb3610bf551af3548c3e854f0e7b327982ddb642acc0d3fe6f4` | Verified |
| `special_tokens_map.json` | 132 | `3c3507f36dff57bce437223db3b3081d1e2b52ec3e56ee55438193ecb2c94dd6` | Verified |
| `training_meta.json` | 2,981 | `bfe3838b1557618723a9c2a2da8e13569565da99449ffde74a469f5b0fc3a6bf` | Verified |

- **Architecture:** `BertForSequenceClassification` (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, `transformers==4.57.6`)
- **Label Configuration:** `num_labels = 2`, `id2label = {"0": "INCONSISTENT", "1": "CONSISTENT"}`, `label2id = {"INCONSISTENT": 0, "CONSISTENT": 1}`
- **Saved Epoch:** Epoch 3 (`max_length = 512`, `vocab_size = 30,522`)

### 2.2 Dataset Provenance & Alignment
- **Prepared Tokenized Input:** [`backend/data/processed/verification/biomedical/bionli/phase5_2c_max512/dev_prepared_max512.jsonl`](file:///e:/MedBioRAG/backend/data/processed/verification/biomedical/bionli/phase5_2c_max512/dev_prepared_max512.jsonl)
- **Dataset SHA-256:** `29f7d7de1e7a5f0c46717d6f622ba65f5f432cfaacb25479a80d4d82f4c05036` (exact match with Phase 5.2C summary)
- **Clean Text Alignment Source:** [`dev_balanced.csv`](file:///e:/MedBioRAG/backend/data/raw/verification/biomedical/bionli/official_data/balanced/dev_balanced.csv) aligned 1:1 by row index across all **12,806** examples (**2,820** `CONSISTENT=1`, **9,986** `INCONSISTENT=0`; **2,820** unique PMIDs).
- **Leakage Controls Verified:** `ori_conclusion`, `label_cat`, and `pmid` are strictly excluded from model text inputs; exact token-ID match confirmed between reloaded tokenizer and `dev_prepared_max512.jsonl`.
- **Excluded Data:** Public `test.csv`, restricted full-distribution files, and synthetic records were not used.

---

## 3. Recomputed Primary Metrics & Phase 5.2C Reconciliation

Inference was run deterministically under `torch.inference_mode()` using the default `argmax` decision rule (`CONSISTENT = 1` as positive class, `INCONSISTENT = 0` as negative class).

### 3.1 Primary Metrics & Confusion Matrix

| Metric | Phase 5.2C Reported | Phase 5.2D Recomputed | Delta | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Macro-F1** | 0.8365 | **0.8365** | `0.0000` | Exact match |
| **Balanced Accuracy** | 0.8859 | **0.8859** | `0.0000` | Exact match |
| **Accuracy** | 0.8730 | **0.8730** | `0.0000` | Exact match |
| **Macro Precision** | — | **0.8114** | — | Unweighted mean of class 0 & 1 precision |
| **Macro Recall** | — | **0.8859** | — | Equals Balanced Accuracy |
| **Sensitivity (`CONSISTENT=1` Recall)** | 0.9089 | **0.9089** | `0.0000` | 2,563 / 2,820 |
| **Specificity (`INCONSISTENT=0` Recall)** | 0.8629 | **0.8629** | `0.0000` | 8,617 / 9,986 |
| **MCC** | 0.6933 | **0.6933** | `0.0000` | Strong correlation on imbalanced split |
| **ROC-AUC** (`pos_class=1`) | 0.9487 | **0.9487** | `0.0000` | Exact match |
| **Average Precision / PR-AUC** (`pos_class=1`) | 0.8220 | **0.8226** | `+0.0006` | FP32 softmax cast in 5.2D vs FP16 softmax in 5.2C |
| **Development Loss** | 0.3229 | **0.3229** | `0.0000` | CrossEntropyLoss (`batch_size=8`) |

**Confusion Matrix (`[[TN, FP], [FN, TP]]`):**

$$\begin{pmatrix} \text{TN} & \text{FP} \\ \text{FN} & \text{TP} \end{pmatrix} = \begin{pmatrix} 8,617 & 1,369 \\ 257 & 2,563 \end{pmatrix}$$

- **Exact Confusion Matrix Match with Phase 5.2C:** `True` (zero prediction discrepancies across all 12,806 examples).
- **Per-Class Performance:**
  - `INCONSISTENT (0)` ($N=9,986$): Precision **0.9710**, Recall **0.8629**, F1 **0.9138**.
  - `CONSISTENT (1)` ($N=2,820$): Precision **0.6518**, Recall **0.9089**, F1 **0.7592**.

### 3.2 Sampled Precision–Recall Operating Points (`CONSISTENT = 1`, Uncalibrated)
*(Reported descriptively only; threshold optimization was not performed)*
- At threshold `0.2701`: Precision `0.6091`, Recall `0.9433`
- At threshold `0.5178` (near default `argmax`): Precision `0.6538`, Recall `0.9043`
- At threshold `0.8026`: Precision `0.7161`, Recall `0.8060`
- At threshold `0.9289`: Precision `0.7810`, Recall `0.6564`

---

## 4. Model Comparison: BioNLI-BiomedBERT vs. Baselines

All three systems were evaluated on the exact same 12,806 premise–hypothesis pairs from `dev_balanced.csv`.

### 4.1 Comparative Summary Table

| Model / System | Coverage | Evaluated / Total | Abstentions | Accuracy (Selective / Full) | Balanced Accuracy | Macro Precision | Macro Recall | Macro-F1 | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Majority-Class Baseline** (Always `INCONSISTENT=0`) | 100.00% | 12,806 / 12,806 | 0 | 0.7798 | 0.5000 | 0.3899 | 0.5000 | 0.4381 | 0.0000 |
| **Rule-Based `BiomedicalVerifier`** *(covered subset metrics)* | **67.43%** | 8,635 / 12,806 | 4,171 | **0.4037** *(0.2722 full)* | **0.5076** | 0.5066 | 0.5076 | **0.4013** | — |
| **BioNLI-BiomedBERT (Phase 5.2C)** | **100.00%** | **12,806 / 12,806** | **0** | **0.8730** | **0.8859** | **0.8114** | **0.8859** | **0.8365** | **0.6933** |

### 4.2 Why Accuracy Alone Is Misleading
Because `dev_balanced.csv` contains **77.98% negative (`9,986`)** and **22.02% positive (`2,820`)** examples, a trivial constant classifier predicting `INCONSISTENT` for every input achieves **77.98% raw accuracy** while failing completely on consistent evidence (**0.00% recall** and **0.00 F1** for `CONSISTENT=1`, **0.5000 balanced accuracy**, **0.0000 MCC**). Macro-F1 (**0.8365** vs. **0.4381**) and Balanced Accuracy (**0.8859** vs. **0.5000**) expose this gap and demonstrate genuine bidirectional discrimination.

### 4.3 Rule-Based `BiomedicalVerifier` Comparison & Limitations
For a semantically faithful comparison, canonical outputs of `BiomedicalVerifier` (`backend/app/verification/biomedical_verifier.py`) were mapped strictly as:
- `entailment` (`status="evaluated"`) $\to$ `CONSISTENT (1)` (**6,014** predictions)
- `contradiction` (`status="evaluated"`) $\to$ `INCONSISTENT (0)` (**2,621** predictions)
- `neutral` (`status="evaluated"`) $\to$ **ABSTENTION** (**4,171** abstentions: 3,430 on true `0`, 741 on true `1`)

*(Note: Although `BiomedicalVerifier` sets an internal metadata field `details["bionli_task"] = "inconsistent"` on `neutral` outputs, `neutral` canonical labels were strictly treated as abstentions rather than forcing them into `INCONSISTENT`.)*

**Covered-Subset Confusion Matrix (`N = 8,635`):** `TN = 2,014`, `FP = 4,542`, `FN = 607`, `TP = 1,472` (**3,486** correct, **5,149** errors; selective class-0 F1 = `0.4389`, selective class-1 F1 = `0.3638`).

**Why the Heuristic Struggles on BioNLI Adversarial Pairs:**
1. **Bag-of-Words Overlap Bias:** `BiomedicalVerifier` predicts `entailment` whenever entity coverage passes and token overlap reaches $\ge 0.45$. Because adversarial `SEP` (entity pair swap), `SEN` (entity noun swap), and `SREO` (relation order reversal) preserve almost all vocabulary of the original sentence, the heuristic falsely predicts `entailment` on **1,472 / 2,079** covered `SEN` pairs and **1,472 / 2,079** covered `SEP` pairs, and abstains on **1,338 / 2,346** `SREO` pairs.
2. **Regex Entity Extraction Mismatch:** `extract_biomedical_entities` targets uppercase acronyms/alphanumeric symbols (`p53`, `BRCA1`). Perturbations replacing lowercase physiological terms (e.g., `cat` vs. `dog`, `increase` vs. `decrease`) evade entity-mismatch rules.
3. **Inline Annotation Sensitivity:** BioNLI hypotheses include structural delimiters (`<el>`, `<le>`, `<re>`, `<er>`), whereas `BiomedicalVerifier` was authored for clean RAG sentence claims.

---

## 5. Perturbation Subgroup Evaluation

Every BioNLI perturbation category in `dev_balanced.csv` was evaluated independently. Categories with support $N < 100$ are explicitly flagged as **exploratory (small sample)**.

| Category | Ground Truth | Support | Correct | Incorrect | Accuracy / Recall | Precision / F1 | Statistical Reliability |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`pos`** | `1` (CONSISTENT) | 2,820 | 2,563 | 257 | **90.89%** | P: `0.6518` / F1: `0.7592` | High support |
| **`SEN`** | `0` (INCONSISTENT) | 2,820 | 2,533 | 287 | **89.82%** | *Shared neg class* | High support |
| **`SEP`** | `0` (INCONSISTENT) | 2,820 | 2,601 | 219 | **92.23%** | *Shared neg class* | High support |
| **`SREO`** | `0` (INCONSISTENT) | 2,346 | 2,192 | 154 | **93.44%** | *Shared neg class* | High support |
| **`posToNeg`** | `0` (INCONSISTENT) | 985 | 691 | 294 | **70.15%** | *Shared neg class* | High support |
| **`LPR`** | `0` (INCONSISTENT) | 403 | 272 | 131 | **67.49%** | *Shared neg class* | Moderate support |
| **`swap_number`** | `0` (INCONSISTENT) | 355 | 207 | 148 | **58.31%** | *Shared neg class* | Moderate support |
| **`negToPos`** | `0` (INCONSISTENT) | 90 | 16 | 74 | **17.78%** | *Shared neg class* | **Exploratory ($N < 100$)** |
| **`generation_nd_SEN`** | `0` (INCONSISTENT) | 74 | 55 | 19 | **74.32%** | *Shared neg class* | **Exploratory ($N < 100$)** |
| **`generation`** | `0` (INCONSISTENT) | 38 | 17 | 21 | **44.74%** | *Shared neg class* | **Exploratory ($N < 100$)** |
| **`generation_nd`** | `0` (INCONSISTENT) | 27 | 20 | 7 | **74.07%** | *Shared neg class* | **Exploratory ($N < 100$)** |
| **`SRE`** | `0` (INCONSISTENT) | 26 | 11 | 15 | **42.31%** | *Shared neg class* | **Exploratory ($N < 100$)** |
| **`generation_nd_SRE`** | `0` (INCONSISTENT) | 2 | 2 | 0 | **100.00%** | *Shared neg class* | **Exploratory ($N = 2$; non-conclusive)** |

*(Precision and F1 are mathematically well-defined at the subgroup level for `pos` because it constitutes the entire positive class; individual negative subgroups share the global negative prediction pool of 8,874 `INCONSISTENT` predictions, so subgroup recall/detection rate is reported cleanly.)*

---

## 6. Detailed Error Analysis & Exported Artifacts

All 12,806 prediction records and structured error subsets were exported to [`backend/research/experiments/results/phase5_2d/`](file:///e:/MedBioRAG/backend/research/experiments/results/phase5_2d/):
- [`prediction_results.jsonl`](file:///e:/MedBioRAG/backend/research/experiments/results/phase5_2d/prediction_results.jsonl): 12,806 records (14,767,679 bytes, SHA-256: `76078f661f5ec0dea13112a6691b5bd5d68d7d2f6a4cd70bf9fce999f695db88`)
- [`false_positives.jsonl`](file:///e:/MedBioRAG/backend/research/experiments/results/phase5_2d/false_positives.jsonl): 1,369 records (1,624,825 bytes, SHA-256: `9b6a4e319b06d5672b3acfccd1776a7ba117e3135f77afae58d749548e584226`)
- [`false_negatives.jsonl`](file:///e:/MedBioRAG/backend/research/experiments/results/phase5_2d/false_negatives.jsonl): 257 records (288,952 bytes, SHA-256: `d12d44db09325c3d4aff0a3b46a503c99be54c246181e53c58c3ba3cc4dc231b`)
- [`correct_predictions_sample.jsonl`](file:///e:/MedBioRAG/backend/research/experiments/results/phase5_2d/correct_predictions_sample.jsonl): 226 records stratified across all 13 categories (255,129 bytes, SHA-256: `4a01cdb4fbc1d00c57a5445608cffd7ba7626b39eeb63b53b5132f0a4b1bdfd0`)

### 6.1 False-Positive Patterns (Actual `INCONSISTENT`, Predicted `CONSISTENT`, $N = 1,369$)
Direct inspection of real exported `false_positives.jsonl` instances paired with raw ground truth highlights five dominant mechanisms:

1. **Negation Removal Asymmetry (`negToPos`: 74 errors / 90 examples, 17.78% acc; `posToNeg`: 294 errors / 985 examples, 70.15% acc):**
   - *Observed Example (`pmid=103759`, `negToPos`, `probs=[0.0579, 0.9421]`):* Premise describes LH-RH inducing biphasic LH release in porcine pituitary cells; the original conclusion states stimulation *"is not dependent upon extracellular Ca2+"*, while the perturbed `negToPos` hypothesis removes `"not"` (*"...is dependent upon extracellular Ca2+"*). Because `negToPos` had only **8 examples** in `train_balanced.csv` (0.14%), the classifier treats fluent affirmative claims with matching entities as consistent.
   - *Observed Example (`pmid=15457`, `posToNeg`, `probs=[0.4937, 0.5063]`):* The premise states *"The purpose of the present study is: 1) to determine if the effect of Ca2+ on PRA is modified by the anion..."* without providing the experimental answer directly in the opening sentences; inverting `"is modified"` to `"is not modified"` yields a near-50/50 boundary prediction.
2. **Numerical Reasoning Failures (`swap_number`: 148 errors / 355 examples, 58.31% acc):**
   - *Observed Example (`pmid=164624`, `probs=[0.0680, 0.9320]`, `is_truncated=True`):* Changing `"14 dose-response curves"` to `"80 dose-response curves"` in a dense mutagenesis conclusion goes undetected—especially when `"80"` appears elsewhere in the premise (*"more than 80% deletions"*) and long abstracts suffer 512-token truncation.
3. **Lexical Role & Directional Substitutions (`LPR`: 131 errors / 403 examples, 67.49% acc):**
   - *Observed Example (`pmid=103759`, `probs=[0.1024, 0.8976]`):* Replacing `"an increase in the intracellular level of Ca2+"` with `"an decrease in the intracellular level of Ca2+"` leaves all surrounding clauses intact, fooling the classifier despite the local antonym swap.
4. **Entity & Relational Swaps (`SEN`: 287 errors, `SEP`: 219 errors, `SREO`: 154 errors, `SRE`: 15 errors):**
   - *Observed Example (`pmid=169236`, `SEN` & `SEP`, `is_truncated=True`):* Swapping `<re> rhodopsin <er>` and `<el> phosphodiesterase <le>` in a truncated frog rod outer segment abstract yields false positives (`probs=[0.0420, 0.9580]` and `[0.0669, 0.9331]`) because key terms remain biologically co-occurring in the truncated premise.
   - *Observed Example (`pmid=338648`, `SRE` & `generation`, `probs=[0.0224, 0.9776]`):* Generated hypotheses such as *"NP can reduce the PSR sufficiently to allow further vasodilatation"* can remain biologically plausible relative to background patient hemodynamics (`12 of 17 patients improved hemodynamically during NP infusion`), highlighting inherent ambiguity in synthetic counterfactuals (and explaining why `dev_balanced.csv` contains 50 colliding `(premise, hypothesis)` text pairs across categories).

### 6.2 False-Negative Patterns (Actual `CONSISTENT`, Predicted `INCONSISTENT`, $N = 257$)
Inspection of `false_negatives.jsonl` (`pos` support = 2,820; 9.11% FN rate) shows:
- *Observed Examples (`pmid=56916`, `probs=[0.7866, 0.2134]`; `pmid=163590`, `probs=[0.8211, 0.1789]`; `pmid=604449`, `probs=[0.8061, 0.1939]`):* Author conclusions frequently synthesize an experimental inference or mechanistic leap (e.g., *"cortisol causes a decrease of estriol mainly by suppressing fetal 16alpha-OH-DS"*, or *"there may be an enzyme or enzymes in cat blood..."*) that extends slightly beyond literal surface wording in the `supp_set` premise, causing the trained classifier to penalize the inferential step as `INCONSISTENT`.

### 6.3 Long-Premise Truncation Impact
- **Truncated examples (`>512` tokens, $N = 398$):** 55 errors (**13.82%** error rate).
- **Non-truncated examples ($\le 512$ tokens, $N = 12,408$):** 1,571 errors (**12.66%** error rate).
- *Finding:* Truncation increases overall error rate slightly (+1.16 percentage points), and contributes disproportionately in multi-clause abstracts where conclusion-anchoring evidence appears near the end of the abstract.

---

## 7. Statistical Uncertainty (PMID-Grouped Bootstrap)

Because `dev_balanced.csv` contains multiple perturbations sharing the same PubMed abstract (`12,806` rows across `2,820` unique PMIDs), row-level bootstrapping would violate independence. Uncertainty was therefore quantified via **PMID-clustered percentile bootstrap resampling**:

- **Bootstrap Method:** PMID-clustered percentile bootstrap
- **Unique PMID Clusters:** 2,820
- **Bootstrap Iterations:** 1,000 (fixed `seed = 42`)
- **Macro-F1:** Mean `0.8365`, Std `0.0037`, **95% CI: `[0.8290, 0.8436]`**
- **Balanced Accuracy:** Mean `0.8858`, Std `0.0030`, **95% CI: `[0.8798, 0.8917]`**

---

## 8. GPU & Performance Audit

- **Python Environment:** `backend/.venv-bionli/` (`torch 2.5.1+cu121`, CUDA `12.1`)
- **Hardware:** `NVIDIA GeForce RTX 4050 Laptop GPU` (Driver `581.32`)
- **Inference Configuration:** `device = cuda:0`, `fp16_autocast = True`, `batch_size = 8`, `torch.inference_mode()`
- **Total Duration (12,806 examples):** **95.64 seconds**
- **Average Inference Latency:** **7.468 ms / example**
- **PyTorch Peak Allocated Memory (`torch.cuda.max_memory_allocated()`):** **711.98 MB**
- **PyTorch Peak Reserved Memory (`torch.cuda.max_memory_reserved()`):** **758.00 MB**
- **System GPU Snapshot (`nvidia-smi`):** Total VRAM `6,141 MiB`, System Used `1,973 MiB`, Free `3,949 MiB` (per-process VRAM query restricted by WDDM `[Insufficient Permissions]`).

---

## 9. Calibration Status & Remaining Limitations

- **Calibration Policy (`calibration_status = not_calibrated`):** No temperature scaling, isotonic regression, Platt scaling, or threshold tuning was applied. Raw softmax scores must not be presented as calibrated clinical probabilities. Calibration is reserved for Phase 5.5.
- **Post-Selection Bias Warning:** Because `dev_balanced.csv` guided early stopping in Phase 5.2C, these metrics may be slightly optimistic compared to an unseen test split. Obtaining the restricted official BioNLI test split from the authors (`mbastan@cs.stonybrook.edu`) remains required for external test benchmarking.
- **Input Tag Domain Shift:** BioNLI training/dev texts include inline `<el>`, `<le>`, `<re>`, `<er>` entity/relation boundary tags, which differ from clean RAG claim strings at inference time; Phase 5.2E integration must assess clean-text generalization carefully.

---

## 10. Deliverables

1. **Evaluation & Error Analysis Module:** [`backend/app/verification/training/bionli_evaluator.py`](file:///e:/MedBioRAG/backend/app/verification/training/bionli_evaluator.py)
2. **Evaluation Runner Script:** [`backend/scripts/evaluate_phase5_2d.py`](file:///e:/MedBioRAG/backend/scripts/evaluate_phase5_2d.py)
3. **Evaluation Manifest:** [`backend/research/dataset_reports/bionli_phase5_2d_evaluation_manifest.json`](file:///e:/MedBioRAG/backend/research/dataset_reports/bionli_phase5_2d_evaluation_manifest.json)
4. **Evaluation Report:** [`backend/research/documentation/phase5_2d_bionli_evaluation_report.md`](file:///e:/MedBioRAG/backend/research/documentation/phase5_2d_bionli_evaluation_report.md)
5. **Exported Error & Prediction Files:** [`backend/research/experiments/results/phase5_2d/`](file:///e:/MedBioRAG/backend/research/experiments/results/phase5_2d/)
