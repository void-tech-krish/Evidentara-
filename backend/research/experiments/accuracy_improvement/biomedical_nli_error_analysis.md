# Evidentara — Step 4 Biomedical NLI Error Analysis (`BioNLI-BiomedBERT`)

**Generated:** `2026-12-01T09:46:47.747223+00:00`  
**Model:** `BioNLI-BiomedBERT` (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, Epoch 3, CPU, `calibrated=False`)  
**Dataset Scope:** BioNLI `dev_balanced.csv` (`N = 12,806` — checkpoint-selection split, not independent held-out test).

## 1. Error & Truncation Breakdown (`N = 12,806`)
- **Non-Truncated Examples (`<= 512` tokens):** `12408` (`1571` errors, error rate **`0.1266`**)
- **Truncated Examples (`> 512` tokens):** `398` (`55` errors, error rate **`0.1382`**)

### Per-Subgroup Error & Accuracy Distribution
| Perturbation Subgroup | Support | Correct | Accuracy | False Positives (True 0 -> 1) | False Negatives (True 1 -> 0) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `SEP` | 2820 | 2601 | 0.9223 | 219 | 0 |
| `pos` | 2820 | 2563 | 0.9089 | 0 | 257 |
| `SEN` | 2820 | 2533 | 0.8982 | 287 | 0 |
| `SREO` | 2346 | 2192 | 0.9344 | 154 | 0 |
| `posToNeg` | 985 | 691 | 0.7015 | 294 | 0 |
| `LPR` | 403 | 272 | 0.6749 | 131 | 0 |
| `swap_number` | 355 | 207 | 0.5831 | 148 | 0 |
| `negToPos` | 90 | 16 | 0.1778 | 74 | 0 |
| `generation_nd_SEN` | 74 | 55 | 0.7432 | 19 | 0 |
| `generation` | 38 | 17 | 0.4474 | 21 | 0 |
| `generation_nd` | 27 | 20 | 0.7407 | 7 | 0 |
| `SRE` | 26 | 11 | 0.4231 | 15 | 0 |
| `generation_nd_SRE` | 2 | 2 | 1.0000 | 0 | 0 |

## 2. Live BioNLI + Phase 5.2F Applicability Diagnostic Probes (`N = 9`)
- **Diagnostic Pass Rate:** **6 / 9** (`66.7%`)

| Probe ID | Error Mode | Expected | Actual Status | Applicability Category | Passed |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `bio_cons_1` | `mechanistic_consistent` | `supported` | `insufficient_evidence` | `molecular_interaction` | `False` |
| `bio_cons_2` | `mechanistic_consistent` | `supported` | `insufficient_evidence` | `molecular_interaction` | `False` |
| `bio_rev_1` | `mechanistic_reversal` | `inconsistent` | `insufficient_evidence` | `molecular_interaction` | `True` |
| `bio_rev_2` | `mechanistic_reversal` | `inconsistent` | `insufficient_evidence` | `molecular_interaction` | `True` |
| `bio_neg_1` | `negation_error` | `inconsistent` | `insufficient_evidence` | `mechanistic_consistency` | `True` |
| `bio_ent_1` | `entity_substitution` | `not_supported_or_inadequate` | `insufficient_evidence` | `mechanistic_consistency` | `True` |
| `bio_ood_comp` | `ood_drug_composition` | `not_evaluated` | `not_evaluated` | `drug_composition` | `True` |
| `bio_ood_fact` | `ood_biomedical_factoid` | `not_evaluated` | `not_evaluated` | `biomedical_factoid` | `True` |
| `bio_inadeq_1` | `context_truncation_guard` | `not_evaluated` | `insufficient_evidence` | `molecular_interaction` | `False` |

## 3. Root Causes & Guardrails
- **Low-Resource Negation Removal (`negToPos`, 17.78% acc, N=90) & Numeric Swaps (`swap_number`, 58.31% acc, N=355):** Reflects BioNLI training distribution scarcity rather than threshold bugs. Checkpoints remain untouched; `BioNLIModel.predict_batch` now enforces `truncation="only_first"` to protect claim integrity.
- **Out-of-Scope Biomedical Inputs (`drug_composition`, `biomedical_factoid`, `clinical_outcome`, `multi_passage_synthesis`):** Strictly routed to `NOT_EVALUATED` by Phase 5.2F applicability & context adequacy gates rather than forcing non-mechanistic claims through `BioNLI-BiomedBERT`.
