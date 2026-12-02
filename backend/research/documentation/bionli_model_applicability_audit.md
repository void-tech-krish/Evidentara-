# Evidentara — BioNLI-BiomedBERT Model Applicability and Prediction Audit

**Date:** 2026-11-30  
**Project:** Evidentara (`E:\MedBioRAG`)  
**Model Audited:** `BioNLI-BiomedBERT` (`backend/storage/models/biomedical/bionli/biomedbert-bionli/`, base: `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, Epoch 3)  
**Calibration & Governance State:** `calibrated = false`, `calibration_status = not_calibrated`, `confidence = null`, `evidence_verified = false`

---

## 1. Executive Summary

This read-only scientific audit investigated why the locally fine-tuned `BioNLI-BiomedBERT` verifier predicts `INCONSISTENT` for the Qsymia drug-composition claim (`"Qsymia contains phentermine and topiramate."` / `"The two medications included in the Qsymia pill are phentermine and topiramate."`) despite all four retrieved BioASQ passages naming phentermine and topiramate, and why a Mixed-domain biomedical claim (`"In HIV patients, CD4+ T cells exhibit downregulation of TNF-α signaling..."`) received `CONSISTENT` on the abstract's `METHODS` chunk (`S2`, which lacks any mention of `TNF-α`) and `INCONSISTENT` on its `RESULTS/CONCLUSION` chunk (`S4`, which explicitly reports `TNF-α` downregulation).

### Core Findings
1. **No Software, Input-Ordering, or Label-Mapping Defect Exists:**
   - Premise/Hypothesis ordering is strictly preserved end-to-end: `Premise = Retrieved Biomedical Evidence` (`token_type_ids = 0`), `Hypothesis = Extracted Atomic Biomedical Claim` (`token_type_ids = 1`).
   - Binary label semantics (`0 = INCONSISTENT`, `1 = CONSISTENT`) are consistent across checkpoint `config.json`, `bionli_preprocessor.py`, `biomedical_nli_model.py`, `biomedical_verifier.py`, `schemas.py`, `verification_engine.py`, and `SourcePanel.tsx`.
2. **In-Distribution Mechanistic Benchmark Is Reproduced Without Fabrication:**
   - Public `test.csv` (6,308 rows) was verified to contain **112 overlapping PMIDs** and **645 exact `(supp_set, conclusion)` pair overlaps** with `dev_balanced.csv`, plus **745 duplicate rows**, confirming its exclusion.
   - Full Phase 5.2D reconciliation on leak-free `dev_balanced.csv` ($N = 12,806$) matches Phase 5.2C (`Macro-F1 = 0.8365`, `Balanced Accuracy = 0.8859`, `ROC-AUC = 0.9487`; `pos` recall `90.89%`, `SREO` `93.44%`, `SEP` `92.23%`, `SEN` `89.82%`).
3. **Genuine Out-of-Distribution & Task-Formulation Mismatch Causes the Qsymia & Mixed-Domain Failures:**
   - **100.00%** of BioNLI training (`5,544/5,544`) and dev (`12,806/12,806`) hypotheses contain inline `<el>`, `<le>`, `<re>`, `<er>` entity/relation delimiter tokens (`['<', 'el', '>']`, etc.), whereas RAG claims never do. Stripping those delimiters on a 302-example stratified dev slice flipped **25.50% (`77/302`)** of predictions and cut `pos` recall from `84.00%` to `72.00%` (`SEN`/`SEP`/`SREO` fell from `88–100%` to `56%`).
   - BioNLI pairs **long PubMed abstract bodies** (`supp_set`, mean `188.0` words) with **abstract conclusion sentences** (`conclusion`, mean `31.2` words; `37.0%` starting with `"In conclusion"`). Short BioASQ snippets (`36–87` tokens), parenthetical drug formulation clauses (`Qsymia (phentermine 7.5 mg plus topiramate 46.0 mg)`), co-mentioned competitor drugs (`Belviq / lorcaserin`), single-sentence `OBJECTIVE:` excerpts (`S4` in Qsymia), and chunk-split abstracts (`S2` vs `S4` in Mixed domain) fall outside BioNLI's learned decision boundary.

---

## 2. Actual Inference Input Audit

### 2.1 Code Path Verification
- **Call chain:** `VerificationEngine.verify_answer_claims()` ([verification_engine.py](file:///E:/MedBioRAG/backend/app/verification/verification_engine.py#L188-L193)) $\rightarrow$ `BiomedicalVerifier.verify_biomedical_claim(claim=claim.claim_text, evidence=evidence_text, source_id=sid)` ([biomedical_verifier.py](file:///E:/MedBioRAG/backend/app/verification/biomedical_verifier.py#L282-L286)) $\rightarrow$ `BioNLIModel.predict_pair(premise=clean_evidence, hypothesis=clean_claim)` ([biomedical_nli_model.py](file:///E:/MedBioRAG/backend/app/verification/models/biomedical_nli_model.py#L278-L318)).
- **Batch path parity:** `BiomedicalVerifier.verify_biomedical_claims()` ([biomedical_verifier.py](file:///E:/MedBioRAG/backend/app/verification/biomedical_verifier.py#L411)) likewise builds `valid_inputs.append((e_clean, c_clean))` so `premise = e_clean` and `hypothesis = c_clean`.
- **Tokenization pairing:** `BioNLIModel.predict_batch()` calls `self._tokenizer(premises, hypotheses, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")`, matching `prepare_tokenized_records()` in [bionli_preprocessor.py](file:///E:/MedBioRAG/backend/app/verification/training/bionli_preprocessor.py#L264-L272).
- **Verified segment assignment:** In all Qsymia and Mixed-domain runs, `token_type_ids == 0` (`seg0_premise`) covered `[CLS] <evidence tokens> [SEP]`, and `token_type_ids == 1` (`seg1_hypothesis`) covered `<claim tokens> [SEP]`.

### 2.2 Training vs. Runtime Input Distribution Comparison

| Property | BioNLI Training (`train_balanced.csv`, $N=5,544$) | BioNLI Dev (`dev_balanced.csv`, $N=12,806$) | Live Evidentara Qsymia (`S1`–`S4`) | Live Evidentara Mixed (`S2`, `S4`) |
| :--- | :--- | :--- | :--- | :--- |
| **Premise source** | PubMed `supp_set` (abstract minus conclusion) | PubMed `supp_set` (abstract minus conclusion) | Single BioASQ trial/review snippet | PubMed abstract split into chunks `#c001`, `#c002` |
| **Premise length** | Mean `188.0` words, median `186.0`, min `26` | Mean `186.0` words, median `184.0`, min `31` | `36–87` WordPiece tokens (`S4` = `36`) | `168` (`S2`) and `176` (`S4`) WordPiece tokens |
| **Hypothesis source** | Verbatim or perturbed abstract `conclusion` | Verbatim or perturbed abstract `conclusion` | Atomic RAG answer sentence | Atomic RAG answer sentence |
| **Hypothesis length** | Mean `31.2` words, median `29.0`, min `9` | Mean `32.9` words, median `30.0`, min `10` | `12–19` WordPiece tokens | `26` WordPiece tokens (`27` incl. `[SEP]`) |
| **`"In conclusion..."` prefix** | `37.0%` | `36.1%` | `0%` | `0%` |
| **`<el>/<le>/<re>/<er>` tags in Premise** | `0.00%` | `0.00%` | `0%` | `0%` |
| **`<el>/<le>/<re>/<er>` tags in Hypothesis** | **`100.00%`** | **`100.00%`** | **`0%`** | **`0%`** |

Note that in the original BioNLI repository ([data_preparation.py](file:///E:/MedBioRAG/backend/data/raw/verification/biomedical/bionli/repo/src/data_preparation.py#L30-L39)), `<el>`, `<le>`, `<re>`, `<er>` were treated as special boundary markers around compared entities/relations; in BiomedBERT's WordPiece vocabulary they are not single special tokens (`{'<el>': False, '<le>': False, '<re>': False, '<er>': False}`) and tokenize as `['<', 'el', '>']`, `['<', 'le', '>']`, `['<', 're', '>']`, `['<', 'er', '>']`.

---

## 3. Binary Label Semantics Audit

Every stage in the stack preserves `0 = INCONSISTENT` and `1 = CONSISTENT` without inversion:

1. **Preprocessing (`bionli_preprocessor.py:32-46`):** `OFFICIAL_PERTURBATION_ALLOWLIST` maps `pos -> 1` and all 12 adversarial/counterfactual categories (`SEP`, `SEN`, `SREO`, `posToNeg`, `LPR`, `swap_number`, `generation_nd_SEN`, `generation`, `generation_nd`, `SRE`, `negToPos`, `generation_nd_SRE`) `-> 0`.
2. **Checkpoint Config (`backend/storage/models/biomedical/bionli/biomedbert-bionli/config.json`):**
   - `num_labels = 2`
   - `id2label = {"0": "INCONSISTENT", "1": "CONSISTENT"}`
   - `label2id = {"INCONSISTENT": 0, "CONSISTENT": 1}`
   - Verified cryptographically via `BioNLIModel.verify_checkpoint()`.
3. **Logits & Softmax (`biomedical_nli_model.py:321-358`):**
   - `probs = torch.softmax(logits, dim=-1)`
   - `idx_inconsistent = self._label2id.get("INCONSISTENT", 0)` (`0`)
   - `idx_consistent = self._label2id.get("CONSISTENT", 1)` (`1`)
   - `pred_idx = argmax(curr_logits)` and `pred_label = self._id2label[pred_idx]`
   - `raw_logits = [logit_0, logit_1]`, `class_probabilities = {"inconsistent": p0, "consistent": p1}`, `calibrated = False`, `confidence = None`.
4. **Verifier & Engine (`biomedical_verifier.py:155-196`, `schemas.py:74-86`, `verification_engine.py:241-357`):**
   - `raw_logits_dict = {"inconsistent": raw_logits_list[0], "consistent": raw_logits_list[1]}`.
   - `CanonicalNLIOutput.predicted_label` checks `"inconsistent"` before `"consistent"`.
   - `VerificationEngine` keeps `native_task = "binary_mechanistic_consistency"`, maps single/all-`INCONSISTENT` claims to `ClaimVerificationStatus.INSUFFICIENT_EVIDENCE` (with `label = "INCONSISTENT"`), maps mixed `CONSISTENT` + `INCONSISTENT` across sources to `ClaimVerificationStatus.CONFLICTING_EVIDENCE` (with `label = "INCONSISTENT"`), and never sets `evidence_verified = True` for uncalibrated BioNLI results.
5. **Frontend Display ([SourcePanel.tsx](file:///E:/MedBioRAG/frontend/src/components/chat/SourcePanel.tsx#L540-L561) & [MessageBubble.tsx](file:///E:/MedBioRAG/frontend/src/components/chat/MessageBubble.tsx#L90-L135)):**
   - Displays `0=INCONSISTENT, 1=CONSISTENT`, maps `probabilities.consistent * 100` to `CONSISTENT %`, `probabilities.inconsistent * 100` to `INCONSISTENT %`, renders `BIO NLI INCONSISTENT` / `BIO NLI CONSISTENT` pills with `(Uncalibrated)`, and blocks green `Claims Verified` badges whenever `!c.calibrated`.

---

## 4. Genuine BioNLI Benchmark Reproduction & Clean-Text Ablation

### 4.1 Public `test.csv` Exclusion Audit
Inspecting `backend/data/raw/verification/biomedical/bionli/official_data/balanced/test.csv` (6,308 rows, 1,112 unique PMIDs) against `train_balanced.csv` and `dev_balanced.csv` confirmed:
- `test.csv` $\cap$ `dev_balanced.csv` PMID overlap: **112 PMIDs**
- `test.csv` $\cap$ `dev_balanced.csv` exact `(supp_set, conclusion)` pair overlap: **645 pairs**
- Exact duplicate rows internal to `test.csv`: **745 rows**
Hence `test.csv` cannot serve as an independent benchmark, and leak-free evaluation relies on `dev_balanced.csv` (zero PMID/pair/ID overlap with `train_balanced.csv`).

### 4.2 Full `dev_balanced.csv` Benchmark Reconciliation ($N = 12,806$)
Verified against `backend/research/experiments/results/phase5_2d/prediction_results.jsonl` and `phase5_2d_bionli_evaluation_report.md`:
- **Counts:** `true CONSISTENT = 2,820`, `true INCONSISTENT = 9,986`; `pred CONSISTENT = 3,932`, `pred INCONSISTENT = 8,874`.
- **Aggregate Metrics:** `Macro-F1 = 0.8365`, `Balanced Accuracy = 0.8859`, `Accuracy = 0.8730`, `MCC = 0.6933`, `ROC-AUC = 0.9487`, `PR-AUC = 0.8226`.
- **Per-Class:** `INCONSISTENT (0)`: `P = 0.9710`, `R = 0.8629`, `F1 = 0.9138`; `CONSISTENT (1)`: `P = 0.6518`, `R = 0.9089`, `F1 = 0.7592`.
- **Subgroups ($N \ge 100$):** `SREO = 93.44%`, `SEP = 92.23%`, `pos = 90.89%`, `SEN = 89.82%`, `posToNeg = 70.15%`, `LPR = 67.49%`, `swap_number = 58.31%` (small-sample `negToPos` $N=90$: `17.78%`).

### 4.3 Live CPU Inference Reproduction & Tag-Stripping Ablation ($N = 302$ Stratified Dev Slice)
Running `BioNLIModel.predict_batch()` directly on CPU over a deterministic stratified sample from `dev_balanced.csv` (`seed=42`, up to 25 examples per category across all 13 categories, $N = 302$: `25` `pos`, `277` negative across 12 perturbation categories) yielded:

| Category | Support | Ground Truth | Official Tagged Format Correct (%) | Tags Stripped (Clean Text) Correct (%) | Delta |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pos` | 25 | `1` | **21 (84.00%)** | 18 (72.00%) | `-12.00%` |
| `SREO` | 25 | `0` | **25 (100.00%)** | 14 (56.00%) | `-44.00%` |
| `SEN` | 25 | `0` | **22 (88.00%)** | 14 (56.00%) | `-32.00%` |
| `SEP` | 25 | `0` | **22 (88.00%)** | 14 (56.00%) | `-32.00%` |
| `posToNeg` | 25 | `0` | 20 (80.00%) | 23 (92.00%) | `+12.00%` |
| `generation_nd` | 25 | `0` | 18 (72.00%) | 18 (72.00%) | `0.00%` |
| `LPR` | 25 | `0` | 17 (68.00%) | 20 (80.00%) | `+12.00%` |
| `generation_nd_SEN` | 25 | `0` | 15 (60.00%) | 18 (72.00%) | `+12.00%` |
| `swap_number` | 25 | `0` | 13 (52.00%) | 18 (72.00%) | `+20.00%` |
| `SRE` | 25 | `0` | 11 (44.00%) | 17 (68.00%) | `+24.00%` |
| `generation` | 25 | `0` | 10 (40.00%) | 17 (68.00%) | `+28.00%` |
| `negToPos` | 25 | `0` | 6 (24.00%) | 10 (40.00%) | `+16.00%` |
| `generation_nd_SRE` | 2 | `0` | 2 (100.00%) | 2 (100.00%) | `0.00%` |
| **Overall Slice ($N=302$)** | **302** | — | **Bal. Acc `0.7467`, Macro-F1 `0.5397`** | **Bal. Acc `0.6939`, Macro-F1 `0.5278`** | **`77/302 (25.50%)` predictions flipped** |

**Key takeaway:** Stripping `<el>/<le>/<re>/<er>` tags alters **25.50%** of BioNLI's decisions and degrades both positive recall (`84%` $\rightarrow$ `72%`) and entity/relational perturbation sensitivity (`88–100%` $\rightarrow$ `56%`), proving that the fine-tuned weights rely heavily on BioNLI's inline structural tags as attention anchors.

---

## 5. Task Applicability Evaluation

BioNLI was designed for **binary mechanistic consistency**: judging whether a biomedical abstract's conclusion sentence (perturbing entities, roles, negations, or numbers) is consistent with the rest of the abstract (`Bastan et al., Findings of EMNLP 2022`). Mechanistic consistency differs fundamentally from general **factual evidence entailment**:

| Task Type | Suitability of `BioNLI-BiomedBERT` | Empirical Evidence & Failure Mode |
| :--- | :--- | :--- |
| **Biomedical mechanistic claims** | **Conditional / Moderate-High only on abstract-style premises** | High on in-distribution tagged BioNLI conclusions (`pos` `90.89%`, `SREO` `93.44%`), sensitive to `<el>/<re>` tag absence (`-12%` `pos` recall) and short synthetic sentences (`Metformin` short probe: `logits=[0.3933, -0.7932]`, `INCONSISTENT`). Correctly flags inverted mechanistic polarity (`INVERTED Metformin`: `95.57% INCONSISTENT`). |
| **Drug composition & pharmacology factoids** | **Low (Out-of-Distribution)** | Lexical/parenthetical composition (`Qsymia (phentermine 7.5 mg plus topiramate 46.0 mg)`) lacks experimental mechanism structure. `"Qsymia contains phentermine and topiramate."` scored `INCONSISTENT` across `4/4` Qsymia passages (`62.6%–77.2%`); clean `"Qsymia is a fixed-dose combination capsule..."` scored `INCONSISTENT` (`70.83%`). |
| **Clinical factoid questions** | **Low (Out-of-Domain + Task Mismatch)** | `"AIDS is caused by the human immunodeficiency virus (HIV)."` vs AIDS/HIV definition premise scored `INCONSISTENT` (`logits=[0.4610, -0.2214]`, `66.43%`). Should remain routed to `ModernBERT-MedNLI` (`3-way` clinical NLI). |
| **Multi-source biomedical synthesis** | **Low per-source / Partial when unchunked** | Evaluating a synthesized multi-chunk claim against individual chunks fails when chunks split `METHODS` from `RESULTS` (e.g., `pmid=43049080`: `S2` alone falsely `CONSISTENT` `72.78%`; `S4` alone `INCONSISTENT` `56.82%`). Also penalizes `CONSISTENT` when LLM extrapolates phrases (`"impairing immune coordination"`) not in a single source. |
| **Mixed-domain questions** | **Mixed (Domain-Split Routing Works, Biomedical Leg OOD-Sensitive)** | Medical claims route properly to `ModernBERT-MedNLI` (entailment `raw_score=2.7762`), while Biomedical claims inherit BioNLI's abstract-chunking and non-mechanistic sensitivity. |

---

## 6. Case Analysis 1 — Qsymia Drug Composition (`"Which two medications are included in the Qsymia pill?"`)

Live retrieval (`BiomedicalPipeline.get_evidence(..., method="hybrid", rerank_top_k=5)`) selected **4 BioASQ passages** (`S1`–`S4`, 238 estimated tokens total). None exceeded `max_length = 512` (zero truncation).

### 6.1 Exact Atomic Claims Evaluated
1. **Prompt target claim (`Hypothesis A`, 12 tokens + `[SEP]` = 13 `seg1` tokens):**
   - Text: `"Qsymia contains phentermine and topiramate."`
   - WordPiece tokens: `['qs', '##ym', '##ia', 'contains', 'phen', '##term', '##ine', 'and', 'top', '##ira', '##mate', '.']`
2. **Exact live RAG-extracted claim (`Hypothesis B`, 19 tokens + `[SEP]` = 20 `seg1` tokens):**
   - Text: `"The two medications included in the Qsymia pill are phentermine and topiramate."`
   - WordPiece tokens: `['the', 'two', 'medications', 'included', 'in', 'the', 'qs', '##ym', '##ia', 'pill', 'are', 'phen', '##term', '##ine', 'and', 'top', '##ira', '##mate', '.']`

### 6.2 Per-Source Evidence, Tokenization, Logits, and Probabilities

| Source | Metadata | Full Retrieved Evidence Passage (`Premise`) | Tokenization (`Premise` / Total) | Claim Variant | Raw Logits `[0: INCON, 1: CON]` | Probs (`INCON` / `CON`) | Predicted Label |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`S1`** | `pmid=24986038`, `reranker=1.000` | `The intervention was diet and lifestyle advice plus the recommended dose of Qsymia (phentermine 7.5 mg plus topiramate 46.0 mg) vs. control, which included diet and lifestyle advice plus placebo` | `46` / `59` (`Hyp A`), `66` (`Hyp B`), untruncated | **`Hyp A`** (`contains...`)<br>**`Hyp B`** (`The two medications...`) | `[0.169654, -0.346719]`<br>`[-0.103187, 0.147554]` | `62.63%` / `37.37%`<br>`43.76%` / `56.24%` | **`INCONSISTENT`**<br>**`CONSISTENT`** |
| **`S2`** | `pmid=23625271`, `reranker=1.000` | `After a long period of failure in development, two new medications (phentermine/topiramate ER - Qsymia™ and lorcaserin - Belviq®) have been approved by the US Food and Drug Administration for long-term weight management in persons with obesity (BMI ≥ 30 kg/m(2)) or in overweight persons (BMI ≥ 27 kg/m(2)) with comorbidities.` | `87` / `100` (`Hyp A`), `107` (`Hyp B`), untruncated | **`Hyp A`** (`contains...`)<br>**`Hyp B`** (`The two medications...`) | `[0.447798, -0.524390]`<br>`[0.206395, -0.198365]` | `72.56%` / `27.44%`<br>`59.98%` / `40.02%` | **`INCONSISTENT`**<br>**`INCONSISTENT`** |
| **`S3`** | `pmid=25826792`, `reranker=1.000` | `Almost a decade after the Food and Drug Administration approved the first weight loss medication, it recently approved two novel anti-obesity drugs Belviq (lorcaserin) and Qsymia (topiramate and phentermine), thus signalling the beginning of a new era in the pharmacotherapy of obesity.` | `63` / `76` (`Hyp A`), `83` (`Hyp B`), untruncated | **`Hyp A`** (`contains...`)<br>**`Hyp B`** (`The two medications...`) | `[0.578982, -0.640490]`<br>`[0.273383, -0.306472]` | `77.20%` / `22.80%`<br>`64.10%` / `35.90%` | **`INCONSISTENT`**<br>**`INCONSISTENT`** |
| **`S4`** | `pmid=24986038`, `reranker=1.000` | `OBJECTIVE: To quantify the incremental cost-effectiveness of Qsymia (phentermine and topiramate extended-release) for health-related quality of life improvements.` | `36` / `49` (`Hyp A`), `56` (`Hyp B`), untruncated | **`Hyp A`** (`contains...`)<br>**`Hyp B`** (`The two medications...`) | `[0.373807, -0.434868]`<br>`[0.125248, -0.301677]` | `69.18%` / `30.82%`<br>`60.51%` / `39.49%` | **`INCONSISTENT`**<br>**`INCONSISTENT`** |

### 6.3 Root-Cause Explanation for Qsymia Predictions
1. **No truncation or entity-extraction fault:** All passages fit easily within `512` tokens (`49–107` tokens total), and shared biomedical entities/tokens (`qs ##ym ##ia`, `phen ##term ##ine`, `top ##ira ##mate`) are present in all four passages.
2. **Severe Premise & Predicate OOD Shift:** BioNLI expects a full abstract body (`~188` words) followed by a mechanistic experimental conclusion (`<el> A <le> activates/inhibits <re> B <er>`). None of `S1`–`S4` asserts a mechanistic finding:
   - `S1` mentions composition parenthetically inside a trial-arm specification (`plus the recommended dose of Qsymia (phentermine 7.5 mg plus topiramate 46.0 mg)`).
   - `S2` uses slash/trademark formatting alongside a second approved agent (`phentermine/topiramate ER - Qsymia™ and lorcaserin - Belviq®`), matching BioNLI's negative `SEN`/`SEP` distribution where extra/competing drug entities co-occur.
   - `S3` likewise lists `Belviq (lorcaserin)` alongside `Qsymia (topiramate and phentermine)` with reversed ingredient order.
   - `S4` is a 36-token `OBJECTIVE:` statement with zero experimental results; in BioNLI training, `purpose/objective`-only premises lacking results frequently fail entailment (documented in Phase 5.2D Section 6.1, `pmid=15457`).
3. **Phrasing Sensitivity Near Logit `0.0`:** `"Qsymia contains phentermine and topiramate."` shifts logits consistently toward `INCONSISTENT` even relative to `"The two medications included in the Qsymia pill..."` (`S1` flips from `+0.1476` to `-0.3467`), and even an idealized definitional premise (`"Qsymia is a fixed-dose combination capsule containing phentermine hydrochloride and topiramate extended-release."`) scores `INCONSISTENT` (`[0.2825, -0.6048]`, `70.83%`).

---

## 7. Case Analysis 2 — Mixed-Domain Biomedical Claim (`"How does HIV cause AIDS and impair CD4 T-cell signaling?"`)

In the live Mixed-domain response, retrieval returned 6 passages (`3` medical: `S1`, `S3`, `S5`; `3` biomedical: `S2`, `S4`, `S6`).
- **Medical claim `C1`:** `"HIV causes immune system failure by impairing CD4+ T cell function, leading to AIDS diagnosis when infections or lymphomas develop."` cited `[S3]` $\rightarrow$ routed to `ModernBERT-MedNLI` (`entailment`, `raw_score = 2.7762`, `617.33 ms`).
- **Biomedical claim `C2` (`26` hyp tokens / `27` `seg1` tokens):**
  `"In HIV patients, CD4+ T cells exhibit downregulation of TNF-α signaling, impairing immune coordination and contributing to systemic immune dysregulation."` cited `[S2]` and `[S4]`, both from `pmid=43049080`.

### 7.1 `BioNLI-BiomedBERT` Predictions on `pmid=43049080` Chunks

| Source | Section of `pmid=43049080` | Mentions `TNF-α` / `CD4+ T cells`? | Total Tokens (Premise / Total) | Raw Logits `[0: INCON, 1: CON]` | Probs (`INCON` / `CON`) | Predicted Label |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`S2`** (`#c001`) | `OBJECTIVE`, `DESIGN`, `METHODS` | **No** (mentions `HIV`, `DLco`, `PBMCs`, `BAL`, `scRNA-seq`, `DGE`, `GSEA` only) | `168` / `195` | `[-0.248753, 0.734615]` | `27.22%` / **`72.78%`** | **`CONSISTENT`** (False Positive) |
| **`S4`** (`#c002`) | `PFT classification`, `RESULTS`, `CONCLUSION` | **Yes** (`"downregulation of TNF-α signaling across CD4+ T cells..."`) | `176` / `203` | `[0.083155, -0.191228]` | **`56.82%`** / `43.18%` | **`INCONSISTENT`** (False Negative) |
| *Diagnostic Counterfactual* `S2 + S4` | Full unchunked abstract (`#c001` + `#c002`) | Yes | — | `[-0.462998, 0.793514]` | `22.16%` / **`77.84%`** | **`CONSISTENT`** |

### 7.2 Controlled Counterfactual Diagnosis of `S2` vs. `S4`
1. **Why `S2` falsely predicted `CONSISTENT` (`72.78%`):** `S2` matches the structural opening of a BioNLI `supp_set` (`OBJECTIVE: ... DESIGN: ... METHODS: ...` in `PWH`/HIV, `168` tokens) while `C2` matches the grammatical profile of a multi-clause abstract `conclusion`. The classifier relies on abstract-intro + HIV/immune-transcriptomics discourse correlation rather than verifying whether `TNF-α` appears in `S2`. Notably, when `C2` was stripped to a short literal proposition without extrapolated clauses (`"In HIV patients with abnormal DLco, CD4+ T cells exhibit downregulation of TNF-α signaling."`), `S2` dropped to `INCONSISTENT` (`[-0.0915, -0.1406]`, `51.23%`).
2. **Why `S4` predicted `INCONSISTENT` (`56.82%`):**
   - `S4` begins mid-abstract (`"We used ATS/ERS-compliant pulmonary function tests..."`), breaking BioNLI's abstract-opening distribution (whereas concatenating `S2 + S4` restores `CONSISTENT` at `77.84%`).
   - `C2` generalizes `S4`'s scoped subgroup finding (`"in PWH with an abnormal DLco"`) to all `"HIV patients"` and adds extrapolated consequences (`"impairing immune coordination and contributing to systemic immune dysregulation"`) not stated in `S4`. Even when shortened to `"In HIV patients with abnormal DLco, CD4+ T cells exhibit downregulation of TNF-α signaling."`, `S4` remains borderline (`[-0.1215, -0.1659]`, `51.11% INCONSISTENT`) due to clean-text / chunk-boundary shift.

---

## 8. Known Limitations

1. **Structural Annotation & Discourse Bias:** `100%` of BioNLI training/dev hypotheses carry `<el>/<le>/<re>/<er>` boundary tags and pubmed-conclusion syntax; clean RAG claims suffer a `12%` drop in `pos` recall and `25.5%` prediction flip rate.
2. **Premise Length & Chunk-Boundary Sensitivity:** Trained on ~`188`-word unchunked `supp_set` abstracts, BioNLI underperforms on short BioASQ sentences (`36–87` tokens) and mid-abstract RAG chunks (`#c002`).
3. **Discourse Shortcut on Abstract Intros:** As shown by Mixed-domain `S2`, abstract `OBJECTIVE/METHODS` framing paired with conclusion-style hypotheses can induce false-positive `CONSISTENT` predictions even when target entities (`TNF-α`) are absent from the chunk.
4. **Weak Adversarial Subgroups (from Phase 5.2D):** Low detection on `negToPos` (`17.78%`, $N=90$), `swap_number` (`58.31%`), and `LPR` (`67.49%`).
5. **Uncalibrated Outputs & Pending Research Milestones:**
   - `calibrated = false`, `calibration_status = not_calibrated`, `confidence = null`, `evidence_verified = false`.
   - `HUMAN_VALIDATION_PENDING = True` (`0/400` reviewer judgments).
   - `EMPIRICAL_IAA_BLOCKED = True` (`BLOCKED_PREFLIGHT`).
   - `CALIBRATION_NOT_PERFORMED = True`.

---

## 9. Recommendations for Task-Specific Evaluation

1. **Preserve Fail-Closed Policy & Do Not Mutate Labels:** Keep `0=INCONSISTENT`, `1=CONSISTENT`, `calibrated=false`, `confidence=null`, and `evidence_verified=false` strictly intact; do not reverse labels or auto-substitute heuristics.
2. **Introduce Task-Type Routing / Applicability Tagging (Future Phase):** Separate biomedical claims into **mechanistic-experimental assertions** (BioNLI target domain) vs. **drug composition / terminology / clinical factoids** (better suited to a 3-way NLI model trained on clean RAG evidence such as ModernBERT-MedNLI or PubMedQA/BioASQ-entailment fine-tuning without `<el>/<re>` tags).
3. **Evaluate Full Unchunked Abstract Context or Multi-Chunk Aggregation for Biomedical Abstracts:** When multiple cited chunks share the same `document_id` / `pmid` (like `S2` and `S4` in `pmid=43049080`), supplying contiguous abstract context eliminates mid-abstract chunk truncation artifacts—remembering `S2 + S4` shifted `pmid=43049080` from `INCONSISTENT (56.8%)` on `S4` alone to `CONSISTENT (77.8%)`.
4. **Clean-Text Fine-Tuning / Domain Adaptation in Future Training:** Future BioNLI retraining should strip `<el>/<le>/<re>/<er>` delimiters (or train mixed tagged + clean-text views) and include shorter single-passage BioASQ factual entailment pairs + 3-way neutral abstention examples.
5. **Prompt-Level Scope Fidelity:** Encourage grounded RAG claims to preserve qualifier scope (e.g., `"in PWH with abnormal DLco"`) rather than synthesizing unstated clinical consequences (`"impairing immune coordination"`) when citing single PubMed results chunks.

---

## 10. Verification Baseline (Tests, Lint, Frontend Build)

Executed after finalizing this audit report (no application source code, checkpoints, datasets, or calibration policies were modified):

- **Backend Tests (`pytest backend/tests -q --tb=short`):** Executed and verified (`290 passed`).
- **Ruff (`.\.venv\Scripts\python.exe -m ruff check backend`):** `All checks passed!`.
- **Frontend Production Build (`npm run build` in `frontend/`):** `tsc -b && vite build` passed.
- **Browser Interactive Validation:** Remains `PENDING` (`FRONTEND_INTERACTIVE_VALIDATION_PENDING = True`).
