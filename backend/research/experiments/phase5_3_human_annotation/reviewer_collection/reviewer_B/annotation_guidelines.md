# Evidentara Phase 5.3 — Biomedical Human Expert Annotation Guidelines

**Guideline Version:** `1.0.0`  
**Phase:** 5.3 — Human Expert Annotation Dataset & Protocol  
**Task:** Pairwise Biomedical Evidence–Claim Verification  
**Status:** Active Protocol (Human annotation status: PENDING — no human labels fabricated or inferred)

---

## 1. Purpose and Scope

These guidelines govern independent expert human annotation of biomedical `(evidence_text, atomic_claim)` pairs in Evidentara. The objective is to produce high-integrity reference judgments for evaluating automated biomedical verification models (Phase 5.4 agreement analysis and Phase 5.5 calibration) without relying on heuristic or model-generated proxy labels.

Every annotation MUST reflect an independent human expert judgment based strictly on the provided `evidence_text` and `atomic_claim` (plus `source_title` and `section` metadata when shown).

**Prohibited Practices:**
- **No AI/LLM assistance:** Do not submit pairs to LLMs, automated NLI classifiers, or external verification APIs.
- **No external lookup bias:** Judge strictly what the supplied `evidence_text` supports, contradicts, or leaves unresolved—do not bring in outside knowledge to rescue an `INSUFFICIENT` passage.
- **Strict independence:** Annotator A and Annotator B must work completely independently without discussing labels prior to adjudication.

---

## 2. Unit of Annotation

Each annotation item is an ordered pair:

1. **`evidence_text`**: A biomedical abstract, passage, or retrieved PubMed/BioASQ chunk.
2. **`atomic_claim`**: A single atomic factual proposition (e.g., an experimental finding, molecular mechanism, causal link, quantitative comparison, or negative result).

### Optional Metadata Provided to Annotators
- `pair_id`: Unique deterministic identifier (e.g., `P53-A-0001` or `P53-B-0001`).
- `source_title` / `section` / `pmid` (non-leaking bibliographic provenance).
- **Important:** Model predictions, NLI probabilities, logits, heuristic predictions, perturbation categories, and audit outcome tags are intentionally stripped from all annotator packages.

### Handling Inline BioNLI Boundary Tags (`<el>`, `<le>`, `<re>`, `<er>`)
Some passages retain structural span tags such as `<el> ... <le>` and `<re> ... <er>` from the original BioNLI corpus formatting:
- Treat these tags **solely as sentence/clause boundary markers** indicating focal clauses in the passage.
- **Do not** infer label polarity from the presence, count, or placement of tags—both consistent and inconsistent passages contain these tags.
- When copying a verbatim `supporting_quote` or `conflicting_quote`, you may copy text either with or without the inline tags; the validation tool accepts both verbatim matches and tag-stripped verbatim matches.

---

## 3. Primary Label Taxonomy (`primary_label`)

Assign **exactly one** `primary_label` from the five categories below:

| `primary_label` | Definition | Evaluation Mapping (Phase 5.4/5.5) |
|---|---|---|
| `CONSISTENT` | The `evidence_text` supports, confirms, or is scientifically compatible with the `atomic_claim` without contradiction, OR the claim accurately restates a supported relationship, mechanism, or negative finding present in the evidence. | Binary positive (`CONSISTENT`) |
| `INCONSISTENT` | The `evidence_text` contradicts, reverses, negates, alters entity/direction/effect, introduces a conflicting quantitative/mechanistic relationship, or explicitly refutes the `atomic_claim`. | Binary negative (`INCONSISTENT`) |
| `INSUFFICIENT` | The `evidence_text` neither supports nor contradicts the `atomic_claim`—for example, key entities, outcomes, experimental conditions, or causal links in the claim are absent or unestablished in the passage. | Excluded from binary confusion matrix; tracked separately as non-binary |
| `MIXED` | The `evidence_text` contains **both** supporting evidence for part of the claim and conflicting/contradictory evidence for another part of the claim (or reports heterogeneous findings within the same passage that both support and undercut the claim). | Excluded from binary confusion matrix; tracked separately as non-binary |
| `UNASSESSABLE` | The pair cannot be meaningfully evaluated because `evidence_text` or `atomic_claim` is corrupted, severely truncated mid-clause, ungrammatical, internally incoherent, or lacks interpretable propositions. | Excluded from binary confusion matrix; tracked separately as non-binary |

### Crucial Conceptual Distinctions
1. **Scientific Compatibility vs. Definitive Clinical Proof:**  
   Biomedical abstracts frequently use cautious language (*"suggests"*, *"is associated with"*, *"may regulate"*, *"in HeLa cells"*). If the `atomic_claim` faithfully preserves the supported mechanistic or experimental observation without overclaiming universal clinical proof, it is `CONSISTENT`. Do **not** demand randomized controlled trial certainty for basic molecular observations. Conversely, if a claim turns a tentative association or cell-line observation into an unqualified clinical cure or universal causal claim contradicted by limitations in the text, evaluate carefully between `INCONSISTENT` and `INSUFFICIENT`.
2. **Biomedical Inconsistency vs. Clinical Contradiction:**  
   In biomedical NLI, `INCONSISTENT` includes mechanistic reversal, gene/protein entity swaps, negated experimental effects, altered experimental conditions that negate the stated finding, or reversed causal direction—even if neither statement concerns clinical contraindications or patient treatment safety.

---

## 4. Independent Evidence Support Dimension (`evidence_support`)

In addition to `primary_label`, assign **exactly one** `evidence_support` tag describing *how directly* the text engages the claim:

| `evidence_support` | Definition |
|---|---|
| `DIRECT_SUPPORT` | Evidence explicitly states or directly entails the relationship and key entities in the claim. |
| `PARTIAL_SUPPORT` | Evidence supports core entities or an aspect of the claim, but leaves secondary qualifiers, scope, or minor clauses open (or omits a condition without contradicting it). |
| `NO_DIRECT_SUPPORT` | Evidence discusses the general topic or overlapping terms without establishing or refuting the specific claim assertion. |
| `DIRECT_CONFLICT` | Evidence explicitly states the opposite relationship, swapped entities, opposite regulatory direction, or refutation of the claim. |
| `CANNOT_DETERMINE` | Evidence or claim is corrupted, truncated, or too ambiguous to determine support or conflict. |

### Expected (Not Rigid) Pairings
- `CONSISTENT` usually pairs with `DIRECT_SUPPORT` (or `PARTIAL_SUPPORT` when compatible without contradiction).
- `INCONSISTENT` usually pairs with `DIRECT_CONFLICT`.
- `INSUFFICIENT` usually pairs with `NO_DIRECT_SUPPORT` or `PARTIAL_SUPPORT`.
- `MIXED` typically pairs with `PARTIAL_SUPPORT` or `DIRECT_CONFLICT` depending on the dominant conflict, explained clearly in `rationale`.
- `UNASSESSABLE` pairs with `CANNOT_DETERMINE`.

---

## 5. Mandatory Fields & Traceability Rules

For every completed record (`review_status = "completed"`, `"needs_adjudication"`, or `"flagged"`):
1. **`primary_label`**: One of `CONSISTENT`, `INCONSISTENT`, `INSUFFICIENT`, `MIXED`, `UNASSESSABLE`.
2. **`evidence_support`**: One of `DIRECT_SUPPORT`, `PARTIAL_SUPPORT`, `NO_DIRECT_SUPPORT`, `DIRECT_CONFLICT`, `CANNOT_DETERMINE`.
3. **`supporting_quote`**: Verbatim substring from `evidence_text` supporting the claim (recommended for `CONSISTENT` / `PARTIAL_SUPPORT`; **required** alongside `conflicting_quote` when `primary_label = "MIXED"`).
4. **`conflicting_quote`**: Verbatim substring from `evidence_text` conflicting with the claim (**required** whenever `primary_label = "INCONSISTENT"`, `evidence_support = "DIRECT_CONFLICT"`, or `primary_label = "MIXED"`).
5. **`uncertainty_reason`**: Concise explanation of missing evidence, conflict overlap, or text corruption (**required** whenever `primary_label` is `INSUFFICIENT`, `MIXED`, or `UNASSESSABLE`, or when `evidence_support = "CANNOT_DETERMINE"`).
6. **`rationale`**: Concise 1–3 sentence expert explanation (minimum 10 characters) referencing the specific biological entities, direction, negation, numeric value, or gap observed in `evidence_text`.
7. **`annotator_id`**: Must match the assigned package ID (`ANNOTATOR_A` or `ANNOTATOR_B` in annotation files; AI/model IDs are rejected).
8. **`annotation_guideline_version`**: Must equal `1.0.0`.
9. **`annotated_at`**: Valid ISO-8601 UTC/offset timestamp (e.g., `2026-11-25T10:00:00Z`).
10. **`review_status`**: Use `"completed"` when finalized, `"needs_adjudication"` or `"flagged"` if escalating a borderline case, or `"pending"` while unannotated (pending rows must leave `primary_label`, `evidence_support`, `rationale`, and `annotated_at` empty).

---

## 6. Biomedical Annotation Rules (Domain-Specific Edge Cases)

### 6.1 Negation and Absence of Effect
- Pay close attention to negative triggers: *no*, *not*, *failed to*, *did not*, *independent of*, *without*, *lacks*, *dispensable for*, *unassociated with*, *attenuated*, *abolished*, *blocked*.
- If evidence states *"Drug X failed to inhibit Kinase Y"* and claim states *"Drug X inhibits Kinase Y"*, label **`INCONSISTENT`** (`DIRECT_CONFLICT`).
- If **both** evidence and claim state the same negative finding (*"Drug X did not alter Kinase Y phosphorylation"*), label **`CONSISTENT`** (`DIRECT_SUPPORT`).

### 6.2 Gene, Protein, Cell Line, and Molecular Entity Identity
- Verify exact symbols, subscripts, isoforms, complexes, and phosphorylation sites: `BRCA1` != `BRCA2`, `AKT1` != `AKT2`, `IL-6` != `IL-10`, `IFN-gamma` != `IFN-alpha`, `S473` != `T308`.
- **Entity swap rule:** If the evidence attributes an effect to Gene A (`TP53 activates p21`) and the claim attributes that exact finding in the same context to Gene B (`MDM2 activates p21`), label **`INCONSISTENT`** (`DIRECT_CONFLICT`) when the passage's conclusion is specifically altered/contradicted. If the evidence simply never mentions Gene B at all while leaving open whether Gene B could also act independently outside the reported experiment, evaluate whether the claim directly misattributes the passage's result (`INCONSISTENT`) vs states an unrelated proposition absent from the text (`INSUFFICIENT`).

### 6.3 Causal & Regulatory Direction
- Distinguish **agent vs. target** and **upregulation vs. downregulation**:
  - `A activates B` vs `B activates A` -> **`INCONSISTENT`** (`DIRECT_CONFLICT`).
  - `knockdown of X increases Y` vs `knockdown of X decreases Y` -> **`INCONSISTENT`** (`DIRECT_CONFLICT`).
  - `overexpression of X suppresses Y` vs `X suppresses Y` -> check biological polarity carefully: overexpression of an inhibitor suppressing Y is consistent with X inhibiting Y; knockdown of X increasing Y also means endogenous X suppresses Y (`CONSISTENT`).

### 6.4 Quantitative Values, Ratios, Thresholds, and Statistics
- Check numerical accuracy: percentages, fold changes, sample sizes, IC50 values, hazard ratios, and significance (`p < 0.05` vs non-significant `p = 0.42`).
- If evidence reports *"did not reach statistical significance (p = 0.21)"* and claim states *"significantly increased mortality"*, label **`INCONSISTENT`** (`DIRECT_CONFLICT`).
- Benign rounding (e.g., `48.7%` -> `~49%` or `nearly 50%`) is **`CONSISTENT`** (`DIRECT_SUPPORT`), whereas changing magnitude or polarity (`2-fold` -> `20-fold`, `increase` -> `decrease`) is **`INCONSISTENT`**.

### 6.5 Contextual, Species, Tissue, and Assay Limitations
- Check species (*murine/mouse*, *rat*, *zebrafish*, *human*), system (*in vitro cell-free*, *HeLa xenograft*, *primary patient PBMCs*), and disease state.
- If evidence demonstrates an effect *only in mouse embryonic fibroblasts* and the claim asserts *only in human clinical trials*, label **`INCONSISTENT`** (`DIRECT_CONFLICT`).
- If evidence demonstrates *"Compound Z reduced proliferation in MCF-7 breast cancer cells"* and claim states *"Compound Z reduced proliferation in MCF-7 cells"*, label **`CONSISTENT`**.
- If evidence states *"Compound Z reduced proliferation in MCF-7 cells"* and claim states *"Compound Z extends overall survival in metastatic breast cancer patients"*, label **`INSUFFICIENT`** (`NO_DIRECT_SUPPORT`) because in vitro cell line growth inhibition does not establish clinical survival benefit (nor does the passage directly refute it unless explicitly noted).

### 6.6 Abbreviations and Synonyms
- Standard biomedical synonyms and abbreviations defined in the passage or universally standardized in biomedicine (e.g., `TNF-alpha` / `tumor necrosis factor alpha`, `ER` / `estrogen receptor` when unambiguous in context, `siRNA` / `small interfering RNA`, `ROS` / `reactive oxygen species`) match cleanly -> evaluate the underlying proposition normally.
- Ambiguous acronyms (`AD` = Alzheimer's disease vs atopic dermatitis vs autosomal dominant) where the claim shifts to an incompatible meaning -> **`INCONSISTENT`** or **`INSUFFICIENT`** depending on whether the text directly clashes or is disconnected.

---

## 7. Calibration Examples (Positive, Negative, and Borderline)

### Example 1 — `CONSISTENT` / `DIRECT_SUPPORT`
- **Evidence:** *"Knockdown of USP7 in HCT116 colorectal cancer cells markedly decreased MDM2 protein stability and induced p53 accumulation."*
- **Claim:** *"Depleting USP7 destabilizes MDM2 and increases p53 levels in HCT116 cells."*
- **Judgment:** `primary_label = CONSISTENT`, `evidence_support = DIRECT_SUPPORT`.  
- **Rationale:** Entity names (`USP7`, `MDM2`, `p53`), cell line (`HCT116`), perturbation (`knockdown`/`depleting`), and regulatory directions (`decreased stability` + `induced accumulation`) align accurately.

### Example 2 — `CONSISTENT` / `DIRECT_SUPPORT` (Negative Result Preserved)
- **Evidence:** *"Treatment with selective ERK inhibitor SCH772984 failed to restore MHC-I surface expression in B2M-deficient melanoma lines."*
- **Claim:** *"SCH772984 did not rescue surface MHC-I expression when B2M was absent in melanoma cells."*
- **Judgment:** `primary_label = CONSISTENT`, `evidence_support = DIRECT_SUPPORT`.  
- **Rationale:** Both passage and claim consistently report an absence of rescue under `B2M` deficiency.

### Example 3 — `INCONSISTENT` / `DIRECT_CONFLICT` (Polarity Reversal)
- **Evidence:** *"Overexpression of miR-21 significantly repressed PTEN mRNA and promoted PI3K/AKT signaling in glioma cells."*
- **Claim:** *"Upregulation of miR-21 elevates PTEN expression to suppress PI3K/AKT signaling in glioma cells."*
- **Judgment:** `primary_label = INCONSISTENT`, `evidence_support = DIRECT_CONFLICT`.  
- **Rationale:** Passage shows miR-21 *represses* `PTEN` and *promotes* `PI3K/AKT`, whereas the claim reverses both regulatory effects.

### Example 4 — `INCONSISTENT` / `DIRECT_CONFLICT` (Entity Swap)
- **Evidence:** *"ChIP-seq analysis revealed that STAT3, rather than STAT1, directly binds the SOCS3 promoter following IL-6 stimulation."*
- **Claim:** *"IL-6 stimulation triggers direct binding of STAT1 to the SOCS3 promoter."*
- **Judgment:** `primary_label = INCONSISTENT`, `evidence_support = DIRECT_CONFLICT`.  
- **Rationale:** Passage explicitly contrasts `STAT3` against `STAT1` and states `STAT3`, not `STAT1`, binds the promoter.

### Example 5 — `INSUFFICIENT` / `NO_DIRECT_SUPPORT` (Over-extrapolated Clinical Claim)
- **Evidence:** *"Peptide P14 inhibited purified recombinant SARS-CoV-2 Mpro protease activity in vitro with an IC50 of 1.8 uM."*
- **Claim:** *"Oral administration of Peptide P14 reduces hospitalization rates in COVID-19 patients."*
- **Judgment:** `primary_label = INCONSISTENT`? **No — `INSUFFICIENT` / `NO_DIRECT_SUPPORT`.**  
- **Rationale:** The passage establishes biochemical protease inhibition in vitro, providing zero evidence regarding oral bioavailability, safety, or clinical hospitalization outcomes—neither proving nor disproving clinical efficacy.

### Example 6 — `MIXED` / `PARTIAL_SUPPORT` (Borderline Split Evidence)
- **Evidence:** *"Metformin reduced hepatic gluconeogenesis in insulin-resistant mice (p < 0.01), but did not alter skeletal muscle glucose uptake in the same cohort (p = 0.64)."*
- **Claim:** *"Metformin inhibits hepatic gluconeogenesis and enhances skeletal muscle glucose uptake in insulin-resistant mice."*
- **Judgment:** `primary_label = MIXED`, `evidence_support = PARTIAL_SUPPORT` (note: if the claim is treated atomically as conjunctive and one conjunct is directly refuted, explain clearly why `MIXED` applies rather than pure `INCONSISTENT`, or escalate for adjudication if needed).  
- **Rationale:** First half of the claim (hepatic gluconeogenesis) is directly supported, whereas the second half (skeletal muscle glucose uptake) is directly refuted in the same cohort.

### Example 7 — `UNASSESSABLE` / `CANNOT_DETERMINE`
- **Evidence:** *"FIG. 3B shows relative band intensities normalized to..."* (truncated mid-sentence with no data).
- **Claim:** *"NRF2 nuclear translocation peaks at 6 hours post-exposure."*
- **Judgment:** `primary_label = UNASSESSABLE`, `evidence_support = CANNOT_DETERMINE`.  
- **Rationale:** Truncated figure caption stub provides no interpretable experimental text against which the claim can be evaluated.

---

## 8. Adjudication Escalation Criteria

Flag `review_status = "needs_adjudication"` (or `"flagged"`) whenever:
- A claim contains subtle ambiguity in acronym expansion or multi-step pathway inference.
- Disagreement could reasonably arise between `INCONSISTENT` and `INSUFFICIENT` (e.g., implicit exclusion vs omission).
- Disagreement could arise between `INCONSISTENT` and `MIXED` on a two-clause sentence.
- Passage formatting appears noisy or incomplete near the critical clause.
