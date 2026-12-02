# Evidentara — Step 4 Medical NLI Error Analysis (`ModernBERT-MedNLI`)

**Generated:** `2026-12-01T09:46:47.747223+00:00`  
**Model:** `ygivenx/modernbert-base-mednli` (CPU, `calibrated=False`, `confidence=None`)  
**Held-Out Official MedNLI Test Status:** `NOT EVALUATED` (credentialed PhysioNet MIMIC-III/MedNLI raw JSONL files are access-restricted and absent locally).

## 1. Live Adversarial Diagnostic Suite (`N = 15` Clinical Probes)
- **Diagnostic Pass Rate:** **13 / 15** (`86.7%`)

| Probe ID | Error Mode | Expected | Actual Status | Model Label | Passed |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `med_ent_1` | `valid_entailment` | `supported` | `supported` | `entailment` | `True` |
| `med_ent_2` | `valid_entailment` | `supported` | `supported` | `entailment` | `True` |
| `med_ent_3` | `valid_entailment` | `supported` | `supported` | `entailment` | `True` |
| `med_ent_4` | `valid_entailment` | `supported` | `supported` | `entailment` | `True` |
| `med_neg_1` | `negation_error` | `contradicted` | `contradicted` | `contradiction` | `True` |
| `med_neg_2` | `negation_error` | `contradicted` | `contradicted` | `contradiction` | `True` |
| `med_neg_3` | `negation_error` | `contradicted` | `contradicted` | `contradiction` | `True` |
| `med_num_1` | `numerical_mismatch` | `contradicted` | `supported` | `entailment` | `False` |
| `med_dos_1` | `drug_dosage_mismatch` | `contradicted` | `contradicted` | `contradiction` | `True` |
| `med_ent_sub_1` | `entity_substitution` | `contradicted` | `supported` | `entailment` | `False` |
| `med_causal_1` | `unsupported_causal` | `not_supported` | `insufficient_evidence` | `neutral` | `True` |
| `med_meta_1` | `evidence_meta_gating` | `not_evaluated` | `not_evaluated` | `not_evaluated` | `True` |
| `med_meta_2` | `evidence_meta_gating` | `not_evaluated` | `not_evaluated` | `not_evaluated` | `True` |
| `med_uncited_1` | `uncited_claim_guard` | `insufficient_evidence` | `insufficient_evidence` | `insufficient_evidence` | `True` |
| `med_trunc_1` | `context_truncation` | `supported` | `supported` | `entailment` | `True` |

## 2. Engineering Fixes Implemented in Step 4
1. **Premise-Only Truncation Guard (`medical_nli_model.py`):** Switched tokenizer call from `truncation=True` to `truncation="only_first"` (with safe fallback), preventing long retrieved premises from ever truncating the atomic hypothesis claim.
2. **Abbreviation & Numbered-List Sentence Splitting (`claim_extractor.py`):** Added ``al.` (fixing multi-token `'et al.'`), clinical dosing abbreviations (`p.o.`, `i.v.`, `i.m.`, `est.`, `ca.`), numbered-list dot guards (`1.`), and markdown heading/bullet stripping so citations stay cleanly bound to atomic claims.
3. **Comma-Aware Citation Evaluation (`answer_metrics.py`):** Fixed `extract_cited_tags` so multi-source tags (`[S1, S2]`) are accurately parsed instead of producing false `0.0` precision.
