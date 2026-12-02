# Evidentara — Final Accuracy Improvement Report (Steps 0–6)

**Generated:** `2026-12-01T10:37:12.536888+00:00`  
**Checkpoints Modified:** None (`ModernBERT-MedNLI` and `BioNLI-BiomedBERT` preserved)  
**Calibration Status:** `CALIBRATION_NOT_READY` (`calibrated=False`, `confidence=None`, `0/400` human annotations)

## Step 6F Comparison Table (Baseline vs Improved)

| Metric | Baseline | Improved | Delta / Change | Sample Counts | Honest Limitations |
| :--- | :---: | :---: | :---: | :--- | :--- |
| Medical Recall@10 (Exhaustive Multi-Doc Qrels) | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED | 22,661 v1 / 27,859 v2 chunks; 0 exhaustive multi-doc qrels | MedQuAD has no exhaustive multi-document relevance labels across all corpus chunks. |
| Medical Known-Item Origin Recall@10 (Benchmark v1) | 0.9722 | 0.9722 | 0.0 | N=36 disjoint unseen questions | Origin-document lookup only (not exhaustive multi-doc qrels); gain comes from Step 1 colliding-ID recovery. |
| Biomedical Recall@10 (Independent PubMed-Only) | 0.0 | 0.0 | 0.0 | N=8 BioASQ queries; 0 / 116 GT PMIDs in local 495-abstract PubMed sample | Zero GT PMID overlap with local PubMed-NCBI sample; external corpus expansion blocked by scope. |
| Biomedical Recall@10 (BioASQ Full Corpus w/ Snippets) | 0.5866 | 0.601 | 0.0144 | N=8 BioASQ queries (v1 Hybrid k=60 vs v2 Hybrid k=60 + MedCPT ret=20) | Self-referential full corpus includes 93 BioASQ snippet chunks. |
| Comparative Both-Entities Coverage (Held-Out + Step 2) | 6/6 (Bench), 10/12 (Step2) | 6/6 (Bench), 12/12 (Step2) | +100% coverage & 0 stubs across both sets | N=6 held-out clinical comparative + N=12 Step 2 dev comparative | Measured on top-5 retrieved evidence coverage & stub absence, not human answer grading. |
| Answer Correctness (End-to-End Clinical Human Eval) | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED | 0 / 400 pending Reviewer A/B clinical annotations | No qualified physician/biomedical domain annotations received yet. |
| Citation Precision (Comma-Aware Parser, Cohere / OpenRouter) | 0.75 | Cohere 0.75; OpenRouter 1.0 (Pooled 0.875) | +0.125 pooled | N=4 diagnostic probes per provider (8 succeeded prompt_v2 calls) | Small diagnostic probe set; 4/6 providers unavailable (Gemini 429, Groq 404, Z.ai 429, NVIDIA 410). |
| Unsupported Claim Rate (Lower Is Better) | 0.0833 | Cohere 0.1357; OpenRouter 0.05 (Pooled 0.0929) | Cohere +0.0524; OpenRouter 0.05 | N=4 diagnostic probes per provider (factual claims only, evidence_meta excluded) | Uncalibrated NLI support/unsupported counts; Gemini/Groq/Z.ai/NVIDIA could not run. |
| Medical Macro-F1 (Held-Out PhysioNet MedNLI) | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED | 0 held-out PhysioNet rows locally (13/15 diagnostic unit probes pass) | Credentialed PhysioNet MedNLI mli_test_v1.jsonl is absent locally. |
| Biomedical Macro-F1 (Disjoint Held-Out BioNLI Test) | Majority=0.4434; Heuristic=0.5076 (Dev=0.8365) | 0.813 | +0.3054 vs Heuristic | N=4,918 rows across 1,000 strictly train/dev-disjoint PMIDs (3,918 INCONSISTENT / 1,000 CONSISTENT) | Held-out dataset has 112 dev-overlapping PMIDs removed from official balanced test.csv; calibrated=False. |

## Corpus & Index Improvements (`v1_baseline` -> `v2_clean`)
- Medical documents cleaned: `16,407` -> `15788` kept (`619` quarantined stubs/duplicates/echoes; `4,091` colliding IDs repaired).
- Medical chunks: `22,661` -> `27859` (`2246` GARD/Orphanet boilerplate chunks removed; `0` orphan parent IDs).
- Biomedical documents cleaned: `588` -> `582` (`6` quarantined, `1302` clean chunks, `0` orphans).

## Disjoint Held-Out Retrieval (`medical_benchmark_v1`, N=36 known-item + N=6 comparative)
- Known-item Recall@10: `0.9722` (95% CI `[0.9167, 1.0]`) -> `0.9722` (95% CI `[0.9167, 1.0]`).
- Known-item MRR: `0.9375` -> `0.919` (`nDCG@10`: `0.9462` -> `0.9323`).
- Comparative both-entities covered (`N=6` unseen): `6/6` (`1` stubs) -> `6/6` (`0` stubs).

## Disjoint Held-Out BioNLI Verification (`bionli_heldout_disjoint_test_v1`, N=4,918, 1,000 unseen PMIDs)
- **Majority-Class Baseline (`INCONSISTENT`):** Accuracy `0.7967`, Balanced Acc `0.5`, Macro-F1 `0.4434`, MCC `0.0`.
- **Rule-Based Heuristic (`BiomedicalVerifier`):** Accuracy `0.6289`, Balanced Acc `0.5161`, Macro-F1 `0.5076`, MCC `0.0283`.
- **BioNLI-BiomedBERT (CPU):** Accuracy `0.8591` (95% CI `[0.8488, 0.8695]`), Balanced Acc `0.8713` (`[0.8611, 0.8818]`), Macro-F1 `0.813` (`[0.8011, 0.825]`), MCC `0.6521`, ROC-AUC `0.9433`.
