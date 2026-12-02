# Evidentara — Step 3 Answer Generation Quality & Controlled Provider Comparison

**Generated:** `2026-12-01T09:44:08.425417+00:00`  
**Prompt Version:** `2.0.0`  
**Evidence Corpus:** Identical `v2_clean` retrieved sources (`[S1]..[S5]`) across all prompts and providers.  
**Verification Disclaimer:** Local NLI support rates (`ModernBERT-MedNLI` / `BioNLI-BiomedBERT`) remain uncalibrated (`calibrated=False`); agreement across API providers is NOT treated as ground truth.

## 1. Prompt v1 vs Prompt v2 Controlled Ablation (Active Configured Live Providers)
| Provider | Version | Cases OK | Mean Cit. Prec. | Mean Cit. Comp. | Unsupp. Rate | Uncalib. NLI Support | Dim. Comp. | Trap Abstain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cohere` | `prompt_v1` | 4/4 | 0.75 | 0.9167 | 0.0833 | 0.7833 | 0.8333 | `True` |
| `cohere` | `prompt_v2` | 4/4 | 0.75 | 0.8643 | 0.1357 | 0.6857 | 1.0 | `True` |
| `openrouter` | `prompt_v1` | 4/4 | 0.75 | 1.0 | 0.0 | 0.775 | 0.8333 | `True` |
| `openrouter` | `prompt_v2` | 4/4 | 0.75 | 0.95 | 0.05 | 0.6 | 0.8333 | `True` |

## 2. Controlled Multi-Provider Comparison (Prompt v2.0, Identical Inputs)
| Provider | Model | Calls OK | Cit. Prec. | Cit. Comp. | Unsupp. Rate | Uncalib. NLI Support | Dim. Comp. | Trap Abstain | Mean Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemini` | `gemini-2.5-flash` | 0/4 | None | None | None | None | None | `None` | None |
| `groq` | `llama-3.3-70b-versatile` | 0/4 | None | None | None | None | None | `None` | None |
| `openrouter` | `meta-llama/llama-3.3-70b-instruct` | 4/4 | 0.75 | 0.95 | 0.05 | 0.6 | 0.8333 | `True` | 2614.025 |
| `zai` | `glm-4.7` | 0/4 | None | None | None | None | None | `None` | None |
| `cohere` | `command-a-03-2025` | 4/4 | 0.75 | 0.8643 | 0.1357 | 0.6857 | 1.0 | `True` | 3491.35 |
| `nvidia` | `meta/llama-3.3-70b-instruct` | 0/4 | None | None | None | None | None | `None` | None |

### Errors / Rate-Limit Observations (Reported Without Suppression)
- `gemini` (`comp_clinical_hf_ca`): gemini quota/billing exhausted (HTTP 429): You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. 
* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 20, model: gemini-2.5-flash, description: Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.
Please retry in 22h16m0.880875257s.
- `gemini` (`multipart_clinical_htn`): gemini quota/billing exhausted (HTTP 429): You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. 
* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 20, model: gemini-2.5-flash, description: Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.
Please retry in 22h16m0.579041676s.
- `gemini` (`bio_mech_tp53`): gemini quota/billing exhausted (HTTP 429): You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. 
* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 20, model: gemini-2.5-flash, description: Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.
Please retry in 22h16m0.101549085s.
- `gemini` (`abstention_trap_zyx`): gemini quota/billing exhausted (HTTP 429): You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. 
* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 20, model: gemini-2.5-flash, description: Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.
Please retry in 22h15m59.877851354s.
- `groq` (`comp_clinical_hf_ca`): groq rejected request (HTTP 404): The model `llama-3.3-70b-versatile` does not exist or you do not have access to it.
- `groq` (`multipart_clinical_htn`): groq rejected request (HTTP 404): The model `llama-3.3-70b-versatile` does not exist or you do not have access to it.
- `groq` (`bio_mech_tp53`): groq rejected request (HTTP 404): The model `llama-3.3-70b-versatile` does not exist or you do not have access to it.
- `groq` (`abstention_trap_zyx`): groq rejected request (HTTP 404): The model `llama-3.3-70b-versatile` does not exist or you do not have access to it.
- `zai` (`comp_clinical_hf_ca`): zai quota/billing exhausted (HTTP 429): Insufficient balance or no resource package. Please recharge.
- `zai` (`multipart_clinical_htn`): zai quota/billing exhausted (HTTP 429): Insufficient balance or no resource package. Please recharge.
- `zai` (`bio_mech_tp53`): zai quota/billing exhausted (HTTP 429): Insufficient balance or no resource package. Please recharge.
- `zai` (`abstention_trap_zyx`): zai quota/billing exhausted (HTTP 429): Insufficient balance or no resource package. Please recharge.
- `nvidia` (`comp_clinical_hf_ca`): nvidia returned unexpected HTTP 410: The model 'meta/llama-3.3-70b-instruct' has reached its end of life on 2026-08-26T09:00:00Z and is no longer available.
- `nvidia` (`multipart_clinical_htn`): nvidia returned unexpected HTTP 410: The model 'meta/llama-3.3-70b-instruct' has reached its end of life on 2026-08-26T09:00:00Z and is no longer available.
- `nvidia` (`bio_mech_tp53`): nvidia returned unexpected HTTP 410: The model 'meta/llama-3.3-70b-instruct' has reached its end of life on 2026-08-26T09:00:00Z and is no longer available.
- `nvidia` (`abstention_trap_zyx`): nvidia returned unexpected HTTP 410: The model 'meta/llama-3.3-70b-instruct' has reached its end of life on 2026-08-26T09:00:00Z and is no longer available.
