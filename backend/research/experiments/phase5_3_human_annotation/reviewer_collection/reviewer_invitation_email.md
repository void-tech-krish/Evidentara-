# Evidentara Phase 5.3 — Biomedical Reviewer Invitation Email Template

**Note:** *This is an invitation draft template for real human experts. No invitations have been sent and no reviewer acceptance is claimed.*

---

**Subject:** Invitation to Participate as an Independent Biomedical Expert Reviewer — Evidentara Claim Verification Study

Dear `[Dr. / Candidate Name]`,

We invite you to participate as one of two independent qualified biomedical reviewers for **Evidentara**, an academic research study evaluating claim-level scientific consistency between biomedical research claims and retrieved PubMed/BioASQ literature passages.

### 1. Research Purpose
Biomedical Retrieval-Augmented Generation (RAG) systems must accurately distinguish whether a generated scientific claim is directly supported, contradicted, or unsupported by source abstracts. To build a trustworthy human reference benchmark for evaluating automated biomedical verification models, we are collecting independent expert annotations across a curated sample of biomedical evidence–claim pairs.

### 2. Annotation Task & Scope
- **Volume:** `200` `(evidence_text, atomic_claim)` pairs drawn from biomedical literature.
- **Task:** For each pair, read the supplied passage carefully, read the atomic claim, and assign:
  - A **primary compatibility label** (`CONSISTENT`, `INCONSISTENT`, `INSUFFICIENT`, `MIXED`, or `UNASSESSABLE`),
  - A **direct evidence support category** (`DIRECT_SUPPORT`, `PARTIAL_SUPPORT`, `NO_DIRECT_SUPPORT`, `DIRECT_CONFLICT`, or `CANNOT_DETERMINE`),
  - A concise scientific rationale and verbatim supporting/conflicting quote(s) copied from the supplied passage.
- **Estimated Commitment:** Approximately `[X–Y hours]` total, completed at your pace within `[Agreed Timeline, e.g., 10 business days]`.

### 3. Strict Independence, Blinding & Anti-AI Policy
To preserve scientific validity:
- Annotations must represent your **sole independent human judgment** based strictly on the supplied passage.
- **Do not** discuss pairs or compare decisions with the other study reviewer during collection.
- **Do not** use ChatGPT, LLMs, external AI assistants, or automated NLI/verification tools on study items.

### 4. Confidentiality, Conflict of Interest & Deliverables
Before receiving the annotation package (`reviewer_[A|B]/`), please confirm:
1. Your relevant biomedical academic background and literature-evaluation experience,
2. Any potential conflict of interest (or absence thereof),
3. Confidentiality acknowledgment regarding the shared evaluation dataset.

Upon completion, you will return:
1. Your completed annotation sheet (`annotator_[A|B]_template.csv` or `.jsonl`), keeping all columns and `pair_id`s intact,
2. Your signed `DECLARATION_OF_INDEPENDENCE.md` confirming independent human authorship.

Thank you for considering contributing your biomedical expertise to this benchmark. Please reply with your availability and brief qualification summary so we can confirm onboarding.

Sincerely,  
`[Study Coordinator Name / Title]`  
`[Institution / Evidentara Research Team]`  
`[Contact Email]`
