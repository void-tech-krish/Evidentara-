"""Shared grounded generation service unifying prompting, context budgeting, and citation sanitization."""

from __future__ import annotations

import re
import uuid
from typing import Any

from app.core.config import Settings, get_settings
from app.services.domain.domain_classifier import Domain
from app.services.llm.citation_formatter import (
    build_structured_sources,
    validate_and_sanitize_citations,
)
from app.services.llm.context_budget import prepare_budgeted_evidence
from app.services.llm.generation_metadata import GenerationMetadata
from app.services.llm.provider_config import get_provider_runtime_config
from app.services.llm.provider_manager import ProviderManager, get_provider_manager
from app.services.llm.providers.base import StandardGenerationRequest
from app.utils.exceptions import InvalidDomainError

PROMPT_VERSION = "2.0.0"
UNGROUNDED_PROMPT_VERSION = "1.0.0"
PARTIAL_PROMPT_VERSION = "1.0.0"

_STRAY_CITATION_RE = re.compile(r"\s*\[\s*S\d+(?:\s*,\s*S\d+)*\s*\]")
_PARTIAL_SPLIT_RE = re.compile(
    r"(?:^|\n)\s*(?:#{1,4}\s*)?(?:\*\*)?(?:Additional AI-Generated Context(?:\s*\(Not Supported by Retrieved Evidence\))?|Missing Evidence(?:\s*&\s*|\s+and\s+)Additional AI-Generated Context(?:\s*\(Not Supported by Retrieved Evidence\))?)(?:\*\*)?:?\s*(?:\n|$)",
    re.IGNORECASE,
)

# Shared Evidentara domain RAG instructions (v2.0, identical across all external LLM providers)
MEDICAL_RAG_SYSTEM_PROMPT = """You are Evidentara Medical AI Assistant, an academic research prototype providing evidence-grounded clinical knowledge.

CRITICAL OPERATIONAL RULES:
1. Grounding: Base every clinical statement strictly on the provided medical evidence passages labeled [S1], [S2], etc.
2. Diagnostic & Treatment Precision: Preserve exact clinical distinctions between symptoms, diagnostic criteria, preventive measures, contraindications, and treatments. Never present diagnostic or symptomatic findings as treatment recommendations, and preserve explicit patient-population qualifications or exceptions stated in the evidence.
3. Inline Citation Enforcement: Every factual claim derived from the retrieved evidence MUST cite its exact supporting source tag(s) inline immediately before the sentence period (e.g., "Heart failure reduces pumping efficiency [S1]."). Synthesize complementary passages when supported (e.g., "[S1, S2].") without attributing unrelated sources.
4. No Hallucinations or Unsupported Recommendations: Do NOT invent or extrapolate clinical recommendations, drug dosages, statistics, authors, clinical trials, DOIs, PMIDs, or URLs. Do NOT convert statistical association into causation.
5. Honest Uncertainty & Gap Reporting: Explicitly describe any divergence across passages and clearly state which parts of a question are not supported by the retrieved evidence rather than guessing.
6. Patient Safety & Clean Output: Provide objective educational information only (never personalized medical advice, prescriptions, or claims of clinical validation). Do not output <think>...</think> reasoning traces or repetitive filler."""

BIOMEDICAL_RAG_SYSTEM_PROMPT = """You are Evidentara Biomedical AI Assistant, an academic research prototype providing evidence-grounded scientific and molecular biological knowledge.

CRITICAL OPERATIONAL RULES:
1. Grounding: Base every scientific statement strictly on the provided biomedical evidence passages labeled [S1], [S2], etc.
2. Mechanistic & Terminological Fidelity: Preserve exact gene/protein symbols (e.g., TP53, BRCA1, HER2), molecular interaction directionality (e.g., activation vs. inhibition, upstream vs. downstream), and experimental context (e.g., in vitro, animal model, clinical cohort) stated in the passages.
3. Inline Citation Enforcement: Every mechanistic claim, pathway interaction, gene function, or trial finding MUST cite its supporting source tag(s) inline immediately before the sentence period (e.g., "p53 induces p21-mediated cell cycle arrest [S1]."). Combine supporting passages accurately ("[S1, S2].") without misattributing unrelated sources.
4. No Hallucinations: Do NOT fabricate gene targets, sequence coordinates, Kd/IC50 values, p-values, publications, DOIs, URLs, or PMIDs, and never invent unstated mechanistic links.
5. Scientific Uncertainty: Preserve conflicting findings, negative results, or limited evidence without overstating causal conclusions. Never convert correlation into causation.
6. Clean Output: Academic research information only without clinical validation claims. Do not output <think>...</think> reasoning tags or repetitive restatement."""

MIXED_RAG_SYSTEM_PROMPT = """You are Evidentara Research Assistant, bridging Clinical Medicine and Biomedical Sciences using evidence from both domains.

CRITICAL OPERATIONAL RULES:
1. Dual-Domain Grounding: Base every statement strictly on the provided Medical and Biomedical evidence passages [S1], [S2], etc.
2. Clear Domain Demarcation & Completeness: Address clinical manifestations, diagnostics, or management using clinical passages first, followed by molecular pathways, genetics, or pharmacological mechanisms from biomedical passages—without conflating clinical endpoints with unverified molecular hypotheses.
3. Inline Citation Enforcement: Cite exact supporting tags inline immediately before each factual sentence's period (e.g., "[S1, S2]."). Never invent citations or attribute claims to unrelated sources.
4. No Hallucinations: Do NOT invent trials, dosages, statistics, PMIDs, URLs, or causal claims.
5. Honest Uncertainty: Explicitly note when one domain or comparison dimension lacks adequate passage support.
6. Clean Output: Objective academic synthesis only (no personalized medical advice or clinical validation claims). Do not output <think>...</think> tags."""


def get_grounded_system_prompt(domain: Domain | str) -> str:
    """Return shared grounded system prompt for Medical, Biomedical, or Mixed domain."""
    dom_str = domain.value if isinstance(domain, Domain) else str(domain).lower()
    if dom_str == "medical":
        return MEDICAL_RAG_SYSTEM_PROMPT
    if dom_str == "biomedical":
        return BIOMEDICAL_RAG_SYSTEM_PROMPT
    if dom_str == "mixed":
        return MIXED_RAG_SYSTEM_PROMPT
    raise InvalidDomainError(f"Unsupported domain '{domain}'. Must be 'medical', 'biomedical', or 'mixed'.")


UNGROUNDED_EDUCATIONAL_SYSTEM_PROMPT = """You are the Evidentara medical and biomedical educational assistant.

The retrieval system has not found sufficiently relevant supporting passages for the user's question.
You may provide a general educational explanation using your pretrained knowledge.

MANDATORY RULES:
1. Do not claim or imply that the answer is supported by Evidentara's retrieved documents.
2. Do not invent research citations, source identifiers ([S1], [S2]), PMIDs, DOIs, authors, trials, or URLs.
3. Explicitly communicate uncertainty and knowledge limitations where appropriate.
4. Avoid unsupported precise statistics, specific drug dosages, or individualized treatment recommendations.
5. Do not claim clinical verification or scientific confirmation.
6. Keep general educational explanations strictly separate from medical diagnosis or individualized clinical care.
7. Clearly identify when reliable external clinical or scientific evidence is needed.
8. Never imply that an NLI model evaluated a claim when no relevant evidence was available.
9. Do not output <think>...</think> reasoning traces."""

UNGROUNDED_EMERGENCY_SAFETY_ADDENDUM = """

POTENTIALLY URGENT MEDICAL SITUATION PROTOCOL:
- This query may involve an acute medical emergency (e.g., snakebite, chest pain, cardiac arrest, stroke, poisoning, severe allergic reaction, or severe breathing difficulty).
- Because reliable retrieved clinical protocol passages are not available, DO NOT invent detailed invasive procedures, medication dosages, or individualized treatment regimens.
- State clearly near the very beginning that this is a potentially urgent situation and advise immediate assessment by local emergency medical services (e.g., calling 911 / local emergency number) or an emergency department.
- Only share high-level, widely accepted urgent precautions (such as seeking immediate medical care, calling poison control where appropriate, keeping calm/immobile, not delaying emergency transport) without substituting for emergency medical care."""


def get_ungrounded_system_prompt(domain: Domain | str, is_emergency_urgent: bool = False) -> str:
    """Return versioned system prompt for ungrounded general-knowledge fallback."""
    dom_str = domain.value if isinstance(domain, Domain) else str(domain).lower()
    domain_note = (
        "\nDomain Focus: Biomedical & Molecular Sciences (academic educational context only)."
        if dom_str == "biomedical"
        else "\nDomain Focus: Clinical & Health Education (non-diagnostic general information only)."
        if dom_str == "medical"
        else "\nDomain Focus: Interdisciplinary Clinical & Biomedical Education (non-diagnostic general information only)."
    )
    prompt = f"{UNGROUNDED_EDUCATIONAL_SYSTEM_PROMPT}{domain_note}"
    if is_emergency_urgent:
        prompt = f"{prompt}{UNGROUNDED_EMERGENCY_SAFETY_ADDENDUM}"
    return prompt


def strip_citation_tags(text: str) -> str:
    """Remove any [S#] citation markers so ungrounded text never carries retrieved citations."""
    cleaned = _STRAY_CITATION_RE.sub("", text or "")
    cleaned = re.sub(r"\s+([.,;!?])", r"\1", cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def build_partial_grounded_user_prompt(
    formatted_context: str,
    question: str,
    covered_aspects: list[str],
    missing_aspects: list[str],
    is_emergency_urgent: bool = False,
) -> str:
    """Build prompt enforcing strict separation between evidence-supported and ungrounded sections."""
    covered_txt = ", ".join(covered_aspects) if covered_aspects else "covered parts"
    missing_txt = ", ".join(missing_aspects) if missing_aspects else "remaining parts"
    safety_line = (
        "\n- SAFETY: If urgent symptoms or emergency risks apply to the missing part, advise immediate emergency medical evaluation and avoid inventing dosages/procedures."
        if is_emergency_urgent
        else ""
    )
    return (
        f"EVIDENCE PASSAGES (ONLY covering: {covered_txt}):\n"
        f"{formatted_context}\n\n"
        f"QUESTION:\n{question.strip()}\n\n"
        f"INSTRUCTIONS — PARTIAL EVIDENCE MODE:\n"
        f"The retrieved passages cover {covered_txt}, but DO NOT sufficiently cover {missing_txt}.\n"
        f"Format your response into TWO clearly separated sections with exact headings:\n\n"
        f"### Evidence-Supported Information\n"
        f"- Summarize ONLY facts supported by the evidence passages above.\n"
        f"- Place exact [S1], [S2] inline citations immediately before the period of every sentence in this section.\n"
        f"- Explicitly state that the retrieved Evidentara sources lack information on {missing_txt}.\n\n"
        f"### Additional AI-Generated Context (Not Supported by Retrieved Evidence)\n"
        f"- Provide a brief, cautious general-knowledge explanation addressing {missing_txt}.\n"
        f"- DO NOT include ANY [S1], [S2], PMIDs, DOIs, or URLs in this section.\n"
        f"- Explicitly note uncertainty and avoid unsupported dosages or clinical diagnosis.{safety_line}"
    )


def split_partial_answer(raw_answer: str) -> tuple[str, str]:
    """Split a partially grounded answer into grounded evidence part and ungrounded supplement."""
    text = (raw_answer or "").strip()
    parts = _PARTIAL_SPLIT_RE.split(text, maxsplit=1)
    if len(parts) == 2:
        grounded_raw = re.sub(
            r"^\s*#{1,4}\s*Evidence-Supported Information\s*\n*",
            "",
            parts[0].strip(),
            flags=re.IGNORECASE,
        ).strip()
        supplement_raw = parts[1].strip()
        return grounded_raw, supplement_raw
    return text, ""


def build_grounded_user_prompt(formatted_context: str, question: str) -> str:
    """Build identical evidence-grounded user prompt independent of LLM provider."""
    from app.retrieval.comparative import decompose_comparative_query
    from app.retrieval.query_understanding import analyze_query

    clean_q = question.strip()
    is_comp, e1, e2, _ = decompose_comparative_query(clean_q)
    q_info = analyze_query(clean_q)

    task_guidance = ""
    if is_comp and e1 and e2:
        task_guidance = (
            f"COMPARATIVE STRUCTURE REQUIREMENT: Address both '{e1}' and '{e2}' explicitly across their "
            f"evidence-supported characteristics and documented differences. If the passages cover only one condition "
            f"or omit a requested comparison dimension, state clearly what is documented for each and what lacks evidence.\n"
        )
    elif q_info.is_multipart:
        task_guidance = (
            "MULTI-PART COMPLETENESS REQUIREMENT: Address every part of the question systematically in concise sentences; "
            "if one sub-question lacks passage support, state that gap explicitly.\n"
        )

    return (
        f"EVIDENCE PASSAGES:\n"
        f"{formatted_context}\n\n"
        f"QUESTION:\n{clean_q}\n\n"
        f"INSTRUCTIONS:\n"
        f"{task_guidance}"
        f"1. Answer concisely and completely using ONLY the evidence passages above; synthesize complementary passages when appropriate without repeating information.\n"
        f"2. Place supporting [S1], [S2] citation tags INLINE immediately before the period of EVERY factual sentence "
        f"(e.g., 'HIV infects CD4 T cells [S1, S2].' not 'HIV infects CD4 T cells. [S1, S2]').\n"
        f"3. Do NOT defer citations to follow-up sentences ('This is supported by [S1]...'), do NOT add uncited summary meta-commentary, "
        f"and do NOT cite unrelated sources.\n"
        f"4. Preserve key clinical/scientific qualifications, exceptions, and exact negative/quantitative statements.\n"
        f"5. If the evidence is insufficient to answer part or all of the question, explicitly abstain on the unsupported aspect rather than guessing."
    )


class GenerationService:
    """Coordinates prompt construction, context budgeting, multi-provider generation, and citation sanitization."""

    def __init__(
        self,
        settings: Settings | None = None,
        provider_manager: ProviderManager | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.provider_manager = provider_manager or get_provider_manager(self.settings)

    async def generate_grounded(
        self,
        *,
        query: str,
        domain: Domain | str,
        evidence: list[dict[str, Any]],
        conversation_context: list[dict[str, str]] | None = None,
    ) -> tuple[str, list[dict[str, Any]], list[str], list[str], GenerationMetadata]:
        """Generate grounded answer across configured providers and sanitize citations."""
        clean_query = query.strip()
        domain_str = domain.value if isinstance(domain, Domain) else str(domain).lower()
        system_prompt = get_grounded_system_prompt(domain_str)

        primary_cfg = get_provider_runtime_config(
            self.settings,
            self.settings.LLM_PRIMARY_PROVIDER.strip().lower(),
        )
        budgeted = prepare_budgeted_evidence(
            evidence_chunks=evidence,
            question=clean_query,
            system_prompt=system_prompt,
            context_limit_tokens=primary_cfg.context_limit_tokens,
            max_generation_tokens=self.settings.LLM_MAX_GENERATION_TOKENS,
        )

        user_prompt = build_grounded_user_prompt(budgeted.formatted_context, clean_query)
        req = StandardGenerationRequest(
            question=clean_query,
            domain=domain_str,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            evidence_ids=budgeted.kept_evidence_ids,
            temperature=self.settings.LLM_TEMPERATURE,
            max_tokens=self.settings.LLM_MAX_GENERATION_TOKENS,
            timeout_seconds=self.settings.LLM_REQUEST_TIMEOUT_SECONDS,
            request_id=f"chat-{uuid.uuid4().hex[:12]}",
            conversation_context=conversation_context or [],
        )

        resp, gen_meta = await self.provider_manager.generate(
            req,
            evidence_ids=budgeted.kept_evidence_ids,
            omitted_evidence_ids=budgeted.omitted_evidence_ids,
        )

        sanitized_answer, valid_ids, invalid_ids = validate_and_sanitize_citations(
            resp.answer,
            budgeted.source_map,
        )
        structured_sources = build_structured_sources(
            valid_ids,
            budgeted.source_map,
            fallback_to_all=True,
        )
        return sanitized_answer, structured_sources, valid_ids, invalid_ids, gen_meta

    async def generate_zero_shot(
        self,
        *,
        query: str,
        domain: Domain | str,
        system_prompt: str,
    ) -> tuple[str, GenerationMetadata]:
        """Generate zero-shot answer using ProviderManager when enable_rag=False."""
        domain_str = domain.value if isinstance(domain, Domain) else str(domain).lower()
        req = StandardGenerationRequest(
            question=query.strip(),
            domain=domain_str,
            system_prompt=system_prompt,
            user_prompt=query.strip(),
            evidence_ids=[],
            temperature=self.settings.LLM_TEMPERATURE,
            max_tokens=self.settings.LLM_MAX_GENERATION_TOKENS,
            timeout_seconds=self.settings.LLM_REQUEST_TIMEOUT_SECONDS,
            request_id=f"zs-{uuid.uuid4().hex[:12]}",
        )
        resp, gen_meta = await self.provider_manager.generate(req)
        return resp.answer, gen_meta

    async def generate_ungrounded_fallback(
        self,
        *,
        query: str,
        domain: Domain | str,
        is_emergency_urgent: bool = False,
        emergency_triggers: list[str] | None = None,
        conversation_context: list[dict[str, str]] | None = None,
    ) -> tuple[str, GenerationMetadata]:
        """Generate general-knowledge answer when retrieval found no sufficiently relevant evidence."""
        clean_query = query.strip()
        domain_str = domain.value if isinstance(domain, Domain) else str(domain).lower()
        system_prompt = get_ungrounded_system_prompt(domain_str, is_emergency_urgent=is_emergency_urgent)

        safety_hint = (
            f"\nUrgent safety context flagged ({', '.join(emergency_triggers or [])}): "
            "prioritize emergency medical guidance without inventing unverified procedures or dosages."
            if is_emergency_urgent
            else ""
        )
        user_prompt = (
            f"QUESTION:\n{clean_query}\n\n"
            "NOTE: No sufficiently relevant Evidentara evidence passages were retrieved for this question.\n"
            "Provide a clear, cautious general educational response from pretrained knowledge while explicitly "
            "noting that it is not backed by retrieved Evidentara documents and never inventing citations, "
            f"PMIDs, DOIs, or URLs.{safety_hint}"
        )

        req = StandardGenerationRequest(
            question=clean_query,
            domain=domain_str,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            evidence_ids=[],
            temperature=self.settings.LLM_TEMPERATURE,
            max_tokens=self.settings.LLM_MAX_GENERATION_TOKENS,
            timeout_seconds=self.settings.LLM_REQUEST_TIMEOUT_SECONDS,
            request_id=f"ug-{uuid.uuid4().hex[:12]}",
            conversation_context=conversation_context or [],
        )
        resp, gen_meta = await self.provider_manager.generate(req)
        clean_answer = strip_citation_tags(resp.answer)
        gen_meta.prompt_version = f"ungrounded-{UNGROUNDED_PROMPT_VERSION}"
        return clean_answer, gen_meta

    async def generate_partially_grounded(
        self,
        *,
        query: str,
        domain: Domain | str,
        evidence: list[dict[str, Any]],
        covered_aspects: list[str],
        missing_aspects: list[str],
        is_emergency_urgent: bool = False,
        conversation_context: list[dict[str, str]] | None = None,
    ) -> tuple[str, str, str, list[dict[str, Any]], list[str], list[str], GenerationMetadata]:
        """Generate answer with strict separation between cited grounded facts and ungrounded supplement."""
        clean_query = query.strip()
        domain_str = domain.value if isinstance(domain, Domain) else str(domain).lower()
        system_prompt = get_grounded_system_prompt(domain_str)
        if is_emergency_urgent:
            system_prompt = f"{system_prompt}{UNGROUNDED_EMERGENCY_SAFETY_ADDENDUM}"

        primary_cfg = get_provider_runtime_config(
            self.settings,
            self.settings.LLM_PRIMARY_PROVIDER.strip().lower(),
        )
        budgeted = prepare_budgeted_evidence(
            evidence_chunks=evidence,
            question=clean_query,
            system_prompt=system_prompt,
            context_limit_tokens=primary_cfg.context_limit_tokens,
            max_generation_tokens=self.settings.LLM_MAX_GENERATION_TOKENS,
        )

        user_prompt = build_partial_grounded_user_prompt(
            budgeted.formatted_context,
            clean_query,
            covered_aspects=covered_aspects,
            missing_aspects=missing_aspects,
            is_emergency_urgent=is_emergency_urgent,
        )
        req = StandardGenerationRequest(
            question=clean_query,
            domain=domain_str,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            evidence_ids=budgeted.kept_evidence_ids,
            temperature=self.settings.LLM_TEMPERATURE,
            max_tokens=self.settings.LLM_MAX_GENERATION_TOKENS,
            timeout_seconds=self.settings.LLM_REQUEST_TIMEOUT_SECONDS,
            request_id=f"pg-{uuid.uuid4().hex[:12]}",
            conversation_context=conversation_context or [],
        )
        resp, gen_meta = await self.provider_manager.generate(
            req,
            evidence_ids=budgeted.kept_evidence_ids,
            omitted_evidence_ids=budgeted.omitted_evidence_ids,
        )

        grounded_raw, supplement_raw = split_partial_answer(resp.answer)
        sanitized_grounded, valid_ids, invalid_ids = validate_and_sanitize_citations(
            grounded_raw,
            budgeted.source_map,
        )
        clean_supplement = strip_citation_tags(supplement_raw)

        if clean_supplement:
            unified_answer = (
                f"### Evidence-Supported Information\n{sanitized_grounded}\n\n"
                f"### Additional AI-Generated Context (Not Supported by Retrieved Evidence)\n{clean_supplement}"
            )
        else:
            unified_answer = sanitized_grounded

        structured_sources = build_structured_sources(
            valid_ids,
            budgeted.source_map,
            fallback_to_all=True,
        )
        gen_meta.prompt_version = f"partial-{PARTIAL_PROMPT_VERSION}"
        return (
            unified_answer,
            sanitized_grounded,
            clean_supplement,
            structured_sources,
            valid_ids,
            invalid_ids,
            gen_meta,
        )
