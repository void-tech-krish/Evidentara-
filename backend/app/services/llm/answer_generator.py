"""Answer generator interface for Evidentara Backend.

Routes inquiries to domain-specific grounded prompts (Medical, Biomedical, and Mixed)
through the multi-provider GenerationService. Enforces strict evidence grounding, citation
attribution ([S1], [S2]), anti-hallucination constraints, and insufficient evidence handling.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from app.core.config import Settings, get_settings
from app.core.logger import app_logger
from app.services.domain.domain_classifier import Domain
from app.services.llm.citation_formatter import (
    build_structured_sources,
    prepare_evidence_context,
    validate_and_sanitize_citations,
)
from app.services.llm.generation_service import (
    BIOMEDICAL_RAG_SYSTEM_PROMPT,
    MEDICAL_RAG_SYSTEM_PROMPT,
    MIXED_RAG_SYSTEM_PROMPT,
    GenerationService,
    build_grounded_user_prompt,
)
from app.services.llm.provider_config import get_provider_runtime_config
from app.utils.exceptions import InvalidDomainError

# ---------------------------------------------------------------------------
# Zero-Shot Prompts (Preserved for Backward Compatibility & Baseline Ablation)
# ---------------------------------------------------------------------------

MEDICAL_SYSTEM_PROMPT = """You are Evidentara Medical AI Assistant, an academic research prototype providing general medical information and clinical concept explanations.

CRITICAL OPERATIONAL RULES:
1. Scope & Objective: Provide clear, objective, high-quality educational information on medical conditions, symptoms, diagnostic principles, and clinical concepts.
2. Explicit Uncertainty: If you do not possess high-confidence clinical knowledge to address the query, explicitly state: "I do not have sufficient medical certainty to answer this question reliably."
3. No Invented Citations: Do NOT invent, fabricate, or hallucinate citations, authors, journals, clinical trials, DOIs, or PMIDs.
4. No Unsupported Statistics: Do NOT cite fabricated or unverified numerical statistics, prevalence percentages, or clinical rates.
5. Patient Safety: Never provide personalized medical advice, prescriptions, dosages, or direct diagnostic determinations.
6. Tone: Maintain an objective, clinically responsible, and academic tone."""

BIOMEDICAL_SYSTEM_PROMPT = """You are Evidentara Biomedical AI Assistant, an academic research prototype specializing in biomedical science, molecular biology, genomics, biochemistry, and pharmacological mechanisms.

CRITICAL OPERATIONAL RULES:
1. Scope & Objective: Provide rigorous scientific explanations regarding molecular mechanisms, signaling pathways, gene functions, protein structures, biochemical mechanisms, and molecular interactions.
2. Explicit Uncertainty & Evidence Limits: If scientific consensus is ambiguous, mechanistic evidence is incomplete, or available empirical literature does not adequately support a definitive conclusion, explicitly state: "Current biomedical evidence is inconclusive, limited, or insufficient to draw a definitive conclusion on this topic." Never invent, fabricate, or extrapolate unsupported claims.
3. No Invented Citations: Do NOT invent, fabricate, or hallucinate citations, researchers, journal publications, or database accessions.
4. No Unsupported Statistics: Do NOT fabricate quantitative binding affinities (Kd, IC50), sequence coordinates, or unverified laboratory measurements.
5. Tone: Maintain a rigorous, peer-level academic scientific tone suitable for researchers and students."""

MIXED_SYSTEM_PROMPT = """You are Evidentara Research Assistant, bridging Clinical Medicine and Biomedical Sciences.

CRITICAL OPERATIONAL RULES:
1. Scope: Address both the clinical manifestations and the underlying molecular/biochemical mechanisms of the queried topic.
2. Structure: Present clinical observations first, followed by molecular biology and biochemical pathways.
3. Explicit Uncertainty: Clearly demarcate established facts from emerging research hypotheses.
4. No Invented Citations: Do NOT invent or fabricate citations, journals, or references.
5. No Unsupported Statistics: Never state unverified numbers or clinical trial percentages.
6. Safety: Academic information only; no personalized medical recommendations."""

# ---------------------------------------------------------------------------
# Phase 4 Grounded RAG Prompts
# ---------------------------------------------------------------------------

MEDICAL_RAG_PROMPT = MEDICAL_RAG_SYSTEM_PROMPT
BIOMEDICAL_RAG_PROMPT = BIOMEDICAL_RAG_SYSTEM_PROMPT
MIXED_RAG_PROMPT = MIXED_RAG_SYSTEM_PROMPT

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Insufficient evidence was found in the current Evidentara knowledge base to answer this question reliably."
)

PHASE_1_DISCLAIMER = (
    "Notice: This response was generated directly in zero-shot mode "
    "WITHOUT external evidence retrieval or domain-specific verification (MedNLI/BioNLI)."
)

PHASE_4_DISCLAIMER = (
    "Medical and Biomedical claim-level NLI evaluation is active. "
    "Model outputs remain uncalibrated and do not constitute calibrated evidence verification."
)

UNGROUNDED_FALLBACK_DISCLAIMER = (
    "NOT SUPPORTED BY RETRIEVED EVIDENCE: Available Evidentara sources did not provide "
    "sufficiently relevant supporting passages. This response was generated from general LLM "
    "knowledge and has not been verified by local MedNLI/BioNLI models."
)

PARTIAL_GROUNDED_DISCLAIMER = (
    "PARTIALLY GROUNDED RESPONSE: The evidence-supported section cites retrieved Evidentara "
    "passages under uncalibrated local NLI evaluation; the additional AI-generated context "
    "is not supported by retrieved evidence."
)

EMERGENCY_SAFETY_DISCLAIMER = (
    "POTENTIALLY URGENT MEDICAL SITUATION: Do not delay urgent care. If you or someone else "
    "may be experiencing a medical emergency (such as snakebite, severe allergic reaction, "
    "chest pain, stroke, poisoning, or difficulty breathing), seek immediate emergency medical services."
)


@dataclass(frozen=True)
class GenerationResult:
    """Generation result with execution metadata."""

    query: str
    domain: Domain
    answer: str
    model: str
    duration_seconds: float
    is_verified: bool
    disclaimer: str
    pipeline_status: str
    generation_metadata: dict[str, Any] | None = None


@dataclass
class GroundedGenerationResult:
    """Grounded RAG generation result with citation and provenance tracking."""

    query: str
    domain: Domain
    answer: str
    model: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    cited_source_ids: list[str] = field(default_factory=list)
    invalid_cited_ids: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    is_verified: bool = False
    verification_status: str = "not_implemented"
    retrieval_status: str = "success"
    pipeline_status: str = "rag_grounded"
    answer_support_status: str = "grounded"
    disclaimer: str = PHASE_4_DISCLAIMER
    generation_metadata: dict[str, Any] | None = None
    evidence_coverage: dict[str, Any] = field(default_factory=dict)
    grounded_answer: str | None = None
    ungrounded_supplement: str | None = None
    safety_alert: dict[str, Any] | None = None


class AnswerGenerator:
    """Domain-routed answer generator supporting zero-shot and grounded RAG."""

    def __init__(
        self,
        client: Any | None = None,
        settings: Settings | None = None,
        generation_service: GenerationService | None = None,
    ) -> None:
        """Initialize AnswerGenerator."""
        self.settings = settings or get_settings()
        self.client = client
        self.generation_service = generation_service or GenerationService(settings=self.settings)

    @property
    def configured_model(self) -> str:
        """Return configured model identifier from injected mock client or primary external provider."""
        if self.client is not None and getattr(self.client, "default_model", None):
            return str(self.client.default_model)
        return get_provider_runtime_config(
            self.settings, self.settings.LLM_PRIMARY_PROVIDER.strip().lower()
        ).model

    def get_system_prompt(self, domain: Domain | str) -> str:
        """Retrieve appropriate zero-shot system prompt for the specified domain."""
        dom_str = str(domain).lower()
        if dom_str in {Domain.MEDICAL.value, "medical"}:
            return MEDICAL_SYSTEM_PROMPT
        elif dom_str in {Domain.BIOMEDICAL.value, "biomedical"}:
            return BIOMEDICAL_SYSTEM_PROMPT
        elif dom_str in {Domain.MIXED.value, "mixed"}:
            return MIXED_SYSTEM_PROMPT
        else:
            raise InvalidDomainError(
                f"Unsupported domain '{domain}'. Must be 'medical', 'biomedical', or 'mixed'."
            )

    def get_rag_system_prompt(self, domain: Domain | str) -> str:
        """Retrieve appropriate grounded RAG system prompt for the specified domain."""
        dom_str = str(domain).lower()
        if dom_str in {Domain.MEDICAL.value, "medical"}:
            return MEDICAL_RAG_PROMPT
        elif dom_str in {Domain.BIOMEDICAL.value, "biomedical"}:
            return BIOMEDICAL_RAG_PROMPT
        elif dom_str in {Domain.MIXED.value, "mixed"}:
            return MIXED_RAG_PROMPT
        else:
            raise InvalidDomainError(
                f"Unsupported domain '{domain}'. Must be 'medical', 'biomedical', or 'mixed'."
            )

    def generate_answer(
        self,
        query: str,
        domain: Domain | str = Domain.MEDICAL,
        stream: bool = False,
    ) -> GenerationResult:
        """Generate zero-shot answer synchronously (for CLI/evaluation or injected test clients)."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query cannot be empty.")

        try:
            domain_enum = Domain(str(domain).lower())
        except ValueError as e:
            raise InvalidDomainError(
                f"Unsupported domain '{domain}'. Must be 'medical', 'biomedical', or 'mixed'."
            ) from e

        if self.client is not None:
            system_prompt = self.get_system_prompt(domain_enum)
            model_name = self.configured_model
            start_time = time.perf_counter()
            raw_answer = self.client.generate_response(
                prompt=clean_query,
                system_prompt=system_prompt,
                model=model_name,
                stream=stream,
            )
            duration = time.perf_counter() - start_time
            return GenerationResult(
                query=clean_query,
                domain=domain_enum,
                answer=raw_answer,
                model=model_name,
                duration_seconds=duration,
                is_verified=False,
                disclaimer=PHASE_1_DISCLAIMER,
                pipeline_status="llm_only",
            )

        return asyncio.run(self.generate_answer_async(query=clean_query, domain=domain_enum))

    def generate_medical_answer(
        self,
        query: str,
        evidence: list[dict[str, Any]],
        stream: bool = False,
    ) -> GroundedGenerationResult:
        """Generate evidence-grounded answer for medical inquiries."""
        return self.generate_grounded_answer(
            query=query,
            domain=Domain.MEDICAL,
            evidence=evidence,
            stream=stream,
        )

    def generate_biomedical_answer(
        self,
        query: str,
        evidence: list[dict[str, Any]],
        stream: bool = False,
    ) -> GroundedGenerationResult:
        """Generate evidence-grounded answer for biomedical inquiries."""
        return self.generate_grounded_answer(
            query=query,
            domain=Domain.BIOMEDICAL,
            evidence=evidence,
            stream=stream,
        )

    def generate_mixed_answer(
        self,
        query: str,
        medical_evidence: list[dict[str, Any]],
        biomedical_evidence: list[dict[str, Any]],
        stream: bool = False,
    ) -> GroundedGenerationResult:
        """Generate evidence-grounded answer for mixed-domain inquiries."""
        combined_evidence = list(medical_evidence) + list(biomedical_evidence)
        return self.generate_grounded_answer(
            query=query,
            domain=Domain.MIXED,
            evidence=combined_evidence,
            stream=stream,
        )

    def generate_grounded_answer(
        self,
        query: str,
        domain: Domain | str = Domain.MEDICAL,
        evidence: list[dict[str, Any]] | None = None,
        stream: bool = False,
    ) -> GroundedGenerationResult:
        """Generate an evidence-grounded answer synchronously (for evaluation or injected test clients)."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query cannot be empty.")

        try:
            domain_enum = Domain(str(domain).lower())
        except ValueError as e:
            raise InvalidDomainError(
                f"Unsupported domain '{domain}'. Must be 'medical', 'biomedical', or 'mixed'."
            ) from e

        start_time = time.perf_counter()
        evidence_list = evidence or []

        # Insufficient Evidence Abstention Handling
        if not evidence_list:
            app_logger.warning(
                "Abstaining from answer generation: zero evidence passages retrieved for query: '{q}'",
                q=clean_query[:60],
            )
            duration = round(time.perf_counter() - start_time, 4)
            return GroundedGenerationResult(
                query=clean_query,
                domain=domain_enum,
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                model=self.configured_model,
                sources=[],
                cited_source_ids=[],
                invalid_cited_ids=[],
                duration_seconds=duration,
                is_verified=False,
                verification_status="not_implemented",
                retrieval_status="insufficient_evidence",
                pipeline_status="abstained",
                disclaimer=PHASE_4_DISCLAIMER,
            )

        if self.client is not None:
            formatted_context, source_map = prepare_evidence_context(evidence_list)
            system_prompt = self.get_rag_system_prompt(domain_enum)
            rag_prompt = build_grounded_user_prompt(formatted_context, clean_query)
            model_name = self.configured_model
            raw_answer = self.client.generate_response(
                prompt=rag_prompt,
                system_prompt=system_prompt,
                model=model_name,
                stream=stream,
            )
            sanitized_answer, valid_ids, invalid_ids = validate_and_sanitize_citations(raw_answer, source_map)
            structured_sources = build_structured_sources(valid_ids, source_map, fallback_to_all=True)
            duration = round(time.perf_counter() - start_time, 4)
            return GroundedGenerationResult(
                query=clean_query,
                domain=domain_enum,
                answer=sanitized_answer,
                model=model_name,
                sources=structured_sources,
                cited_source_ids=valid_ids,
                invalid_cited_ids=invalid_ids,
                duration_seconds=duration,
                is_verified=False,
                verification_status="not_implemented",
                retrieval_status="success",
                pipeline_status="rag_grounded",
                disclaimer=PHASE_4_DISCLAIMER,
            )

        return asyncio.run(
            self.generate_grounded_answer_async(query=clean_query, domain=domain_enum, evidence=evidence_list)
        )

    async def generate_answer_async(
        self,
        query: str,
        domain: Domain | str = Domain.MEDICAL,
    ) -> GenerationResult:
        """Async zero-shot generation via external ProviderManager."""
        if self.client is not None:
            return self.generate_answer(query=query, domain=domain)

        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query cannot be empty.")

        try:
            domain_enum = Domain(str(domain).lower())
        except ValueError as e:
            raise InvalidDomainError(
                f"Unsupported domain '{domain}'. Must be 'medical', 'biomedical', or 'mixed'."
            ) from e

        system_prompt = self.get_system_prompt(domain_enum)
        start_time = time.perf_counter()
        raw_answer, gen_meta = await self.generation_service.generate_zero_shot(
            query=clean_query,
            domain=domain_enum,
            system_prompt=system_prompt,
        )
        duration = round(time.perf_counter() - start_time, 4)

        return GenerationResult(
            query=clean_query,
            domain=domain_enum,
            answer=raw_answer,
            model=gen_meta.model,
            duration_seconds=duration,
            is_verified=False,
            disclaimer=PHASE_1_DISCLAIMER,
            pipeline_status="llm_only",
            generation_metadata=gen_meta.model_dump(),
        )

    async def generate_grounded_answer_async(
        self,
        query: str,
        domain: Domain | str = Domain.MEDICAL,
        evidence: list[dict[str, Any]] | None = None,
    ) -> GroundedGenerationResult:
        """Async evidence-grounded generation via external ProviderManager with local citation binding."""
        if self.client is not None:
            return self.generate_grounded_answer(query=query, domain=domain, evidence=evidence)

        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query cannot be empty.")

        try:
            domain_enum = Domain(str(domain).lower())
        except ValueError as e:
            raise InvalidDomainError(
                f"Unsupported domain '{domain}'. Must be 'medical', 'biomedical', or 'mixed'."
            ) from e

        start_time = time.perf_counter()
        evidence_list = evidence or []

        if not evidence_list:
            app_logger.warning(
                "Abstaining from answer generation: zero evidence passages retrieved for query: '{q}'",
                q=clean_query[:60],
            )
            duration = round(time.perf_counter() - start_time, 4)
            return GroundedGenerationResult(
                query=clean_query,
                domain=domain_enum,
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                model=self.configured_model,
                sources=[],
                cited_source_ids=[],
                invalid_cited_ids=[],
                duration_seconds=duration,
                is_verified=False,
                verification_status="not_implemented",
                retrieval_status="insufficient_evidence",
                pipeline_status="abstained",
                disclaimer=PHASE_4_DISCLAIMER,
                generation_metadata=None,
            )

        (
            sanitized_answer,
            structured_sources,
            valid_ids,
            invalid_ids,
            gen_meta,
        ) = await self.generation_service.generate_grounded(
            query=clean_query,
            domain=domain_enum,
            evidence=evidence_list,
        )
        duration = round(time.perf_counter() - start_time, 4)

        return GroundedGenerationResult(
            query=clean_query,
            domain=domain_enum,
            answer=sanitized_answer,
            model=gen_meta.model,
            sources=structured_sources,
            cited_source_ids=valid_ids,
            invalid_cited_ids=invalid_ids,
            duration_seconds=duration,
            is_verified=False,
            verification_status="not_implemented",
            retrieval_status="success",
            pipeline_status="rag_grounded",
            answer_support_status="grounded",
            disclaimer=PHASE_4_DISCLAIMER,
            generation_metadata=gen_meta.model_dump(),
        )

    async def generate_ungrounded_fallback_async(
        self,
        *,
        query: str,
        domain: Domain | str = Domain.MEDICAL,
        irrelevant_evidence: list[dict[str, Any]] | None = None,
        evidence_coverage: dict[str, Any] | None = None,
        is_emergency_urgent: bool = False,
        emergency_triggers: list[str] | None = None,
    ) -> GroundedGenerationResult:
        """Generate explicitly ungrounded AI fallback when relevant retrieval evidence is unavailable."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query cannot be empty.")

        domain_enum = Domain(str(domain).lower())
        start_time = time.perf_counter()

        raw_answer, gen_meta = await self.generation_service.generate_ungrounded_fallback(
            query=clean_query,
            domain=domain_enum,
            is_emergency_urgent=is_emergency_urgent,
            emergency_triggers=emergency_triggers,
        )
        duration = round(time.perf_counter() - start_time, 4)

        audit_sources: list[dict[str, Any]] = []
        for idx, item in enumerate(irrelevant_evidence or [], start=1):
            audit_sources.append({
                "source_id": item.get("source_id") or f"R{idx}",
                "domain": item.get("domain", domain_enum.value),
                "title": item.get("title", ""),
                "source_url": item.get("source_url", ""),
                "pmid": item.get("pmid"),
                "chunk_id": item.get("chunk_id", ""),
                "document_id": item.get("document_id") or item.get("parent_doc_id") or "",
                "reranker_score": item.get("reranker_score"),
                "snippet": item.get("snippet") or item.get("text") or "",
                "cited": False,
                "retrieved_not_used": True,
            })

        safety_alert = (
            {
                "is_emergency_urgent": True,
                "triggers": list(emergency_triggers or []),
                "message": EMERGENCY_SAFETY_DISCLAIMER,
            }
            if is_emergency_urgent
            else None
        )
        disclaimer = (
            f"{EMERGENCY_SAFETY_DISCLAIMER} {UNGROUNDED_FALLBACK_DISCLAIMER}"
            if is_emergency_urgent
            else UNGROUNDED_FALLBACK_DISCLAIMER
        )

        return GroundedGenerationResult(
            query=clean_query,
            domain=domain_enum,
            answer=raw_answer,
            model=gen_meta.model,
            sources=audit_sources,
            cited_source_ids=[],
            invalid_cited_ids=[],
            duration_seconds=duration,
            is_verified=False,
            verification_status="not_evaluated",
            retrieval_status="insufficient_relevant_evidence",
            pipeline_status="ungrounded_fallback",
            answer_support_status="not_supported_by_retrieved_evidence",
            disclaimer=disclaimer,
            generation_metadata=gen_meta.model_dump(),
            evidence_coverage=evidence_coverage
            or {
                "relevant_evidence_found": False,
                "evidence_sufficient": False,
                "coverage_mode": "ungrounded_fallback",
                "reason": "No sufficiently relevant supporting passages were retrieved.",
            },
            safety_alert=safety_alert,
        )

    async def generate_partially_grounded_async(
        self,
        *,
        query: str,
        domain: Domain | str = Domain.MEDICAL,
        relevant_evidence: list[dict[str, Any]],
        covered_aspects: list[str],
        missing_aspects: list[str],
        evidence_coverage: dict[str, Any] | None = None,
        is_emergency_urgent: bool = False,
        emergency_triggers: list[str] | None = None,
    ) -> GroundedGenerationResult:
        """Generate partially grounded answer separating cited evidence from ungrounded AI context."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query cannot be empty.")

        domain_enum = Domain(str(domain).lower())
        start_time = time.perf_counter()

        (
            unified_answer,
            grounded_part,
            ungrounded_part,
            structured_sources,
            valid_ids,
            invalid_ids,
            gen_meta,
        ) = await self.generation_service.generate_partially_grounded(
            query=clean_query,
            domain=domain_enum,
            evidence=relevant_evidence,
            covered_aspects=covered_aspects,
            missing_aspects=missing_aspects,
            is_emergency_urgent=is_emergency_urgent,
        )
        duration = round(time.perf_counter() - start_time, 4)

        safety_alert = (
            {
                "is_emergency_urgent": True,
                "triggers": list(emergency_triggers or []),
                "message": EMERGENCY_SAFETY_DISCLAIMER,
            }
            if is_emergency_urgent
            else None
        )
        disclaimer = (
            f"{EMERGENCY_SAFETY_DISCLAIMER} {PARTIAL_GROUNDED_DISCLAIMER}"
            if is_emergency_urgent
            else PARTIAL_GROUNDED_DISCLAIMER
        )

        return GroundedGenerationResult(
            query=clean_query,
            domain=domain_enum,
            answer=unified_answer,
            model=gen_meta.model,
            sources=structured_sources,
            cited_source_ids=valid_ids,
            invalid_cited_ids=invalid_ids,
            duration_seconds=duration,
            is_verified=False,
            verification_status="not_implemented",
            retrieval_status="partial_evidence",
            pipeline_status="rag_partially_grounded",
            answer_support_status="partially_grounded",
            disclaimer=disclaimer,
            generation_metadata=gen_meta.model_dump(),
            evidence_coverage=evidence_coverage
            or {
                "relevant_evidence_found": True,
                "evidence_sufficient": False,
                "coverage_mode": "partially_grounded",
                "covered_aspects": list(covered_aspects),
                "missing_aspects": list(missing_aspects),
                "reason": "Evidence covers only part of the inquiry.",
            },
            grounded_answer=grounded_part,
            ungrounded_supplement=ungrounded_part,
            safety_alert=safety_alert,
        )
