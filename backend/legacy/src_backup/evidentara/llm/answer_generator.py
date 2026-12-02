"""Answer generator interface for Evidentara (Phase 1).

Orchestrates domain-specific prompts for Medical and Biomedical queries
using the shared local Ollama LLM (Qwen3:4b). Enforces strict uncertainty rules,
forbids fabricated citations, and attaches unverified-evidence disclaimers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from config.settings import Settings, get_settings
from src.evidentara.llm.ollama_client import OllamaClient
from src.evidentara.routing.domain_classifier import Domain
from src.evidentara.utils.logger import app_logger

# Domain-specific system prompts with strict grounding and uncertainty guidelines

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
2. Explicit Uncertainty: If scientific consensus is ambiguous or mechanistic evidence is incomplete, explicitly acknowledge limitations: "Current biomedical evidence is inconclusive or limited on this topic."
3. No Invented Citations: Do NOT invent, fabricate, or hallucinate citations, researchers, journal publications, or database accessions.
4. No Unsupported Statistics: Do NOT fabricate quantitative binding affinities (Kd, IC50), sequence coordinates, or unverified laboratory measurements.
5. Tone: Maintain a rigorous, peer-level academic scientific tone suitable for researchers and students."""

PHASE_1_DISCLAIMER = (
    "Notice: This response was generated directly by the shared Qwen3:4B model in Phase 1 "
    "WITHOUT external evidence retrieval or domain-specific verification (MedNLI/BioNLI). "
    "Domain-specific RAG pipelines and claim verification are scheduled for Phase 2."
)


@dataclass(frozen=True)
class GenerationResult:
    """Encapsulates the generated answer and associated execution metadata."""

    query: str
    domain: Domain
    answer: str
    model: str
    duration_seconds: float
    is_verified: bool
    disclaimer: str
    system_prompt_used: str


class AnswerGenerator:
    """Domain-aware answer generator for Evidentara Phase 1."""

    def __init__(
        self,
        client: OllamaClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Initialize the AnswerGenerator.

        Args:
            client: Optional preconfigured OllamaClient.
            settings: Optional explicit Settings instance.
        """
        self.settings = settings or get_settings()
        self.client = client or OllamaClient(settings=self.settings)

    def get_system_prompt(self, domain: Domain | str) -> str:
        """Retrieve the appropriate system prompt for the specified domain."""
        dom_str = str(domain).lower()
        if dom_str == Domain.MEDICAL.value or dom_str == "medical":
            return MEDICAL_SYSTEM_PROMPT
        elif dom_str == Domain.BIOMEDICAL.value or dom_str == "biomedical":
            return BIOMEDICAL_SYSTEM_PROMPT
        else:
            raise ValueError(
                f"Unsupported domain '{domain}'. Must be '{Domain.MEDICAL.value}' or '{Domain.BIOMEDICAL.value}'."
            )

    def generate_answer(
        self,
        query: str,
        domain: Domain | str = Domain.MEDICAL,
        stream: bool = False,
    ) -> GenerationResult:
        """Generate an answer for the given query routed to the chosen domain.

        Args:
            query: User research question.
            domain: Target domain ('medical' or 'biomedical').
            stream: Whether to stream (strictly False in Phase 1).

        Returns:
            GenerationResult containing answer, duration, and safety metadata.

        Raises:
            ValueError: If query is blank or domain is invalid.
            OllamaClientError: If communication with Ollama fails.
        """
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query cannot be empty.")

        # Resolve domain enum
        domain_enum = Domain(str(domain).lower())
        system_prompt = self.get_system_prompt(domain_enum)

        app_logger.info(
            "Generating answer | Domain: {domain} | Model: {model}",
            domain=domain_enum.value,
            model=self.client.default_model,
        )

        start_time = time.perf_counter()
        raw_answer = self.client.generate_response(
            prompt=clean_query,
            system_prompt=system_prompt,
            model=self.client.default_model,
            stream=stream,
        )
        duration = time.perf_counter() - start_time

        return GenerationResult(
            query=clean_query,
            domain=domain_enum,
            answer=raw_answer,
            model=self.client.default_model,
            duration_seconds=duration,
            is_verified=False,
            disclaimer=PHASE_1_DISCLAIMER,
            system_prompt_used=system_prompt,
        )
