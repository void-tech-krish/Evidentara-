"""Chat schemas for request and response handling in Evidentara."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.schemas.common import DomainType


class SourceItem(BaseModel):
    """Structured evidence source item in ChatResponse."""

    source_id: str = Field(default="", description="Citation tag e.g. [S1]")
    domain: str = Field(default="medical", description="Origin domain: medical or biomedical")
    title: str = Field(default="", description="Document or article title")
    source_url: str = Field(default="", description="Source URL or reference link")
    pmid: str | None = Field(default=None, description="PubMed identifier if biomedical")
    chunk_id: str = Field(default="", description="Evidence chunk identifier")
    document_id: str = Field(default="", description="Parent document identifier")
    reranker_score: float | None = Field(default=None, description="Cross-encoder relevance score")
    snippet: str = Field(default="", description="Relevant evidence snippet text")
    cited: bool = Field(default=False, description="Whether cited in final answer")
    retrieved_not_used: bool = Field(
        default=False,
        description="True when candidate failed relevance gate and was excluded from generation/NLI",
    )


class ChatRequest(BaseModel):
    """Inbound chat request from frontend client."""

    question: str = Field(..., min_length=1, description="Research or clinical inquiry text")
    domain: DomainType = Field(default=DomainType.MEDICAL, description="Target domain for prompt routing")
    enable_rag: bool = Field(default=True, description="Enable grounded retrieval-augmented generation")
    retrieval_method: str = Field(default="hybrid", description="Retrieval method: hybrid, bm25, or dense")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of evidence passages to rerank and select")
    enable_verification: bool = Field(default=False, description="Enable claim-level evidence verification (Phase 5)")

    @field_validator("question")
    @classmethod
    def validate_non_empty_question(cls, v: str) -> str:
        """Ensure question is not empty or whitespace."""
        clean = v.strip()
        if not clean:
            raise ValueError("Question cannot be blank.")
        return clean


class ChatResponse(BaseModel):
    """Outbound chat response matching Phase 4 specification."""

    question: str = Field(..., description="Original user question")
    domain: str = Field(..., description="Inquiry domain: medical, biomedical, or mixed")
    model: str = Field(..., description="LLM model used for inference")
    answer: str = Field(..., description="Generated answer text")
    sources: list[SourceItem | dict[str, Any]] = Field(
        default_factory=list,
        description="Retrieved and reranked evidence sources",
    )
    cited_source_ids: list[str] = Field(
        default_factory=list,
        description="List of evidence tags cited in answer e.g. ['[S1]', '[S2]']",
    )
    evidence_verified: bool = Field(
        default=False,
        description="Whether claims were verified against knowledge base (Phase 5)",
    )
    verification_status: str = Field(
        default="not_implemented",
        description="Claim verification status: not_implemented, verified, contradicted, completed",
    )
    claims: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Claim-level evidence verification evaluations (Phase 5)",
    )
    unsupported_claim_count: int = Field(default=0, description="Count of unsupported claims")
    contradicted_claim_count: int = Field(default=0, description="Count of contradicted claims")
    conflicting_claim_count: int = Field(default=0, description="Count of conflicting claims")
    decision_reason: str = Field(default="", description="Verification decision rationale")
    research_models: dict[str, Any] = Field(
        default_factory=dict,
        description="Separate research-model verification results e.g. bionli_biomedbert",
    )
    retrieval_status: str = Field(
        default="grounded",
        description="Retrieval status: grounded, partial_evidence, insufficient_relevant_evidence, insufficient_evidence, or disabled",
    )
    pipeline_status: str = Field(
        default="llm_only",
        description="Current execution pipeline stage: llm_only, rag_grounded, rag_partially_grounded, ungrounded_fallback, abstained",
    )
    answer_support_status: str = Field(
        default="grounded",
        description="Answer support mode: grounded, partially_grounded, or not_supported_by_retrieved_evidence",
    )
    calibrated: bool = Field(
        default=False,
        description="Whether verification confidence probabilities are calibrated",
    )
    calibration_status: str = Field(
        default="not_calibrated",
        description="Calibration state of NLI scores",
    )
    confidence: float | None = Field(
        default=None,
        description="Calibrated confidence score (None until calibration complete)",
    )
    evidence_coverage: dict[str, Any] = Field(
        default_factory=dict,
        description="Query-to-evidence relevance and coverage details",
    )
    citations: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Explicit list of bound citation references",
    )
    grounded_answer: str | None = Field(
        default=None,
        description="Evidence-supported answer section in partially_grounded mode",
    )
    ungrounded_supplement: str | None = Field(
        default=None,
        description="General-knowledge AI supplement in partially_grounded mode",
    )
    safety_alert: dict[str, Any] | None = Field(
        default=None,
        description="Urgent medical emergency safety notice when applicable",
    )
    generation_metadata: dict[str, Any] | None = Field(
        default=None,
        description="Sanitized generation provenance metadata (provider, model, fallback, latency, token usage)",
    )
    status: str = Field(default="success", description="Response status")
    duration_seconds: float = Field(default=0.0, description="Latency in seconds")
    disclaimer: str = Field(default="", description="Safety and research disclaimer")
