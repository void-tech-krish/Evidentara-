"""Canonical Natural Language Inference (NLI) and Evidence Verification Schemas.

Defines standardized Pydantic models for:
- Canonical premise-hypothesis input and verifier output.
- Atomic claim representation with citation bindings and contradiction tracking.
- Verification decision states (SUPPORTED, CONTRADICTED, INSUFFICIENT_EVIDENCE, CONFLICTING_EVIDENCE, NOT_EVALUATED, LOW_CONFIDENCE).
- Aggregate answer verification results and API contracts.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class NLILabel(StrEnum):
    """Canonical 3-way NLI classification labels with evaluation failure states."""

    ENTAILMENT = "entailment"
    CONTRADICTION = "contradiction"
    NEUTRAL = "neutral"
    NOT_EVALUATED = "not_evaluated"
    MODEL_UNAVAILABLE = "model_unavailable"


class BioNLILabel(StrEnum):
    """Native binary BioNLI classification labels."""

    CONSISTENT = "CONSISTENT"
    INCONSISTENT = "INCONSISTENT"


class ClaimVerificationStatus(StrEnum):
    """Status outcomes under the Evidentara Phase 5 decision policy."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    NOT_EVALUATED = "not_evaluated"
    LOW_CONFIDENCE = "low_confidence"
    MODEL_UNAVAILABLE = "model_unavailable"


class CanonicalNLIPremiseHypothesis(BaseModel):
    """Canonical input record for domain premise-hypothesis verification."""

    premise: str = Field(..., description="Retrieved source passage or abstract context")
    hypothesis: str = Field(..., description="Atomic generated factual claim to verify")
    domain: str = Field(default="medical", description="Inquiry domain: medical or biomedical")
    source_id: str = Field(..., description="Citation marker e.g. [S1]")


class CanonicalNLIOutput(BaseModel):
    """Canonical output record produced by domain NLI verifiers."""

    source_id: str = Field(..., description="Citation marker e.g. [S1]")
    domain: str = Field(..., description="Inquiry domain: medical or biomedical")
    label: str = Field(..., description="Classification label (entailment, contradiction, neutral, etc.)")
    raw_score: float | None = Field(default=None, description="Raw uncalibrated logit or model score; null when unavailable")
    confidence: float | None = Field(default=None, description="Calibrated probability if available, else null")
    probabilities: dict[str, float] | None = Field(default=None, description="Class probabilities if normalized")
    raw_logits: dict[str, float] | list[float] | None = Field(
        default=None, description="Raw logits per class or ordered logit list"
    )
    calibrated: bool = Field(default=False, description="Whether probability scores are formally calibrated")
    calibration_status: str = Field(default="not_calibrated", description="Status of calibration: calibrated or not_calibrated")
    model_name: str = Field(default="", description="Identifier of the executing verifier model")
    status: str = Field(default="evaluated", description="Execution status: evaluated, not_evaluated, error")
    details: dict[str, Any] = Field(default_factory=dict, description="Diagnostic and mechanistic evaluation details")

    @property
    def predicted_label(self) -> NLILabel:
        """Map label string to NLILabel enum."""
        val = str(self.label).lower()
        if "model_unavail" in val or self.status == "model_unavailable":
            return NLILabel.MODEL_UNAVAILABLE
        if "not_eval" in val:
            return NLILabel.NOT_EVALUATED
        if "contra" in val or "inconsistent" in val:
            return NLILabel.CONTRADICTION
        if "entail" in val or "consistent" in val:
            return NLILabel.ENTAILMENT
        return NLILabel.NEUTRAL

    @property
    def data_split_evaluated(self) -> str:
        """Data split evaluated or baseline indicator."""
        status = self.details.get("mednli_training_status", "mednli_baseline")
        return f"mednli_{status}"


class EvidenceSourceEvaluation(BaseModel):
    """Detailed evaluation of an atomic claim against a single cited source."""

    source_id: str = Field(..., description="Citation marker e.g. [S1]")
    domain: str = Field(default="medical", description="Origin domain of the source")
    title: str = Field(default="", description="Source article/document title")
    pmid: str | None = Field(default=None, description="PubMed ID if applicable")
    label: str = Field(..., description="NLI label for this source")
    raw_score: float | None = Field(default=None, description="Verifier raw score; null when unavailable")
    confidence: float | None = Field(default=None, description="Calibrated confidence")
    probabilities: dict[str, float] | None = Field(default=None, description="Class probabilities")
    raw_logits: dict[str, float] | list[float] | None = Field(default=None, description="Raw model logits")
    calibrated: bool = Field(default=False, description="Whether score is calibrated")
    calibration_status: str = Field(default="not_calibrated", description="Calibration state")
    model_name: str = Field(default="", description="Model used")
    native_task: str | None = Field(default=None, description="Native model task identifier e.g. binary_mechanistic_consistency")
    latency_ms: float | None = Field(default=None, description="Inference latency in milliseconds")
    status: str = Field(default="evaluated", description="Source evaluation status: evaluated, model_unavailable, error")
    snippet: str = Field(default="", description="Passage snippet evaluated")
    research_models: dict[str, Any] = Field(default_factory=dict, description="Domain research-model raw output")


class ClaimItem(BaseModel):
    """Atomic factual claim with citation attribution and verification results."""

    claim_id: str = Field(..., description="Unique claim identifier e.g. C1, C2")
    claim_text: str = Field(..., description="Atomic factual claim text")
    source_ids: list[str] = Field(default_factory=list, description="Citations bound to this claim e.g. ['[S1]']")
    invalid_source_ids: list[str] = Field(
        default_factory=list,
        description="Cited source IDs missing from the retrieved evidence pool",
    )
    domain: str = Field(default="medical", description="Target domain: medical or biomedical")
    label: str = Field(default="neutral", description="Dominant NLI label (entailment, contradiction, neutral)")
    status: ClaimVerificationStatus = Field(
        default=ClaimVerificationStatus.NOT_EVALUATED,
        description="Verification decision policy status",
    )
    confidence: float | None = Field(default=None, description="Calibrated decision confidence, null if uncalibrated")
    raw_score: float | None = Field(default=None, description="Underlying verifier score")
    probabilities: dict[str, float] | None = Field(default=None, description="Class probabilities")
    raw_logits: dict[str, float] | list[float] | None = Field(default=None, description="Raw model logits")
    calibrated: bool = Field(default=False, description="Whether decision is calibrated")
    calibration_status: str = Field(default="not_calibrated", description="Status of confidence calibration")
    model_name: str = Field(default="", description="Name of the verifier model utilized")
    native_task: str | None = Field(default=None, description="Native task formulation if binary or domain-specific")
    latency_ms: float | None = Field(default=None, description="Claim inference latency in milliseconds")
    evidence_sources: list[EvidenceSourceEvaluation] = Field(
        default_factory=list,
        description="Per-source evaluations for cited sources",
    )
    contradicting_sources: list[str] = Field(
        default_factory=list,
        description="Source IDs that actively contradict this claim",
    )
    research_models: dict[str, Any] = Field(
        default_factory=dict,
        description="Separate native model output records e.g. bionli_biomedbert",
    )
    applicability_category: str | None = Field(
        default=None,
        description="Phase 5.2F claim applicability classification (e.g. mechanistic_consistency, drug_composition)",
    )
    applicability_status: str | None = Field(
        default=None,
        description="Phase 5.2F routing decision: applicable, out_of_scope, or insufficient_context",
    )
    applicability_reason: str = Field(
        default="",
        description="Auditable rationale for claim applicability or context adequacy routing",
    )
    context_adequacy: dict[str, Any] = Field(
        default_factory=dict,
        description="Phase 5.2F context adequacy diagnostic signals",
    )
    evidence_provenance: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Original chunk IDs, parent_doc_id, PMIDs, and source URLs preserved across aggregation",
    )

    @property
    def citations(self) -> list[str]:
        """Convenience alias for bound source IDs."""
        return self.source_ids


class VerificationRequest(BaseModel):
    """Inbound request payload for POST /api/v1/verify."""

    answer: str = Field(..., min_length=1, description="Generated RAG answer text containing citations")
    domain: str = Field(default="medical", description="Inquiry domain: medical, biomedical, or mixed")
    sources: list[dict[str, Any]] = Field(default_factory=list, description="Retrieved Phase 4 source items")


class VerificationResponse(BaseModel):
    """Outbound response payload for POST /api/v1/verify and chat verification integration."""

    evidence_verified: bool = Field(
        default=False,
        description="Whether ALL material claims are entailed without contradiction",
    )
    verification_status: str = Field(
        default="completed",
        description="Status of verification pipeline: completed, pending, not_implemented",
    )
    claims: list[ClaimItem] = Field(default_factory=list, description="List of evaluated atomic claims")
    total_claims: int = Field(default=0, description="Total atomic claims extracted")
    supported_claim_count: int = Field(default=0, description="Count of supported claims")
    unsupported_claim_count: int = Field(default=0, description="Count of insufficient or neutral claims")
    contradicted_claim_count: int = Field(default=0, description="Count of contradicted claims")
    conflicting_claim_count: int = Field(default=0, description="Count of claims with conflicting evidence")
    not_evaluated_count: int = Field(default=0, description="Count of un-evaluated claims")
    decision_reason: str = Field(default="", description="Explanatory rationale for evidence_verified decision")
    audit_trail: list[dict[str, Any]] = Field(default_factory=list, description="Detailed verification audit records")
    research_models: dict[str, Any] = Field(
        default_factory=dict,
        description="Domain research-model summaries e.g. bionli_biomedbert",
    )
    applicability_summary: dict[str, Any] = Field(
        default_factory=dict,
        description="Phase 5.2F biomedical applicability, context adequacy, and parent-document aggregation summary",
    )
    duration_seconds: float = Field(default=0.0, description="Verification latency in seconds")

    @property
    def overall_status(self) -> ClaimVerificationStatus:
        """Determine top-level verification status outcome."""
        if self.contradicted_claim_count > 0:
            return ClaimVerificationStatus.CONTRADICTED
        if self.conflicting_claim_count > 0:
            return ClaimVerificationStatus.CONFLICTING_EVIDENCE
        if self.unsupported_claim_count > 0 or self.not_evaluated_count > 0:
            return ClaimVerificationStatus.INSUFFICIENT_EVIDENCE
        if self.evidence_verified and self.supported_claim_count > 0:
            return ClaimVerificationStatus.SUPPORTED
        return ClaimVerificationStatus.NOT_EVALUATED

