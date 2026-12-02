"""Sanitized generation provenance metadata and research logging."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from app.core.logger import app_logger

PROMPT_VERSION = "evidentara-grounded-v1.1"


class GenerationMetadata(BaseModel):
    """Sanitized generation provenance returned in API responses and research logs."""

    provider: str = Field(..., description="Actual LLM provider that produced the answer")
    model: str = Field(..., description="Configured model identifier used by that provider")
    request_id: str = Field(..., description="Unique per-request generation identifier")
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    domain: str = Field(default="medical", description="Routed Evidentara domain")
    primary_provider: str = Field(default="gemini", description="Configured primary provider")
    fallback_used: bool = Field(default=False, description="True if fallback provider generated the answer")
    fallback_sequence: list[str] = Field(default_factory=list, description="Ordered providers attempted")
    attempt_count: int = Field(default=1, description="Total provider generation attempts executed")
    latency_ms: float = Field(default=0.0, description="End-to-end generation latency in milliseconds")
    input_tokens: int | None = Field(default=None, description="Prompt token count if reported by provider")
    output_tokens: int | None = Field(default=None, description="Completion token count if reported by provider")
    retry_outcome: str = Field(default="primary_succeeded", description="Summary of retry/fallback outcome")
    error_category: str | None = Field(default=None, description="Sanitized error category if prior attempts failed")
    evidence_ids: list[str] = Field(default_factory=list, description="Supplied retrieval citation tags")
    omitted_evidence_ids: list[str] = Field(
        default_factory=list, description="Citation tags omitted due to context budget"
    )
    prompt_version: str = Field(default=PROMPT_VERSION, description="Shared prompt template identifier")
    calibrated: bool = Field(default=False, description="Always False prior to empirical calibration")
    calibration_status: str = Field(default="not_calibrated", description="Calibration status invariant")


def log_generation_provenance(metadata: GenerationMetadata, extra: dict[str, Any] | None = None) -> None:
    """Record sanitized generation provenance without secrets, prompts, or medical content."""
    app_logger.info(
        "LLM generation | req={req} | domain={dom} | primary={prim} | actual={act} | model={mdl} | "
        "fallback={fb} | attempts={att} | latency_ms={lat} | in_tok={in_t} | out_tok={out_t} | outcome={outc}",
        req=metadata.request_id,
        dom=metadata.domain,
        prim=metadata.primary_provider,
        act=metadata.provider,
        mdl=metadata.model,
        fb=metadata.fallback_used,
        att=metadata.attempt_count,
        lat=metadata.latency_ms,
        in_t=metadata.input_tokens,
        out_t=metadata.output_tokens,
        outc=metadata.retry_outcome,
    )
    if extra:
        app_logger.debug("LLM provenance trace | req={req} | trace={tr}", req=metadata.request_id, tr=extra)
