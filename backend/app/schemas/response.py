"""System status and diagnostic API response schemas."""

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Backend health check response."""

    status: str = Field(default="healthy", description="Backend operational status")
    app_name: str = Field(default="Evidentara", description="Application name")
    version: str = Field(default="0.1.0", description="API version")
    environment: str = Field(default="development", description="Runtime environment")


class ModelsResponse(BaseModel):
    """Configured external LLM provider model inventory response."""

    models: list[str] = Field(default_factory=list, description="Configured model identifiers for enabled providers")
    count: int = Field(default=0, description="Total configured models")
    primary_provider: str = Field(default="gemini", description="Configured primary external LLM provider")
    providers: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Sanitized per-provider readiness descriptors (no secrets)",
    )


class StatusResponse(BaseModel):
    """Comprehensive system status report for dashboard."""

    backend_status: str = Field(default="healthy", description="FastAPI status")
    primary_provider: str = Field(default="gemini", description="Configured primary external LLM provider")
    configured_model: str = Field(default="", description="Configured model identifier for primary provider")
    python_version: str = Field(default="", description="Python runtime version")
    app_name: str = Field(default="Evidentara", description="Application title")
    environment: str = Field(default="development", description="Runtime environment")
    gpu_info: dict[str, Any] = Field(default_factory=dict, description="Hardware GPU diagnostics from nvidia-smi")
    dataset_statistics: dict[str, Any] = Field(default_factory=dict, description="Dynamic dataset metrics and validation counts")
    rag_status: dict[str, Any] = Field(default_factory=dict, description="RAG and evidence verification pipeline status")
    biomedical_sample_questions: list[dict[str, Any]] = Field(default_factory=list, description="BioASQ sample demonstration questions")
    sample_documents: dict[str, Any] = Field(default_factory=dict, description="Representative processed document previews")
    llm_generation: dict[str, Any] = Field(
        default_factory=dict,
        description="Sanitized multi-provider LLM configuration, active primary/fallback chain, and circuit states",
    )


class ErrorResponse(BaseModel):
    """Structured error response schema."""

    detail: str = Field(..., description="Error message description")
    error_code: str = Field(default="SERVER_ERROR", description="Machine-readable error category")
    status: str = Field(default="error", description="Error status indicator")
