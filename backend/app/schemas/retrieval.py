"""Pydantic schemas for the Evidence Retrieval API."""

from enum import StrEnum

from pydantic import BaseModel, Field, field_validator

from app.schemas.common import DomainType


class RetrievalMethod(StrEnum):
    """Supported retrieval methods."""

    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"


class RetrieveRequest(BaseModel):
    """Inbound evidence retrieval search request."""

    query: str = Field(..., min_length=1, description="Clinical or biomedical search query")
    domain: DomainType = Field(default=DomainType.MEDICAL, description="Target domain: medical, biomedical, or mixed")
    method: str = Field(default="hybrid", description="Retrieval method: bm25, dense, or hybrid")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of top ranked evidence items to return")

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, v: str) -> str:
        """Ensure search query is not blank."""
        clean = v.strip()
        if not clean:
            raise ValueError("Query cannot be blank.")
        return clean

    @field_validator("method")
    @classmethod
    def validate_method(cls, v: str) -> str:
        """Ensure method is one of bm25, dense, or hybrid."""
        clean = v.strip().lower()
        if clean not in {"bm25", "dense", "hybrid"}:
            raise ValueError(f"Invalid retrieval method '{v}'. Supported: 'bm25', 'dense', 'hybrid'.")
        return clean


class RetrievedItem(BaseModel):
    """Individual retrieved evidence chunk representation."""

    chunk_id: str = Field(..., description="Unique chunk identifier (e.g., doc_id#c001)")
    document_id: str = Field(..., description="Parent document identifier")
    domain: str = Field(..., description="Domain origin: medical or biomedical")
    rank: int = Field(..., description="Rank in retrieved candidate list (1-indexed)")
    score: float = Field(..., description="Relevance score (BM25, Cosine similarity, or RRF)")
    title: str = Field(default="", description="Parent document title or header")
    snippet: str = Field(..., description="Text content snippet of the evidence chunk")
    source_name: str = Field(default="", description="Data source name (e.g., MedQuAD, PubMed, BioASQ)")
    source_url: str = Field(default="", description="Original source link or citation")
    pmid: str | None = Field(default=None, description="PubMed PMID if available")
    method: str = Field(default="hybrid", description="Method used to produce this rank")
    bm25_score: float | None = Field(default=None, description="Raw BM25 score if computed")
    dense_score: float | None = Field(default=None, description="Cosine similarity score if computed")
    interleaved_rank: int | None = Field(default=None, description="Rank in interleaved mixed domain output")


class RetrieveResponse(BaseModel):
    """Outbound evidence retrieval response."""

    query: str = Field(..., description="Search query executed")
    domain: str = Field(..., description="Target domain executed: medical, biomedical, or mixed")
    method: str = Field(..., description="Retrieval method used: bm25, dense, or hybrid")
    results: list[RetrievedItem] = Field(default_factory=list, description="Ranked evidence candidates")
    total_results: int = Field(..., description="Total candidate count returned")
    duration_seconds: float = Field(..., description="Latency of search in seconds")
    index_status: str = Field(default="ready", description="Operational state of underlying indexes")
    status: str = Field(default="success", description="Response status: success or error")
    notice: str = Field(
        default="Evidence Retrieval Only: RAG answer generation is scheduled for Phase 4.",
        description="Phase 3 research notice",
    )


class DomainStatusDetail(BaseModel):
    """Diagnostic detail for a domain-specific retrieval index."""

    domain: str
    is_built: bool
    is_loaded: bool
    chunk_count: int = 0
    document_count: int = 0
    embedding_model: str = ""
    index_date: str = ""
    manifest_valid: bool = False
    index_path: str = ""


class RetrievalStatusResponse(BaseModel):
    """Diagnostic status response for the retrieval subsystem."""

    status: str = "success"
    active_device: str = "cpu"
    medical: DomainStatusDetail
    biomedical: DomainStatusDetail
