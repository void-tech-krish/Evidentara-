"""Canonical Document Record schema for Evidentara.

Represents a normalized retrievable text passage, encyclopedic document,
or literature abstract across medical and biomedical knowledge bases.
"""

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

RecordDomain = Literal["medical", "biomedical"]
RecordType = Literal["document", "abstract", "guideline", "encyclopedic", "passage", "snippet"]


class DocumentRecord(BaseModel):
    """Normalized document corpus record for knowledge retrieval."""

    model_config = ConfigDict(extra="ignore")

    record_id: str = Field(
        ...,
        description="Deterministic unique record identifier (e.g. doc_med_medquad_a1b2c3d4)",
        min_length=3,
    )
    domain: RecordDomain = Field(
        ...,
        description="Clinical or scientific knowledge domain: 'medical' or 'biomedical'",
    )
    record_type: RecordType = Field(
        default="document",
        description="Type of document entity (e.g. document, abstract, encyclopedic, snippet)",
    )
    title: str = Field(
        ...,
        description="Document title, section headline, or clinical topic",
        min_length=1,
    )
    text: str = Field(
        ...,
        description="Normalized retrievable body content",
        min_length=1,
    )
    source_name: str = Field(
        ...,
        description="Originating organization or portal (e.g. NIH MedlinePlus, PubMed, BioASQ)",
        min_length=1,
    )
    source_url: str | None = Field(
        default=None,
        description="Canonical source URL or permalink if available",
    )
    source_dataset: str = Field(
        ...,
        description="Name of the ingestion dataset (e.g. MedQuAD, BioASQ-14b, PubMed-NCBI)",
        min_length=1,
    )
    license: str = Field(
        default="Unknown / Restricted",
        description="Dataset or publication license declaration (e.g. CC BY 4.0, Public Domain)",
    )
    publication_date: str | None = Field(
        default=None,
        description="Publication date or last updated date in ISO/Year format",
    )
    retrieved_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(),
        description="UTC timestamp when the record was ingested",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Domain-specific auxiliary metadata (PMID, MeSH terms, UMLS CUIs, etc.)",
    )

    @field_validator("title", "text", "source_name", "source_dataset", mode="before")
    @classmethod
    def strip_whitespace(cls, v: Any) -> str:
        """Strip leading/trailing whitespace from string fields."""
        if isinstance(v, str):
            return v.strip()
        return str(v)
