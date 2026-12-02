"""Canonical Question-Answer Record schema for Evidentara.

Represents benchmark evaluation pairs or reference QA records.
Kept strictly separate from the document retrieval corpus to prevent test contamination.
"""

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

RecordDomain = Literal["medical", "biomedical"]


class QuestionAnswerRecord(BaseModel):
    """Normalized question-answer benchmark record."""

    model_config = ConfigDict(extra="ignore")

    record_id: str = Field(
        ...,
        description="Deterministic unique record identifier (e.g. qa_med_medquad_a1b2c3d4)",
        min_length=3,
    )
    domain: RecordDomain = Field(
        ...,
        description="Knowledge domain: 'medical' or 'biomedical'",
    )
    question: str = Field(
        ...,
        description="Clinical or biomedical inquiry text",
        min_length=1,
    )
    answer: str | None = Field(
        default=None,
        description="Comprehensive reference answer (e.g. MedQuAD answer text)",
    )
    question_type: str | None = Field(
        default=None,
        description="Categorical question classification (e.g. treatment, diagnosis, factoid, summary, yesno)",
    )
    question_focus: str | None = Field(
        default=None,
        description="Primary medical/biomedical entity or condition focus (e.g. Asthma, BRCA1)",
    )
    ideal_answer: str | None = Field(
        default=None,
        description="BioASQ ideal answer summary or synthesis",
    )
    exact_answer: Any | None = Field(
        default=None,
        description="BioASQ exact answer (e.g. 'yes'/'no', entity name, list of entities)",
    )
    pmid: str | None = Field(
        default=None,
        description="Associated PubMed ID if applicable",
    )
    supporting_snippets: list[str] = Field(
        default_factory=list,
        description="Literature snippets cited as ground-truth evidence",
    )
    source_name: str = Field(
        ...,
        description="Originating source or authority",
        min_length=1,
    )
    source_url: str | None = Field(
        default=None,
        description="Canonical URL of question origin if available",
    )
    source_dataset: str = Field(
        ...,
        description="Source dataset name (e.g. MedQuAD, BioASQ-14b)",
        min_length=1,
    )
    license: str = Field(
        default="Unknown / Restricted",
        description="Dataset license declaration (e.g. CC BY 4.0)",
    )
    publication_date: str | None = Field(
        default=None,
        description="Publication or update date",
    )
    retrieved_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(),
        description="UTC timestamp of ingestion",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Auxiliary metadata (UMLS CUIs, semantic types, question IDs, etc.)",
    )

    @field_validator("question", "source_name", "source_dataset", mode="before")
    @classmethod
    def strip_whitespace(cls, v: Any) -> str:
        """Strip leading/trailing whitespace from string fields."""
        if isinstance(v, str):
            return v.strip()
        return str(v)
