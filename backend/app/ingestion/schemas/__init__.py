"""Canonical schemas package for Evidentara data ingestion."""

from app.ingestion.schemas.document import DocumentRecord, RecordDomain, RecordType
from app.ingestion.schemas.question_answer import QuestionAnswerRecord

__all__ = [
    "DocumentRecord",
    "QuestionAnswerRecord",
    "RecordDomain",
    "RecordType",
]
