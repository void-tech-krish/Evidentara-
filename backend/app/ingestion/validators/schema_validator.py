"""Schema validator for raw and intermediate ingestion records."""

from typing import Any
from urllib.parse import urlparse

from pydantic import ValidationError

from app.ingestion.schemas.document import DocumentRecord
from app.ingestion.schemas.question_answer import QuestionAnswerRecord


class SchemaValidator:
    """Validates records against canonical Evidentara Pydantic schemas."""

    @staticmethod
    def is_valid_url(url: str | None) -> bool:
        """Verify URL string has valid scheme and network location."""
        if not url:
            return False
        try:
            parsed = urlparse(url)
            return bool(parsed.scheme in {"http", "https"} and parsed.netloc)
        except Exception:
            return False

    @staticmethod
    def validate_document(data: dict[str, Any]) -> tuple[DocumentRecord | None, list[str]]:
        """Validate raw dictionary against DocumentRecord schema.

        Returns:
            Tuple of (DocumentRecord instance or None, list of validation error strings)
        """
        errors: list[str] = []
        try:
            doc = DocumentRecord.model_validate(data)
            if not doc.text.strip():
                errors.append("Document text is empty or whitespace.")
            if not doc.title.strip():
                errors.append("Document title is empty or whitespace.")
            if doc.source_url and not SchemaValidator.is_valid_url(doc.source_url):
                errors.append(f"Invalid source_url: {doc.source_url}")
            if errors:
                return None, errors
            return doc, []
        except ValidationError as e:
            for err in e.errors():
                loc = " -> ".join(str(item) for item in err.get("loc", []))
                errors.append(f"Field '{loc}': {err.get('msg', 'validation error')}")
            return None, errors
        except Exception as e:
            return None, [f"Unexpected validation error: {str(e)}"]

    @staticmethod
    def validate_qa_record(data: dict[str, Any]) -> tuple[QuestionAnswerRecord | None, list[str]]:
        """Validate raw dictionary against QuestionAnswerRecord schema.

        Returns:
            Tuple of (QuestionAnswerRecord instance or None, list of validation error strings)
        """
        errors: list[str] = []
        try:
            qa = QuestionAnswerRecord.model_validate(data)
            if not qa.question.strip():
                errors.append("Question text is empty or whitespace.")
            if qa.source_url and not SchemaValidator.is_valid_url(qa.source_url):
                errors.append(f"Invalid source_url: {qa.source_url}")
            if errors:
                return None, errors
            return qa, []
        except ValidationError as e:
            for err in e.errors():
                loc = " -> ".join(str(item) for item in err.get("loc", []))
                errors.append(f"Field '{loc}': {err.get('msg', 'validation error')}")
            return None, errors
        except Exception as e:
            return None, [f"Unexpected validation error: {str(e)}"]
