"""Unit tests for schema and dataset validation auditing."""

import json
from pathlib import Path

from app.ingestion.schemas.document import DocumentRecord
from app.ingestion.validators.dataset_validator import DatasetValidator
from app.ingestion.validators.schema_validator import SchemaValidator


def test_schema_validator_url() -> None:
    """Test URL validity checks."""
    assert SchemaValidator.is_valid_url("https://pubmed.ncbi.nlm.nih.gov/29087512/") is True
    assert SchemaValidator.is_valid_url("http://medlineplus.gov/ency/article/001.htm") is True
    assert SchemaValidator.is_valid_url("not-a-valid-url") is False
    assert SchemaValidator.is_valid_url(None) is False
    assert SchemaValidator.is_valid_url("") is False


def test_schema_validator_document() -> None:
    """Test DocumentRecord validation."""
    valid_data = {
        "record_id": "doc_med_001",
        "domain": "medical",
        "title": "Hypertension Guidelines",
        "text": "Hypertension is defined as blood pressure above 130/80 mmHg.",
        "source_name": "AHA",
        "source_url": "https://heart.org/guidelines",
        "source_dataset": "AHA-Guidelines",
    }
    doc, errors = SchemaValidator.validate_document(valid_data)
    assert doc is not None
    assert len(errors) == 0

    # Test invalid: empty text
    invalid_data = valid_data.copy()
    invalid_data["text"] = "   "
    doc_bad, errors_bad = SchemaValidator.validate_document(invalid_data)
    assert doc_bad is None
    assert any("empty" in e.lower() or "character" in e.lower() for e in errors_bad)


def test_schema_validator_qa() -> None:
    """Test QuestionAnswerRecord validation."""
    valid_qa = {
        "record_id": "qa_bio_001",
        "domain": "biomedical",
        "question": "What is PCR?",
        "source_name": "NCBI",
        "source_dataset": "BioASQ",
    }
    qa, errors = SchemaValidator.validate_qa_record(valid_qa)
    assert qa is not None
    assert len(errors) == 0

    # Test invalid: missing question
    invalid_qa = valid_qa.copy()
    invalid_qa["question"] = ""
    qa_bad, errors_bad = SchemaValidator.validate_qa_record(invalid_qa)
    assert qa_bad is None
    assert len(errors_bad) > 0


def test_dataset_validator_jsonl(tmp_path: Path) -> None:
    """Test auditing a JSONL file with valid records, duplicates, and errors."""
    jsonl_file = tmp_path / "test_corpus.jsonl"

    rec1 = DocumentRecord(
        record_id="doc_med_1",
        domain="medical",
        title="Doc 1",
        text="Content 1",
        source_name="NIH",
        source_dataset="MedQuAD",
        license="CC BY 4.0",
    ).model_dump()

    rec2_dup = DocumentRecord(
        record_id="doc_med_1",  # Duplicate ID
        domain="medical",
        title="Doc 1",
        text="Content 1",
        source_name="NIH",
        source_dataset="MedQuAD",
        license="CC BY 4.0",
    ).model_dump()

    rec3_bad_url = DocumentRecord(
        record_id="doc_med_3",
        domain="medical",
        title="Doc 3",
        text="Content 3",
        source_name="CDC",
        source_url="invalid_url_no_scheme",
        source_dataset="CDC",
        license="Public Domain",
    ).model_dump()

    lines = [
        json.dumps(rec1),
        json.dumps(rec2_dup),
        json.dumps(rec3_bad_url),
        "{invalid json line",
    ]
    jsonl_file.write_text("\n".join(lines), encoding="utf-8")

    report = DatasetValidator.validate_jsonl_file(jsonl_file, expected_type="documents")

    assert report.total_records == 4
    assert report.valid_records == 1
    assert report.duplicate_records == 1
    assert report.invalid_source_urls == 1
    assert report.missing_required_fields >= 1
    assert "CC BY 4.0" in report.license_distribution

    # Test markdown report rendering
    md = DatasetValidator.generate_markdown_report(report)
    assert "# Dataset Validation Report:" in md
    assert "Total Records" in md
    assert "License Distribution" in md
