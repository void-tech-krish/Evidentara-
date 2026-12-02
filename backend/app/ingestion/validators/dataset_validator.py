"""Dataset validator and audit reporter for processed JSONL corpora."""

import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.ingestion.validators.schema_validator import SchemaValidator


class ValidationReport(BaseModel):
    """Structured audit report evaluating an ingested dataset."""

    file_path: str = Field(..., description="Path to validated JSONL file")
    domain: str = Field(default="unknown", description="Dominant domain (medical or biomedical)")
    dataset_type: Literal["documents", "qa", "mixed", "unknown"] = Field(
        default="unknown",
        description="Corpus type: documents or QA",
    )
    total_records: int = Field(default=0, ge=0)
    valid_records: int = Field(default=0, ge=0)
    missing_required_fields: int = Field(default=0, ge=0)
    duplicate_records: int = Field(default=0, ge=0)
    empty_documents: int = Field(default=0, ge=0)
    invalid_source_urls: int = Field(default=0, ge=0)
    missing_attribution: int = Field(default=0, ge=0)
    license_distribution: dict[str, int] = Field(default_factory=dict)
    question_type_distribution: dict[str, int] = Field(default_factory=dict)
    domain_distribution: dict[str, int] = Field(default_factory=dict)
    errors_sample: list[str] = Field(default_factory=list)


class DatasetValidator:
    """Validates processed JSONL files and generates compliance reports."""

    @staticmethod
    def validate_jsonl_file(
        file_path: Path,
        expected_type: Literal["documents", "qa", "auto"] = "auto",
    ) -> ValidationReport:
        """Audit a processed JSONL dataset and compile quality metrics.

        Args:
            file_path: Path to the JSONL dataset file.
            expected_type: 'documents', 'qa', or 'auto' to infer from fields.

        Returns:
            ValidationReport detailing health, schema adherence, and distributions.
        """
        report = ValidationReport(file_path=str(file_path))

        if not file_path.exists() or not file_path.is_file():
            report.errors_sample.append(f"File not found: {file_path}")
            return report

        seen_record_ids: set[str] = set()
        seen_content_hashes: set[str] = set()
        licenses = Counter()
        qtypes = Counter()
        domains = Counter()

        with open(file_path, encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                clean_line = line.strip()
                if not clean_line:
                    continue

                report.total_records += 1

                try:
                    data: dict[str, Any] = json.loads(clean_line)
                except json.JSONDecodeError as e:
                    report.missing_required_fields += 1
                    if len(report.errors_sample) < 10:
                        report.errors_sample.append(f"Line {line_idx}: Invalid JSON syntax - {str(e)}")
                    continue

                # Infer record type if auto
                is_qa = "question" in data
                rec_type = "qa" if is_qa else "documents"
                if report.dataset_type == "unknown":
                    report.dataset_type = rec_type
                elif report.dataset_type != rec_type:
                    report.dataset_type = "mixed"

                # Check duplicate by record_id
                is_duplicate = False
                rec_id = str(data.get("record_id", ""))
                if rec_id:
                    if rec_id in seen_record_ids:
                        report.duplicate_records += 1
                        is_duplicate = True
                    else:
                        seen_record_ids.add(rec_id)
                else:
                    report.missing_required_fields += 1

                # Check content hash for near-duplicate text
                content_key = str(data.get("question") or data.get("text") or "").strip().lower()
                if content_key:
                    if content_key in seen_content_hashes:
                        if not is_duplicate:
                            report.duplicate_records += 1
                            is_duplicate = True
                    else:
                        seen_content_hashes.add(content_key)
                else:
                    report.empty_documents += 1

                # Check source attribution and URL
                source_name = str(data.get("source_name", "")).strip()
                if not source_name:
                    report.missing_attribution += 1

                source_url = data.get("source_url")
                if source_url and not SchemaValidator.is_valid_url(source_url):
                    report.invalid_source_urls += 1

                # Track distributions
                lic = str(data.get("license") or "Undeclared").strip()
                licenses[lic] += 1

                dom = str(data.get("domain") or "unknown").strip()
                domains[dom] += 1

                if is_qa:
                    qt = str(data.get("question_type") or "unspecified").strip().lower()
                    qtypes[qt] += 1

                # Schema validation
                if is_qa:
                    _, errs = SchemaValidator.validate_qa_record(data)
                else:
                    _, errs = SchemaValidator.validate_document(data)

                if errs:
                    report.missing_required_fields += 1
                    if len(report.errors_sample) < 10:
                        report.errors_sample.append(f"Line {line_idx} ({rec_id}): {'; '.join(errs)}")
                elif not is_duplicate:
                    report.valid_records += 1

        report.license_distribution = dict(licenses)
        report.question_type_distribution = dict(qtypes)
        report.domain_distribution = dict(domains)
        if domains:
            report.domain = domains.most_common(1)[0][0]

        return report

    @staticmethod
    def generate_markdown_report(report: ValidationReport) -> str:
        """Format a ValidationReport into an academic markdown summary."""
        lines = [
            f"# Dataset Validation Report: {Path(report.file_path).name}",
            f"- **Target File:** `{report.file_path}`",
            f"- **Corpus Type:** `{report.dataset_type}` | **Primary Domain:** `{report.domain}`",
            f"- **Total Records:** {report.total_records}",
            f"- **Valid Records:** {report.valid_records} ({round(report.valid_records / max(report.total_records, 1) * 100, 1)}%)",
            f"- **Duplicates Identified:** {report.duplicate_records}",
            f"- **Missing Required Fields / Schema Errors:** {report.missing_required_fields}",
            f"- **Empty Documents:** {report.empty_documents}",
            f"- **Invalid Source URLs:** {report.invalid_source_urls}",
            f"- **Missing Attribution:** {report.missing_attribution}",
            "",
            "## License Distribution",
        ]
        for lic, count in report.license_distribution.items():
            lines.append(f"- **{lic}**: {count} records")

        if report.question_type_distribution:
            lines.extend(["", "## Question Type Distribution"])
            for qt, count in report.question_type_distribution.items():
                lines.append(f"- `{qt}`: {count}")

        if report.domain_distribution:
            lines.extend(["", "## Domain Distribution"])
            for dom, count in report.domain_distribution.items():
                lines.append(f"- `{dom}`: {count}")

        if report.errors_sample:
            lines.extend(["", "## Sample Validation Issues (First 10)"])
            for err in report.errors_sample:
                lines.append(f"- {err}")

        return "\n".join(lines)
