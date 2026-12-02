"""Dataset manifest tracking for reproducible data ingestion runs."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class DatasetManifest(BaseModel):
    """Manifest describing an ingestion execution run and its output artifacts."""

    dataset_name: str = Field(
        ...,
        description="Name of the processed dataset (e.g. MedQuAD, BioASQ, PubMed-NCBI)",
    )
    dataset_version: str = Field(
        default="1.0.0",
        description="Dataset version identifier",
    )
    source_url: str = Field(
        ...,
        description="Official source URL or repository link",
    )
    license_declaration: str = Field(
        ...,
        description="Declared copyright or license (e.g. CC BY 4.0, NLM Terms)",
    )
    retrieval_timestamp: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(),
        description="UTC timestamp when the ingestion run concluded",
    )
    input_record_count: int = Field(
        default=0,
        ge=0,
        description="Total records read from raw source files",
    )
    successfully_processed_count: int = Field(
        default=0,
        ge=0,
        description="Valid records written to processed output",
    )
    duplicate_count: int = Field(
        default=0,
        ge=0,
        description="Duplicate records detected and excluded",
    )
    skipped_record_count: int = Field(
        default=0,
        ge=0,
        description="Records intentionally skipped (e.g. removed answers, empty body)",
    )
    error_count: int = Field(
        default=0,
        ge=0,
        description="Records that failed schema validation or parsing",
    )
    output_file_path: str = Field(
        default="",
        description="Relative or canonical path to generated JSONL file",
    )
    sha256_checksum: str = Field(
        default="",
        description="SHA-256 hash of the generated output file",
    )
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional run breakdown (skipped reasons, category counts, etc.)",
    )


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 checksum of a file.

    Args:
        file_path: Path to the target file.

    Returns:
        Hexadecimal SHA-256 checksum string. Empty string if file doesn't exist.
    """
    if not file_path.exists() or not file_path.is_file():
        return ""

    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_manifest(manifest: DatasetManifest, target_path: Path) -> Path:
    """Save dataset manifest as indented JSON.

    Args:
        manifest: DatasetManifest instance to persist.
        target_path: Destination JSON file path.

    Returns:
        Path where manifest was saved.
    """
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(manifest.model_dump(), f, indent=2, ensure_ascii=False)
    return target_path
