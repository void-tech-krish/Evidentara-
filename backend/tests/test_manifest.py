"""Unit tests for dataset manifest generation and sha256 checksumming."""

import hashlib
import json
from pathlib import Path

from app.ingestion.manifest import DatasetManifest, compute_file_sha256, save_manifest


def test_compute_file_sha256(tmp_path: Path) -> None:
    """Test SHA-256 calculation for existing and missing files."""
    test_file = tmp_path / "sample.txt"
    content = b"Evidentara Phase 2 Dataset Verification"
    test_file.write_bytes(content)

    expected_hash = hashlib.sha256(content).hexdigest()
    actual_hash = compute_file_sha256(test_file)

    assert actual_hash == expected_hash

    # Missing file returns empty string
    missing_file = tmp_path / "does_not_exist.txt"
    assert compute_file_sha256(missing_file) == ""


def test_save_and_load_manifest(tmp_path: Path) -> None:
    """Test manifest persistence and JSON formatting."""
    manifest = DatasetManifest(
        dataset_name="MedQuAD",
        dataset_version="47k",
        source_url="https://github.com/abachaa/MedQuAD",
        license_declaration="CC BY 4.0",
        input_record_count=100,
        successfully_processed_count=85,
        duplicate_count=5,
        skipped_record_count=10,
        output_file_path="data/processed/medical/medical_documents.jsonl",
        sha256_checksum="abcdef123456",
        details={"focus_terms": ["Asthma", "Diabetes"]},
    )

    manifest_path = tmp_path / "test_manifest.json"
    saved_path = save_manifest(manifest, manifest_path)

    assert saved_path.exists()

    with open(saved_path, encoding="utf-8") as f:
        data = json.load(f)

    loaded = DatasetManifest.model_validate(data)
    assert loaded.dataset_name == "MedQuAD"
    assert loaded.successfully_processed_count == 85
    assert loaded.details["focus_terms"] == ["Asthma", "Diabetes"]
