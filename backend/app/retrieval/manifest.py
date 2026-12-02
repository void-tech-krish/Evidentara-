"""Index manifest and data integrity verification for Evidentara.

Manages index metadata, schema validation, and source file SHA-256 checksum tracking
to prevent silently loading stale or out-of-sync retrieval indexes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.logger import app_logger


def compute_file_sha256(file_path: Path | str) -> str:
    """Calculate SHA-256 hexadecimal digest for a file."""
    path = Path(file_path).resolve()
    if not path.exists():
        return ""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


@dataclass
class IndexManifest:
    """Structured metadata manifest for an indexed domain corpus."""

    domain: str
    source_dataset_name: str
    source_file_path: str
    source_file_sha256: str
    source_document_count: int
    unique_document_count: int
    chunk_count: int
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    embedding_dimension: int
    faiss_index_type: str
    created_at_utc: str
    software_versions: dict[str, str]
    index_files: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Convert manifest to dict."""
        return asdict(self)


def create_index_manifest(
    domain: str,
    source_dataset_name: str,
    source_file_path: Path | str,
    source_document_count: int,
    unique_document_count: int,
    chunk_count: int,
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
    embedding_dimension: int,
    faiss_index_type: str,
    index_files: dict[str, str],
    software_versions: dict[str, str] | None = None,
) -> IndexManifest:
    """Generate IndexManifest with source file SHA-256 and UTC timestamp."""
    src = Path(source_file_path).resolve()
    sha = compute_file_sha256(src)

    versions = software_versions or {
        "python": "3.12.3",
        "faiss": "1.16.0",
        "sentence_transformers": "6.3.0",
        "rank_bm25": "0.2.2",
    }

    return IndexManifest(
        domain=domain,
        source_dataset_name=source_dataset_name,
        source_file_path=str(src),
        source_file_sha256=sha,
        source_document_count=source_document_count,
        unique_document_count=unique_document_count,
        chunk_count=chunk_count,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_model=embedding_model,
        embedding_dimension=embedding_dimension,
        faiss_index_type=faiss_index_type,
        created_at_utc=datetime.now(UTC).isoformat(),
        software_versions=versions,
        index_files=index_files,
    )


def save_index_manifest(manifest: IndexManifest, target_file: Path | str) -> None:
    """Save manifest to JSON file."""
    path = Path(target_file).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, indent=2)
    app_logger.info("Saved {dom} index manifest to {path}", dom=manifest.domain, path=path)


def load_and_verify_index_manifest(
    manifest_file: Path | str,
    check_source_freshness: bool = True,
) -> tuple[dict[str, Any], bool, str]:
    """Load index manifest and optionally verify that source file checksum has not changed.

    Returns:
        tuple (manifest_data, is_valid, message)
    """
    path = Path(manifest_file).resolve()
    if not path.exists():
        return {}, False, f"Index manifest not found at {path}"

    with path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    if not check_source_freshness:
        return manifest, True, "Manifest loaded (freshness check bypassed)"

    source_path = Path(manifest.get("source_file_path", ""))
    if not source_path.exists():
        return manifest, False, f"Source dataset file no longer exists at {source_path}"

    current_sha = compute_file_sha256(source_path)
    recorded_sha = manifest.get("source_file_sha256", "")

    if current_sha != recorded_sha:
        msg = (
            f"Stale index detected for domain '{manifest.get('domain')}'. "
            f"Source file checksum changed ({current_sha[:12]}... != {recorded_sha[:12]}...). "
            "Please rebuild the index using python scripts/build_retrieval_indexes.py --force"
        )
        app_logger.warning(msg)
        return manifest, False, msg

    return manifest, True, "Index manifest verified; source checksum matches recorded signature."
