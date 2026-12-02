"""Pipeline manager providing cached access to Medical, Biomedical, and Mixed pipelines."""

from __future__ import annotations

import threading
from typing import Any

from app.core.logger import app_logger
from app.pipelines.biomedical_pipeline import BiomedicalPipeline
from app.pipelines.medical_pipeline import MedicalPipeline
from app.pipelines.mixed_pipeline import MixedPipeline


class RetrievalPipelineManager:
    """Thread-safe singleton holding initialized retrieval pipelines."""

    _instance: RetrievalPipelineManager | None = None
    _lock = threading.RLock()

    def __init__(self) -> None:
        """Initialize PipelineManager with lazy-loaded pipeline instances."""
        self._medical_pipeline: MedicalPipeline | None = None
        self._biomedical_pipeline: BiomedicalPipeline | None = None
        self._mixed_pipeline: MixedPipeline | None = None
        self._init_lock = threading.RLock()

    @classmethod
    def get_instance(cls) -> RetrievalPipelineManager:
        """Get or create singleton manager instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def get_medical_pipeline(self) -> MedicalPipeline:
        """Retrieve cached MedicalPipeline, initializing if necessary."""
        with self._init_lock:
            if self._medical_pipeline is None:
                app_logger.info("Initializing cached MedicalPipeline...")
                self._medical_pipeline = MedicalPipeline()
                if self._medical_pipeline.is_index_built():
                    self._medical_pipeline.load_indexes()
            return self._medical_pipeline

    def get_biomedical_pipeline(self) -> BiomedicalPipeline:
        """Retrieve cached BiomedicalPipeline, initializing if necessary."""
        with self._init_lock:
            if self._biomedical_pipeline is None:
                app_logger.info("Initializing cached BiomedicalPipeline...")
                self._biomedical_pipeline = BiomedicalPipeline()
                if self._biomedical_pipeline.is_index_built():
                    self._biomedical_pipeline.load_indexes()
            return self._biomedical_pipeline

    def get_mixed_pipeline(self) -> MixedPipeline:
        """Retrieve MixedPipeline wrapping the cached singletons."""
        with self._init_lock:
            if self._mixed_pipeline is None:
                med = self.get_medical_pipeline()
                bio = self.get_biomedical_pipeline()
                self._mixed_pipeline = MixedPipeline()
                self._mixed_pipeline.medical = med
                self._mixed_pipeline.biomedical = bio
            return self._mixed_pipeline

    def get_status(self) -> dict[str, Any]:
        """Collect diagnostic status across all pipelines without forcing index loading."""
        med_pipe = self._medical_pipeline or MedicalPipeline()
        bio_pipe = self._biomedical_pipeline or BiomedicalPipeline()

        med_status = med_pipe.get_status()
        bio_status = bio_pipe.get_status()

        med_manifest = med_status.get("manifest", {})
        bio_manifest = bio_status.get("manifest", {})

        return {
            "medical": {
                "domain": "medical",
                "is_built": med_status["is_built"],
                "is_loaded": med_status["is_loaded"],
                "chunk_count": med_manifest.get("chunk_count", 0),
                "document_count": med_manifest.get("unique_document_count", med_manifest.get("document_count", 0)),
                "embedding_model": med_manifest.get("embedding_model", ""),
                "index_date": med_manifest.get("created_at_utc", med_manifest.get("created_at", "")),
                "manifest_valid": bool(med_manifest),
                "index_path": med_status["index_directory"],
            },
            "biomedical": {
                "domain": "biomedical",
                "is_built": bio_status["is_built"],
                "is_loaded": bio_status["is_loaded"],
                "chunk_count": bio_manifest.get("chunk_count", 0),
                "document_count": bio_manifest.get("unique_document_count", bio_manifest.get("document_count", 0)),
                "embedding_model": bio_manifest.get("embedding_model", ""),
                "index_date": bio_manifest.get("created_at_utc", bio_manifest.get("created_at", "")),
                "manifest_valid": bool(bio_manifest),
                "index_path": bio_status["index_directory"],
            },
        }


def get_pipeline_manager() -> RetrievalPipelineManager:
    """Convenience helper to obtain pipeline manager."""
    return RetrievalPipelineManager.get_instance()
