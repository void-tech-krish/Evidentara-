"""End-to-end ingestion pipeline coordinating loaders, normalization, and JSONL persistence."""

import json
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import BaseModel

from app.core.config import get_settings
from app.ingestion.loaders.biomedical_bioasq import BioASQLoader
from app.ingestion.loaders.medical_medquad import MedQuADLoader
from app.ingestion.loaders.pubmed_eutils import PubMedEUtilsFetcher
from app.ingestion.manifest import DatasetManifest, compute_file_sha256, save_manifest
from app.ingestion.schemas.document import DocumentRecord
from app.ingestion.schemas.question_answer import QuestionAnswerRecord
from app.ingestion.validators.dataset_validator import DatasetValidator, ValidationReport


class IngestionPipeline:
    """Orchestrates dataset loading, cleaning, validation, and JSONL persistence."""

    def __init__(self, backend_root: Path | None = None) -> None:
        self.settings = get_settings()
        self.backend_root = backend_root or self.settings.BACKEND_ROOT

        self.raw_medical_dir = self.backend_root / "data" / "raw" / "medical"
        self.raw_biomedical_dir = self.backend_root / "data" / "raw" / "biomedical"

        self.processed_medical_dir = self.backend_root / "data" / "processed" / "medical"
        self.processed_biomedical_dir = self.backend_root / "data" / "processed" / "biomedical"

        self.reports_dir = self.backend_root / "research" / "dataset_reports"

        # Ensure directories exist
        for d in [
            self.processed_medical_dir,
            self.processed_biomedical_dir,
            self.reports_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def write_jsonl(records: list[BaseModel | dict[str, Any]], output_path: Path) -> Path:
        """Write list of Pydantic models or dicts to JSONL with UTF-8 encoding.

        Args:
            records: Items to write.
            output_path: Target .jsonl file path.

        Returns:
            Output Path.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for rec in records:
                if isinstance(rec, BaseModel):
                    line = rec.model_dump_json(exclude_none=True)
                else:
                    line = json.dumps(rec, ensure_ascii=False)
                f.write(line + "\n")
        return output_path

    def run_medical_ingestion(
        self,
        input_dir: Path | None = None,
        max_files: int | None = None,
    ) -> tuple[DatasetManifest, ValidationReport, ValidationReport]:
        """Execute Medical (MedQuAD) dataset ingestion.

        Produces:
        - `backend/data/processed/medical/medical_qa.jsonl`
        - `backend/data/processed/medical/medical_documents.jsonl`
        - `backend/data/processed/medical/medical_manifest.json`
        """
        source_dir = input_dir or (self.raw_medical_dir / "medquad")
        logger.info(f"Starting Medical ingestion from {source_dir}...")

        loader = MedQuADLoader(raw_data_dir=source_dir)
        qa_records, doc_records, manifest = loader.load_directory(
            directory_path=source_dir,
            max_files=max_files,
        )

        qa_path = self.processed_medical_dir / "medical_qa.jsonl"
        doc_path = self.processed_medical_dir / "medical_documents.jsonl"

        self.write_jsonl(qa_records, qa_path)
        self.write_jsonl(doc_records, doc_path)

        manifest.output_file_path = str(doc_path.relative_to(self.backend_root))
        manifest.sha256_checksum = compute_file_sha256(doc_path)
        manifest.details["qa_output_file"] = str(qa_path.relative_to(self.backend_root))
        manifest.details["qa_sha256"] = compute_file_sha256(qa_path)
        manifest.details["qa_count"] = len(qa_records)
        manifest.details["doc_count"] = len(doc_records)

        manifest_path = self.processed_medical_dir / "medical_manifest.json"
        save_manifest(manifest, manifest_path)
        logger.info(f"Medical manifest persisted to {manifest_path}")

        # Run validations
        qa_report = DatasetValidator.validate_jsonl_file(qa_path, expected_type="qa")
        doc_report = DatasetValidator.validate_jsonl_file(doc_path, expected_type="documents")

        # Save validation report markdown
        report_md = DatasetValidator.generate_markdown_report(doc_report)
        report_path = self.reports_dir / "medical_documents_validation_report.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_md)

        return manifest, qa_report, doc_report

    def run_biomedical_ingestion(
        self,
        bioasq_file: Path | None = None,
        pubmed_file: Path | None = None,
        pubmed_query: str | None = None,
        pubmed_limit: int = 100,
    ) -> tuple[DatasetManifest, ValidationReport, ValidationReport]:
        """Execute Biomedical (BioASQ + PubMed) dataset ingestion.

        Produces:
        - `backend/data/processed/biomedical/biomedical_qa.jsonl`
        - `backend/data/processed/biomedical/biomedical_documents.jsonl`
        - `backend/data/processed/biomedical/biomedical_manifest.json`
        """
        all_qa: list[QuestionAnswerRecord] = []
        all_docs: list[DocumentRecord] = []
        manifest_details: dict[str, Any] = {}

        # 1. Process BioASQ if file supplied or present
        bioasq_target = (
            Path(bioasq_file).resolve()
            if bioasq_file
            else (self.raw_biomedical_dir / "bioasq" / "bioasq_sample.json")
        )
        if bioasq_target.exists():
            logger.info(f"Processing BioASQ from {bioasq_target}...")
            bioasq_loader = BioASQLoader()
            bio_qa, bio_snip_docs, bio_manifest = bioasq_loader.load_file(bioasq_target)
            all_qa.extend(bio_qa)
            all_docs.extend(bio_snip_docs)
            manifest_details["bioasq"] = bio_manifest.details
        else:
            logger.warning(f"No BioASQ dataset file found at {bioasq_target}. Proceeding with literature fetch.")

        # 2. Process PubMed (check local file first or execute query)
        local_pubmed = (
            Path(pubmed_file).resolve()
            if pubmed_file
            else (self.raw_biomedical_dir / "pubmed" / "pubmed_starter_sample.jsonl")
        )
        if local_pubmed and local_pubmed.exists() and not pubmed_query:
            logger.info(f"Loading local PubMed literature from {local_pubmed}...")
            pubmed_fetcher = PubMedEUtilsFetcher()
            pubmed_docs = pubmed_fetcher.load_local_file(local_pubmed)
            all_docs.extend(pubmed_docs)
            manifest_details["pubmed"] = {
                "source_file": str(local_pubmed.resolve().relative_to(self.backend_root.resolve())),
                "records_loaded": len(pubmed_docs),
            }
        elif pubmed_query:
            logger.info(f"Processing PubMed literature with query: '{pubmed_query}'...")
            pubmed_fetcher = PubMedEUtilsFetcher()
            pubmed_docs, pub_manifest = pubmed_fetcher.search_and_fetch(
                query=pubmed_query,
                max_records=pubmed_limit,
            )
            all_docs.extend(pubmed_docs)
            manifest_details["pubmed"] = pub_manifest.details

        qa_path = self.processed_biomedical_dir / "biomedical_qa.jsonl"
        doc_path = self.processed_biomedical_dir / "biomedical_documents.jsonl"

        self.write_jsonl(all_qa, qa_path)
        self.write_jsonl(all_docs, doc_path)

        manifest = DatasetManifest(
            dataset_name="BioASQ-PubMed-Biomedical",
            dataset_version="Phase2-Composite",
            source_url="https://participants-area.bioasq.org/ & https://pubmed.ncbi.nlm.nih.gov/",
            license_declaration="BioASQ Challenge License / NLM Terms and Conditions",
            input_record_count=len(all_qa) + len(all_docs),
            successfully_processed_count=len(all_docs),
            output_file_path=str(doc_path.relative_to(self.backend_root)),
            sha256_checksum=compute_file_sha256(doc_path),
            details={
                "qa_output_file": str(qa_path.relative_to(self.backend_root)),
                "qa_sha256": compute_file_sha256(qa_path),
                "qa_count": len(all_qa),
                "doc_count": len(all_docs),
                **manifest_details,
            },
        )

        manifest_path = self.processed_biomedical_dir / "biomedical_manifest.json"
        save_manifest(manifest, manifest_path)
        logger.info(f"Biomedical manifest persisted to {manifest_path}")

        # Run validations
        qa_report = DatasetValidator.validate_jsonl_file(qa_path, expected_type="qa")
        doc_report = DatasetValidator.validate_jsonl_file(doc_path, expected_type="documents")

        # Save validation report markdown
        report_md = DatasetValidator.generate_markdown_report(doc_report)
        report_path = self.reports_dir / "biomedical_documents_validation_report.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_md)

        return manifest, qa_report, doc_report
