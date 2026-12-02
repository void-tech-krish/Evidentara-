"""Evidentara data ingestion package.

Handles medical and biomedical dataset loading, cleaning, normalization,
manifest generation, and schema validation.
"""

from app.ingestion.loaders.biomedical_bioasq import BioASQLoader
from app.ingestion.loaders.medical_medquad import MedQuADLoader
from app.ingestion.loaders.pubmed_eutils import PubMedEUtilsFetcher
from app.ingestion.manifest import DatasetManifest, compute_file_sha256, save_manifest
from app.ingestion.normalization.biomedical_normalizer import BiomedicalNormalizer
from app.ingestion.normalization.medical_normalizer import MedicalNormalizer
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.schemas.document import DocumentRecord, RecordDomain, RecordType
from app.ingestion.schemas.question_answer import QuestionAnswerRecord
from app.ingestion.validators.dataset_validator import DatasetValidator, ValidationReport
from app.ingestion.validators.schema_validator import SchemaValidator

__all__ = [
    "BioASQLoader",
    "BiomedicalNormalizer",
    "DatasetManifest",
    "DatasetValidator",
    "DocumentRecord",
    "IngestionPipeline",
    "MedQuADLoader",
    "MedicalNormalizer",
    "PubMedEUtilsFetcher",
    "QuestionAnswerRecord",
    "RecordDomain",
    "RecordType",
    "SchemaValidator",
    "ValidationReport",
    "compute_file_sha256",
    "save_manifest",
]
