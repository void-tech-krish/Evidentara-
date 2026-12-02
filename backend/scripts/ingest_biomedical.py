"""CLI script to ingest BioASQ and PubMed biomedical literature datasets.

Usage:
    python backend/scripts/ingest_biomedical.py [--bioasq-file PATH] [--pubmed-query QUERY] [--pubmed-limit N]
"""

import argparse
import sys
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from loguru import logger

from app.ingestion.pipeline import IngestionPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Evidentara Biomedical (BioASQ + PubMed) Ingestion Runner")
    parser.add_argument(
        "--bioasq-file",
        type=str,
        default=None,
        help="Path to BioASQ training/benchmark JSON file",
    )
    parser.add_argument(
        "--pubmed-file",
        type=str,
        default=None,
        help="Path to pre-downloaded PubMed JSONL or XML file (e.g. data/raw/biomedical/pubmed/pubmed_starter_sample.jsonl)",
    )
    parser.add_argument(
        "--pubmed-query",
        type=str,
        default=None,
        help="Search query to retrieve PubMed abstracts via NCBI E-utilities (e.g. 'oncology immunotherapy')",
    )
    parser.add_argument(
        "--pubmed-limit",
        type=int,
        default=100,
        help="Maximum PubMed abstracts to retrieve (default: 100)",
    )

    args = parser.parse_args()
    pipeline = IngestionPipeline(backend_root=backend_dir)

    bioasq_path = Path(args.bioasq_file) if args.bioasq_file else None
    pubmed_path = Path(args.pubmed_file) if args.pubmed_file else None
    logger.info("Executing Evidentara Biomedical Data Ingestion...")

    manifest, qa_report, doc_report = pipeline.run_biomedical_ingestion(
        bioasq_file=bioasq_path,
        pubmed_file=pubmed_path,
        pubmed_query=args.pubmed_query,
        pubmed_limit=args.pubmed_limit,
    )

    print("\n" + "=" * 60)
    print("EVIDENTARA BIOMEDICAL INGESTION COMPLETE")
    print("=" * 60)
    print(f"Manifest Dataset:      {manifest.dataset_name} ({manifest.dataset_version})")
    print(f"Total Input Scanned:   {manifest.input_record_count}")
    print(f"Valid Documents:       {doc_report.valid_records}")
    print(f"Valid QA Pairs:        {qa_report.valid_records}")
    print(f"Output Documents:      {manifest.output_file_path}")
    print(f"SHA-256 Checksum:      {manifest.sha256_checksum[:24]}...")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
