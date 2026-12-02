"""CLI script to ingest MedQuAD medical XML datasets.

Usage:
    python backend/scripts/ingest_medical.py [--input-dir PATH] [--max-files N]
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
    parser = argparse.ArgumentParser(description="Evidentara Medical (MedQuAD) Ingestion Runner")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Custom path to raw MedQuAD directory containing XML files",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional limit on number of XML files to process",
    )

    args = parser.parse_args()
    pipeline = IngestionPipeline(backend_root=backend_dir)

    custom_input = Path(args.input_dir) if args.input_dir else None
    logger.info("Executing Evidentara Medical (MedQuAD) Data Ingestion...")

    manifest, qa_report, doc_report = pipeline.run_medical_ingestion(
        input_dir=custom_input,
        max_files=args.max_files,
    )

    print("\n" + "=" * 60)
    print("EVIDENTARA MEDICAL INGESTION COMPLETE")
    print("=" * 60)
    print(f"Manifest Dataset:      {manifest.dataset_name} ({manifest.dataset_version})")
    print(f"Total Input Scanned:   {manifest.input_record_count}")
    print(f"Valid Documents:       {doc_report.valid_records}")
    print(f"Valid QA Pairs:        {qa_report.valid_records}")
    print(f"Duplicates Excluded:   {manifest.duplicate_count}")
    print(f"Skipped Records:       {manifest.skipped_record_count}")
    print(f"Output Documents:      {manifest.output_file_path}")
    print(f"SHA-256 Checksum:      {manifest.sha256_checksum[:24]}...")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
