"""CLI script to audit and validate processed Medical and Biomedical datasets.

Usage:
    python backend/scripts/validate_datasets.py [--reports-dir PATH]
"""

import argparse
import sys
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.ingestion.validators.dataset_validator import DatasetValidator


def main() -> None:
    parser = argparse.ArgumentParser(description="Evidentara Processed Dataset Validator")
    parser.add_argument(
        "--reports-dir",
        type=str,
        default=None,
        help="Directory to save generated markdown validation audit reports",
    )

    args = parser.parse_args()
    reports_dir = Path(args.reports_dir) if args.reports_dir else (backend_dir / "research" / "dataset_reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    processed_dir = backend_dir / "data" / "processed"
    target_files = [
        ("medical", "documents", processed_dir / "medical" / "medical_documents.jsonl"),
        ("medical", "qa", processed_dir / "medical" / "medical_qa.jsonl"),
        ("biomedical", "documents", processed_dir / "biomedical" / "biomedical_documents.jsonl"),
        ("biomedical", "qa", processed_dir / "biomedical" / "biomedical_qa.jsonl"),
    ]

    print("\n" + "=" * 70)
    print("EVIDENTARA DATASET COMPLIANCE AND VALIDATION AUDIT")
    print("=" * 70)

    for domain, expected_type, path in target_files:
        if not path.exists():
            print(f"[-] {domain.upper()} {expected_type.upper()}: No file found at {path.name}")
            continue

        report = DatasetValidator.validate_jsonl_file(path, expected_type=expected_type)  # type: ignore[arg-type]
        report_md = DatasetValidator.generate_markdown_report(report)

        report_file = reports_dir / f"{domain}_{expected_type}_validation_report.md"
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(report_md)

        pass_rate = (report.valid_records / max(report.total_records, 1)) * 100
        print(f"[+] {domain.upper()} {expected_type.upper()}:")
        print(f"    Records:     {report.total_records} (Valid: {report.valid_records} / {pass_rate:.1f}%)")
        print(f"    Duplicates:  {report.duplicate_records}")
        print(f"    Empty/Err:   {report.empty_documents + report.missing_required_fields}")
        print(f"    Report:      {report_file.name}")

    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
