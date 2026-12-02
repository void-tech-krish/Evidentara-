"""Annotation Validation & Canonical Dataset Builder CLI (Evidentara Phase 5.3).

Validates completed Annotator A, Annotator B, and Adjudication CSV/JSONL files
against the Phase 5.3 eligible pair catalog and writes the canonical analysis-ready
dataset without merging raw annotator labels or fabricating missing entries.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow standalone execution from repository root or experiment directory
REPO_ROOT = Path(__file__).resolve().parents[4]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.verification.human_annotation import (  # noqa: E402
    ANNOTATION_GUIDELINE_VERSION,
    AnnotationValidationError,
    build_canonical_analysis_dataset,
    load_annotation_records,
    validate_annotation_file,
    write_jsonl_rows,
)

DEFAULT_DIR = BACKEND_ROOT / "research" / "experiments" / "phase5_3_human_annotation"


def run_validation(
    base_dir: Path = DEFAULT_DIR,
    annotator_a_file: Path | None = None,
    annotator_b_file: Path | None = None,
    adjudication_file: Path | None = None,
) -> dict:
    """Validate annotation files and rebuild canonical_annotation_dataset.jsonl."""
    eligible_path = base_dir / "eligible_pairs_catalog.jsonl"
    if not eligible_path.is_file():
        raise FileNotFoundError(f"Eligible pairs catalog not found at {eligible_path}")

    eligible_pairs = load_annotation_records(eligible_path)
    pair_lookup = {str(p["pair_id"]): p for p in eligible_pairs}

    file_a = annotator_a_file or (base_dir / "annotator_A_template.csv")
    file_b = annotator_b_file or (base_dir / "annotator_B_template.csv")
    file_adj = adjudication_file or (base_dir / "adjudication_template.csv")

    res_a = validate_annotation_file(file_a, pair_lookup=pair_lookup, expected_annotator_id="ANNOTATOR_A")
    res_b = validate_annotation_file(file_b, pair_lookup=pair_lookup, expected_annotator_id="ANNOTATOR_B")

    adj_records = load_annotation_records(file_adj) if file_adj.is_file() else []

    canonical = build_canonical_analysis_dataset(
        eligible_pairs=eligible_pairs,
        annotator_a_records=res_a["completed_records"],
        annotator_b_records=res_b["completed_records"],
        adjudication_records=adj_records,
    )

    canonical_path = base_dir / "canonical_annotation_dataset.jsonl"
    size_bytes, sha256 = write_jsonl_rows(canonical["records"], canonical_path)

    return {
        "guideline_version": ANNOTATION_GUIDELINE_VERSION,
        "dataset_status": canonical["dataset_status"],
        "summary": canonical["summary"],
        "annotator_a_validation": {
            "completed": res_a["completed_count"],
            "pending": res_a["pending_count"],
            "missing": len(res_a["missing_pair_ids"]),
        },
        "annotator_b_validation": {
            "completed": res_b["completed_count"],
            "pending": res_b["pending_count"],
            "missing": len(res_b["missing_pair_ids"]),
        },
        "canonical_dataset_path": str(canonical_path.as_posix()),
        "canonical_size_bytes": size_bytes,
        "canonical_sha256": sha256,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Phase 5.3 human annotation files")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--annotator-a", type=Path, default=None)
    parser.add_argument("--annotator-b", type=Path, default=None)
    parser.add_argument("--adjudication", type=Path, default=None)
    args = parser.parse_args()

    try:
        report = run_validation(
            base_dir=args.dir,
            annotator_a_file=args.annotator_a,
            annotator_b_file=args.annotator_b,
            adjudication_file=args.adjudication,
        )
        print(json.dumps(report, indent=2))
    except (AnnotationValidationError, FileNotFoundError, ValueError) as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
