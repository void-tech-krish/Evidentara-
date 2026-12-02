"""Submission Validation & Immutable Collection Tracker CLI for Evidentara Phase 5.3.

Validates returned Reviewer A and Reviewer B CSV/JSONL files independently, archives
immutable raw submissions with SHA-256 checksums, writes separate validation reports,
and updates reviewer_collection_tracker.csv and annotation_collection_status.json
without fabricating labels, auto-repairing errors, or merging A/B judgments.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.verification.human_annotation import load_annotation_records, write_csv_rows  # noqa: E402
from app.verification.reviewer_collection import (  # noqa: E402
    TRACKER_COLUMNS,
    archive_raw_submission,
    build_collection_state,
    load_assignment_register,
    validate_reviewer_submission,
)

DEFAULT_PHASE5_3_DIR = BACKEND_ROOT / "research" / "experiments" / "phase5_3_human_annotation"


def run_submission_validation(
    base_dir: Path = DEFAULT_PHASE5_3_DIR,
    reviewer_a_submission: Path | None = None,
    reviewer_b_submission: Path | None = None,
    archive_raw: bool = True,
) -> dict[str, Any]:
    """Validate Reviewer A & B submissions, save separate reports, and refresh tracker."""
    collection_dir = base_dir / "reviewer_collection"
    eligible_pairs = load_annotation_records(base_dir / "eligible_pairs_catalog.jsonl")
    pair_lookup = {str(p["pair_id"]): p for p in eligible_pairs}
    register_rows = load_assignment_register(collection_dir / "reviewer_assignment_register.csv")

    path_a = reviewer_a_submission or (collection_dir / "reviewer_A" / "annotator_A_template.csv")
    path_b = reviewer_b_submission or (collection_dir / "reviewer_B" / "annotator_B_template.csv")

    archived_paths: dict[str, str | None] = {"A": None, "B": None}
    if archive_raw and reviewer_a_submission is not None:
        dest_a, _ = archive_raw_submission(path_a, collection_dir / "raw_submissions", slot="A")
        archived_paths["A"] = str(dest_a.as_posix())
    if archive_raw and reviewer_b_submission is not None:
        dest_b, _ = archive_raw_submission(path_b, collection_dir / "raw_submissions", slot="B")
        archived_paths["B"] = str(dest_b.as_posix())

    val_a = validate_reviewer_submission(path_a, slot="A", pair_lookup=pair_lookup)
    val_b = validate_reviewer_submission(path_b, slot="B", pair_lookup=pair_lookup)

    reports_dir = collection_dir / "validation_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    for label, val, arch in (("A", val_a, archived_paths["A"]), ("B", val_b, archived_paths["B"])):
        serializable = {k: v for k, v in val.items() if k != "completed_records"}
        serializable["archived_raw_path"] = arch
        (reports_dir / f"reviewer_{label}_validation_report.json").write_text(
            json.dumps(serializable, indent=2) + "\n", encoding="utf-8"
        )

    tracker_rows, status_summary = build_collection_state(register_rows, eligible_pairs, val_a, val_b)
    write_csv_rows(tracker_rows, TRACKER_COLUMNS, collection_dir / "reviewer_collection_tracker.csv")
    (collection_dir / "annotation_collection_status.json").write_text(
        json.dumps(status_summary, indent=2) + "\n", encoding="utf-8"
    )
    return status_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Phase 5.3 Reviewer A/B submissions")
    parser.add_argument("--dir", type=Path, default=DEFAULT_PHASE5_3_DIR)
    parser.add_argument("--reviewer-a", type=Path, default=None)
    parser.add_argument("--reviewer-b", type=Path, default=None)
    parser.add_argument("--no-archive", action="store_true")
    args = parser.parse_args()

    summary = run_submission_validation(
        base_dir=args.dir,
        reviewer_a_submission=args.reviewer_a,
        reviewer_b_submission=args.reviewer_b,
        archive_raw=not args.no_archive,
    )
    print(json.dumps(summary, indent=2))
    if not (summary["reviewer_A_validation_passed"] and summary["reviewer_B_validation_passed"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
