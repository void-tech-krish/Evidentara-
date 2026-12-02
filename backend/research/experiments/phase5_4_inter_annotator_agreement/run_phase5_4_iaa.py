"""Phase 5.4 Inter-Annotator Agreement, Disagreement Analysis, and Adjudication CLI.

Enforces mandatory Phase 5.3 pre-flight validation prior to computing any IAA statistics.
When pre-flight validation fails, stops statistical agreement analysis, preserves existing
files immutably, writes explicit BLOCKED_PREFLIGHT / not_estimable outputs, and exits 0
only with --allow-blocked (or exits 2 otherwise to alert CI/pipeline callers).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.verification.inter_annotator_agreement import run_phase5_4_pipeline  # noqa: E402

DEFAULT_PHASE5_3_DIR = BACKEND_ROOT / "research" / "experiments" / "phase5_3_human_annotation"
DEFAULT_OUT_DIR = BACKEND_ROOT / "research" / "experiments" / "phase5_4_inter_annotator_agreement"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Evidentara Phase 5.4 IAA & Adjudication pipeline")
    parser.add_argument("--phase5-3-dir", type=Path, default=DEFAULT_PHASE5_3_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reviewer-a", type=Path, default=None)
    parser.add_argument("--reviewer-b", type=Path, default=None)
    parser.add_argument(
        "--allow-blocked",
        action="store_true",
        help="Exit 0 even when pre-flight stops IAA calculation cleanly.",
    )
    args = parser.parse_args()

    result = run_phase5_4_pipeline(
        phase5_3_dir=args.phase5_3_dir,
        out_dir=args.out_dir,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        reviewer_a_path=args.reviewer_a,
        reviewer_b_path=args.reviewer_b,
    )
    print(
        json.dumps(
            {
                "preflight_passed": result["preflight"]["preflight_passed"],
                "blockers": result["preflight"]["blockers"],
                "manifest": result["manifest"],
            },
            indent=2,
        )
    )
    if not result["preflight"]["preflight_passed"] and not args.allow_blocked:
        sys.exit(2)


if __name__ == "__main__":
    main()
