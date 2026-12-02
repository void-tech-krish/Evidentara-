"""Import owner/reviewer-verified face-to-face or handwritten annotation records (Phase 5.3).

Converts digitized manual annotations (JSONL or CSV) into a valid reviewer package CSV
without fabricating missing labels or overwriting original raw files.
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

from app.verification.human_annotation import load_annotation_records  # noqa: E402
from app.verification.reviewer_collection import import_transcribed_face_to_face_records  # noqa: E402

DEFAULT_PHASE5_3_DIR = BACKEND_ROOT / "research" / "experiments" / "phase5_3_human_annotation"


def main() -> None:
    parser = argparse.ArgumentParser(description="Import verified face-to-face/handwritten Phase 5.3 annotations")
    parser.add_argument("--slot", required=True, choices=["A", "B", "a", "b"])
    parser.add_argument("--input", required=True, type=Path, help="Transcribed CSV or JSONL with annotation_source & verified_by")
    parser.add_argument("--output", required=True, type=Path, help="Destination CSV path for validation")
    parser.add_argument("--dir", type=Path, default=DEFAULT_PHASE5_3_DIR)
    args = parser.parse_args()

    slot = args.slot.upper()
    tpl_name = f"annotator_{slot}_template.csv"
    template_path = args.dir / "reviewer_collection" / f"reviewer_{slot}" / tpl_name
    catalog = load_annotation_records(args.dir / "eligible_pairs_catalog.jsonl")
    pair_lookup = {str(p["pair_id"]): p for p in catalog}
    transcribed = load_annotation_records(args.input)

    summary = import_transcribed_face_to_face_records(
        template_path=template_path,
        transcribed_records=transcribed,
        slot=slot,
        pair_lookup=pair_lookup,
        out_csv_path=args.output,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
