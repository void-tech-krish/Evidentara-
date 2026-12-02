"""Reviewer onboarding, blind package distribution, tracking, and validation for Phase 5.3.

Enforces strict research integrity guarantees:
- Keeps Reviewer A (200) and Reviewer B (200) submissions strictly independent (400 total expected).
- Rejects fabricated, AI-generated, duplicate, cross-mixed, or prediction-leaking submissions.
- Preserves raw reviewer files immutably and stores validation reports separately.
- Tracks Pool A (independent RAG corpus) and Pool B (Phase 5.2D dev audit) provenance internally
  without exposing pool identity, strata, or model signals in reviewer-facing packages.
- Marks human_annotation_status='completed' only when both reviewers are verified/confirmed
  AND all 400 valid independent annotations have been received.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.verification.human_annotation import (
    ANNOTATION_GUIDELINE_VERSION,
    DISALLOWED_AI_ANNOTATOR_MARKERS,
    PROHIBITED_ANNOTATOR_FIELDS,
    AnnotationValidationError,
    load_annotation_records,
    validate_annotation_record,
    write_csv_rows,
)

REGISTER_COLUMNS: list[str] = [
    "reviewer_id",
    "reviewer_name",
    "academic_qualification",
    "relevant_biomedical_experience",
    "institution_or_affiliation",
    "qualification_verified",
    "conflict_of_interest_declared",
    "confidentiality_acknowledged",
    "assigned_pair_count",
    "assignment_status",
    "onboarding_date",
    "submission_status",
    "reviewer_confirmation_method",
    "confirmation_method",
    "reviewer_confirmation_status",
    "confirmation_source",
    "confirmation_recorded_by",
    "confirmation_recorded_at",
    "reviewer_coordination_status",
    "reviewer_assignment_status",
    "qualification_verification_notes",
]

TRANSCRIPTION_COLUMNS: list[str] = [
    "pair_id",
    "primary_label",
    "evidence_support",
    "rationale",
    "supporting_quote",
    "conflicting_quote",
    "reviewer_id",
    "transcription_method",
    "reviewer_confirmation_status",
]

TRACKER_COLUMNS: list[str] = [
    "pair_id",
    "pmid",
    "reviewer_A_status",
    "reviewer_B_status",
    "pair_completion_status",
    "reviewer_A_primary_label",
    "reviewer_B_primary_label",
    "validation_status",
    "notes",
]

REVIEWER_SLOT_IDS: dict[str, set[str]] = {
    "A": {"BIO_REVIEWER_A", "ANNOTATOR_A"},
    "B": {"BIO_REVIEWER_B", "ANNOTATOR_B"},
}

SLOT_PLACEHOLDER_IDS: dict[str, str] = {
    "A": "BIO_REVIEWER_A",
    "B": "BIO_REVIEWER_B",
}

SLOT_TEMPLATE_NAMES: dict[str, tuple[str, str]] = {
    "A": ("annotator_A_template.csv", "annotator_A_template.jsonl"),
    "B": ("annotator_B_template.csv", "annotator_B_template.jsonl"),
}


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val or "").strip().lower() in {"true", "1", "yes"}


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_initial_register_rows(pair_count: int = 200) -> list[dict[str, Any]]:
    """Return unverified initial register rows for BIO_REVIEWER_A and BIO_REVIEWER_B."""
    return [
        {
            "reviewer_id": SLOT_PLACEHOLDER_IDS[slot],
            "reviewer_name": "",
            "academic_qualification": "",
            "relevant_biomedical_experience": "",
            "institution_or_affiliation": "",
            "qualification_verified": "false",
            "conflict_of_interest_declared": "false",
            "confidentiality_acknowledged": "false",
            "assigned_pair_count": str(pair_count),
            "assignment_status": "pending_confirmation",
            "onboarding_date": "",
            "submission_status": "pending",
            "reviewer_confirmation_method": "",
            "confirmation_method": "",
            "reviewer_confirmation_status": "pending",
            "confirmation_source": "",
            "confirmation_recorded_by": "",
            "confirmation_recorded_at": "",
            "reviewer_coordination_status": "pending",
            "reviewer_assignment_status": "pending",
            "qualification_verification_notes": "",
        }
        for slot in ("A", "B")
    ]


def record_face_to_face_confirmation(
    register_rows: list[dict[str, str]],
    *,
    confirmation_recorded_by: str = "project_owner",
    confirmation_source: str = "project_owner_attestation",
    confirmed_at: str | None = None,
    qualification_verification_notes: str = (
        "Participation confirmed face-to-face by project_owner; academic qualifications, "
        "biomedical research experience, COI declaration, and confidentiality acknowledgment "
        "not yet verified or documented."
    ),
) -> list[dict[str, str]]:
    """Record face-to-face participation confirmation without falsely marking qualifications verified."""
    ts = confirmed_at or datetime.now(UTC).astimezone().isoformat()
    updated: list[dict[str, str]] = []
    for row in register_rows:
        new_row = dict(row)
        new_row["reviewer_confirmation_method"] = "face_to_face"
        new_row["confirmation_method"] = "face_to_face"
        new_row["reviewer_confirmation_status"] = "confirmed"
        new_row["confirmation_source"] = confirmation_source
        new_row["confirmation_recorded_by"] = confirmation_recorded_by
        new_row["confirmation_recorded_at"] = ts
        new_row["reviewer_coordination_status"] = "completed"
        new_row["reviewer_assignment_status"] = "completed"
        if not _parse_bool(new_row.get("qualification_verified")):
            new_row["qualification_verification_notes"] = qualification_verification_notes
        updated.append(new_row)
    return updated


def import_transcribed_face_to_face_records(
    template_path: str | Path,
    transcribed_records: list[dict[str, Any]],
    slot: str,
    pair_lookup: dict[str, dict[str, Any]],
    out_csv_path: str | Path,
) -> dict[str, Any]:
    """Import owner/reviewer-verified face-to-face or handwritten records into a reviewer CSV package.

    Preserves exact original reviewer judgments, requires explicit annotation_source and
    verified_by in {'project_owner', reviewer slot IDs} with transcription_verified=True,
    and leaves any unsubmitted pairs strictly 'pending' (never fabricates missing labels).
    """
    norm_slot = slot.strip().upper()
    if norm_slot not in REVIEWER_SLOT_IDS:
        raise ValueError(f"Invalid reviewer slot '{slot}'. Expected 'A' or 'B'.")

    allowed_verifiers = {"project_owner"} | REVIEWER_SLOT_IDS[norm_slot]
    template_rows = load_annotation_records(template_path)
    if not template_rows:
        raise AnnotationValidationError(f"Empty base template at {template_path}")

    transcribed_by_pid: dict[str, dict[str, Any]] = {}
    sources_seen: set[str] = set()
    verifiers_seen: set[str] = set()

    for idx, rec in enumerate(transcribed_records, start=1):
        pid = str(rec.get("pair_id", "") or "").strip()
        if not pid or pid not in pair_lookup:
            raise AnnotationValidationError(f"Transcribed row {idx} references unknown pair_id '{pid}'.")
        if pid in transcribed_by_pid:
            raise AnnotationValidationError(f"Duplicate transcribed entry for pair_id '{pid}'.")

        source = str(rec.get("annotation_source") or rec.get("transcription_method") or "").strip()
        if not source:
            raise AnnotationValidationError(f"Missing annotation_source / transcription_method for transcribed pair '{pid}'.")

        rev_id = str(rec.get("reviewer_id", "") or "").strip()
        if rev_id and rev_id not in REVIEWER_SLOT_IDS[norm_slot]:
            raise AnnotationValidationError(
                f"Transcribed pair '{pid}' reviewer_id '{rev_id}' does not match slot {norm_slot}."
            )

        rev_conf = str(rec.get("reviewer_confirmation_status", "") or "").strip().lower()
        verifier = str(rec.get("verified_by", "") or "").strip()
        has_flag_verification = _parse_bool(rec.get("transcription_verified")) and verifier in allowed_verifiers
        has_reviewer_confirmation = rev_conf == "confirmed" and rev_id in REVIEWER_SLOT_IDS[norm_slot]
        if not (has_flag_verification or has_reviewer_confirmation):
            raise AnnotationValidationError(
                f"Transcribed pair '{pid}' requires verified confirmation (either transcription_verified=true by {sorted(allowed_verifiers)} or reviewer_confirmation_status='confirmed' with matching reviewer_id)."
            )

        sources_seen.add(source)
        verifiers_seen.add(verifier or rev_id)
        transcribed_by_pid[pid] = dict(rec)

    merged_rows: list[dict[str, Any]] = []
    fieldnames = list(template_rows[0].keys())
    imported_count = 0
    pending_count = 0

    for base_row in template_rows:
        pid = str(base_row["pair_id"])
        row = dict(base_row)
        if pid in transcribed_by_pid:
            t = transcribed_by_pid[pid]
            for col in (
                "primary_label",
                "evidence_support",
                "rationale",
                "supporting_quote",
                "conflicting_quote",
                "uncertainty_reason",
                "annotated_at",
                "review_status",
            ):
                if col in t and str(t[col] or "").strip():
                    row[col] = str(t[col]).strip()
            if str(t.get("review_status", "")).strip() == "":
                row["review_status"] = "completed"
            validate_annotation_record(row, pair_lookup=pair_lookup)
            imported_count += 1
        else:
            pending_count += 1
        merged_rows.append(row)

    out_path = Path(out_csv_path)
    size_bytes, sha256 = write_csv_rows(merged_rows, fieldnames, out_path)
    return {
        "slot": norm_slot,
        "output_csv_path": str(out_path.as_posix()),
        "size_bytes": size_bytes,
        "sha256": sha256,
        "imported_completed_count": imported_count,
        "remaining_pending_count": pending_count,
        "annotation_sources": sorted(sources_seen),
        "verified_by": sorted(verifiers_seen),
    }


def load_assignment_register(register_path: Path) -> list[dict[str, str]]:
    """Read reviewer assignment register CSV."""
    with open(register_path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def is_reviewer_confirmed_and_qualified(row: dict[str, Any]) -> bool:
    """Return True only when all qualification, COI, confidentiality, and identity checks are confirmed."""
    required_text = (
        "reviewer_id",
        "reviewer_name",
        "academic_qualification",
        "relevant_biomedical_experience",
        "institution_or_affiliation",
        "onboarding_date",
    )
    if any(not str(row.get(k, "")).strip() for k in required_text):
        return False
    if str(row.get("assignment_status", "")).strip().lower() != "confirmed":
        return False
    return (
        _parse_bool(row.get("qualification_verified"))
        and _parse_bool(row.get("conflict_of_interest_declared"))
        and _parse_bool(row.get("confidentiality_acknowledged"))
    )


def validate_reviewer_submission(
    file_path: str | Path,
    slot: str,
    pair_lookup: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Validate a single reviewer's returned CSV/JSONL submission without modifying raw rows.

    Enforces:
    - Exact 200 pair_id coverage (no missing, unexpected, or duplicate pair_ids).
    - Strict slot identity consistency (all rows match the slot's reviewer ID and never mix A/B or AI IDs).
    - Zero prohibited model/sidecar/pool leakage columns.
    - Full schema, rationale, timestamp, and verbatim quote traceability for completed rows.
    - Pending rows remain cleanly unannotated.
    """
    norm_slot = slot.strip().upper()
    if norm_slot not in REVIEWER_SLOT_IDS:
        raise ValueError(f"Invalid reviewer slot '{slot}'. Expected 'A' or 'B'.")

    path = Path(file_path)
    records = load_annotation_records(path)
    allowed_ids = REVIEWER_SLOT_IDS[norm_slot]
    other_ids = REVIEWER_SLOT_IDS["B" if norm_slot == "A" else "A"]

    prohibited_found: list[str] = []
    if records:
        prohibited_found = sorted(PROHIBITED_ANNOTATOR_FIELDS.intersection(records[0].keys()))

    seen_pair_ids: set[str] = set()
    duplicate_pair_ids: list[str] = []
    unexpected_pair_ids: list[str] = []
    identity_mismatch_errors: list[dict[str, Any]] = []
    row_errors: list[dict[str, Any]] = []
    seen_ids_in_file: set[str] = set()

    completed_records: list[dict[str, Any]] = []
    pending_records: list[dict[str, Any]] = []

    seen_pairs_for_schema: set[tuple[str, str]] = set()

    for idx, rec in enumerate(records, start=1):
        pid = str(rec.get("pair_id", "") or "").strip()
        ann_id = str(rec.get("annotator_id", "") or "").strip()

        if pid:
            if pid in seen_pair_ids:
                duplicate_pair_ids.append(pid)
            seen_pair_ids.add(pid)
            if pid not in pair_lookup:
                unexpected_pair_ids.append(pid)

        # Row-level prohibited field check (handles JSONL heterogeneous keys)
        row_leaked = PROHIBITED_ANNOTATOR_FIELDS.intersection(rec.keys())
        if row_leaked:
            prohibited_found = sorted(set(prohibited_found) | row_leaked)

        # Identity checks: reject empty, AI markers, cross-reviewer IDs, and mixed IDs within one file
        if not ann_id:
            identity_mismatch_errors.append({"row": idx, "pair_id": pid, "error": "Missing annotator_id."})
        else:
            seen_ids_in_file.add(ann_id)
            lower_ann = ann_id.lower()
            if any(marker in lower_ann for marker in DISALLOWED_AI_ANNOTATOR_MARKERS):
                identity_mismatch_errors.append(
                    {"row": idx, "pair_id": pid, "error": f"Disallowed AI/model annotator_id '{ann_id}'."}
                )
            elif ann_id in other_ids or ann_id not in allowed_ids:
                identity_mismatch_errors.append(
                    {
                        "row": idx,
                        "pair_id": pid,
                        "error": f"Reviewer slot {norm_slot} mismatch: got '{ann_id}', expected one of {sorted(allowed_ids)}.",
                    }
                )

        try:
            state = validate_annotation_record(rec, pair_lookup=pair_lookup, seen_pairs=seen_pairs_for_schema)
            if state == "pending":
                pending_records.append(rec)
            else:
                completed_records.append(rec)
        except AnnotationValidationError as exc:
            row_errors.append({"row": idx, "pair_id": pid, "error": str(exc)})

    if len(seen_ids_in_file) > 1:
        identity_mismatch_errors.append(
            {
                "row": None,
                "pair_id": None,
                "error": f"Mixed annotator_id values within single file: {sorted(seen_ids_in_file)}.",
            }
        )

    missing_pair_ids = sorted(set(pair_lookup.keys()) - seen_pair_ids)
    file_integrity_passed = (
        not prohibited_found
        and not duplicate_pair_ids
        and not unexpected_pair_ids
        and not missing_pair_ids
        and not identity_mismatch_errors
        and not row_errors
        and len(records) == len(pair_lookup)
    )
    submission_complete = file_integrity_passed and len(completed_records) == len(pair_lookup) and not pending_records

    return {
        "guideline_version": ANNOTATION_GUIDELINE_VERSION,
        "slot": norm_slot,
        "reviewer_id": SLOT_PLACEHOLDER_IDS[norm_slot],
        "file_path": str(path.as_posix()),
        "size_bytes": path.stat().st_size,
        "sha256": _file_sha256(path),
        "total_rows": len(records),
        "expected_pair_count": len(pair_lookup),
        "valid_completed_count": len(completed_records),
        "pending_count": len(pending_records),
        "invalid_row_count": len(row_errors) + len(identity_mismatch_errors),
        "missing_pair_ids": missing_pair_ids,
        "unexpected_pair_ids": sorted(set(unexpected_pair_ids)),
        "duplicate_pair_ids": sorted(set(duplicate_pair_ids)),
        "prohibited_columns_found": prohibited_found,
        "identity_mismatch_errors": identity_mismatch_errors,
        "row_errors": row_errors,
        "file_integrity_passed": file_integrity_passed,
        "submission_complete": submission_complete,
        "completed_records": completed_records,
    }


def archive_raw_submission(source_path: Path, raw_dir: Path, slot: str) -> tuple[Path, str]:
    """Copy a raw reviewer submission immutably into raw_submissions/reviewer_{A|B}/."""
    dest_dir = raw_dir / f"reviewer_{slot.upper()}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    sha = _file_sha256(source_path)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    dest_path = dest_dir / f"{ts}_{sha[:8]}_{source_path.name}"
    shutil.copy2(source_path, dest_path)
    return dest_path, sha


def build_collection_state(
    register_rows: list[dict[str, str]],
    eligible_pairs: list[dict[str, Any]],
    validation_a: dict[str, Any],
    validation_b: dict[str, Any],
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build per-pair tracker rows and exact 400-submission collection status summary."""
    total_pairs = len(eligible_pairs)
    expected_per_reviewer = total_pairs
    total_expected = expected_per_reviewer * 2

    reg_by_id = {str(r.get("reviewer_id", "")).strip(): r for r in register_rows}
    qualified_a = is_reviewer_confirmed_and_qualified(reg_by_id.get("BIO_REVIEWER_A", {}))
    qualified_b = is_reviewer_confirmed_and_qualified(reg_by_id.get("BIO_REVIEWER_B", {}))
    qualified_experts_assigned = qualified_a and qualified_b
    confirmed_reviewer_count = int(qualified_a) + int(qualified_b)

    # Rejected submissions do not count toward accepted annotations
    accepted_a = (
        {str(r["pair_id"]): r for r in validation_a["completed_records"]}
        if validation_a["file_integrity_passed"]
        else {}
    )
    accepted_b = (
        {str(r["pair_id"]): r for r in validation_b["completed_records"]}
        if validation_b["file_integrity_passed"]
        else {}
    )

    reviewer_a_received = len(accepted_a)
    reviewer_b_received = len(accepted_b)
    total_received = reviewer_a_received + reviewer_b_received
    missing_a = expected_per_reviewer - reviewer_a_received
    missing_b = expected_per_reviewer - reviewer_b_received
    missing_total = total_expected - total_received
    invalid_rows = validation_a["invalid_row_count"] + validation_b["invalid_row_count"]

    fully_annotated = 0
    partially_annotated = 0
    unannotated = 0

    pool_counts: dict[str, dict[str, int]] = {}
    tracker_rows: list[dict[str, str]] = []

    for pair in eligible_pairs:
        pid = str(pair["pair_id"])
        pool = str(pair.get("corpus_pool", "unknown"))
        if pool not in pool_counts:
            pool_counts[pool] = {
                "total_pairs": 0,
                "fully_annotated_pairs": 0,
                "partially_annotated_pairs": 0,
                "unannotated_pairs": 0,
            }
        pool_counts[pool]["total_pairs"] += 1

        rec_a = accepted_a.get(pid)
        rec_b = accepted_b.get(pid)

        status_a = "completed" if rec_a else ("rejected_invalid" if not validation_a["file_integrity_passed"] else "pending")
        status_b = "completed" if rec_b else ("rejected_invalid" if not validation_b["file_integrity_passed"] else "pending")

        if rec_a and rec_b:
            pair_status = "fully_annotated"
            fully_annotated += 1
            pool_counts[pool]["fully_annotated_pairs"] += 1
        elif rec_a or rec_b:
            pair_status = "partially_annotated"
            partially_annotated += 1
            pool_counts[pool]["partially_annotated_pairs"] += 1
        else:
            pair_status = "unannotated"
            unannotated += 1
            pool_counts[pool]["unannotated_pairs"] += 1

        if not validation_a["file_integrity_passed"] or not validation_b["file_integrity_passed"]:
            val_status = "validation_errors_present"
        elif rec_a or rec_b:
            val_status = "validated_raw_immutable"
        else:
            val_status = "pending"

        tracker_rows.append(
            {
                "pair_id": pid,
                "pmid": str(pair.get("pmid", "")),
                "reviewer_A_status": status_a,
                "reviewer_B_status": status_b,
                "pair_completion_status": pair_status,
                "reviewer_A_primary_label": str(rec_a["primary_label"]) if rec_a else "",
                "reviewer_B_primary_label": str(rec_b["primary_label"]) if rec_b else "",
                "validation_status": val_status,
                "notes": "",
            }
        )

    is_complete = (
        qualified_experts_assigned
        and validation_a["submission_complete"]
        and validation_b["submission_complete"]
        and reviewer_a_received == expected_per_reviewer
        and reviewer_b_received == expected_per_reviewer
        and total_received == total_expected
        and fully_annotated == total_pairs
        and invalid_rows == 0
    )

    reg_a = reg_by_id.get("BIO_REVIEWER_A", {})
    reg_b = reg_by_id.get("BIO_REVIEWER_B", {})
    part_a_confirmed = str(reg_a.get("reviewer_confirmation_status", "")).strip().lower() == "confirmed"
    part_b_confirmed = str(reg_b.get("reviewer_confirmation_status", "")).strip().lower() == "confirmed"

    reviewer_a_reg_status = (
        "confirmed"
        if qualified_a
        else ("participation_confirmed_pending_qualification" if part_a_confirmed else "pending")
    )
    reviewer_b_reg_status = (
        "confirmed"
        if qualified_b
        else ("participation_confirmed_pending_qualification" if part_b_confirmed else "pending")
    )

    overall_status = (
        "COMPLETED"
        if is_complete
        else ("COMPLETED_WITH_LIMITATION" if (part_a_confirmed and part_b_confirmed) else "IN_PROGRESS")
    )
    conf_method = (
        reg_a.get("confirmation_method")
        or reg_b.get("confirmation_method")
        or reg_a.get("reviewer_confirmation_method")
        or reg_b.get("reviewer_confirmation_method")
        or None
    )
    conf_source = reg_a.get("confirmation_source") or reg_b.get("confirmation_source") or None

    status_summary = {
        "phase": "5.3",
        "phase5_3_overall_status": overall_status,
        "guideline_version": ANNOTATION_GUIDELINE_VERSION,
        "updated_at": datetime.now(UTC).isoformat(),
        "reviewer_coordination_status": "completed" if (part_a_confirmed and part_b_confirmed) else "pending",
        "reviewer_assignment_status": "completed",
        "human_annotation_status": "completed" if is_complete else "pending_human_annotation",
        "qualified_experts_assigned": qualified_experts_assigned,
        "confirmed_qualified_reviewers": confirmed_reviewer_count,
        "required_qualified_reviewers": 2,
        "reviewer_confirmation_method": conf_method,
        "confirmation_method": conf_method,
        "confirmation_source": conf_source,
        "reviewer_confirmation_status": "confirmed" if (part_a_confirmed and part_b_confirmed) else "pending",
        "reviewer_A_status": reviewer_a_reg_status,
        "reviewer_B_status": reviewer_b_reg_status,
        "reviewer_A_participation_confirmed": part_a_confirmed,
        "reviewer_B_participation_confirmed": part_b_confirmed,
        "total_pairs": total_pairs,
        "reviewer_A_expected": expected_per_reviewer,
        "reviewer_B_expected": expected_per_reviewer,
        "total_expected_annotations": total_expected,
        "annotations_received_count": total_received,
        "missing_annotation_submissions": missing_total,
        "reviewer_A_received": reviewer_a_received,
        "reviewer_B_received": reviewer_b_received,
        "total_received": total_received,
        "missing_reviewer_A": missing_a,
        "missing_reviewer_B": missing_b,
        "fully_annotated_pairs": fully_annotated,
        "partially_annotated_pairs": partially_annotated,
        "unannotated_pairs": unannotated,
        "invalid_annotation_rows": invalid_rows,
        "reviewer_A_validation_passed": validation_a["file_integrity_passed"],
        "reviewer_B_validation_passed": validation_b["file_integrity_passed"],
        "phase5_4_ready": is_complete,
        "inter_annotator_agreement_status": "ready_for_analysis" if is_complete else "not_estimable",
        "pool_provenance_internal": {
            "pool_a_independent_rag_corpus": pool_counts.get("independent_rag_corpus", {}),
            "pool_b_phase5_2d_dev_audit": pool_counts.get("phase5_2d_dev_audit", {}),
            "research_limitation_note": (
                "Pool B originates from BioNLI development evaluation and must not be represented as "
                "an independent test set or standalone calibration set."
            ),
        },
    }

    return tracker_rows, status_summary


def prepare_reviewer_collection_workspace(base_phase5_3_dir: Path) -> dict[str, Any]:
    """Create reviewer_collection/ packages, register, tracker, and status files from Phase 5.3 artifacts."""
    collection_dir = base_phase5_3_dir / "reviewer_collection"
    rev_a_dir = collection_dir / "reviewer_A"
    rev_b_dir = collection_dir / "reviewer_B"
    (collection_dir / "raw_submissions" / "reviewer_A").mkdir(parents=True, exist_ok=True)
    (collection_dir / "raw_submissions" / "reviewer_B").mkdir(parents=True, exist_ok=True)
    (collection_dir / "validation_reports").mkdir(parents=True, exist_ok=True)
    rev_a_dir.mkdir(parents=True, exist_ok=True)
    rev_b_dir.mkdir(parents=True, exist_ok=True)

    # Copy authoritative templates, guidelines, and schema verbatim into each reviewer package
    shared_docs = ("annotation_guidelines.md", "annotation_schema.json")
    for slot, target_dir in (("A", rev_a_dir), ("B", rev_b_dir)):
        for tpl_name in SLOT_TEMPLATE_NAMES[slot]:
            shutil.copy2(base_phase5_3_dir / tpl_name, target_dir / tpl_name)
        for doc_name in shared_docs:
            shutil.copy2(base_phase5_3_dir / doc_name, target_dir / doc_name)

    eligible_pairs = load_annotation_records(base_phase5_3_dir / "eligible_pairs_catalog.jsonl")
    pair_lookup = {str(p["pair_id"]): p for p in eligible_pairs}

    register_path = collection_dir / "reviewer_assignment_register.csv"
    if not register_path.exists():
        reg_rows = build_initial_register_rows(pair_count=len(eligible_pairs))
        write_csv_rows(reg_rows, REGISTER_COLUMNS, register_path)
    register_rows = load_assignment_register(register_path)

    val_a = validate_reviewer_submission(rev_a_dir / "annotator_A_template.csv", slot="A", pair_lookup=pair_lookup)
    val_b = validate_reviewer_submission(rev_b_dir / "annotator_B_template.csv", slot="B", pair_lookup=pair_lookup)

    tracker_rows, status_summary = build_collection_state(register_rows, eligible_pairs, val_a, val_b)
    write_csv_rows(tracker_rows, TRACKER_COLUMNS, collection_dir / "reviewer_collection_tracker.csv")
    (collection_dir / "annotation_collection_status.json").write_text(
        json.dumps(status_summary, indent=2) + "\n", encoding="utf-8"
    )
    return status_summary
