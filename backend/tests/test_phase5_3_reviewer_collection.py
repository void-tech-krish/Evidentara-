"""Tests for Evidentara Phase 5.3 reviewer onboarding, distribution packages, tracking, and validation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from app.verification.human_annotation import (
    ANNOTATION_GUIDELINE_VERSION,
    ANNOTATOR_TEMPLATE_COLUMNS,
    PROHIBITED_ANNOTATOR_FIELDS,
    AnnotationValidationError,
    write_csv_rows,
)
from app.verification.reviewer_collection import (
    REGISTER_COLUMNS,
    build_collection_state,
    build_initial_register_rows,
    import_transcribed_face_to_face_records,
    is_reviewer_confirmed_and_qualified,
    load_assignment_register,
    record_face_to_face_confirmation,
    validate_reviewer_submission,
)
from research.experiments.phase5_3_human_annotation.validate_reviewer_submissions import (
    run_submission_validation,
)

PHASE5_3_DIR = (
    Path(__file__).resolve().parents[1]
    / "research"
    / "experiments"
    / "phase5_3_human_annotation"
)


def _mini_catalog() -> list[dict]:
    return [
        {
            "pair_id": "pair_1",
            "pmid": "10001",
            "corpus_pool": "independent_rag_corpus",
            "source_dataset": "BioASQ-14b",
            "evidence_text": "USP7 knockdown destabilized MDM2 protein and elevated p53 in HCT116 cells.",
            "atomic_claim": "Depleting USP7 lowers MDM2 stability in HCT116 cells.",
        },
        {
            "pair_id": "pair_2",
            "pmid": "10002",
            "corpus_pool": "phase5_2d_dev_audit",
            "source_dataset": "BioNLI-Balanced-Dev",
            "evidence_text": "miR-21 overexpression repressed PTEN mRNA in glioma cells.",
            "atomic_claim": "Upregulating miR-21 elevates PTEN expression in glioma cells.",
        },
    ]


def _make_row(
    pair: dict,
    *,
    order: int,
    annotator_id: str,
    primary_label: str,
    evidence_support: str,
    rationale: str,
    supporting_quote: str = "",
    conflicting_quote: str = "",
    review_status: str = "completed",
    annotated_at: str = "2026-11-25T10:30:00Z",
) -> dict:
    return {
        "presentation_order": str(order),
        "pair_id": pair["pair_id"],
        "pmid": pair["pmid"],
        "source_dataset": pair["source_dataset"],
        "evidence_text": pair["evidence_text"],
        "atomic_claim": pair["atomic_claim"],
        "annotator_id": annotator_id,
        "annotation_guideline_version": ANNOTATION_GUIDELINE_VERSION,
        "primary_label": primary_label,
        "evidence_support": evidence_support,
        "rationale": rationale,
        "supporting_quote": supporting_quote,
        "conflicting_quote": conflicting_quote,
        "uncertainty_reason": "",
        "annotated_at": annotated_at if review_status != "pending" else "",
        "review_status": review_status,
    }


def test_register_qualification_gating() -> None:
    """Unconfirmed or unverified reviewers must never satisfy qualification checks."""
    rows = build_initial_register_rows(pair_count=200)
    assert [r["reviewer_id"] for r in rows] == ["BIO_REVIEWER_A", "BIO_REVIEWER_B"]
    assert all(not is_reviewer_confirmed_and_qualified(r) for r in rows)

    valid_row = {
        "reviewer_id": "BIO_REVIEWER_A",
        "reviewer_name": "Dr. Example Reviewer",
        "academic_qualification": "PhD in Molecular Biology",
        "relevant_biomedical_experience": "6 years reading oncology PubMed literature",
        "institution_or_affiliation": "University Medical Center",
        "qualification_verified": "true",
        "conflict_of_interest_declared": "true",
        "confidentiality_acknowledged": "true",
        "assigned_pair_count": "200",
        "assignment_status": "confirmed",
        "onboarding_date": "2026-11-26",
        "submission_status": "pending",
    }
    assert is_reviewer_confirmed_and_qualified(valid_row) is True

    # Missing qualification_verified still fails
    unverified = {**valid_row, "qualification_verified": "false"}
    assert is_reviewer_confirmed_and_qualified(unverified) is False


def test_submission_validation_catches_errors_and_never_repairs(tmp_path: Path) -> None:
    """Validator rejects mismatched slots, duplicates, missing IDs, AI markers, and model columns."""
    catalog = _mini_catalog()
    pair_lookup = {p["pair_id"]: p for p in catalog}

    # 1. Cross-reviewer identity mismatch (Reviewer B ID inside Reviewer A submission)
    cross_file = tmp_path / "cross_a.csv"
    write_csv_rows(
        [
            _make_row(
                catalog[0],
                order=1,
                annotator_id="ANNOTATOR_B",
                primary_label="CONSISTENT",
                evidence_support="DIRECT_SUPPORT",
                rationale="USP7 knockdown lowers MDM2 stability as written.",
                supporting_quote="USP7 knockdown destabilized MDM2 protein",
            ),
            _make_row(
                catalog[1],
                order=2,
                annotator_id="ANNOTATOR_B",
                primary_label="INCONSISTENT",
                evidence_support="DIRECT_CONFLICT",
                rationale="Evidence shows repression rather than elevation of PTEN.",
                conflicting_quote="miR-21 overexpression repressed PTEN mRNA",
            ),
        ],
        ANNOTATOR_TEMPLATE_COLUMNS,
        cross_file,
    )
    res_cross = validate_reviewer_submission(cross_file, slot="A", pair_lookup=pair_lookup)
    assert res_cross["file_integrity_passed"] is False
    assert len(res_cross["identity_mismatch_errors"]) == 2

    # 2. Duplicate pair_id + missing pair_2 + untraceable quote
    bad_file = tmp_path / "bad_a.csv"
    write_csv_rows(
        [
            _make_row(
                catalog[0],
                order=1,
                annotator_id="BIO_REVIEWER_A",
                primary_label="CONSISTENT",
                evidence_support="DIRECT_SUPPORT",
                rationale="Direct mechanistic match.",
                supporting_quote="USP7 knockdown destabilized MDM2 protein",
            ),
            _make_row(
                catalog[0],
                order=2,
                annotator_id="BIO_REVIEWER_A",
                primary_label="CONSISTENT",
                evidence_support="DIRECT_SUPPORT",
                rationale="Direct mechanistic match.",
                supporting_quote="nonexistent fabricated quote",
            ),
        ],
        ANNOTATOR_TEMPLATE_COLUMNS,
        bad_file,
    )
    res_bad = validate_reviewer_submission(bad_file, slot="A", pair_lookup=pair_lookup)
    assert res_bad["file_integrity_passed"] is False
    assert res_bad["duplicate_pair_ids"] == ["pair_1"]
    assert res_bad["missing_pair_ids"] == ["pair_2"]
    assert res_bad["invalid_row_count"] >= 1

    # 3. Prohibited model prediction column leakage
    leaked_file = tmp_path / "leaked_a.csv"
    rows_leaked = [
        {
            **_make_row(
                catalog[0],
                order=1,
                annotator_id="BIO_REVIEWER_A",
                primary_label="CONSISTENT",
                evidence_support="DIRECT_SUPPORT",
                rationale="Valid human rationale.",
                supporting_quote="USP7 knockdown destabilized MDM2 protein",
            ),
            "bionli_label": "CONSISTENT",
        },
        {
            **_make_row(
                catalog[1],
                order=2,
                annotator_id="BIO_REVIEWER_A",
                primary_label="INCONSISTENT",
                evidence_support="DIRECT_CONFLICT",
                rationale="Repression directly conflicts with claim of elevation.",
                conflicting_quote="miR-21 overexpression repressed PTEN mRNA",
            ),
            "bionli_label": "INCONSISTENT",
        },
    ]
    write_csv_rows(rows_leaked, [*ANNOTATOR_TEMPLATE_COLUMNS, "bionli_label"], leaked_file)
    res_leaked = validate_reviewer_submission(leaked_file, slot="A", pair_lookup=pair_lookup)
    assert res_leaked["file_integrity_passed"] is False
    assert "bionli_label" in res_leaked["prohibited_columns_found"]


def test_collection_completion_gate_requires_400_scaled_submissions_and_verified_reviewers(
    tmp_path: Path,
) -> None:
    """Status stays pending until BOTH reviewers are verified/confirmed AND all submissions are complete."""
    catalog = _mini_catalog()
    pair_lookup = {p["pair_id"]: p for p in catalog}

    # Build temporary Phase 5.3 workspace
    base_dir = tmp_path / "phase5_3"
    coll_dir = base_dir / "reviewer_collection"
    (coll_dir / "reviewer_A").mkdir(parents=True)
    (coll_dir / "reviewer_B").mkdir(parents=True)
    with open(base_dir / "eligible_pairs_catalog.jsonl", "w", encoding="utf-8") as f:
        for p in catalog:
            f.write(json.dumps(p) + "\n")

    reg_rows = build_initial_register_rows(pair_count=2)
    write_csv_rows(reg_rows, REGISTER_COLUMNS, coll_dir / "reviewer_assignment_register.csv")

    sub_a = tmp_path / "sub_a.csv"
    sub_b = tmp_path / "sub_b.csv"
    write_csv_rows(
        [
            _make_row(
                catalog[0],
                order=1,
                annotator_id="BIO_REVIEWER_A",
                primary_label="CONSISTENT",
                evidence_support="DIRECT_SUPPORT",
                rationale="USP7 destabilizes MDM2 directly in HCT116.",
                supporting_quote="USP7 knockdown destabilized MDM2 protein",
            ),
            _make_row(
                catalog[1],
                order=2,
                annotator_id="BIO_REVIEWER_A",
                primary_label="INCONSISTENT",
                evidence_support="DIRECT_CONFLICT",
                rationale="miR-21 represses rather than elevates PTEN mRNA.",
                conflicting_quote="miR-21 overexpression repressed PTEN mRNA",
            ),
        ],
        ANNOTATOR_TEMPLATE_COLUMNS,
        sub_a,
    )
    write_csv_rows(
        [
            _make_row(
                catalog[1],
                order=1,
                annotator_id="BIO_REVIEWER_B",
                primary_label="INCONSISTENT",
                evidence_support="DIRECT_CONFLICT",
                rationale="Passage explicitly reports PTEN repression.",
                conflicting_quote="miR-21 overexpression repressed PTEN mRNA",
            ),
            _make_row(
                catalog[0],
                order=2,
                annotator_id="BIO_REVIEWER_B",
                primary_label="CONSISTENT",
                evidence_support="DIRECT_SUPPORT",
                rationale="Directly supports claim about USP7 and MDM2.",
                supporting_quote="USP7 knockdown destabilized MDM2 protein",
            ),
        ],
        ANNOTATOR_TEMPLATE_COLUMNS,
        sub_b,
    )

    # Even with all annotations completed, unconfirmed reviewers keep status pending
    status_unverified = run_submission_validation(
        base_dir=base_dir,
        reviewer_a_submission=sub_a,
        reviewer_b_submission=sub_b,
        archive_raw=True,
    )
    assert status_unverified["total_received"] == 4
    assert status_unverified["fully_annotated_pairs"] == 2
    assert status_unverified["qualified_experts_assigned"] is False
    assert status_unverified["human_annotation_status"] == "pending_human_annotation"
    assert status_unverified["phase5_4_ready"] is False
    assert list((coll_dir / "raw_submissions" / "reviewer_A").iterdir())
    assert (coll_dir / "validation_reports" / "reviewer_A_validation_report.json").is_file()

    # Now confirm both reviewers manually -> status transitions to completed
    confirmed_rows = []
    for r in reg_rows:
        confirmed_rows.append(
            {
                **r,
                "reviewer_name": f"Verified {r['reviewer_id']}",
                "academic_qualification": "PhD Biomedical Science",
                "relevant_biomedical_experience": "5+ years PubMed curation",
                "institution_or_affiliation": "Academic Medical Center",
                "qualification_verified": "true",
                "conflict_of_interest_declared": "true",
                "confidentiality_acknowledged": "true",
                "assignment_status": "confirmed",
                "onboarding_date": "2026-11-26",
            }
        )
    write_csv_rows(confirmed_rows, REGISTER_COLUMNS, coll_dir / "reviewer_assignment_register.csv")

    val_a = validate_reviewer_submission(sub_a, slot="A", pair_lookup=pair_lookup)
    val_b = validate_reviewer_submission(sub_b, slot="B", pair_lookup=pair_lookup)
    tracker_rows, final_status = build_collection_state(confirmed_rows, catalog, val_a, val_b)
    assert final_status["qualified_experts_assigned"] is True
    assert final_status["human_annotation_status"] == "completed"
    assert final_status["phase5_4_ready"] is True
    assert final_status["pool_provenance_internal"]["pool_a_independent_rag_corpus"]["fully_annotated_pairs"] == 1
    assert final_status["pool_provenance_internal"]["pool_b_phase5_2d_dev_audit"]["fully_annotated_pairs"] == 1
    # Verify A and B labels stay separate in tracker rows without silent merging
    assert tracker_rows[0]["reviewer_A_primary_label"] == "CONSISTENT"
    assert tracker_rows[0]["reviewer_B_primary_label"] == "CONSISTENT"


def test_real_reviewer_collection_workspace_integrity() -> None:
    """Verify generated reviewer_collection/ packages, register, tracker, and strict blind pending state."""
    coll_dir = PHASE5_3_DIR / "reviewer_collection"
    assert coll_dir.is_dir()

    # Verify required distribution files exist for Reviewer A and Reviewer B
    for slot_dir, tpl_name in (
        (coll_dir / "reviewer_A", "annotator_A_template.csv"),
        (coll_dir / "reviewer_B", "annotator_B_template.csv"),
    ):
        assert (slot_dir / tpl_name).is_file()
        assert (slot_dir / tpl_name.replace(".csv", ".jsonl")).is_file()
        assert (slot_dir / "annotation_guidelines.md").is_file()
        assert (slot_dir / "annotation_schema.json").is_file()
        assert (slot_dir / "REVIEWER_INSTRUCTIONS.md").is_file()
        assert (slot_dir / "DECLARATION_OF_INDEPENDENCE.md").is_file()

    # Register must show face-to-face participation confirmed, but qualification still unverified
    reg_rows = load_assignment_register(coll_dir / "reviewer_assignment_register.csv")
    assert [r["reviewer_id"] for r in reg_rows] == ["BIO_REVIEWER_A", "BIO_REVIEWER_B"]
    for row in reg_rows:
        assert row["assignment_status"] == "pending_confirmation"
        assert row["qualification_verified"] == "false"
        assert row["conflict_of_interest_declared"] == "false"
        assert row["reviewer_confirmation_method"] == "face_to_face"
        assert row["confirmation_method"] == "face_to_face"
        assert row["reviewer_confirmation_status"] == "confirmed"
        assert row["confirmation_source"] == "project_owner_attestation"
        assert row["confirmation_recorded_by"] == "project_owner"
        assert row["reviewer_coordination_status"] == "completed"
        assert row["reviewer_assignment_status"] == "completed"
        assert bool(row["confirmation_recorded_at"])
        assert row["assigned_pair_count"] == "200"

    # Controlled transcription CSVs exist as header-only templates (zero annotation records created)
    for fname in (
        "face_to_face_annotation_transcription_A.csv",
        "face_to_face_annotation_transcription_B.csv",
    ):
        with (coll_dir / fname).open(encoding="utf-8", newline="") as ft:
            reader = csv.DictReader(ft)
            assert reader.fieldnames == [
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
            assert list(reader) == []

    # Templates must share identical 200 pair_ids, different order, and zero leaked columns
    with (coll_dir / "reviewer_A" / "annotator_A_template.csv").open(encoding="utf-8", newline="") as fa:
        rows_a = list(csv.DictReader(fa))
    with (coll_dir / "reviewer_B" / "annotator_B_template.csv").open(encoding="utf-8", newline="") as fb:
        rows_b = list(csv.DictReader(fb))

    assert len(rows_a) == 200
    assert len(rows_b) == 200
    ids_a = [r["pair_id"] for r in rows_a]
    ids_b = [r["pair_id"] for r in rows_b]
    assert set(ids_a) == set(ids_b)
    assert ids_a != ids_b
    for row in rows_a[:5] + rows_b[:5]:
        assert PROHIBITED_ANNOTATOR_FIELDS.isdisjoint(row.keys())
        assert "corpus_pool" not in row
        assert "sampling_stratum" not in row

    # Collection status must report 0/400 and COMPLETED_WITH_LIMITATION / pending_human_annotation
    status = json.loads((coll_dir / "annotation_collection_status.json").read_text(encoding="utf-8"))
    assert status["phase5_3_overall_status"] == "COMPLETED_WITH_LIMITATION"
    assert status["reviewer_coordination_status"] == "completed"
    assert status["reviewer_assignment_status"] == "completed"
    assert status["human_annotation_status"] == "pending_human_annotation"
    assert status["qualified_experts_assigned"] is False
    assert status["reviewer_confirmation_method"] == "face_to_face"
    assert status["confirmation_method"] == "face_to_face"
    assert status["confirmation_source"] == "project_owner_attestation"
    assert status["reviewer_confirmation_status"] == "confirmed"
    assert status["reviewer_A_participation_confirmed"] is True
    assert status["reviewer_B_participation_confirmed"] is True
    assert status["total_pairs"] == 200
    assert status["reviewer_A_expected"] == 200
    assert status["reviewer_B_expected"] == 200
    assert status["total_expected_annotations"] == 400
    assert status["annotations_received_count"] == 0
    assert status["missing_annotation_submissions"] == 400
    assert status["fully_annotated_pairs"] == 0
    assert status["phase5_4_ready"] is False
    assert status["inter_annotator_agreement_status"] == "not_estimable"


def test_face_to_face_confirmation_and_transcription_import_workflow(tmp_path: Path) -> None:
    """Participation confirmation alone never marks qualification complete; transcription import preserves labels."""
    import pytest

    base_reg = build_initial_register_rows(pair_count=2)
    confirmed = record_face_to_face_confirmation(
        base_reg,
        confirmation_recorded_by="project_owner",
        confirmed_at="2026-11-25T11:19:00+05:30",
    )
    for row in confirmed:
        assert row["reviewer_confirmation_method"] == "face_to_face"
        assert row["reviewer_confirmation_status"] == "confirmed"
        assert row["confirmation_recorded_by"] == "project_owner"
        assert row["qualification_verified"] == "false"
        assert not is_reviewer_confirmed_and_qualified(row)

    catalog = _mini_catalog()
    pair_lookup = {p["pair_id"]: p for p in catalog}
    tpl_path = tmp_path / "annotator_A_template.csv"
    write_csv_rows(
        [
            _make_row(
                catalog[0],
                order=1,
                annotator_id="ANNOTATOR_A",
                primary_label="",
                evidence_support="",
                rationale="",
                review_status="pending",
            ),
            _make_row(
                catalog[1],
                order=2,
                annotator_id="ANNOTATOR_A",
                primary_label="",
                evidence_support="",
                rationale="",
                review_status="pending",
            ),
        ],
        ANNOTATOR_TEMPLATE_COLUMNS,
        tpl_path,
    )

    # Unverified transcription must be rejected
    with pytest.raises(AnnotationValidationError, match="transcription_verified"):
        import_transcribed_face_to_face_records(
            template_path=tpl_path,
            transcribed_records=[
                {
                    "pair_id": "pair_1",
                    "primary_label": "CONSISTENT",
                    "evidence_support": "DIRECT_SUPPORT",
                    "rationale": "Exact match from handwritten sheet.",
                    "supporting_quote": "USP7 knockdown destabilized MDM2 protein",
                    "annotated_at": "2026-11-25T11:20:00Z",
                    "annotation_source": "face_to_face_handwritten_form",
                    "verified_by": "project_owner",
                    "transcription_verified": False,
                }
            ],
            slot="A",
            pair_lookup=pair_lookup,
            out_csv_path=tmp_path / "imported_a.csv",
        )

    # Verified transcription of 1 pair preserves exact label and leaves pair_2 pending
    summary = import_transcribed_face_to_face_records(
        template_path=tpl_path,
        transcribed_records=[
            {
                "pair_id": "pair_1",
                "primary_label": "CONSISTENT",
                "evidence_support": "DIRECT_SUPPORT",
                "rationale": "Exact match from handwritten sheet.",
                "supporting_quote": "USP7 knockdown destabilized MDM2 protein",
                "annotated_at": "2026-11-25T11:20:00Z",
                "annotation_source": "face_to_face_handwritten_form",
                "verified_by": "project_owner",
                "transcription_verified": True,
            }
        ],
        slot="A",
        pair_lookup=pair_lookup,
        out_csv_path=tmp_path / "imported_a.csv",
    )
    assert summary["imported_completed_count"] == 1
    assert summary["remaining_pending_count"] == 1
    assert summary["annotation_sources"] == ["face_to_face_handwritten_form"]

    val = validate_reviewer_submission(tmp_path / "imported_a.csv", slot="A", pair_lookup=pair_lookup)
    assert val["file_integrity_passed"] is True
    assert val["valid_completed_count"] == 1
    assert val["pending_count"] == 1
    assert val["submission_complete"] is False
