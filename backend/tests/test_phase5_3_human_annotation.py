"""Tests for Evidentara Phase 5.3 human expert annotation schema, blinding, and validation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from app.verification.human_annotation import (
    ADJUDICATION_TEMPLATE_COLUMNS,
    ANNOTATION_GUIDELINE_VERSION,
    BINARY_EVAL_MAPPING,
    EVIDENCE_SUPPORT_LABELS,
    PRIMARY_LABELS,
    PROHIBITED_ANNOTATOR_FIELDS,
    AnnotationValidationError,
    build_annotator_package,
    build_canonical_analysis_dataset,
    compute_lexical_overlap,
    validate_annotation_file,
    validate_annotation_record,
    verify_quote_traceable,
    write_csv_rows,
    write_jsonl_rows,
)
from research.experiments.phase5_3_human_annotation.annotation_validation import run_validation

PHASE5_3_DIR = (
    Path(__file__).resolve().parents[1]
    / "research"
    / "experiments"
    / "phase5_3_human_annotation"
)


def _sample_eligible_pairs() -> list[dict]:
    return [
        {
            "pair_id": "P53-A-0001",
            "corpus_pool": "independent_rag_corpus",
            "source_dataset": "BioASQ-14b",
            "pmid": "90000001",
            "evidence_id": "ev_1",
            "claim_id": "claim_1",
            "evidence_text": (
                "Knockdown of USP7 in HCT116 colorectal cancer cells markedly "
                "decreased MDM2 protein stability and induced p53 accumulation."
            ),
            "atomic_claim": "Depleting USP7 destabilizes MDM2 and increases p53 levels in HCT116 cells.",
            "sampling_stratum": "rag_factoid_high_overlap_ge_0.35",
            "sampling_seed": 42,
            "bionli_train_overlap": False,
            "bionli_dev_overlap": False,
        },
        {
            "pair_id": "P53-B-0001",
            "corpus_pool": "phase5_2d_dev_audit",
            "source_dataset": "BioNLI-Balanced-Dev",
            "pmid": "90000002",
            "evidence_id": "ev_2",
            "claim_id": "bionli_1",
            "evidence_text": (
                "<el> Overexpression of miR-21 repressed PTEN mRNA <le> and "
                "<re> promoted PI3K/AKT signaling in glioma cells. <er>"
            ),
            "atomic_claim": "Upregulation of miR-21 elevates PTEN expression in glioma cells.",
            "sampling_stratum": "audit_correct_inconsistent",
            "sampling_seed": 42,
            "bionli_train_overlap": False,
            "bionli_dev_overlap": True,
        },
        {
            "pair_id": "P53-A-0002",
            "corpus_pool": "independent_rag_corpus",
            "source_dataset": "PubMed-NCBI",
            "pmid": "90000003",
            "evidence_id": "ev_3",
            "claim_id": "claim_2",
            "evidence_text": "Peptide P14 inhibited purified SARS-CoV-2 Mpro protease activity in vitro with IC50 of 1.8 uM.",
            "atomic_claim": "Oral administration of Peptide P14 reduces hospitalization rates in COVID-19 patients.",
            "sampling_stratum": "rag_summary_low_overlap_lt_0.35",
            "sampling_seed": 42,
            "bionli_train_overlap": False,
            "bionli_dev_overlap": False,
        },
    ]


def test_schema_constants_and_non_binary_mapping() -> None:
    """Verify 5-class taxonomy and strict non-binary mapping for non-binary classes."""
    assert PRIMARY_LABELS == ("CONSISTENT", "INCONSISTENT", "INSUFFICIENT", "MIXED", "UNASSESSABLE")
    assert set(EVIDENCE_SUPPORT_LABELS) == {
        "DIRECT_SUPPORT",
        "PARTIAL_SUPPORT",
        "NO_DIRECT_SUPPORT",
        "DIRECT_CONFLICT",
        "CANNOT_DETERMINE",
    }
    assert BINARY_EVAL_MAPPING["CONSISTENT"] == "CONSISTENT"
    assert BINARY_EVAL_MAPPING["INCONSISTENT"] == "INCONSISTENT"
    assert BINARY_EVAL_MAPPING["INSUFFICIENT"] is None
    assert BINARY_EVAL_MAPPING["MIXED"] is None
    assert BINARY_EVAL_MAPPING["UNASSESSABLE"] is None


def test_quote_traceability_and_bionli_boundary_tags() -> None:
    """Quotes must trace verbatim or match once BioNLI boundary tags are stripped."""
    evidence = "<el> Overexpression of miR-21 repressed PTEN mRNA <le> in glioma cells."
    assert verify_quote_traceable("Overexpression of miR-21 repressed PTEN mRNA", evidence)
    assert verify_quote_traceable("<el> Overexpression of miR-21 repressed PTEN mRNA <le>", evidence)
    assert not verify_quote_traceable("miR-21 elevated PTEN protein", evidence)
    assert compute_lexical_overlap(evidence, "miR-21 repressed PTEN") > 0.0


def test_valid_completed_and_pending_records() -> None:
    """Valid pending and completed human annotation records pass validation."""
    pairs = {p["pair_id"]: p for p in _sample_eligible_pairs()}
    seen: set[tuple[str, str]] = set()

    pending_rec = {
        "pair_id": "P53-A-0001",
        "annotator_id": "ANNOTATOR_A",
        "annotation_guideline_version": ANNOTATION_GUIDELINE_VERSION,
        "primary_label": "",
        "evidence_support": "",
        "rationale": "",
        "supporting_quote": "",
        "conflicting_quote": "",
        "uncertainty_reason": "",
        "annotated_at": "",
        "review_status": "pending",
    }
    assert validate_annotation_record(pending_rec, pairs, seen_pairs=seen) == "pending"

    completed_rec = {
        "pair_id": "P53-B-0001",
        "annotator_id": "ANNOTATOR_A",
        "annotation_guideline_version": ANNOTATION_GUIDELINE_VERSION,
        "primary_label": "INCONSISTENT",
        "evidence_support": "DIRECT_CONFLICT",
        "rationale": "The passage reports repression of PTEN mRNA, directly conflicting with claim of elevation.",
        "supporting_quote": "",
        "conflicting_quote": "Overexpression of miR-21 repressed PTEN mRNA",
        "uncertainty_reason": "",
        "annotated_at": "2026-11-25T10:00:00Z",
        "review_status": "completed",
    }
    assert validate_annotation_record(completed_rec, pairs, seen_pairs=seen) == "completed"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda r: r.update({"primary_label": "ENTAILMENT"}),
        lambda r: r.update({"evidence_support": "STRONG_GUESS"}),
        lambda r: r.update({"rationale": "too short"}),
        lambda r: r.update({"supporting_quote": "Fabricated quote not present in abstract."}),
        lambda r: r.update({"primary_label": "INCONSISTENT", "evidence_support": "DIRECT_CONFLICT", "conflicting_quote": ""}),
        lambda r: r.update({"primary_label": "MIXED", "evidence_support": "PARTIAL_SUPPORT", "supporting_quote": "decreased MDM2", "conflicting_quote": "", "uncertainty_reason": "Partial conflict."}),
        lambda r: r.update({"primary_label": "INSUFFICIENT", "evidence_support": "NO_DIRECT_SUPPORT", "uncertainty_reason": ""}),
        lambda r: r.update({"annotator_id": "qwen3_4b_auto"}),
        lambda r: r.update({"annotator_id": "bionli_model"}),
        lambda r: r.update({"annotation_guideline_version": "0.1.0"}),
        lambda r: r.update({"review_status": "completed_auto"}),
        lambda r: r.update({"annotated_at": "not-a-timestamp"}),
    ],
)
def test_invalid_records_rejected(mutator) -> None:
    """Invalid labels, missing rationales/quotes/reasons, AI markers, and timestamps fail validation."""
    pairs = {p["pair_id"]: p for p in _sample_eligible_pairs()}
    rec = {
        "pair_id": "P53-A-0001",
        "annotator_id": "ANNOTATOR_A",
        "annotation_guideline_version": ANNOTATION_GUIDELINE_VERSION,
        "primary_label": "CONSISTENT",
        "evidence_support": "DIRECT_SUPPORT",
        "rationale": "Evidence states USP7 knockdown reduces MDM2 stability and elevates p53.",
        "supporting_quote": "decreased MDM2 protein stability and induced p53 accumulation",
        "conflicting_quote": "",
        "uncertainty_reason": "",
        "annotated_at": "2026-11-25T10:00:00Z",
        "review_status": "completed",
    }
    mutator(rec)
    with pytest.raises(AnnotationValidationError):
        validate_annotation_record(rec, pairs, seen_pairs=set())


def test_duplicate_pair_annotator_rejected() -> None:
    """Duplicate (pair_id, annotator_id) entries must raise AnnotationValidationError."""
    pairs = {p["pair_id"]: p for p in _sample_eligible_pairs()}
    seen: set[tuple[str, str]] = set()
    rec = {
        "pair_id": "P53-A-0001",
        "annotator_id": "ANNOTATOR_A",
        "annotation_guideline_version": ANNOTATION_GUIDELINE_VERSION,
        "primary_label": "",
        "evidence_support": "",
        "rationale": "",
        "supporting_quote": "",
        "conflicting_quote": "",
        "uncertainty_reason": "",
        "annotated_at": "",
        "review_status": "pending",
    }
    validate_annotation_record(rec, pairs, seen_pairs=seen)
    with pytest.raises(AnnotationValidationError, match="Duplicate"):
        validate_annotation_record(dict(rec), pairs, seen_pairs=seen)


def test_independent_annotator_packages_blinded_and_reject_leakage() -> None:
    """Packages A & B share identical pair_ids, randomize independently, and block prohibited leakage."""
    pairs = _sample_eligible_pairs()
    contaminated = [{**pairs[0], "bionli_label": "CONSISTENT"}]
    with pytest.raises(AnnotationValidationError, match="Prohibited fields"):
        build_annotator_package(contaminated, annotator_id="ANNOTATOR_A", shuffle_seed=101)

    pkg_a = build_annotator_package(pairs, annotator_id="ANNOTATOR_A", shuffle_seed=101)
    pkg_b = build_annotator_package(pairs, annotator_id="ANNOTATOR_B", shuffle_seed=202)
    pkg_a_repeat = build_annotator_package(pairs, annotator_id="ANNOTATOR_A", shuffle_seed=101)

    assert [r["pair_id"] for r in pkg_a] == [r["pair_id"] for r in pkg_a_repeat]
    assert {r["pair_id"] for r in pkg_a} == {r["pair_id"] for r in pkg_b} == {p["pair_id"] for p in pairs}
    assert [r["presentation_order"] for r in pkg_a] == [1, 2, 3]

    for rec in pkg_a + pkg_b:
        assert PROHIBITED_ANNOTATOR_FIELDS.isdisjoint(rec.keys())
        assert rec["primary_label"] == ""
        assert rec["evidence_support"] == ""
        assert rec["review_status"] == "pending"
        assert rec["annotation_guideline_version"] == ANNOTATION_GUIDELINE_VERSION


def test_canonical_dataset_preserves_independent_records_and_non_binary_status() -> None:
    """Canonical dataset keeps A and B separate and marks non-binary categories as excluded from binary eval."""
    pairs = _sample_eligible_pairs()
    a_recs = [
        {
            "pair_id": "P53-A-0001",
            "annotator_id": "ANNOTATOR_A",
            "annotation_guideline_version": ANNOTATION_GUIDELINE_VERSION,
            "primary_label": "CONSISTENT",
            "evidence_support": "DIRECT_SUPPORT",
            "rationale": "Exact match for USP7 knockdown effects on MDM2 and p53.",
            "supporting_quote": "decreased MDM2 protein stability and induced p53 accumulation",
            "conflicting_quote": "",
            "uncertainty_reason": "",
            "annotated_at": "2026-11-25T10:05:00Z",
            "review_status": "completed",
        },
        {
            "pair_id": "P53-A-0002",
            "annotator_id": "ANNOTATOR_A",
            "annotation_guideline_version": ANNOTATION_GUIDELINE_VERSION,
            "primary_label": "INSUFFICIENT",
            "evidence_support": "NO_DIRECT_SUPPORT",
            "rationale": "In vitro activity does not establish clinical hospitalization outcome.",
            "supporting_quote": "inhibited purified SARS-CoV-2 Mpro protease activity in vitro",
            "conflicting_quote": "",
            "uncertainty_reason": "No clinical trial or oral hospitalization data reported.",
            "annotated_at": "2026-11-25T10:06:00Z",
            "review_status": "completed",
        },
    ]
    b_recs = [
        {
            "pair_id": "P53-A-0001",
            "annotator_id": "ANNOTATOR_B",
            "annotation_guideline_version": ANNOTATION_GUIDELINE_VERSION,
            "primary_label": "CONSISTENT",
            "evidence_support": "DIRECT_SUPPORT",
            "rationale": "Consistent with passage mechanistic findings.",
            "supporting_quote": "decreased MDM2 protein stability",
            "conflicting_quote": "",
            "uncertainty_reason": "",
            "annotated_at": "2026-11-25T10:10:00Z",
            "review_status": "completed",
        }
    ]
    adj_recs = [
        {
            "pair_id": "P53-A-0002",
            "adjudicator_id": "ADJUDICATOR_1",
            "final_adjudicated_label": "INSUFFICIENT",
            "final_evidence_support": "NO_DIRECT_SUPPORT",
        }
    ]

    canonical = build_canonical_analysis_dataset(
        pairs,
        annotator_a_records=a_recs,
        annotator_b_records=b_recs,
        adjudication_records=adj_recs,
    )
    assert canonical["dataset_status"] == "pending_human_annotation"
    assert canonical["summary"]["annotated_by_a"] == 2
    assert canonical["summary"]["annotated_by_b"] == 1
    assert canonical["summary"]["independently_dual_annotated_pairs"] == 1
    assert canonical["summary"]["missing_or_incomplete_pairs"] == 2

    row_a1 = next(r for r in canonical["records"] if r["pair_id"] == "P53-A-0001")
    assert row_a1["annotator_a"]["primary_label"] == "CONSISTENT"
    assert row_a1["annotator_b"]["primary_label"] == "CONSISTENT"
    assert row_a1["disagreement_status"] == "agree_primary_label"
    assert row_a1["binary_eval_mapping_eligible"] is False  # only set from final_adjudicated_label

    row_a2 = next(r for r in canonical["records"] if r["pair_id"] == "P53-A-0002")
    assert row_a2["final_adjudicated_label"] == "INSUFFICIENT"
    assert row_a2["binary_eval_mapping_eligible"] is False
    assert row_a2["binary_eval_mapped_label"] is None


def test_validation_script_end_to_end_temp_workspace(tmp_path: Path) -> None:
    """run_validation validates CSV/JSONL files cleanly and rejects leaked model columns."""
    pairs = _sample_eligible_pairs()
    write_jsonl_rows(pairs, tmp_path / "eligible_pairs_catalog.jsonl")

    pkg_a = build_annotator_package(pairs, "ANNOTATOR_A", shuffle_seed=101)
    pkg_b = build_annotator_package(pairs, "ANNOTATOR_B", shuffle_seed=202)
    adj = [
        {
            "pair_id": p["pair_id"],
            "pmid": p["pmid"],
            "evidence_text": p["evidence_text"],
            "atomic_claim": p["atomic_claim"],
            "annotator_a_id": "ANNOTATOR_A",
            "annotator_a_primary_label": "",
            "annotator_a_evidence_support": "",
            "annotator_a_rationale": "",
            "annotator_b_id": "ANNOTATOR_B",
            "annotator_b_primary_label": "",
            "annotator_b_evidence_support": "",
            "annotator_b_rationale": "",
            "adjudicator_id": "",
            "final_adjudicated_label": "",
            "final_evidence_support": "",
            "adjudication_rationale": "",
            "adjudicated_at": "",
            "adjudication_status": "pending_human_annotation",
        }
        for p in pairs
    ]
    write_csv_rows(pkg_a, list(pkg_a[0].keys()), tmp_path / "annotator_A_template.csv")
    write_csv_rows(pkg_b, list(pkg_b[0].keys()), tmp_path / "annotator_B_template.csv")
    write_csv_rows(adj, ADJUDICATION_TEMPLATE_COLUMNS, tmp_path / "adjudication_template.csv")

    report = run_validation(base_dir=tmp_path)
    assert report["dataset_status"] == "pending_human_annotation"
    assert report["annotator_a_validation"]["pending"] == 3
    assert report["annotator_b_validation"]["completed"] == 0
    assert (tmp_path / "canonical_annotation_dataset.jsonl").exists()

    # Verify validate_annotation_file rejects CSV with leaked bionli_label column
    leaked_rows = [{**pkg_a[0], "bionli_label": "CONSISTENT"}]
    leaked_path = tmp_path / "leaked_a.csv"
    write_csv_rows(leaked_rows, [*pkg_a[0].keys(), "bionli_label"], leaked_path)
    with pytest.raises(AnnotationValidationError, match="Prohibited model/prediction columns"):
        validate_annotation_file(leaked_path, {p["pair_id"]: p for p in pairs})


def test_generated_phase5_3_workspace_integrity_if_present() -> None:
    """Verify generated Phase 5.3 workspace files contain zero leakage and pending status."""
    manifest_path = PHASE5_3_DIR / "annotation_manifest.json"
    if not manifest_path.exists():
        pytest.skip("Phase 5.3 dataset artifacts not generated yet.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["human_annotation_status"] == "pending_human_annotation"
    assert manifest["qualified_experts_assigned"] is False
    assert manifest["sampling"]["total_eligible_pairs"] == 200
    assert manifest["sampling"]["bionli_train_overlap_pairs"] == 0

    catalog_pairs = {}
    with (PHASE5_3_DIR / "eligible_pairs_catalog.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            assert PROHIBITED_ANNOTATOR_FIELDS.isdisjoint(row.keys())
            catalog_pairs[row["pair_id"]] = row

    val_a = validate_annotation_file(
        PHASE5_3_DIR / "annotator_A_template.csv",
        catalog_pairs,
        expected_annotator_id="ANNOTATOR_A",
    )
    val_b = validate_annotation_file(
        PHASE5_3_DIR / "annotator_B_template.csv",
        catalog_pairs,
        expected_annotator_id="ANNOTATOR_B",
    )
    assert val_a["pending_count"] == 200
    assert val_a["completed_count"] == 0
    assert val_b["pending_count"] == 200
    assert val_b["completed_count"] == 0

    with (PHASE5_3_DIR / "annotator_A_template.csv").open("r", encoding="utf-8", newline="") as fh_a:
        ids_a = [row["pair_id"] for row in csv.DictReader(fh_a)]
    with (PHASE5_3_DIR / "annotator_B_template.csv").open("r", encoding="utf-8", newline="") as fh_b:
        ids_b = [row["pair_id"] for row in csv.DictReader(fh_b)]
    assert set(ids_a) == set(ids_b) == set(catalog_pairs.keys())
    assert ids_a != ids_b
