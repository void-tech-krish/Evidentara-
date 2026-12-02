"""Software tests for Phase 5.4 IAA engine, bootstrap CIs, disagreement triage, and pre-flight gate.

All agreement calculations in these tests run strictly on synthetic fixtures for software
verification; real workspace artifacts remain BLOCKED_PREFLIGHT while human annotations are missing.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from app.verification.human_annotation import (
    ANNOTATION_GUIDELINE_VERSION,
    ANNOTATOR_TEMPLATE_COLUMNS,
    write_csv_rows,
)
from app.verification.inter_annotator_agreement import (
    PRIMARY_LABEL_ORDER,
    REVIEWER_PSEUDONYMS,
    SECONDARY_LABEL_ORDER,
    build_disagreement_and_adjudication_queues,
    compute_bootstrap_confidence_intervals,
    compute_nominal_agreement,
    main_check_csv_order,
    run_phase5_4_pipeline,
)
from app.verification.reviewer_collection import (
    REGISTER_COLUMNS,
    build_initial_register_rows,
)

PHASE5_3_REAL_DIR = (
    Path(__file__).resolve().parents[1]
    / "research"
    / "experiments"
    / "phase5_3_human_annotation"
)
PHASE5_4_REAL_DIR = (
    Path(__file__).resolve().parents[1]
    / "research"
    / "experiments"
    / "phase5_4_inter_annotator_agreement"
)


def test_nominal_agreement_perfect_partial_and_zero() -> None:
    """Verify nominal 5-class Cohen's Kappa, raw agreement, and confusion matrix orientation."""
    # Perfect agreement across 5 primary classes
    labels_all = ["CONSISTENT", "INCONSISTENT", "INSUFFICIENT", "MIXED", "UNASSESSABLE"] * 2
    perfect = compute_nominal_agreement(labels_all, labels_all, PRIMARY_LABEL_ORDER)
    assert perfect["cohen_kappa"] == 1.0
    assert perfect["raw_agreement"] == 1.0
    assert perfect["disagree_count"] == 0
    assert perfect["label_order"] == PRIMARY_LABEL_ORDER
    assert [perfect["confusion_matrix"][i][i] for i in range(5)] == [2, 2, 2, 2, 2]

    # Partial agreement: check asymmetric cell confusion matrix orientation (row=A, col=B)
    la = ["CONSISTENT", "CONSISTENT", "INCONSISTENT", "INSUFFICIENT", "MIXED", "UNASSESSABLE"]
    lb = ["CONSISTENT", "INCONSISTENT", "INCONSISTENT", "INSUFFICIENT", "CONSISTENT", "UNASSESSABLE"]
    partial = compute_nominal_agreement(la, lb, PRIMARY_LABEL_ORDER)
    assert 0.0 < partial["cohen_kappa"] < 1.0
    assert partial["agree_count"] == 4
    assert partial["disagree_count"] == 2
    # Row CONSISTENT (0), Col INCONSISTENT (1) == 1
    assert partial["confusion_matrix"][0][1] == 1
    # Row MIXED (3), Col CONSISTENT (0) == 1 (MIXED kept distinct, never collapsed)
    assert partial["confusion_matrix"][3][0] == 1

    # Chance / zero agreement: balanced marginal priors, symmetric off-diagonal disagreements
    z_a = ["CONSISTENT", "CONSISTENT", "INCONSISTENT", "INCONSISTENT"]
    z_b = ["CONSISTENT", "INCONSISTENT", "CONSISTENT", "INCONSISTENT"]
    zero = compute_nominal_agreement(z_a, z_b, PRIMARY_LABEL_ORDER)
    assert zero["raw_agreement"] == 0.5
    assert zero["cohen_kappa"] == 0.0


def test_secondary_labels_and_degenerate_single_class() -> None:
    """Secondary labels preserve exact 5-class order; single-class edge case emits sparsity warning."""
    sec_a = ["DIRECT_SUPPORT", "PARTIAL_SUPPORT", "NO_DIRECT_SUPPORT", "DIRECT_CONFLICT", "CANNOT_DETERMINE"]
    sec_b = ["DIRECT_SUPPORT", "DIRECT_SUPPORT", "NO_DIRECT_SUPPORT", "DIRECT_CONFLICT", "CANNOT_DETERMINE"]
    res = compute_nominal_agreement(sec_a, sec_b, SECONDARY_LABEL_ORDER)
    assert res["label_order"] == SECONDARY_LABEL_ORDER
    assert res["cohen_kappa"] > 0.6
    assert res["agree_count"] == 4

    deg = compute_nominal_agreement(["CONSISTENT"] * 4, ["CONSISTENT"] * 4, PRIMARY_LABEL_ORDER)
    assert deg["cohen_kappa"] == 1.0
    assert deg["sparsity_warning"] is not None


def test_bootstrap_pair_and_source_grouped_pmid() -> None:
    """Fixed-seed pair-level and PMID-grouped bootstrap CIs are reproducible and respect groups."""
    paired = [
        {"pair_id": f"p{i}", "pmid": f"pmid_{i // 2}", "a": la, "b": lb}
        for i, (la, lb) in enumerate(
            [
                ("CONSISTENT", "CONSISTENT"),
                ("CONSISTENT", "CONSISTENT"),
                ("INCONSISTENT", "INCONSISTENT"),
                ("INCONSISTENT", "CONSISTENT"),
                ("INSUFFICIENT", "INSUFFICIENT"),
                ("MIXED", "MIXED"),
                ("UNASSESSABLE", "UNASSESSABLE"),
                ("CONSISTENT", "INSUFFICIENT"),
            ]
        )
    ]
    ci_pair_1 = compute_bootstrap_confidence_intervals(paired, "a", "b", PRIMARY_LABEL_ORDER, n_bootstrap=50, seed=42)
    ci_pair_2 = compute_bootstrap_confidence_intervals(paired, "a", "b", PRIMARY_LABEL_ORDER, n_bootstrap=50, seed=42)
    ci_pmid = compute_bootstrap_confidence_intervals(
        paired, "a", "b", PRIMARY_LABEL_ORDER, n_bootstrap=50, seed=42, group_key="pmid"
    )
    assert ci_pair_1 == ci_pair_2
    assert ci_pair_1["resampling_method"] == "pair_level_bootstrap"
    assert ci_pmid["resampling_method"] == "cluster_bootstrap_by_pmid"
    assert ci_pmid["unique_groups"] == 4
    assert ci_pmid["raw_agreement_ci_95"]["lower_95"] <= ci_pmid["raw_agreement_ci_95"]["upper_95"]


def _build_synthetic_workspace(tmp_path: Path, *, include_duplicate: bool = False, missing_one_b: bool = False, qualified: bool = True):
    p53 = tmp_path / "experiments" / "phase5_3_human_annotation"
    coll = p53 / "reviewer_collection"
    (coll / "raw_submissions" / "reviewer_A").mkdir(parents=True)
    (coll / "raw_submissions" / "reviewer_B").mkdir(parents=True)
    (coll / "validation_reports").mkdir(parents=True)
    doc_dir = tmp_path / "documentation"
    doc_dir.mkdir(parents=True)

    # Synthetic 4-pair catalog across Pool A (2 pairs, 2 PMIDs) & Pool B (2 pairs, 1 PMID)
    catalog = [
        {
            "pair_id": "p1",
            "pmid": "101",
            "corpus_pool": "independent_rag_corpus",
            "source_dataset": "BioASQ-14b",
            "domain": "biomedical",
            "evidence_text": "USP7 knockdown destabilized MDM2 in HCT116 cells.",
            "atomic_claim": "Depleting USP7 lowers MDM2 stability.",
        },
        {
            "pair_id": "p2",
            "pmid": "102",
            "corpus_pool": "independent_rag_corpus",
            "source_dataset": "PubMed-NCBI",
            "domain": "biomedical",
            "evidence_text": "Drug X failed to inhibit Kinase Y in vitro.",
            "atomic_claim": "Drug X inhibits Kinase Y.",
        },
        {
            "pair_id": "p3",
            "pmid": "201",
            "corpus_pool": "phase5_2d_dev_audit",
            "source_dataset": "BioNLI-Balanced-Dev",
            "domain": "biomedical",
            "evidence_text": "STAT3 activated SOCS3 at 5 mg dose.",
            "atomic_claim": "STAT3 increases SOCS3 expression at 5 mg.",
        },
        {
            "pair_id": "p4",
            "pmid": "201",
            "corpus_pool": "phase5_2d_dev_audit",
            "source_dataset": "BioNLI-Balanced-Dev",
            "domain": "biomedical",
            "evidence_text": "Truncated figure caption stub...",
            "atomic_claim": "NRF2 translocation peaks at 6h.",
        },
    ]
    with open(p53 / "eligible_pairs_catalog.jsonl", "w", encoding="utf-8") as f:
        for row in catalog:
            f.write(json.dumps(row) + "\n")

    for name in ("annotation_manifest.json", "annotation_schema.json"):
        (p53 / name).write_text("{}", encoding="utf-8")
    (doc_dir / "phase5_3_final_completion_audit.md").write_text("# audit", encoding="utf-8")
    for rep in ("reviewer_A_validation_report.json", "reviewer_B_validation_report.json"):
        (coll / "validation_reports" / rep).write_text("{}", encoding="utf-8")

    reg = build_initial_register_rows(pair_count=4)
    if qualified:
        for r in reg:
            r.update(
                {
                    "reviewer_name": f"Expert {r['reviewer_id']}",
                    "academic_qualification": "PhD Biomedical Science",
                    "relevant_biomedical_experience": "7 years literature curation",
                    "institution_or_affiliation": "Research Hospital",
                    "qualification_verified": "true",
                    "conflict_of_interest_declared": "true",
                    "confidentiality_acknowledged": "true",
                    "assignment_status": "confirmed",
                    "onboarding_date": "2026-11-26",
                }
            )
    write_csv_rows(reg, REGISTER_COLUMNS, coll / "reviewer_assignment_register.csv")

    status_val = "completed" if (qualified and not missing_one_b and not include_duplicate) else "pending_human_annotation"
    (coll / "annotation_collection_status.json").write_text(
        json.dumps({"human_annotation_status": status_val}), encoding="utf-8"
    )

    def _row(p, order, aid, pl, sl, rat, sq="", cq="", ur="", rs="completed"):
        return {
            "presentation_order": str(order),
            "pair_id": p["pair_id"],
            "pmid": p["pmid"],
            "source_dataset": p["source_dataset"],
            "evidence_text": p["evidence_text"],
            "atomic_claim": p["atomic_claim"],
            "annotator_id": aid,
            "annotation_guideline_version": ANNOTATION_GUIDELINE_VERSION,
            "primary_label": pl if rs != "pending" else "",
            "evidence_support": sl if rs != "pending" else "",
            "rationale": rat if rs != "pending" else "",
            "supporting_quote": sq,
            "conflicting_quote": cq,
            "uncertainty_reason": ur,
            "annotated_at": "2026-11-26T10:00:00Z" if rs != "pending" else "",
            "review_status": rs,
        }

    rows_a = [
        _row(catalog[0], 1, "BIO_REVIEWER_A", "CONSISTENT", "DIRECT_SUPPORT", "Knockdown decreases MDM2.", sq="USP7 knockdown destabilized MDM2"),
        _row(catalog[1], 2, "BIO_REVIEWER_A", "INCONSISTENT", "DIRECT_CONFLICT", "Drug X failed to inhibit.", cq="Drug X failed to inhibit Kinase Y"),
        _row(catalog[2], 3, "BIO_REVIEWER_A", "CONSISTENT", "DIRECT_SUPPORT", "STAT3 activates SOCS3 at 5 mg.", sq="STAT3 activated SOCS3 at 5 mg dose"),
        _row(catalog[3], 4, "BIO_REVIEWER_A", "UNASSESSABLE", "CANNOT_DETERMINE", "Truncated caption stub prevents evaluation.", ur="Truncated stub."),
    ]
    if include_duplicate:
        rows_a[1]["pair_id"] = "p1"

    rows_b = [
        _row(catalog[3], 1, "BIO_REVIEWER_B", "UNASSESSABLE", "CANNOT_DETERMINE", "Text is truncated.", ur="Truncated."),
        _row(catalog[2], 2, "BIO_REVIEWER_B", "CONSISTENT", "PARTIAL_SUPPORT", "Activated vs increases may differ slightly.", sq="STAT3 activated SOCS3 at 5 mg dose"),
        _row(catalog[1], 3, "BIO_REVIEWER_B", "INSUFFICIENT", "NO_DIRECT_SUPPORT", "Unclear assay scope.", ur="Assay gap."),
        _row(catalog[0], 4, "BIO_REVIEWER_B", "CONSISTENT", "DIRECT_SUPPORT", "Directly consistent finding.", sq="USP7 knockdown destabilized MDM2", rs="pending" if missing_one_b else "completed"),
    ]

    write_csv_rows(rows_a, ANNOTATOR_TEMPLATE_COLUMNS, coll / "raw_submissions" / "reviewer_A" / "sub_a.csv")
    write_csv_rows(rows_b, ANNOTATOR_TEMPLATE_COLUMNS, coll / "raw_submissions" / "reviewer_B" / "sub_b.csv")
    return p53


def test_preflight_blocks_missing_or_duplicate_and_end_to_end_synthetic_iaa(tmp_path: Path) -> None:
    """Missing/duplicate inputs fail pre-flight cleanly; full valid synthetic data produces Pool A/B IAA & freeze."""
    # Missing one annotation -> blocked cleanly
    p53_missing = _build_synthetic_workspace(tmp_path / "m", missing_one_b=True)
    res_missing = run_phase5_4_pipeline(p53_missing, tmp_path / "out_m", bootstrap_samples=20, seed=42)
    assert res_missing["preflight"]["preflight_passed"] is False
    assert res_missing["manifest"]["phase5_4_status"] == "BLOCKED_PREFLIGHT"
    assert res_missing["manifest"]["lifecycle_counts"]["agreement_calculated"] is False

    # Duplicate pair_id -> blocked cleanly
    p53_dup = _build_synthetic_workspace(tmp_path / "d", include_duplicate=True)
    res_dup = run_phase5_4_pipeline(p53_dup, tmp_path / "out_d", bootstrap_samples=20, seed=42)
    assert res_dup["preflight"]["preflight_passed"] is False
    assert res_dup["preflight"]["conditions"]["duplicate_or_missing_errors"] is True

    # First run without adjudication -> p2 primary disagreement stays unresolved
    p53_ok = _build_synthetic_workspace(tmp_path / "ok")
    out_unadj = tmp_path / "out_unadj"
    res_unadj = run_phase5_4_pipeline(p53_ok, out_unadj, bootstrap_samples=30, seed=42)
    assert res_unadj["preflight"]["preflight_passed"] is True
    assert res_unadj["manifest"]["phase5_4_status"] == "COMPLETED_PENDING_ADJUDICATION"
    assert res_unadj["manifest"]["lifecycle_counts"]["disagreement_unresolved"] == 1

    # Now supply independent human adjudication for p2 -> p2 becomes human_adjudicated
    out_ok = tmp_path / "out_ok"
    res_ok = run_phase5_4_pipeline(
        p53_ok,
        out_ok,
        bootstrap_samples=30,
        seed=42,
        adjudication_records=[
            {
                "pair_id": "p2",
                "adjudicator_id": "SENIOR_ADJ_1",
                "adjudication_decision": "INCONSISTENT",
                "adjudicator_rationale": "Explicit negation ('failed to inhibit') contradicts claim.",
            }
        ],
    )
    assert res_ok["preflight"]["preflight_passed"] is True
    assert res_ok["manifest"]["phase5_4_status"] == "COMPLETED"
    assert res_ok["manifest"]["lifecycle_counts"]["human_adjudicated"] == 1
    assert res_ok["pool_specific"]["pool_a_independent_rag_corpus"]["n_pairs"] == 2
    assert res_ok["pool_specific"]["pool_b_phase5_2d_dev_audit"]["n_pairs"] == 2
    assert "must not be reported as independent" in res_ok["pool_specific"]["pool_b_phase5_2d_dev_audit"]["limitation"]
    assert main_check_csv_order(out_ok / "primary_label_confusion_matrix.csv")[1:] == PRIMARY_LABEL_ORDER
    assert main_check_csv_order(out_ok / "secondary_label_confusion_matrix.csv")[1:] == SECONDARY_LABEL_ORDER

    # Check pseudonymization & immutable raw label preservation in disagreement queue and frozen dataset
    with open(out_ok / "reviewer_disagreement_queue.csv", encoding="utf-8", newline="") as fq:
        dis_rows = list(csv.DictReader(fq))
    assert len(dis_rows) == 2  # p2 (primary & secondary disagree) and p3 (secondary disagree)
    for dr in dis_rows:
        assert dr["reviewer_a_pseudonym"] == REVIEWER_PSEUDONYMS["A"]
        assert dr["reviewer_b_pseudonym"] == REVIEWER_PSEUDONYMS["B"]
        assert "BIO_REVIEWER" not in dr["reviewer_a_pseudonym"]
        assert dr["adjudication_status"] == "PENDING_ADJUDICATION"

    with (out_ok / "phase5_4_frozen_dataset.jsonl").open(encoding="utf-8") as ff:
        frozen = [json.loads(line) for line in ff]
    p2_row = next(r for r in frozen if r["pair_id"] == "p2")
    assert p2_row["lifecycle_state"] == "human_adjudicated"
    assert p2_row["final_consensus_label"] == "INCONSISTENT"
    # Original A and B labels remain untouched even after adjudication
    assert p2_row["reviewer_a_primary_label"] == "INCONSISTENT"
    assert p2_row["reviewer_b_primary_label"] == "INSUFFICIENT"


def test_disagreement_queue_empty_when_all_agree() -> None:
    """When both primary and secondary labels match on all items, disagreement/adjudication queues are empty."""
    dis, adj = build_disagreement_and_adjudication_queues(
        [
            {
                "pair_id": "p1",
                "corpus_pool": "independent_rag_corpus",
                "evidence_text": "ev",
                "atomic_claim": "cl",
                "reviewer_a_primary_label": "CONSISTENT",
                "reviewer_b_primary_label": "CONSISTENT",
                "reviewer_a_secondary_label": "DIRECT_SUPPORT",
                "reviewer_b_secondary_label": "DIRECT_SUPPORT",
                "reviewer_a_rationale": "Match.",
                "reviewer_b_rationale": "Match.",
            }
        ]
    )
    assert dis == []
    assert adj == []


def test_real_phase5_4_artifacts_honestly_blocked_while_annotations_pending() -> None:
    """Real Phase 5.4 outputs on disk must remain BLOCKED_PREFLIGHT until genuine 400 annotations exist."""
    manifest = json.loads((PHASE5_4_REAL_DIR / "phase5_4_dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["phase5_4_status"] == "BLOCKED_PREFLIGHT"
    assert manifest["phase5_4_complete"] is False
    assert manifest["lifecycle_counts"]["agreement_calculated"] is False
    assert manifest["lifecycle_counts"]["independently_annotated_pairs"] == 0

    prim = json.loads((PHASE5_4_REAL_DIR / "primary_label_agreement.json").read_text(encoding="utf-8"))
    assert prim["status"] == "not_estimable_blocked_preflight"
    assert prim["cohen_kappa"] is None
    assert prim["label_order"] == PRIMARY_LABEL_ORDER
    assert main_check_csv_order(PHASE5_4_REAL_DIR / "primary_label_confusion_matrix.csv")[1:] == PRIMARY_LABEL_ORDER
    assert main_check_csv_order(PHASE5_4_REAL_DIR / "secondary_label_confusion_matrix.csv")[1:] == SECONDARY_LABEL_ORDER
