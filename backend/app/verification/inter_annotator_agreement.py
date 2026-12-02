"""Phase 5.4 Inter-Annotator Agreement (IAA), Disagreement Analysis, and Adjudication Engine.

Strict research-integrity guarantees:
- Executes mandatory pre-flight checks over Phase 5.3 inputs before computing any IAA.
- Stops cleanly and emits explicit BLOCKED_PREFLIGHT / not_estimable outputs if fewer
  than 400 valid independent human annotations or unverified reviewers exist.
- Uses strict nominal 5-class classification for PRIMARY_LABELS and EVIDENCE_SUPPORT_LABELS
  with fixed label ordering; never collapses INSUFFICIENT, MIXED, or UNASSESSABLE.
- Pseudonymizes reviewer identities in analytical exports and preserves raw annotations immutably.
- Computes pair-level and PMID-source-grouped bootstrap 95% confidence intervals deterministically.
- Reports Pool A (independent RAG) separately from Pool B (Phase 5.2D dev audit).
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.verification.human_annotation import (
    ANNOTATION_GUIDELINE_VERSION,
    EVIDENCE_SUPPORT_LABELS,
    PRIMARY_LABELS,
    load_annotation_records,
    write_csv_rows,
)
from app.verification.reviewer_collection import (
    is_reviewer_confirmed_and_qualified,
    load_assignment_register,
    validate_reviewer_submission,
)

PRIMARY_LABEL_ORDER: list[str] = list(PRIMARY_LABELS)
SECONDARY_LABEL_ORDER: list[str] = list(EVIDENCE_SUPPORT_LABELS)

REVIEWER_PSEUDONYMS: dict[str, str] = {
    "A": "REVIEWER_A_PSEUDO",
    "B": "REVIEWER_B_PSEUDO",
}

DISAGREEMENT_QUEUE_COLUMNS: list[str] = [
    "pair_id",
    "domain",
    "corpus_pool",
    "reviewer_a_pseudonym",
    "reviewer_b_pseudonym",
    "reviewer_a_primary_label",
    "reviewer_b_primary_label",
    "reviewer_a_secondary_label",
    "reviewer_b_secondary_label",
    "evidence_text",
    "atomic_claim",
    "reviewer_a_rationale",
    "reviewer_b_rationale",
    "disagreement_category",
    "adjudication_status",
]

ADJUDICATION_QUEUE_COLUMNS: list[str] = [
    "pair_id",
    "corpus_pool",
    "evidence_text",
    "atomic_claim",
    "reviewer_a_pseudonym",
    "reviewer_a_primary_label",
    "reviewer_a_secondary_label",
    "reviewer_a_rationale",
    "reviewer_a_supporting_quote",
    "reviewer_a_conflicting_quote",
    "reviewer_b_pseudonym",
    "reviewer_b_primary_label",
    "reviewer_b_secondary_label",
    "reviewer_b_rationale",
    "reviewer_b_supporting_quote",
    "reviewer_b_conflicting_quote",
    "disagreement_category",
    "adjudicator_id",
    "adjudicator_qualification_verified",
    "adjudication_decision",
    "adjudication_secondary_label",
    "adjudicator_rationale",
    "adjudicated_at",
    "adjudication_status",
]


def _file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def run_preflight_validation(
    phase5_3_dir: Path,
    audit_report_path: Path | None = None,
    reviewer_a_path: Path | None = None,
    reviewer_b_path: Path | None = None,
) -> dict[str, Any]:
    """Verify all mandatory Phase 5.4 entry conditions against Phase 5.3 files."""
    collection_dir = phase5_3_dir / "reviewer_collection"
    audit_path = audit_report_path or (
        phase5_3_dir.parents[1] / "documentation" / "phase5_3_final_completion_audit.md"
    )
    register_path = collection_dir / "reviewer_assignment_register.csv"
    status_path = collection_dir / "annotation_collection_status.json"
    schema_path = phase5_3_dir / "annotation_schema.json"
    manifest_path = phase5_3_dir / "annotation_manifest.json"
    catalog_path = phase5_3_dir / "eligible_pairs_catalog.jsonl"
    val_rep_a_path = collection_dir / "validation_reports" / "reviewer_A_validation_report.json"
    val_rep_b_path = collection_dir / "validation_reports" / "reviewer_B_validation_report.json"

    inspected_files = {
        "phase5_3_final_completion_audit": str(audit_path.as_posix()),
        "reviewer_assignment_register": str(register_path.as_posix()),
        "annotation_collection_status": str(status_path.as_posix()),
        "annotation_manifest": str(manifest_path.as_posix()),
        "annotation_schema": str(schema_path.as_posix()),
        "eligible_pairs_catalog": str(catalog_path.as_posix()),
        "validation_report_a": str(val_rep_a_path.as_posix()),
        "validation_report_b": str(val_rep_b_path.as_posix()),
    }

    blockers: list[str] = []

    for label, p in inspected_files.items():
        if not Path(p).is_file():
            blockers.append(f"Missing required Phase 5.3 artifact '{label}': {p}")

    # Load eligible catalog & check expected 200 pairs + Pool provenance
    eligible_pairs = load_annotation_records(catalog_path) if catalog_path.is_file() else []
    pair_lookup = {str(p["pair_id"]): p for p in eligible_pairs}
    if len(pair_lookup) != len(eligible_pairs):
        blockers.append("Duplicate pair_id values found in eligible_pairs_catalog.jsonl.")

    # Check reviewer assignment & qualification records
    reg_rows = load_assignment_register(register_path) if register_path.is_file() else []
    reg_by_id = {str(r.get("reviewer_id", "")).strip(): r for r in reg_rows}
    qual_a = is_reviewer_confirmed_and_qualified(reg_by_id.get("BIO_REVIEWER_A", {}))
    qual_b = is_reviewer_confirmed_and_qualified(reg_by_id.get("BIO_REVIEWER_B", {}))
    if not qual_a:
        blockers.append(
            "BIO_REVIEWER_A qualification records not verified (qualification_verified=false or missing credentials/COI/confidentiality)."
        )
    if not qual_b:
        blockers.append(
            "BIO_REVIEWER_B qualification records not verified (qualification_verified=false or missing credentials/COI/confidentiality)."
        )

    # Check raw submissions directory vs template paths
    raw_a_files = sorted((collection_dir / "raw_submissions" / "reviewer_A").glob("*")) if (collection_dir / "raw_submissions" / "reviewer_A").is_dir() else []
    raw_b_files = sorted((collection_dir / "raw_submissions" / "reviewer_B").glob("*")) if (collection_dir / "raw_submissions" / "reviewer_B").is_dir() else []

    path_a = reviewer_a_path or (raw_a_files[-1] if raw_a_files else collection_dir / "reviewer_A" / "annotator_A_template.csv")
    path_b = reviewer_b_path or (raw_b_files[-1] if raw_b_files else collection_dir / "reviewer_B" / "annotator_B_template.csv")

    if not raw_a_files and reviewer_a_path is None:
        blockers.append("No submitted Reviewer A file archived in raw_submissions/reviewer_A/.")
    if not raw_b_files and reviewer_b_path is None:
        blockers.append("No submitted Reviewer B file archived in raw_submissions/reviewer_B/.")

    val_a = validate_reviewer_submission(path_a, slot="A", pair_lookup=pair_lookup) if (path_a.is_file() and pair_lookup) else None
    val_b = validate_reviewer_submission(path_b, slot="B", pair_lookup=pair_lookup) if (path_b.is_file() and pair_lookup) else None

    if val_a is None:
        blockers.append(f"Reviewer A file missing: {path_a}")
    else:
        if not val_a["file_integrity_passed"]:
            blockers.append(f"Reviewer A submission failed structural/schema validation ({val_a['invalid_row_count']} invalid rows).")
        if val_a["valid_completed_count"] != len(pair_lookup):
            blockers.append(
                f"Reviewer A completed valid annotations = {val_a['valid_completed_count']} / {len(pair_lookup)} "
                f"({val_a['pending_count']} pending)."
            )

    if val_b is None:
        blockers.append(f"Reviewer B file missing: {path_b}")
    else:
        if not val_b["file_integrity_passed"]:
            blockers.append(f"Reviewer B submission failed structural/schema validation ({val_b['invalid_row_count']} invalid rows).")
        if val_b["valid_completed_count"] != len(pair_lookup):
            blockers.append(
                f"Reviewer B completed valid annotations = {val_b['valid_completed_count']} / {len(pair_lookup)} "
                f"({val_b['pending_count']} pending)."
            )

    status_json = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    if status_json.get("human_annotation_status") != "completed":
        blockers.append(
            f"Collection manifest reports human_annotation_status='{status_json.get('human_annotation_status')}', expected 'completed'."
        )

    common_pair_count = 0
    if val_a and val_b and val_a["file_integrity_passed"] and val_b["file_integrity_passed"]:
        ids_a = {r["pair_id"] for r in val_a["completed_records"]}
        ids_b = {r["pair_id"] for r in val_b["completed_records"]}
        common_pair_count = len(ids_a & ids_b)
        if common_pair_count != len(pair_lookup):
            blockers.append(f"Common completed unique pair_ids = {common_pair_count} / {len(pair_lookup)}.")

    passed = len(blockers) == 0
    return {
        "preflight_passed": passed,
        "checked_at": datetime.now(UTC).isoformat(),
        "inspected_files": inspected_files,
        "conditions": {
            "two_independently_identified_reviewers": len(reg_rows) == 2 and ("BIO_REVIEWER_A" in reg_by_id) and ("BIO_REVIEWER_B" in reg_by_id),
            "verified_reviewer_qualifications": qual_a and qual_b,
            "reviewer_a_valid_completed": val_a["valid_completed_count"] if val_a else 0,
            "reviewer_b_valid_completed": val_b["valid_completed_count"] if val_b else 0,
            "total_valid_completed": (val_a["valid_completed_count"] if val_a else 0) + (val_b["valid_completed_count"] if val_b else 0),
            "expected_per_reviewer": len(pair_lookup),
            "expected_total": len(pair_lookup) * 2,
            "common_completed_pair_ids": common_pair_count,
            "duplicate_or_missing_errors": (
                bool(val_a and (val_a["duplicate_pair_ids"] or val_a["missing_pair_ids"]))
                or bool(val_b and (val_b["duplicate_pair_ids"] or val_b["missing_pair_ids"]))
            ),
            "invalid_schema_records": (val_a["invalid_row_count"] if val_a else 0) + (val_b["invalid_row_count"] if val_b else 0),
        },
        "blockers": blockers,
        "reviewer_a_path": str(path_a.as_posix()),
        "reviewer_b_path": str(path_b.as_posix()),
        "reviewer_a_sha256": _file_sha256(path_a),
        "reviewer_b_sha256": _file_sha256(path_b),
        "eligible_pairs": eligible_pairs,
        "validation_a": val_a,
        "validation_b": val_b,
    }


def compute_nominal_agreement(
    labels_a: list[str],
    labels_b: list[str],
    label_order: list[str],
) -> dict[str, Any]:
    """Compute unweighted nominal Cohen's Kappa, raw agreement, and ordered confusion matrix."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Reviewer label sequences must have equal length.")
    n = len(labels_a)
    if n == 0:
        raise ValueError("Cannot compute agreement on zero paired annotations.")

    allowed = set(label_order)
    for la, lb in zip(labels_a, labels_b, strict=True):
        if la not in allowed or lb not in allowed:
            raise ValueError(f"Unexpected label pair ({la!r}, {lb!r}) outside permitted taxonomy {label_order}.")

    idx_map = {lbl: idx for idx, lbl in enumerate(label_order)}
    k = len(label_order)
    matrix: list[list[int]] = [[0 for _ in range(k)] for _ in range(k)]

    for la, lb in zip(labels_a, labels_b, strict=True):
        matrix[idx_map[la]][idx_map[lb]] += 1

    agree_count = sum(matrix[i][i] for i in range(k))
    p_o = agree_count / n

    dist_a = {lbl: sum(matrix[idx_map[lbl]]) for lbl in label_order}
    dist_b = {lbl: sum(matrix[r][idx_map[lbl]] for r in range(k)) for lbl in label_order}

    p_e = sum((dist_a[lbl] / n) * (dist_b[lbl] / n) for lbl in label_order)
    if abs(1.0 - p_e) < 1e-12:
        kappa: float | None = 1.0 if abs(p_o - 1.0) < 1e-12 else None
        sparsity_warning = "Degenerate expected agreement p_e = 1.0 (single-class concentration)."
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)
        sparsity_warning = None

    per_class: dict[str, dict[str, Any]] = {}
    for lbl in label_order:
        i = idx_map[lbl]
        tp = matrix[i][i]
        row_sum = dist_a[lbl]
        col_sum = dist_b[lbl]
        union_support = row_sum + col_sum - tp
        per_class[lbl] = {
            "agree_count": tp,
            "reviewer_a_count": row_sum,
            "reviewer_b_count": col_sum,
            "union_support": union_support,
            "positive_specific_agreement": round((2.0 * tp) / (row_sum + col_sum), 6) if (row_sum + col_sum) > 0 else None,
            "jaccard_agreement": round(tp / union_support, 6) if union_support > 0 else None,
        }

    sparse_classes = [lbl for lbl in label_order if (dist_a[lbl] + dist_b[lbl]) < 5]

    return {
        "n_pairs": n,
        "label_order": list(label_order),
        "raw_agreement": round(p_o, 6),
        "expected_chance_agreement": round(p_e, 6),
        "cohen_kappa": round(kappa, 6) if kappa is not None else None,
        "agree_count": agree_count,
        "disagree_count": n - agree_count,
        "confusion_matrix": matrix,
        "reviewer_a_distribution": dist_a,
        "reviewer_b_distribution": dist_b,
        "per_class_metrics": per_class,
        "sparse_classes": sparse_classes,
        "sparsity_warning": sparsity_warning,
    }


def compute_bootstrap_confidence_intervals(
    paired_items: list[dict[str, Any]],
    label_field_a: str,
    label_field_b: str,
    label_order: list[str],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    group_key: str | None = None,
) -> dict[str, Any]:
    """Compute pair-level or source-grouped (cluster) bootstrap 95% CIs for kappa and raw agreement."""
    if not paired_items:
        raise ValueError("Cannot run bootstrap resampling on empty paired_items.")

    rng = random.Random(seed)
    kappa_samples: list[float] = []
    raw_samples: list[float] = []

    if group_key is not None:
        groups: dict[str, list[dict[str, Any]]] = {}
        for item in paired_items:
            g_val = str(item.get(group_key) or item.get("pair_id"))
            groups.setdefault(g_val, []).append(item)
        group_keys = sorted(groups.keys())
        n_units = len(group_keys)

        for _ in range(n_bootstrap):
            sampled_keys = rng.choices(group_keys, k=n_units)
            sample = [row for gk in sampled_keys for row in groups[gk]]
            metrics = compute_nominal_agreement(
                [str(r[label_field_a]) for r in sample],
                [str(r[label_field_b]) for r in sample],
                label_order,
            )
            raw_samples.append(metrics["raw_agreement"])
            if metrics["cohen_kappa"] is not None:
                kappa_samples.append(metrics["cohen_kappa"])
        method = f"cluster_bootstrap_by_{group_key}"
    else:
        n_units = len(paired_items)
        for _ in range(n_bootstrap):
            sample = rng.choices(paired_items, k=n_units)
            metrics = compute_nominal_agreement(
                [str(r[label_field_a]) for r in sample],
                [str(r[label_field_b]) for r in sample],
                label_order,
            )
            raw_samples.append(metrics["raw_agreement"])
            if metrics["cohen_kappa"] is not None:
                kappa_samples.append(metrics["cohen_kappa"])
        method = "pair_level_bootstrap"

    def _percentile_ci(vals: list[float]) -> dict[str, float | None]:
        if not vals:
            return {"lower_95": None, "upper_95": None, "valid_replicates": 0}
        ordered = sorted(vals)
        lo_idx = max(0, int(0.025 * (len(ordered) - 1)))
        hi_idx = min(len(ordered) - 1, int(0.975 * (len(ordered) - 1)))
        return {
            "lower_95": round(ordered[lo_idx], 6),
            "upper_95": round(ordered[hi_idx], 6),
            "valid_replicates": len(ordered),
        }

    return {
        "n_pairs": len(paired_items),
        "unique_groups": len({str(r.get(group_key or "pair_id")) for r in paired_items}),
        "bootstrap_samples": n_bootstrap,
        "resampling_method": method,
        "ci_method": "empirical_percentile_95",
        "seed": seed,
        "raw_agreement_ci_95": _percentile_ci(raw_samples),
        "cohen_kappa_ci_95": _percentile_ci(kappa_samples),
    }


def categorize_disagreement(
    rec_a: dict[str, Any],
    rec_b: dict[str, Any],
    pair_meta: dict[str, Any],
) -> str:
    """Heuristically tag the disagreement dimension for human adjudicator triage only."""
    la = str(rec_a["primary_label"])
    lb = str(rec_b["primary_label"])
    sa = str(rec_a["evidence_support"])
    sb = str(rec_b["evidence_support"])

    if "UNASSESSABLE" in (la, lb):
        return "unassessable_evidence"
    if "MIXED" in (la, lb):
        return "mixed_evidence"
    if "INSUFFICIENT" in (la, lb):
        return "missing_contextual_information"
    if "PARTIAL_SUPPORT" in (sa, sb):
        return "partial_evidence_support"

    combined_text = " ".join(
        [
            str(pair_meta.get("atomic_claim", "")),
            str(rec_a.get("rationale", "")),
            str(rec_b.get("rationale", "")),
        ]
    ).lower()

    if re.search(r"\b(no|not|never|neither|fail|failed|lack|without|inhibit|abolish|independent)\b", combined_text):
        return "negation"
    if re.search(r"\b(\d+(\.\d+)?%|fold|mg|ug|ml|ic50|dose|dosage|p\s*[<=>])\b", combined_text):
        return "numerical_or_dosage"
    if re.search(r"\b(activate|suppress|upregulate|downregulate|induce|repress|cause|direction|reverse)\b", combined_text):
        return "molecular_directionality"
    if re.search(r"\b(gene|protein|isoform|receptor|knockdown|mutant|expression)\b", combined_text):
        return "gene_or_protein_entity"
    return "general_consistency_disagreement"


def build_disagreement_and_adjudication_queues(
    paired_records: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Extract all primary/secondary disagreements into immutable triage and adjudication templates."""
    disagreement_rows: list[dict[str, str]] = []
    adjudication_rows: list[dict[str, str]] = []

    for row in paired_records:
        la = str(row["reviewer_a_primary_label"])
        lb = str(row["reviewer_b_primary_label"])
        sa = str(row["reviewer_a_secondary_label"])
        sb = str(row["reviewer_b_secondary_label"])
        if la == lb and sa == sb:
            continue

        cat = categorize_disagreement(
            {
                "primary_label": la,
                "evidence_support": sa,
                "rationale": row["reviewer_a_rationale"],
            },
            {
                "primary_label": lb,
                "evidence_support": sb,
                "rationale": row["reviewer_b_rationale"],
            },
            row,
        )

        disagreement_rows.append(
            {
                "pair_id": str(row["pair_id"]),
                "domain": str(row.get("domain", "biomedical")),
                "corpus_pool": str(row.get("corpus_pool", "")),
                "reviewer_a_pseudonym": REVIEWER_PSEUDONYMS["A"],
                "reviewer_b_pseudonym": REVIEWER_PSEUDONYMS["B"],
                "reviewer_a_primary_label": la,
                "reviewer_b_primary_label": lb,
                "reviewer_a_secondary_label": sa,
                "reviewer_b_secondary_label": sb,
                "evidence_text": str(row["evidence_text"]),
                "atomic_claim": str(row["atomic_claim"]),
                "reviewer_a_rationale": str(row["reviewer_a_rationale"]),
                "reviewer_b_rationale": str(row["reviewer_b_rationale"]),
                "disagreement_category": cat,
                "adjudication_status": "PENDING_ADJUDICATION",
            }
        )

        adjudication_rows.append(
            {
                "pair_id": str(row["pair_id"]),
                "corpus_pool": str(row.get("corpus_pool", "")),
                "evidence_text": str(row["evidence_text"]),
                "atomic_claim": str(row["atomic_claim"]),
                "reviewer_a_pseudonym": REVIEWER_PSEUDONYMS["A"],
                "reviewer_a_primary_label": la,
                "reviewer_a_secondary_label": sa,
                "reviewer_a_rationale": str(row["reviewer_a_rationale"]),
                "reviewer_a_supporting_quote": str(row.get("reviewer_a_supporting_quote", "")),
                "reviewer_a_conflicting_quote": str(row.get("reviewer_a_conflicting_quote", "")),
                "reviewer_b_pseudonym": REVIEWER_PSEUDONYMS["B"],
                "reviewer_b_primary_label": lb,
                "reviewer_b_secondary_label": sb,
                "reviewer_b_rationale": str(row["reviewer_b_rationale"]),
                "reviewer_b_supporting_quote": str(row.get("reviewer_b_supporting_quote", "")),
                "reviewer_b_conflicting_quote": str(row.get("reviewer_b_conflicting_quote", "")),
                "disagreement_category": cat,
                "adjudicator_id": "",
                "adjudicator_qualification_verified": "false",
                "adjudication_decision": "",
                "adjudication_secondary_label": "",
                "adjudicator_rationale": "",
                "adjudicated_at": "",
                "adjudication_status": "PENDING_ADJUDICATION",
            }
        )

    return disagreement_rows, adjudication_rows


def write_confusion_matrix_csv(
    out_path: Path,
    label_order: list[str],
    matrix: list[list[int]] | None,
) -> tuple[int, str]:
    """Write an ordered 5x5 confusion matrix (rows=Reviewer A, cols=Reviewer B), using NA when uncomputed."""
    header = ["reviewer_A_label \\ reviewer_B_label", *label_order]
    rows: list[dict[str, str]] = []
    for i, lbl_a in enumerate(label_order):
        row: dict[str, str] = {header[0]: lbl_a}
        for j, lbl_b in enumerate(label_order):
            row[lbl_b] = str(matrix[i][j]) if matrix is not None else "NA"
        rows.append(row)
    return write_csv_rows(rows, header, out_path)


def run_phase5_4_pipeline(
    phase5_3_dir: Path,
    out_dir: Path,
    *,
    bootstrap_samples: int = 1000,
    seed: int = 42,
    reviewer_a_path: Path | None = None,
    reviewer_b_path: Path | None = None,
    adjudication_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run Phase 5.4 pre-flight validation and (only if passed) full IAA and dataset freeze."""
    out_dir.mkdir(parents=True, exist_ok=True)
    preflight = run_preflight_validation(
        phase5_3_dir=phase5_3_dir,
        reviewer_a_path=reviewer_a_path,
        reviewer_b_path=reviewer_b_path,
    )

    if not preflight["preflight_passed"]:
        # Explicitly halt IAA and emit honest not_estimable / BLOCKED_PREFLIGHT artifacts
        blocked_primary = {
            "phase": "5.4",
            "status": "not_estimable_blocked_preflight",
            "guideline_version": ANNOTATION_GUIDELINE_VERSION,
            "label_order": PRIMARY_LABEL_ORDER,
            "n_pairs_evaluated": 0,
            "raw_agreement": None,
            "cohen_kappa": None,
            "confusion_matrix": None,
            "blockers": preflight["blockers"],
        }
        blocked_secondary = {
            "phase": "5.4",
            "status": "not_estimable_blocked_preflight",
            "guideline_version": ANNOTATION_GUIDELINE_VERSION,
            "label_order": SECONDARY_LABEL_ORDER,
            "n_pairs_evaluated": 0,
            "raw_agreement": None,
            "cohen_kappa": None,
            "confusion_matrix": None,
            "blockers": preflight["blockers"],
        }
        blocked_cis = {
            "phase": "5.4",
            "status": "not_estimable_blocked_preflight",
            "bootstrap_samples": bootstrap_samples,
            "resampling_method": "pair_level_and_pmid_cluster_bootstrap",
            "ci_method": "empirical_percentile_95",
            "seed": seed,
            "unique_pmids": len({str(p.get("pmid", "")) for p in preflight["eligible_pairs"]}),
            "sample_size_expected": len(preflight["eligible_pairs"]),
            "sample_size_evaluated": 0,
            "raw_agreement_ci_95": None,
            "cohen_kappa_ci_95": None,
            "blockers": preflight["blockers"],
        }
        blocked_pools = {
            "phase": "5.4",
            "status": "not_estimable_blocked_preflight",
            "pool_a_independent_rag_corpus": {"expected_pairs": 80, "evaluated_pairs": 0, "cohen_kappa": None, "raw_agreement": None},
            "pool_b_phase5_2d_dev_audit": {
                "expected_pairs": 120,
                "evaluated_pairs": 0,
                "cohen_kappa": None,
                "raw_agreement": None,
                "limitation": "Derived from BioNLI dev evaluation; never valid as independent test or calibration evidence.",
            },
            "combined": {"expected_pairs": 200, "evaluated_pairs": 0, "cohen_kappa": None, "raw_agreement": None},
            "blockers": preflight["blockers"],
        }

        (out_dir / "primary_label_agreement.json").write_text(json.dumps(blocked_primary, indent=2) + "\n", encoding="utf-8")
        (out_dir / "secondary_label_agreement.json").write_text(json.dumps(blocked_secondary, indent=2) + "\n", encoding="utf-8")
        (out_dir / "agreement_confidence_intervals.json").write_text(json.dumps(blocked_cis, indent=2) + "\n", encoding="utf-8")
        (out_dir / "pool_specific_agreement.json").write_text(json.dumps(blocked_pools, indent=2) + "\n", encoding="utf-8")
        write_confusion_matrix_csv(out_dir / "primary_label_confusion_matrix.csv", PRIMARY_LABEL_ORDER, None)
        write_confusion_matrix_csv(out_dir / "secondary_label_confusion_matrix.csv", SECONDARY_LABEL_ORDER, None)
        write_csv_rows([], DISAGREEMENT_QUEUE_COLUMNS, out_dir / "reviewer_disagreement_queue.csv")
        write_csv_rows([], ADJUDICATION_QUEUE_COLUMNS, out_dir / "adjudication_template.csv")

        manifest = {
            "phase": "5.4",
            "phase5_4_status": "BLOCKED_PREFLIGHT",
            "phase5_4_complete": False,
            "phase5_5_calibration_ready": False,
            "generated_at": datetime.now(UTC).isoformat(),
            "source_inputs": {
                "reviewer_a_path": preflight["reviewer_a_path"],
                "reviewer_a_sha256": preflight["reviewer_a_sha256"],
                "reviewer_b_path": preflight["reviewer_b_path"],
                "reviewer_b_sha256": preflight["reviewer_b_sha256"],
            },
            "lifecycle_counts": {
                "expected_pairs": len(preflight["eligible_pairs"]),
                "independently_annotated_pairs": 0,
                "agreement_calculated": False,
                "disagreement_unresolved": 0,
                "human_adjudicated": 0,
                "final_consensus_label": 0,
            },
            "blockers": preflight["blockers"],
        }
        (out_dir / "phase5_4_dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return {"preflight": preflight, "manifest": manifest}

    # --- Full IAA execution path (only entered when all 400 annotations & qualifications pass) ---
    rec_a_map = {str(r["pair_id"]): r for r in preflight["validation_a"]["completed_records"]}
    rec_b_map = {str(r["pair_id"]): r for r in preflight["validation_b"]["completed_records"]}
    adj_map = {
        str(r["pair_id"]): r
        for r in (adjudication_records or [])
        if str(r.get("adjudication_decision", "")).strip() in PRIMARY_LABEL_ORDER
        and str(r.get("adjudicator_id", "")).strip()
    }

    paired_items: list[dict[str, Any]] = []
    for pair in preflight["eligible_pairs"]:
        pid = str(pair["pair_id"])
        ra = rec_a_map[pid]
        rb = rec_b_map[pid]
        paired_items.append(
            {
                "pair_id": pid,
                "pmid": str(pair.get("pmid", "")),
                "domain": str(pair.get("domain", "biomedical")),
                "corpus_pool": str(pair.get("corpus_pool", "")),
                "evidence_text": str(pair["evidence_text"]),
                "atomic_claim": str(pair["atomic_claim"]),
                "reviewer_a_primary_label": str(ra["primary_label"]),
                "reviewer_b_primary_label": str(rb["primary_label"]),
                "reviewer_a_secondary_label": str(ra["evidence_support"]),
                "reviewer_b_secondary_label": str(rb["evidence_support"]),
                "reviewer_a_rationale": str(ra["rationale"]),
                "reviewer_b_rationale": str(rb["rationale"]),
                "reviewer_a_supporting_quote": str(ra.get("supporting_quote", "")),
                "reviewer_a_conflicting_quote": str(ra.get("conflicting_quote", "")),
                "reviewer_b_supporting_quote": str(rb.get("supporting_quote", "")),
                "reviewer_b_conflicting_quote": str(rb.get("conflicting_quote", "")),
            }
        )

    primary_iaa = compute_nominal_agreement(
        [r["reviewer_a_primary_label"] for r in paired_items],
        [r["reviewer_b_primary_label"] for r in paired_items],
        PRIMARY_LABEL_ORDER,
    )
    secondary_iaa = compute_nominal_agreement(
        [r["reviewer_a_secondary_label"] for r in paired_items],
        [r["reviewer_b_secondary_label"] for r in paired_items],
        SECONDARY_LABEL_ORDER,
    )

    ci_pair = compute_bootstrap_confidence_intervals(
        paired_items,
        "reviewer_a_primary_label",
        "reviewer_b_primary_label",
        PRIMARY_LABEL_ORDER,
        n_bootstrap=bootstrap_samples,
        seed=seed,
        group_key=None,
    )
    ci_pmid = compute_bootstrap_confidence_intervals(
        paired_items,
        "reviewer_a_primary_label",
        "reviewer_b_primary_label",
        PRIMARY_LABEL_ORDER,
        n_bootstrap=bootstrap_samples,
        seed=seed,
        group_key="pmid",
    )

    pool_a_items = [r for r in paired_items if r["corpus_pool"] == "independent_rag_corpus"]
    pool_b_items = [r for r in paired_items if r["corpus_pool"] == "phase5_2d_dev_audit"]
    pool_summary = {
        "phase": "5.4",
        "status": "completed",
        "pool_a_independent_rag_corpus": compute_nominal_agreement(
            [r["reviewer_a_primary_label"] for r in pool_a_items],
            [r["reviewer_b_primary_label"] for r in pool_a_items],
            PRIMARY_LABEL_ORDER,
        )
        if pool_a_items
        else None,
        "pool_b_phase5_2d_dev_audit": {
            **(
                compute_nominal_agreement(
                    [r["reviewer_a_primary_label"] for r in pool_b_items],
                    [r["reviewer_b_primary_label"] for r in pool_b_items],
                    PRIMARY_LABEL_ORDER,
                )
                if pool_b_items
                else {}
            ),
            "limitation": "Derived from BioNLI dev evaluation; must not be reported as independent test or calibration evidence.",
        },
        "combined": primary_iaa,
    }

    disagreements, adj_queue = build_disagreement_and_adjudication_queues(paired_items)

    # Preserve pseudonymized versioned dataset freeze
    frozen_rows: list[dict[str, Any]] = []
    adjudicated_count = 0
    consensus_count = 0
    unresolved_count = 0

    for item in paired_items:
        pid = item["pair_id"]
        agree_primary = item["reviewer_a_primary_label"] == item["reviewer_b_primary_label"]
        adj_rec = adj_map.get(pid)
        if agree_primary:
            lifecycle_state = "final_consensus_label"
            consensus_label: str | None = item["reviewer_a_primary_label"]
            consensus_count += 1
        elif adj_rec is not None:
            lifecycle_state = "human_adjudicated"
            consensus_label = str(adj_rec["adjudication_decision"])
            adjudicated_count += 1
            consensus_count += 1
        else:
            lifecycle_state = "disagreement_unresolved"
            consensus_label = None
            unresolved_count += 1

        frozen_rows.append(
            {
                "pair_id": pid,
                "pmid": item["pmid"],
                "corpus_pool": item["corpus_pool"],
                "reviewer_a_pseudonym": REVIEWER_PSEUDONYMS["A"],
                "reviewer_b_pseudonym": REVIEWER_PSEUDONYMS["B"],
                "reviewer_a_primary_label": item["reviewer_a_primary_label"],
                "reviewer_b_primary_label": item["reviewer_b_primary_label"],
                "reviewer_a_secondary_label": item["reviewer_a_secondary_label"],
                "reviewer_b_secondary_label": item["reviewer_b_secondary_label"],
                "independently_annotated": True,
                "agreement_calculated": True,
                "lifecycle_state": lifecycle_state,
                "adjudication": adj_rec,
                "final_consensus_label": consensus_label,
            }
        )

    (out_dir / "primary_label_agreement.json").write_text(json.dumps(primary_iaa, indent=2) + "\n", encoding="utf-8")
    (out_dir / "secondary_label_agreement.json").write_text(json.dumps(secondary_iaa, indent=2) + "\n", encoding="utf-8")
    (out_dir / "agreement_confidence_intervals.json").write_text(
        json.dumps({"pair_level": ci_pair, "source_grouped_pmid": ci_pmid}, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "pool_specific_agreement.json").write_text(json.dumps(pool_summary, indent=2) + "\n", encoding="utf-8")
    write_confusion_matrix_csv(out_dir / "primary_label_confusion_matrix.csv", PRIMARY_LABEL_ORDER, primary_iaa["confusion_matrix"])
    write_confusion_matrix_csv(out_dir / "secondary_label_confusion_matrix.csv", SECONDARY_LABEL_ORDER, secondary_iaa["confusion_matrix"])
    write_csv_rows(disagreements, DISAGREEMENT_QUEUE_COLUMNS, out_dir / "reviewer_disagreement_queue.csv")
    write_csv_rows(adj_queue, ADJUDICATION_QUEUE_COLUMNS, out_dir / "adjudication_template.csv")

    frozen_path = out_dir / "phase5_4_frozen_dataset.jsonl"
    with open(frozen_path, "w", encoding="utf-8", newline="\n") as f:
        for row in frozen_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "phase": "5.4",
        "phase5_4_status": "COMPLETED" if unresolved_count == 0 else "COMPLETED_PENDING_ADJUDICATION",
        "phase5_4_complete": True,
        "adjudication_complete": unresolved_count == 0,
        "generated_at": datetime.now(UTC).isoformat(),
        "source_inputs": {
            "reviewer_a_path": preflight["reviewer_a_path"],
            "reviewer_a_sha256": preflight["reviewer_a_sha256"],
            "reviewer_b_path": preflight["reviewer_b_path"],
            "reviewer_b_sha256": preflight["reviewer_b_sha256"],
        },
        "frozen_dataset_sha256": _file_sha256(frozen_path),
        "lifecycle_counts": {
            "expected_pairs": len(paired_items),
            "independently_annotated_pairs": len(paired_items),
            "agreement_calculated": True,
            "disagreement_unresolved": unresolved_count,
            "human_adjudicated": adjudicated_count,
            "final_consensus_label": consensus_count,
        },
    }
    (out_dir / "phase5_4_dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "preflight": preflight,
        "primary_iaa": primary_iaa,
        "secondary_iaa": secondary_iaa,
        "confidence_intervals": {"pair_level": ci_pair, "source_grouped_pmid": ci_pmid},
        "pool_specific": pool_summary,
        "disagreements": disagreements,
        "manifest": manifest,
    }


def main_check_csv_order(csv_path: Path) -> list[str]:
    """Read header order from a written confusion matrix CSV (verification utility)."""
    with open(csv_path, encoding="utf-8", newline="") as f:
        return next(csv.reader(f))
