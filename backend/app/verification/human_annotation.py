"""Human Expert Annotation Schema, Validation, and Canonical Dataset Builder for Evidentara Phase 5.3.

Enforces strict research-integrity guarantees:
- Distinguishes compatibility (primary_label) from direct evidence support (evidence_support).
- Never fabricates human labels, qualifications, agreement metrics, or adjudication outcomes.
- Strictly blocks model/AI/heuristic outputs from entering annotator-facing packages or annotation records.
- Leaves missing annotations explicitly marked missing rather than imputing model predictions.
- Preserves raw Annotator A and Annotator B records independently in canonical output.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Any

ANNOTATION_GUIDELINE_VERSION = "1.0.0"

PRIMARY_LABELS: tuple[str, ...] = (
    "CONSISTENT",
    "INCONSISTENT",
    "INSUFFICIENT",
    "MIXED",
    "UNASSESSABLE",
)

EVIDENCE_SUPPORT_LABELS: tuple[str, ...] = (
    "DIRECT_SUPPORT",
    "PARTIAL_SUPPORT",
    "NO_DIRECT_SUPPORT",
    "DIRECT_CONFLICT",
    "CANNOT_DETERMINE",
)

REVIEW_STATUSES: tuple[str, ...] = (
    "pending",
    "completed",
    "needs_adjudication",
    "flagged",
)

BINARY_EVAL_MAPPING: dict[str, str | None] = {
    "CONSISTENT": "CONSISTENT",
    "INCONSISTENT": "INCONSISTENT",
    "INSUFFICIENT": None,
    "MIXED": None,
    "UNASSESSABLE": None,
}

# Columns strictly prohibited in annotator-facing packages to avoid bias/leakage
PROHIBITED_ANNOTATOR_FIELDS: frozenset[str] = frozenset(
    {
        "bionli_label",
        "bionli_probabilities",
        "bionli_raw_logits",
        "heuristic_label",
        "model_prediction",
        "model_confidence",
        "phase5_2d_is_correct",
        "bionli_true_label",
        "perturbation_category",
        "label_cat",
        "ori_conclusion",
    }
)

DISALLOWED_AI_ANNOTATOR_MARKERS: tuple[str, ...] = (
    "llm",
    "qwen",
    "gpt",
    "claude",
    "gemini",
    "biomedbert",
    "modernbert",
    "bionli",
    "mednli",
    "heuristic",
    "auto_label",
    "synthetic_annotator",
)

ANNOTATOR_TEMPLATE_COLUMNS: list[str] = [
    "presentation_order",
    "pair_id",
    "pmid",
    "source_dataset",
    "evidence_text",
    "atomic_claim",
    "annotator_id",
    "annotation_guideline_version",
    "primary_label",
    "evidence_support",
    "rationale",
    "supporting_quote",
    "conflicting_quote",
    "uncertainty_reason",
    "annotated_at",
    "review_status",
]

ADJUDICATION_TEMPLATE_COLUMNS: list[str] = [
    "pair_id",
    "pmid",
    "evidence_text",
    "atomic_claim",
    "annotator_a_id",
    "annotator_a_primary_label",
    "annotator_a_evidence_support",
    "annotator_a_rationale",
    "annotator_b_id",
    "annotator_b_primary_label",
    "annotator_b_evidence_support",
    "annotator_b_rationale",
    "adjudicator_id",
    "final_adjudicated_label",
    "final_evidence_support",
    "adjudication_rationale",
    "adjudicated_at",
    "adjudication_status",
]


def normalize_ws(text: str) -> str:
    """Collapse arbitrary whitespace runs into single spaces."""
    return " ".join(str(text or "").split())


def compute_lexical_overlap(evidence_text: str, claim_text: str) -> float:
    """Compute content-token overlap ratio relative to claim length."""
    c_tokens = {w for w in re.findall(r"[a-z0-9\-]+", claim_text.lower()) if len(w) > 2}
    e_tokens = {w for w in re.findall(r"[a-z0-9\-]+", evidence_text.lower()) if len(w) > 2}
    if not c_tokens:
        return 0.0
    return round(len(c_tokens & e_tokens) / len(c_tokens), 4)


def verify_quote_traceable(quote: str, evidence_text: str) -> bool:
    """Verify a supplied quote traces directly back to the provided evidence text."""
    clean_quote = normalize_ws(quote).strip("\"' ").lower()
    if not clean_quote:
        return True
    clean_evidence = normalize_ws(evidence_text).lower()
    if clean_quote in clean_evidence:
        return True
    # Fallback: strip BioNLI inline boundary tags if evidence contains them and check token sequence
    stripped_evidence = normalize_ws(re.sub(r"</?(?:el|le|re|er|exp|end)>", " ", clean_evidence))
    stripped_quote = normalize_ws(re.sub(r"</?(?:el|le|re|er|exp|end)>", " ", clean_quote))
    return bool(stripped_quote) and stripped_quote in stripped_evidence


class AnnotationValidationError(ValueError):
    """Raised when an annotation record or package violates Phase 5.3 integrity rules."""


def validate_annotation_record(
    record: dict[str, Any],
    pair_lookup: dict[str, dict[str, Any]],
    seen_pairs: set[tuple[str, str]] | None = None,
) -> str:
    """Validate a single human annotation record.

    Returns:
        'pending' if the record is an untouched blank template row,
        'completed' if the record is a fully validated human annotation.

    Raises:
        AnnotationValidationError on invalid labels, missing rationales, duplicate pairs,
        untraceable quotes, prohibited AI markers, or schema violations.
    """
    required_keys = {
        "pair_id",
        "annotator_id",
        "annotation_guideline_version",
        "primary_label",
        "evidence_support",
        "rationale",
        "supporting_quote",
        "conflicting_quote",
        "uncertainty_reason",
        "annotated_at",
        "review_status",
    }
    missing_keys = required_keys - set(record.keys())
    if missing_keys:
        raise AnnotationValidationError(f"Missing required annotation fields: {sorted(missing_keys)}")

    pair_id = str(record["pair_id"] or "").strip()
    if not pair_id or pair_id not in pair_lookup:
        raise AnnotationValidationError(f"Unknown or missing pair_id '{pair_id}'.")

    annotator_id = str(record["annotator_id"] or "").strip()
    if not annotator_id:
        raise AnnotationValidationError(f"Missing annotator_id for pair '{pair_id}'.")

    lower_ann = annotator_id.lower()
    if any(marker in lower_ann for marker in DISALLOWED_AI_ANNOTATOR_MARKERS):
        raise AnnotationValidationError(
            f"Disallowed AI/model annotator_id '{annotator_id}'. Only human annotators are permitted."
        )

    if seen_pairs is not None:
        key = (pair_id, annotator_id)
        if key in seen_pairs:
            raise AnnotationValidationError(f"Duplicate annotation for (pair_id={pair_id}, annotator_id={annotator_id}).")
        seen_pairs.add(key)

    guideline_ver = str(record["annotation_guideline_version"] or "").strip()
    if guideline_ver != ANNOTATION_GUIDELINE_VERSION:
        raise AnnotationValidationError(
            f"Guideline version mismatch for pair '{pair_id}': expected '{ANNOTATION_GUIDELINE_VERSION}', got '{guideline_ver}'."
        )

    review_status = str(record["review_status"] or "").strip().lower()
    if review_status not in REVIEW_STATUSES:
        raise AnnotationValidationError(
            f"Invalid review_status '{review_status}' for pair '{pair_id}'. Allowed: {REVIEW_STATUSES}"
        )

    primary_label = str(record["primary_label"] or "").strip()
    evidence_support = str(record["evidence_support"] or "").strip()
    rationale = str(record["rationale"] or "").strip()
    supporting_quote = str(record["supporting_quote"] or "").strip()
    conflicting_quote = str(record["conflicting_quote"] or "").strip()
    uncertainty_reason = str(record["uncertainty_reason"] or "").strip()
    annotated_at = str(record["annotated_at"] or "").strip()

    # Strictly pending blank template rows must have no fabricated/partial labels
    if review_status == "pending":
        if primary_label or evidence_support or rationale or annotated_at:
            raise AnnotationValidationError(
                f"Pending row for pair '{pair_id}' unexpectedly contains partial label/timestamp data."
            )
        return "pending"

    # Completed / flagged / needs_adjudication records require full schema compliance
    if primary_label not in PRIMARY_LABELS:
        raise AnnotationValidationError(
            f"Invalid primary_label '{primary_label}' for pair '{pair_id}'. Allowed: {PRIMARY_LABELS}"
        )

    if evidence_support not in EVIDENCE_SUPPORT_LABELS:
        raise AnnotationValidationError(
            f"Invalid evidence_support '{evidence_support}' for pair '{pair_id}'. Allowed: {EVIDENCE_SUPPORT_LABELS}"
        )

    if len(rationale) < 10:
        raise AnnotationValidationError(
            f"Missing or insufficient rationale (min 10 chars) for pair '{pair_id}'."
        )

    if not annotated_at:
        raise AnnotationValidationError(f"Missing annotated_at timestamp for pair '{pair_id}'.")
    try:
        datetime.fromisoformat(annotated_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise AnnotationValidationError(
            f"Invalid ISO-8601 annotated_at timestamp '{annotated_at}' for pair '{pair_id}'."
        ) from exc

    evidence_text = str(pair_lookup[pair_id]["evidence_text"])

    if supporting_quote and not verify_quote_traceable(supporting_quote, evidence_text):
        raise AnnotationValidationError(
            f"supporting_quote for pair '{pair_id}' is not traceable to the supplied evidence passage."
        )

    if conflicting_quote and not verify_quote_traceable(conflicting_quote, evidence_text):
        raise AnnotationValidationError(
            f"conflicting_quote for pair '{pair_id}' is not traceable to the supplied evidence passage."
        )

    if (primary_label == "INCONSISTENT" or evidence_support == "DIRECT_CONFLICT") and not conflicting_quote:
        raise AnnotationValidationError(
            f"conflicting_quote is required for INCONSISTENT / DIRECT_CONFLICT annotation on pair '{pair_id}'."
        )

    if primary_label == "MIXED" and (not supporting_quote or not conflicting_quote):
        raise AnnotationValidationError(
            f"MIXED label on pair '{pair_id}' requires both supporting_quote and conflicting_quote."
        )

    if (
        primary_label in {"INSUFFICIENT", "MIXED", "UNASSESSABLE"}
        or evidence_support == "CANNOT_DETERMINE"
    ) and not uncertainty_reason:
        raise AnnotationValidationError(
            f"uncertainty_reason is required for '{primary_label}' / '{evidence_support}' on pair '{pair_id}'."
        )

    return "completed"


def load_annotation_records(file_path: str | Path) -> list[dict[str, Any]]:
    """Read annotation records from CSV or JSONL file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {path}")

    if path.suffix.lower() == ".csv":
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    if path.suffix.lower() == ".jsonl":
        records: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return records
    raise ValueError(f"Unsupported annotation file format '{path.suffix}'. Expected .csv or .jsonl.")


def validate_annotation_file(
    file_path: str | Path,
    pair_lookup: dict[str, dict[str, Any]],
    expected_annotator_id: str | None = None,
) -> dict[str, Any]:
    """Validate an entire CSV or JSONL annotation file against pair_lookup."""
    records = load_annotation_records(file_path)
    seen_pairs: set[tuple[str, str]] = set()

    # Check for model prediction leakage in columns
    if records:
        leaked_cols = PROHIBITED_ANNOTATOR_FIELDS.intersection(records[0].keys())
        if leaked_cols:
            raise AnnotationValidationError(
                f"Prohibited model/prediction columns detected in {Path(file_path).name}: {sorted(leaked_cols)}"
            )

    completed_records: list[dict[str, Any]] = []
    pending_records: list[dict[str, Any]] = []

    for rec in records:
        if expected_annotator_id is not None and str(rec.get("annotator_id", "")).strip() != expected_annotator_id:
            raise AnnotationValidationError(
                f"Unexpected annotator_id '{rec.get('annotator_id')}' (expected '{expected_annotator_id}')."
            )
        state = validate_annotation_record(rec, pair_lookup=pair_lookup, seen_pairs=seen_pairs)
        if state == "pending":
            pending_records.append(rec)
        else:
            completed_records.append(rec)

    missing_pair_ids = sorted(set(pair_lookup.keys()) - {str(r["pair_id"]) for r in records})

    return {
        "file_path": str(Path(file_path).as_posix()),
        "total_rows": len(records),
        "completed_count": len(completed_records),
        "pending_count": len(pending_records),
        "missing_pair_ids": missing_pair_ids,
        "completed_records": completed_records,
        "pending_records": pending_records,
        "status": "completed" if len(completed_records) == len(pair_lookup) and not missing_pair_ids else "pending_human_annotation",
    }


def build_annotator_package(
    eligible_pairs: list[dict[str, Any]],
    annotator_id: str,
    shuffle_seed: int,
) -> list[dict[str, Any]]:
    """Build a blind, independently randomized annotator package without model prediction fields."""
    rng = random.Random(shuffle_seed)
    ordered = [dict(p) for p in eligible_pairs]
    rng.shuffle(ordered)

    rows: list[dict[str, Any]] = []
    for order_idx, pair in enumerate(ordered, start=1):
        # Double-check zero prohibited fields leaked
        leaked = PROHIBITED_ANNOTATOR_FIELDS.intersection(pair.keys())
        if leaked:
            raise AnnotationValidationError(f"Prohibited fields present in eligible pair {pair.get('pair_id')}: {leaked}")

        rows.append(
            {
                "presentation_order": order_idx,
                "pair_id": pair["pair_id"],
                "pmid": pair.get("pmid", ""),
                "source_dataset": pair.get("source_dataset", ""),
                "evidence_text": pair["evidence_text"],
                "atomic_claim": pair["atomic_claim"],
                "annotator_id": annotator_id,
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
        )
    return rows


def write_csv_rows(rows: list[dict[str, Any]], fieldnames: list[str], out_path: Path) -> tuple[int, str]:
    """Write rows cleanly to UTF-8 CSV with LF endings and return (size_bytes, sha256)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return out_path.stat().st_size, hashlib.sha256(out_path.read_bytes()).hexdigest()


def write_jsonl_rows(rows: list[dict[str, Any]], out_path: Path) -> tuple[int, str]:
    """Write rows cleanly to UTF-8 JSONL with LF endings and return (size_bytes, sha256)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_path.stat().st_size, hashlib.sha256(out_path.read_bytes()).hexdigest()


def build_canonical_analysis_dataset(
    eligible_pairs: list[dict[str, Any]],
    annotator_a_records: list[dict[str, Any]] | None = None,
    annotator_b_records: list[dict[str, Any]] | None = None,
    adjudication_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble the canonical analysis-ready dataset preserving raw A and B annotations separately.

    Never auto-merges annotator labels, never computes IAA (Phase 5.4), and never calibrates (Phase 5.5).
    """
    a_map = {str(r["pair_id"]): r for r in (annotator_a_records or []) if str(r.get("review_status", "")).lower() != "pending"}
    b_map = {str(r["pair_id"]): r for r in (annotator_b_records or []) if str(r.get("review_status", "")).lower() != "pending"}
    adj_map = {
        str(r["pair_id"]): r
        for r in (adjudication_records or [])
        if str(r.get("final_adjudicated_label", "")).strip() in PRIMARY_LABELS
    }

    canonical_records: list[dict[str, Any]] = []
    annotated_a_count = 0
    annotated_b_count = 0
    both_annotated_count = 0
    disagreement_count = 0
    adjudicated_count = 0
    missing_count = 0

    for pair in eligible_pairs:
        pid = str(pair["pair_id"])
        rec_a = a_map.get(pid)
        rec_b = b_map.get(pid)
        rec_adj = adj_map.get(pid)

        if rec_a:
            annotated_a_count += 1
        if rec_b:
            annotated_b_count += 1

        if rec_a and rec_b:
            both_annotated_count += 1
            missing_status = "complete_dual_annotation"
            if rec_a["primary_label"] == rec_b["primary_label"]:
                disagreement_status = "agree_primary_label"
            else:
                disagreement_status = "disagree_primary_label"
                disagreement_count += 1
        elif rec_a or rec_b:
            missing_status = "partial_single_annotator_missing"
            disagreement_status = "pending_second_annotator"
            missing_count += 1
        else:
            missing_status = "missing_both_annotators"
            disagreement_status = "pending_human_annotation"
            missing_count += 1

        if rec_adj and str(rec_adj.get("adjudicator_id", "")).strip():
            adjudication_status = "adjudicated"
            final_label = str(rec_adj["final_adjudicated_label"]).strip()
            final_support = str(rec_adj.get("final_evidence_support", "")).strip() or None
            adjudicated_count += 1
        elif disagreement_status == "disagree_primary_label":
            adjudication_status = "pending_adjudication"
            final_label = None
            final_support = None
        else:
            adjudication_status = "not_required" if disagreement_status == "agree_primary_label" else "pending_human_annotation"
            final_label = None
            final_support = None

        mapped_binary = BINARY_EVAL_MAPPING.get(final_label) if final_label else None

        canonical_records.append(
            {
                "pair_id": pid,
                "pmid": pair.get("pmid"),
                "source_dataset": pair.get("source_dataset"),
                "corpus_pool": pair.get("corpus_pool"),
                "evidence_id": pair.get("evidence_id"),
                "claim_id": pair.get("claim_id"),
                "evidence_text": pair["evidence_text"],
                "atomic_claim": pair["atomic_claim"],
                "sampling_stratum": pair.get("sampling_stratum"),
                "sampling_seed": pair.get("sampling_seed"),
                "bionli_train_overlap": pair.get("bionli_train_overlap"),
                "bionli_dev_overlap": pair.get("bionli_dev_overlap"),
                "annotator_a": rec_a,
                "annotator_b": rec_b,
                "disagreement_status": disagreement_status,
                "missing_status": missing_status,
                "adjudication_status": adjudication_status,
                "final_adjudicated_label": final_label,
                "final_evidence_support": final_support,
                "binary_eval_mapping_eligible": mapped_binary is not None,
                "binary_eval_mapped_label": mapped_binary,
            }
        )

    dataset_status = (
        "completed"
        if both_annotated_count == len(eligible_pairs) and disagreement_count == adjudicated_count
        else "pending_human_annotation"
    )

    return {
        "annotation_guideline_version": ANNOTATION_GUIDELINE_VERSION,
        "dataset_status": dataset_status,
        "summary": {
            "total_eligible_pairs": len(eligible_pairs),
            "annotated_by_a": annotated_a_count,
            "annotated_by_b": annotated_b_count,
            "independently_dual_annotated_pairs": both_annotated_count,
            "missing_or_incomplete_pairs": missing_count,
            "disagreement_pairs": disagreement_count,
            "adjudicated_pairs": adjudicated_count,
        },
        "binary_evaluation_mapping_spec": {
            "CONSISTENT": "CONSISTENT",
            "INCONSISTENT": "INCONSISTENT",
            "INSUFFICIENT": "EXCLUDED_FROM_BINARY_CALIBRATION",
            "MIXED": "EXCLUDED_FROM_BINARY_CALIBRATION",
            "UNASSESSABLE": "EXCLUDED_FROM_BINARY_CALIBRATION",
        },
        "records": canonical_records,
    }
