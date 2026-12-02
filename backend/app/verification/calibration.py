"""Phase 5.5 Confidence Calibration Infrastructure, Contracts, and Fail-Closed Readiness Evaluator.

Provides reusable calibration infrastructure strictly separated by NLI task:
- medical_nli: ModernBERT-MedNLI 3-class task (entailment, neutral, contradiction)
- biomedical_nli: BioNLI-BiomedBERT binary task (INCONSISTENT, CONSISTENT)

Research-integrity guarantees:
- Fail-closed readiness gating: blocks on missing gold labels, unresolved disagreements,
  incompatible label schemas, Pool B / train / dev / test / PMID leakage, or insufficient splits.
- Never fits or writes production calibration artifacts from synthetic, dev, or unverified data.
- Reuses app.verification.uncertainty primitives (apply_temperature_scaling, calculate_ece,
  calculate_brier_score) without altering existing inference weights or fallback policies.
- Preserves calibrated=False, calibration_status="not_calibrated", confidence=None when no valid
  verified calibration artifact exists.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from scipy.optimize import minimize_scalar

from app.verification.uncertainty import (
    apply_temperature_scaling,
    calculate_brier_score,
    calculate_ece,
)

CALIBRATION_SCHEMA_VERSION = "1.0.0"


class CalibrationStatus(StrEnum):
    """Explicit fail-closed Phase 5.5 calibration readiness and artifact statuses."""

    CALIBRATION_NOT_READY = "CALIBRATION_NOT_READY"
    BLOCKED_NO_GOLD_LABELS = "BLOCKED_NO_GOLD_LABELS"
    BLOCKED_INCOMPATIBLE_LABEL_SCHEMA = "BLOCKED_INCOMPATIBLE_LABEL_SCHEMA"
    BLOCKED_DATA_LEAKAGE = "BLOCKED_DATA_LEAKAGE"
    BLOCKED_INSUFFICIENT_ELIGIBLE_DATA = "BLOCKED_INSUFFICIENT_ELIGIBLE_DATA"
    CALIBRATION_READY = "CALIBRATION_READY"
    CALIBRATED = "CALIBRATED"


TASK_SPECS: dict[str, dict[str, Any]] = {
    "medical_nli": {
        "task_name": "medical_nli",
        "task_type": "multiclass",
        "model_backend": "modernbert_mednli",
        "model_id": "ygivenx/modernbert-base-mednli",
        "checkpoint_rel_path": "backend/storage/models/medical/modernbert-base-mednli",
        "label_space": ("entailment", "neutral", "contradiction"),
        "id2label": {0: "entailment", 1: "neutral", 2: "contradiction"},
        "label2id": {"entailment": 0, "neutral": 1, "contradiction": 2},
        "namespace": "medical_modernbert_mednli",
        "forbidden_pools": frozenset(
            {
                "phase5_2d_dev_audit",
                "mednli_train",
                "mednli_dev",
                "bionli_train",
                "bionli_dev",
                "bionli_public_test",
                "synthetic_unit_test",
            }
        ),
        "forbidden_sources": frozenset(
            {
                "phase5_3_biomedical_human_annotation",
                "bionli_dev",
                "synthetic_unit_test",
                "llm",
                "heuristic",
                "model_prediction",
            }
        ),
    },
    "biomedical_nli": {
        "task_name": "biomedical_nli",
        "task_type": "binary",
        "model_backend": "bionli_biomedbert",
        "model_id": "BioNLI-BiomedBERT",
        "checkpoint_rel_path": "backend/storage/models/biomedical/bionli/biomedbert-bionli",
        "label_space": ("INCONSISTENT", "CONSISTENT"),
        "id2label": {0: "INCONSISTENT", 1: "CONSISTENT"},
        "label2id": {"INCONSISTENT": 0, "CONSISTENT": 1},
        "namespace": "biomedical_bionli_biomedbert",
        "forbidden_pools": frozenset(
            {
                "phase5_2d_dev_audit",
                "bionli_train",
                "bionli_dev",
                "bionli_public_test",
                "mednli_train",
                "mednli_dev",
                "synthetic_unit_test",
            }
        ),
        "forbidden_sources": frozenset(
            {
                "bionli_dev",
                "bionli_public_test",
                "synthetic_unit_test",
                "llm",
                "heuristic",
                "model_prediction",
            }
        ),
    },
}

UNREVIEWED_HUMAN_ANNOTATION_LABELS = frozenset(
    {
        "INSUFFICIENT",
        "MIXED",
        "UNASSESSABLE",
        "DIRECT_SUPPORT",
        "PARTIAL_SUPPORT",
        "NO_DIRECT_SUPPORT",
        "DIRECT_CONFLICT",
        "CANNOT_DETERMINE",
    }
)

DISALLOWED_GOLD_SOURCE_MARKERS = (
    "llm",
    "qwen",
    "gpt",
    "claude",
    "gemini",
    "heuristic",
    "model_prediction",
    "synthetic",
    "auto_label",
)

UNRESOLVED_ADJUDICATION_STATES = frozenset(
    {
        "",
        "pending",
        "pending_adjudication",
        "pending_human_annotation",
        "disagreement_unresolved",
        "unresolved",
        "flagged",
        "needs_adjudication",
    }
)

VALID_ADJUDICATION_STATES = frozenset(
    {
        "agree_consensus",
        "human_adjudicated",
        "final_consensus_label",
    }
)


class CalibrationConfig(BaseModel):
    """Versioned calibration configuration and minimum eligibility policy."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=CALIBRATION_SCHEMA_VERSION)
    task_name: Literal["medical_nli", "biomedical_nli"]
    model_backend: str
    model_id: str
    checkpoint_sha256: str = Field(..., min_length=16)
    method: Literal["temperature_scaling"] = "temperature_scaling"
    namespace: str
    min_fit_samples: int = Field(default=50, ge=1, description="Configured fit minimum (software policy default, not universal empirical proof)")
    min_eval_samples: int = Field(default=50, ge=1, description="Configured eval minimum (software policy default, not universal empirical proof)")
    min_per_class_fit: int = Field(default=15, ge=1)
    min_per_class_eval: int = Field(default=15, ge=1)
    num_ece_bins: int = Field(default=10, ge=2, le=50)
    allow_synthetic_fit: bool = Field(default=False, description="Must remain False outside isolated unit tests")


class CalibrationRecord(BaseModel):
    """Strict Phase 5.5 calibration record contract."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(..., min_length=1)
    pair_id: str = Field(..., min_length=1)
    claim_id: str = Field(..., min_length=1)
    evidence_id: str = Field(..., min_length=1)
    source_group_id: str = Field(..., min_length=1, description="PMID or independent document-group ID")
    task_name: Literal["medical_nli", "biomedical_nli"]
    model_backend: str = Field(..., min_length=1)
    model_id: str = Field(..., min_length=1)
    checkpoint_sha256: str = Field(..., min_length=16)
    raw_logits: list[float] | None = None
    predicted_probabilities: list[float] | None = None
    gold_label: str = Field(..., min_length=1)
    gold_label_schema_version: str = Field(..., min_length=1)
    gold_label_source: str = Field(..., min_length=1)
    label_mapping_contract_id: str | None = None
    independent_annotation_status: str = Field(..., min_length=1)
    adjudication_status: str = Field(..., min_length=1)
    pool_provenance: str = Field(..., min_length=1)
    partition: Literal["calibration_fit", "calibration_eval", "train", "dev", "test"]
    duplicate_audit_passed: bool = False
    overlap_audit_passed: bool = False
    synthetic_fixture: bool = False


class LabelMappingContract(BaseModel):
    """Explicit reviewed contract required before mapping 5-class human labels to an NLI label space."""

    model_config = ConfigDict(extra="forbid")

    contract_id: str = Field(..., min_length=1)
    contract_version: str = Field(..., min_length=1)
    target_task: Literal["medical_nli", "biomedical_nli"]
    reviewed_and_approved: bool = False
    mapping: dict[str, str | None] = Field(default_factory=dict)


def default_task_config(task_name: str, checkpoint_sha256: str) -> CalibrationConfig:
    """Build default versioned CalibrationConfig for medical_nli or biomedical_nli."""
    if task_name not in TASK_SPECS:
        raise ValueError(f"Unsupported task_name '{task_name}'. Expected one of {sorted(TASK_SPECS)}.")
    spec = TASK_SPECS[task_name]
    return CalibrationConfig(
        task_name=task_name,  # type: ignore[arg-type]
        model_backend=spec["model_backend"],
        model_id=spec["model_id"],
        checkpoint_sha256=checkpoint_sha256,
        namespace=spec["namespace"],
    )


def _validate_probability_vector(probs: list[float], expected_len: int) -> str | None:
    if len(probs) != expected_len:
        return f"Expected probability vector of length {expected_len}, got {len(probs)}."
    for val in probs:
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            return f"Invalid probability entry '{val}' outside [0.0, 1.0]."
    total = sum(probs)
    if abs(total - 1.0) > 1e-3:
        return f"Probability vector sum {total:.6f} deviates from 1.0."
    return None


def _validate_logits_vector(logits: list[float], expected_len: int) -> str | None:
    if len(logits) != expected_len:
        return f"Expected raw_logits vector of length {expected_len}, got {len(logits)}."
    for val in logits:
        if not math.isfinite(val):
            return f"Non-finite logit entry '{val}'."
    return None


def validate_calibration_dataset(
    raw_records: list[dict[str, Any]],
    task_name: str,
    expected_checkpoint_sha256: str | None = None,
    *,
    forbidden_pmids: set[str] | None = None,
    mapping_contract: LabelMappingContract | None = None,
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Validate and partition candidate calibration records with zero silent repair or label inference."""
    if task_name not in TASK_SPECS:
        raise ValueError(f"Unknown calibration task '{task_name}'.")
    spec = TASK_SPECS[task_name]
    label_space: tuple[str, ...] = spec["label_space"]
    num_classes = len(label_space)
    forbidden_set = forbidden_pmids or set()

    eligible_records: list[dict[str, Any]] = []
    quarantined_records: list[dict[str, Any]] = []

    seen_sample_ids: set[str] = set()
    seen_pair_ids: set[str] = set()
    fit_groups: set[str] = set()
    eval_groups: set[str] = set()

    leakage_errors: list[str] = []
    schema_incompatibilities: list[str] = []
    duplicate_errors: list[str] = []
    missing_or_invalid_errors: list[str] = []
    unadjudicated_errors: list[str] = []

    for idx, raw in enumerate(raw_records, start=1):
        try:
            rec = CalibrationRecord.model_validate(raw)
        except ValidationError as exc:
            msg = f"Row {idx}: Schema contract violation: {exc.errors()[0]['msg']}"
            missing_or_invalid_errors.append(msg)
            quarantined_records.append({"row": idx, "pair_id": raw.get("pair_id"), "reason": msg})
            continue

        reasons: list[str] = []

        # 1. Task & backend separation
        if rec.task_name != task_name or rec.model_backend != spec["model_backend"]:
            msg = (
                f"Row {idx} ({rec.pair_id}): Cross-task contamination "
                f"(got task={rec.task_name}, backend={rec.model_backend}; expected task={task_name}, backend={spec['model_backend']})."
            )
            reasons.append(msg)
            schema_incompatibilities.append(msg)

        if expected_checkpoint_sha256 and rec.checkpoint_sha256 != expected_checkpoint_sha256:
            msg = f"Row {idx} ({rec.pair_id}): Checkpoint SHA-256 mismatch ({rec.checkpoint_sha256} != {expected_checkpoint_sha256})."
            reasons.append(msg)
            missing_or_invalid_errors.append(msg)

        # 2. Synthetic / AI / non-human source guards
        if rec.synthetic_fixture and not allow_synthetic:
            msg = f"Row {idx} ({rec.pair_id}): Synthetic fixture blocked from production calibration."
            reasons.append(msg)
            missing_or_invalid_errors.append(msg)

        lower_src = rec.gold_label_source.strip().lower()
        if rec.gold_label_source in spec["forbidden_sources"] or any(m in lower_src for m in DISALLOWED_GOLD_SOURCE_MARKERS if not (allow_synthetic and m == "synthetic")):
            msg = f"Row {idx} ({rec.pair_id}): Disallowed gold_label_source '{rec.gold_label_source}'."
            reasons.append(msg)
            schema_incompatibilities.append(msg)

        # 3. Duplicate ID checks
        if rec.sample_id in seen_sample_ids:
            msg = f"Row {idx} ({rec.pair_id}): Duplicate sample_id '{rec.sample_id}'."
            reasons.append(msg)
            duplicate_errors.append(msg)
        seen_sample_ids.add(rec.sample_id)

        if rec.pair_id in seen_pair_ids:
            msg = f"Row {idx} ({rec.pair_id}): Duplicate pair_id '{rec.pair_id}'."
            reasons.append(msg)
            duplicate_errors.append(msg)
        seen_pair_ids.add(rec.pair_id)

        if not rec.duplicate_audit_passed or not rec.overlap_audit_passed:
            msg = f"Row {idx} ({rec.pair_id}): Unverified duplicate/overlap audit flags."
            reasons.append(msg)
            leakage_errors.append(msg)

        # 4. Pool & split leakage checks (never allow Pool B, train, dev, or public test)
        if rec.pool_provenance in spec["forbidden_pools"]:
            msg = f"Row {idx} ({rec.pair_id}): Non-independent or forbidden pool '{rec.pool_provenance}'."
            reasons.append(msg)
            leakage_errors.append(msg)

        if rec.partition in {"train", "dev", "test"}:
            msg = f"Row {idx} ({rec.pair_id}): Forbidden calibration partition '{rec.partition}'."
            reasons.append(msg)
            leakage_errors.append(msg)

        if rec.source_group_id in forbidden_set:
            msg = f"Row {idx} ({rec.pair_id}): Source group / PMID '{rec.source_group_id}' overlaps training/dev/test splits."
            reasons.append(msg)
            leakage_errors.append(msg)

        # 5. Human-review and adjudication checks
        if rec.independent_annotation_status.strip().lower() != "completed_dual_independent":
            msg = f"Row {idx} ({rec.pair_id}): Missing independent dual annotation evidence ('{rec.independent_annotation_status}')."
            reasons.append(msg)
            unadjudicated_errors.append(msg)

        adj_norm = rec.adjudication_status.strip().lower()
        if adj_norm in UNRESOLVED_ADJUDICATION_STATES or adj_norm not in VALID_ADJUDICATION_STATES:
            msg = f"Row {idx} ({rec.pair_id}): Unresolved or invalid adjudication_status '{rec.adjudication_status}'."
            reasons.append(msg)
            unadjudicated_errors.append(msg)

        # 6. Label space compatibility (never auto-coerce 5-class human labels without approved contract)
        resolved_label: str | None = rec.gold_label
        if rec.gold_label in UNREVIEWED_HUMAN_ANNOTATION_LABELS:
            if mapping_contract is None or not mapping_contract.reviewed_and_approved or mapping_contract.target_task != task_name:
                msg = (
                    f"Row {idx} ({rec.pair_id}): Unmapped human annotation label '{rec.gold_label}' "
                    f"cannot be coerced into {task_name} without a reviewed LabelMappingContract."
                )
                reasons.append(msg)
                schema_incompatibilities.append(msg)
            else:
                mapped = mapping_contract.mapping.get(rec.gold_label)
                if mapped is None or mapped not in label_space:
                    msg = f"Row {idx} ({rec.pair_id}): Label '{rec.gold_label}' maps to '{mapped}', excluded from {task_name} binary/multiclass calibration."
                    reasons.append(msg)
                    schema_incompatibilities.append(msg)
                else:
                    resolved_label = mapped
        elif rec.gold_label not in label_space:
            msg = f"Row {idx} ({rec.pair_id}): Label '{rec.gold_label}' incompatible with {task_name} space {label_space}."
            reasons.append(msg)
            schema_incompatibilities.append(msg)

        # 7. Logits & probability vectors
        if rec.raw_logits is None and rec.predicted_probabilities is None:
            msg = f"Row {idx} ({rec.pair_id}): Both raw_logits and predicted_probabilities are missing."
            reasons.append(msg)
            missing_or_invalid_errors.append(msg)
        else:
            if rec.raw_logits is not None:
                l_err = _validate_logits_vector(rec.raw_logits, num_classes)
                if l_err:
                    msg = f"Row {idx} ({rec.pair_id}): {l_err}"
                    reasons.append(msg)
                    missing_or_invalid_errors.append(msg)
            if rec.predicted_probabilities is not None:
                p_err = _validate_probability_vector(rec.predicted_probabilities, num_classes)
                if p_err:
                    msg = f"Row {idx} ({rec.pair_id}): {p_err}"
                    reasons.append(msg)
                    missing_or_invalid_errors.append(msg)

        # 8. Fit/Eval PMID group overlap guard
        if not reasons:
            if rec.partition == "calibration_fit":
                if rec.source_group_id in eval_groups:
                    msg = f"Row {idx} ({rec.pair_id}): Source group '{rec.source_group_id}' appears in both calibration_fit and calibration_eval."
                    reasons.append(msg)
                    leakage_errors.append(msg)
                else:
                    fit_groups.add(rec.source_group_id)
            elif rec.partition == "calibration_eval":
                if rec.source_group_id in fit_groups:
                    msg = f"Row {idx} ({rec.pair_id}): Source group '{rec.source_group_id}' appears in both calibration_fit and calibration_eval."
                    reasons.append(msg)
                    leakage_errors.append(msg)
                else:
                    eval_groups.add(rec.source_group_id)

        if reasons:
            quarantined_records.append(
                {
                    "row": idx,
                    "sample_id": rec.sample_id,
                    "pair_id": rec.pair_id,
                    "reasons": reasons,
                }
            )
        else:
            d = rec.model_dump()
            d["resolved_gold_label"] = resolved_label
            d["resolved_gold_index"] = spec["label2id"][str(resolved_label)]
            eligible_records.append(d)

    return {
        "task_name": task_name,
        "total_input_records": len(raw_records),
        "eligible_count": len(eligible_records),
        "quarantined_count": len(quarantined_records),
        "eligible_records": eligible_records,
        "quarantined_records": quarantined_records,
        "fit_group_count": len(fit_groups),
        "eval_group_count": len(eval_groups),
        "leakage_errors": leakage_errors,
        "schema_incompatibilities": schema_incompatibilities,
        "duplicate_errors": duplicate_errors,
        "missing_or_invalid_errors": missing_or_invalid_errors,
        "unadjudicated_errors": unadjudicated_errors,
    }


def calculate_nll(probabilities: list[list[float]], gold_indices: list[int]) -> float:
    """Compute mean Negative Log-Likelihood across predicted probability vectors."""
    if not probabilities or len(probabilities) != len(gold_indices):
        raise ValueError("Probabilities and gold_indices must be non-empty and equal length.")
    total = 0.0
    for probs, y in zip(probabilities, gold_indices, strict=True):
        if y < 0 or y >= len(probs):
            raise ValueError(f"Gold index {y} out of range for class count {len(probs)}.")
        p_true = max(float(probs[y]), 1e-12)
        total -= math.log(p_true)
    return round(total / len(probabilities), 6)


def calculate_multiclass_brier(probabilities: list[list[float]], gold_indices: list[int], num_classes: int) -> float:
    """Compute multiclass (or binary) Brier score normalized per sample."""
    if not probabilities or len(probabilities) != len(gold_indices):
        raise ValueError("Probabilities and gold_indices must be non-empty and equal length.")
    if num_classes == 2:
        # Delegate binary positive-class Brier to uncertainty.calculate_brier_score
        return calculate_brier_score([float(p[1]) for p in probabilities], gold_indices)
    total = 0.0
    for probs, y in zip(probabilities, gold_indices, strict=True):
        sq = sum((float(probs[c]) - (1.0 if c == y else 0.0)) ** 2 for c in range(num_classes))
        total += sq
    return round(total / len(probabilities), 6)


def compute_reliability_bins(
    confidences: list[float],
    correctness: list[int],
    num_bins: int = 10,
) -> list[dict[str, Any]]:
    """Build per-bin empirical accuracy vs mean predicted confidence reliability table."""
    if not confidences or len(confidences) != len(correctness):
        return []
    n = len(confidences)
    bin_size = 1.0 / num_bins
    bins: list[dict[str, Any]] = []
    for i in range(num_bins):
        lo = round(i * bin_size, 4)
        hi = round((i + 1) * bin_size, 4)
        idxs = [
            idx
            for idx, c in enumerate(confidences)
            if lo <= c < hi or (i == num_bins - 1 and c <= hi and c >= lo)
        ]
        if not idxs:
            bins.append({"bin_lower": lo, "bin_upper": hi, "count": 0, "mean_confidence": None, "empirical_accuracy": None, "gap": None})
            continue
        mean_c = sum(confidences[idx] for idx in idxs) / len(idxs)
        emp_acc = sum(correctness[idx] for idx in idxs) / len(idxs)
        bins.append(
            {
                "bin_lower": lo,
                "bin_upper": hi,
                "count": len(idxs),
                "weight": round(len(idxs) / n, 6),
                "mean_confidence": round(mean_c, 6),
                "empirical_accuracy": round(emp_acc, 6),
                "gap": round(abs(emp_acc - mean_c), 6),
            }
        )
    return bins


def evaluate_calibration_metrics(
    logits: list[list[float]],
    gold_indices: list[int],
    label_space: tuple[str, ...],
    *,
    temperature: float = 1.0,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Evaluate NLL, Brier, ECE, reliability bins, and per-class OvR diagnostics."""
    if not logits or len(logits) != len(gold_indices):
        raise ValueError("Non-empty logits and equal-length gold_indices are required.")
    num_classes = len(label_space)
    for row in logits:
        err = _validate_logits_vector(row, num_classes)
        if err:
            raise ValueError(err)

    probs = [apply_temperature_scaling(row, temperature=temperature) for row in logits]
    confidences = [max(p) for p in probs]
    preds = [int(np.argmax(p)) for p in probs]
    correctness = [1 if pred == y else 0 for pred, y in zip(preds, gold_indices, strict=True)]

    nll = calculate_nll(probs, gold_indices)
    brier = calculate_multiclass_brier(probs, gold_indices, num_classes)
    ece = calculate_ece(confidences, correctness, num_bins=num_bins)
    accuracy = round(sum(correctness) / len(correctness), 6)
    bins = compute_reliability_bins(confidences, correctness, num_bins=num_bins)

    class_distribution = {
        label_space[c]: sum(1 for y in gold_indices if y == c)
        for c in range(num_classes)
    }

    per_class_diagnostics: dict[str, dict[str, Any]] = {}
    if num_classes >= 2:
        for c, lbl in enumerate(label_space):
            p_c = [float(p[c]) for p in probs]
            y_c = [1 if y == c else 0 for y in gold_indices]
            per_class_diagnostics[lbl] = {
                "support": class_distribution[lbl],
                "ovr_brier": calculate_brier_score(p_c, y_c),
                "ovr_ece": calculate_ece(p_c, y_c, num_bins=num_bins),
                "mean_predicted_probability": round(sum(p_c) / len(p_c), 6),
            }

    return {
        "n_samples": len(logits),
        "temperature": round(temperature, 6),
        "accuracy": accuracy,
        "nll": nll,
        "brier_score": brier,
        "ece": ece,
        "num_bins": num_bins,
        "class_distribution": class_distribution,
        "reliability_bins": bins,
        "per_class_diagnostics": per_class_diagnostics,
    }


class TemperatureScaler:
    """Model-independent post-hoc temperature scaling fitter and applier."""

    def __init__(self, task_name: str, initial_temperature: float = 1.0) -> None:
        if task_name not in TASK_SPECS:
            raise ValueError(f"Unsupported task '{task_name}'.")
        self.task_name = task_name
        self.num_classes = len(TASK_SPECS[task_name]["label_space"])
        self.temperature = float(initial_temperature)
        self.fitted = False

    def fit(self, logits: list[list[float]], gold_indices: list[int]) -> dict[str, Any]:
        """Fit positive scalar temperature T minimizing validation NLL via bounded Brent search."""
        if not logits or len(logits) != len(gold_indices):
            raise ValueError("TemperatureScaler.fit requires non-empty aligned logits and gold_indices.")
        for row in logits:
            err = _validate_logits_vector(row, self.num_classes)
            if err:
                raise ValueError(err)
        unique_classes = set(gold_indices)
        if len(unique_classes) < 2:
            raise ValueError("Cannot meaningfully fit temperature scaling with fewer than 2 observed classes.")

        logits_arr = np.asarray(logits, dtype=np.float64)
        y_arr = np.asarray(gold_indices, dtype=np.int64)

        def _nll_objective(t: float) -> float:
            scaled = logits_arr / max(float(t), 1e-4)
            scaled -= np.max(scaled, axis=1, keepdims=True)
            exp_s = np.exp(scaled)
            probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
            chosen = np.clip(probs[np.arange(len(y_arr)), y_arr], 1e-12, 1.0)
            return float(-np.mean(np.log(chosen)))

        before_nll = _nll_objective(1.0)
        opt = minimize_scalar(_nll_objective, bounds=(0.05, 20.0), method="bounded")
        self.temperature = float(round(float(opt.x), 6))
        self.fitted = True
        after_nll = float(opt.fun)

        return {
            "task_name": self.task_name,
            "method": "temperature_scaling",
            "temperature": self.temperature,
            "nll_before": round(before_nll, 6),
            "nll_after": round(after_nll, 6),
            "converged": bool(opt.success),
        }

    def transform_logits(self, logits: list[float]) -> list[float]:
        """Apply fitted temperature T using uncertainty.apply_temperature_scaling."""
        err = _validate_logits_vector(logits, self.num_classes)
        if err:
            raise ValueError(err)
        return apply_temperature_scaling(logits, temperature=self.temperature)


def serialize_calibration_artifact(
    out_path: Path,
    *,
    config: CalibrationConfig,
    temperature: float,
    fit_summary: dict[str, Any],
    eval_comparison: dict[str, Any],
    synthetic_fixture: bool = False,
) -> Path:
    """Serialize a versioned calibration parameter artifact with SHA-256 integrity envelope."""
    if synthetic_fixture and not config.allow_synthetic_fit:
        raise ValueError("Refusing to serialize synthetic calibration artifact unless config.allow_synthetic_fit=True.")
    payload = {
        "schema_version": config.schema_version,
        "task_name": config.task_name,
        "namespace": config.namespace,
        "model_backend": config.model_backend,
        "model_id": config.model_id,
        "checkpoint_sha256": config.checkpoint_sha256,
        "method": config.method,
        "temperature": float(temperature),
        "synthetic_fixture": synthetic_fixture,
        "production_eligible": not synthetic_fixture,
        "created_at": datetime.now(UTC).isoformat(),
        "fit_summary": fit_summary,
        "eval_comparison": eval_comparison,
    }
    canonical_bytes = json.dumps(payload, sort_keys=True).encode("utf-8")
    payload["artifact_sha256"] = hashlib.sha256(canonical_bytes).hexdigest()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def inspect_calibration_artifact_status(
    artifact_path: Path | None,
    *,
    expected_task: str,
    expected_checkpoint_sha256: str,
) -> dict[str, Any]:
    """Fail-closed inspection of an optional calibration artifact on disk."""
    if artifact_path is None or not artifact_path.is_file():
        return {
            "calibrated": False,
            "calibration_status": "not_calibrated",
            "confidence": None,
            "artifact_state": "calibration_artifact_missing",
            "reason": "No fitted calibration parameter artifact exists for this model backend.",
        }

    try:
        raw = json.loads(artifact_path.read_text(encoding="utf-8"))
        recorded_sha = raw.pop("artifact_sha256", None)
        computed_sha = hashlib.sha256(json.dumps(raw, sort_keys=True).encode("utf-8")).hexdigest()
        if not recorded_sha or recorded_sha != computed_sha:
            return {
                "calibrated": False,
                "calibration_status": "not_calibrated",
                "confidence": None,
                "artifact_state": "calibration_artifact_invalid",
                "reason": "Calibration artifact checksum mismatch (corrupted or tampered).",
            }
        if raw.get("synthetic_fixture") or not raw.get("production_eligible"):
            return {
                "calibrated": False,
                "calibration_status": "not_calibrated",
                "confidence": None,
                "artifact_state": "calibration_artifact_invalid",
                "reason": "Synthetic or non-production calibration artifact is strictly disallowed at runtime.",
            }
        if raw.get("task_name") != expected_task or raw.get("checkpoint_sha256") != expected_checkpoint_sha256:
            return {
                "calibrated": False,
                "calibration_status": "not_calibrated",
                "confidence": None,
                "artifact_state": "calibration_artifact_invalid",
                "reason": "Calibration artifact task_name or checkpoint_sha256 mismatch.",
            }
        temp = float(raw["temperature"])
        if not math.isfinite(temp) or temp <= 0.0:
            raise ValueError("Non-positive or non-finite temperature.")
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return {
            "calibrated": False,
            "calibration_status": "not_calibrated",
            "confidence": None,
            "artifact_state": "calibration_artifact_invalid",
            "reason": f"Invalid calibration artifact: {exc}",
        }

    return {
        "calibrated": True,
        "calibration_status": "calibrated",
        "artifact_state": "valid",
        "temperature": temp,
        "namespace": raw.get("namespace"),
        "reason": "Verified production calibration artifact loaded.",
    }


def evaluate_calibration_readiness(
    task_name: str,
    candidate_records: list[dict[str, Any]],
    config: CalibrationConfig,
    *,
    forbidden_pmids: set[str] | None = None,
    mapping_contract: LabelMappingContract | None = None,
    phase5_3_status: dict[str, Any] | None = None,
    phase5_4_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed Phase 5.5 readiness assessment across all 10 calibration eligibility criteria."""
    spec = TASK_SPECS[task_name]
    validation = validate_calibration_dataset(
        candidate_records,
        task_name=task_name,
        expected_checkpoint_sha256=config.checkpoint_sha256,
        forbidden_pmids=forbidden_pmids,
        mapping_contract=mapping_contract,
        allow_synthetic=False,  # Real readiness strictly rejects synthetic fixtures
    )

    eligible = validation["eligible_records"]
    fit_rows = [r for r in eligible if r["partition"] == "calibration_fit"]
    eval_rows = [r for r in eligible if r["partition"] == "calibration_eval"]

    fit_class_counts = {
        lbl: sum(1 for r in fit_rows if r["resolved_gold_label"] == lbl)
        for lbl in spec["label_space"]
    }
    eval_class_counts = {
        lbl: sum(1 for r in eval_rows if r["resolved_gold_label"] == lbl)
        for lbl in spec["label_space"]
    }

    blockers: list[str] = []
    status = CalibrationStatus.CALIBRATION_READY

    # Precedence-ordered fail-closed checks
    if phase5_3_status is not None:
        if phase5_3_status.get("human_annotation_status") != "completed":
            blockers.append(
                f"Phase 5.3 human_annotation_status='{phase5_3_status.get('human_annotation_status')}' "
                f"(annotations_received_count={phase5_3_status.get('annotations_received_count', 0)}/400)."
            )
        if not phase5_3_status.get("qualified_experts_assigned"):
            blockers.append("Phase 5.3 qualified_experts_assigned=false (reviewer credentials unverified).")

    if phase5_4_manifest is not None and not phase5_4_manifest.get("phase5_4_complete"):
        blockers.append(
            f"Phase 5.4 IAA & adjudication status='{phase5_4_manifest.get('phase5_4_status')}' (must be completed before calibration)."
        )

    if validation["leakage_errors"]:
        status = CalibrationStatus.BLOCKED_DATA_LEAKAGE
        blockers.extend(validation["leakage_errors"])
    elif validation["schema_incompatibilities"]:
        status = CalibrationStatus.BLOCKED_INCOMPATIBLE_LABEL_SCHEMA
        blockers.extend(validation["schema_incompatibilities"])
    elif len(eligible) == 0:
        status = CalibrationStatus.BLOCKED_NO_GOLD_LABELS
        blockers.append(f"Zero eligible human-adjudicated gold calibration records available for {task_name}.")
    elif (
        len(fit_rows) < config.min_fit_samples
        or len(eval_rows) < config.min_eval_samples
        or any(c < config.min_per_class_fit for c in fit_class_counts.values())
        or any(c < config.min_per_class_eval for c in eval_class_counts.values())
    ):
        status = CalibrationStatus.BLOCKED_INSUFFICIENT_ELIGIBLE_DATA
        blockers.append(
            f"Insufficient eligible partitioned support for {task_name}: "
            f"fit={len(fit_rows)} (min {config.min_fit_samples}, per-class min {config.min_per_class_fit}: {fit_class_counts}), "
            f"eval={len(eval_rows)} (min {config.min_eval_samples}, per-class min {config.min_per_class_eval}: {eval_class_counts})."
        )
    elif blockers:
        status = CalibrationStatus.CALIBRATION_NOT_READY

    if blockers and status == CalibrationStatus.CALIBRATION_READY:
        status = CalibrationStatus.CALIBRATION_NOT_READY

    return {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "task_name": task_name,
        "model_backend": config.model_backend,
        "model_id": config.model_id,
        "checkpoint_sha256": config.checkpoint_sha256,
        "namespace": config.namespace,
        "readiness_status": status.value,
        "calibration_ready": status == CalibrationStatus.CALIBRATION_READY,
        "calibration_status": "not_calibrated",
        "calibrated": False,
        "confidence": None,
        "eligible_counts": {
            "total_eligible": len(eligible),
            "calibration_fit": len(fit_rows),
            "calibration_eval": len(eval_rows),
            "fit_class_distribution": fit_class_counts,
            "eval_class_distribution": eval_class_counts,
            "fit_unique_groups": validation["fit_group_count"],
            "eval_unique_groups": validation["eval_group_count"],
        },
        "policy": config.model_dump(),
        "validation_summary": {
            "total_input_records": validation["total_input_records"],
            "quarantined_count": validation["quarantined_count"],
            "leakage_errors_count": len(validation["leakage_errors"]),
            "schema_incompatibilities_count": len(validation["schema_incompatibilities"]),
            "duplicate_errors_count": len(validation["duplicate_errors"]),
            "unadjudicated_errors_count": len(validation["unadjudicated_errors"]),
        },
        "blockers": blockers,
    }
