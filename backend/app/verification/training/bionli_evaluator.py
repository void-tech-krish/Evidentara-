"""Offline Evaluation, Heuristic Comparison, Bootstrap Uncertainty & Error Analysis for BioNLI-BiomedBERT.

Evidentara Phase 5.2D:
- Pre-evaluation checkpoint cryptographic checksum and configuration audit.
- Deterministic inference on prepared max512 development dataset (uncalibrated probabilities).
- Recomputed primary classification metrics, confusion matrix, PR/ROC curves.
- Majority-class baseline comparison.
- Task-compatible comparison against rule-based BiomedicalVerifier with explicit abstention handling.
- Perturbation-category subgroup evaluation with small-sample flagging.
- PMID-grouped bootstrap 95% confidence intervals.
- Structured error export (FP, FN, full predictions, correct sample).
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

from app.verification.biomedical_verifier import BiomedicalVerifier

logger = logging.getLogger(__name__)

CALIBRATION_STATUS = "not_calibrated"
ID2LABEL = {0: "INCONSISTENT", 1: "CONSISTENT"}
LABEL2ID = {"INCONSISTENT": 0, "CONSISTENT": 1}

REQUIRED_CHECKPOINT_FILES = [
    "model.safetensors",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "special_tokens_map.json",
    "training_meta.json",
    "checksums.json",
]


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using buffered reads."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint_integrity(
    checkpoint_dir: str | Path,
    training_manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify required checkpoint files, SHA-256 checksums, and binary label config."""
    ckpt = Path(checkpoint_dir)
    if not ckpt.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt}")

    missing = [fname for fname in REQUIRED_CHECKPOINT_FILES if not (ckpt / fname).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required checkpoint files in {ckpt}: {missing}")

    with open(ckpt / "checksums.json", encoding="utf-8") as f:
        expected_checksums: dict[str, str] = json.load(f)

    verified_checksums: dict[str, dict[str, Any]] = {}
    for fname in REQUIRED_CHECKPOINT_FILES:
        if fname == "checksums.json":
            continue
        fpath = ckpt / fname
        actual_hash = sha256_file(fpath)
        expected_hash = expected_checksums.get(fname)
        if expected_hash is None:
            raise ValueError(f"Checksum entry missing for {fname} in checksums.json")
        if actual_hash != expected_hash:
            raise ValueError(
                f"SHA-256 mismatch for {fname}: expected {expected_hash}, got {actual_hash}"
            )
        verified_checksums[fname] = {
            "size_bytes": fpath.stat().st_size,
            "sha256": actual_hash,
            "verified": True,
        }

    with open(ckpt / "config.json", encoding="utf-8") as f:
        model_config = json.load(f)

    id2label = model_config.get("id2label", {})
    label2id = model_config.get("label2id", {})
    num_labels = model_config.get("num_labels", len(id2label))

    if num_labels != 2:
        raise ValueError(f"Expected num_labels=2, got {num_labels}")
    if id2label != {"0": "INCONSISTENT", "1": "CONSISTENT"}:
        raise ValueError(f"Unexpected id2label mapping: {id2label}")
    if label2id != {"INCONSISTENT": 0, "CONSISTENT": 1}:
        raise ValueError(f"Unexpected label2id mapping: {label2id}")

    with open(ckpt / "training_meta.json", encoding="utf-8") as f:
        training_meta = json.load(f)

    manifest_check: dict[str, Any] = {"checked": False}
    if training_manifest_path is not None:
        mpath = Path(training_manifest_path)
        if not mpath.is_file():
            raise FileNotFoundError(f"Phase 5.2C training manifest not found: {mpath}")
        with open(mpath, encoding="utf-8") as f:
            train_manifest = json.load(f)
        manifest_check = {
            "checked": True,
            "manifest_path": str(mpath.as_posix()),
            "base_model": train_manifest.get("model_architecture", {}).get("base_model"),
            "saved_epoch": training_meta.get("saved_epoch"),
            "manifest_best_epoch": train_manifest.get("training_results", {}).get("best_epoch"),
            "train_count": train_manifest.get("datasets", {}).get("train_count"),
            "dev_count": train_manifest.get("datasets", {}).get("dev_count"),
        }

    return {
        "checkpoint_dir": str(ckpt.as_posix()),
        "files": verified_checksums,
        "config": {
            "architectures": model_config.get("architectures"),
            "num_labels": num_labels,
            "id2label": id2label,
            "label2id": label2id,
            "max_position_embeddings": model_config.get("max_position_embeddings"),
            "vocab_size": model_config.get("vocab_size"),
            "transformers_version": model_config.get("transformers_version"),
        },
        "training_meta": training_meta,
        "manifest_cross_check": manifest_check,
        "integrity_status": "verified",
    }


def compute_binary_classification_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    y_probs_pos: list[float] | np.ndarray,
    dev_loss: float | None = None,
) -> dict[str, Any]:
    """Compute binary classification metrics with CONSISTENT=1 as positive class."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    probs_1 = np.asarray(y_probs_pos, dtype=float)

    acc = float(accuracy_score(yt, yp))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))

    p_per, r_per, f1_per, sup_per = precision_recall_fscore_support(
        yt, yp, labels=[0, 1], zero_division=0
    )
    macro_precision = float(np.mean(p_per))
    macro_recall = float(np.mean(r_per))

    mcc = float(matthews_corrcoef(yt, yp))

    # ROC-AUC and Average Precision strictly use positive class (1 = CONSISTENT) probabilities
    roc_auc = float(roc_auc_score(yt, probs_1)) if len(np.unique(yt)) > 1 else 0.0
    pr_auc = float(average_precision_score(yt, probs_1)) if len(np.unique(yt)) > 1 else 0.0

    # PR curve operating points (sampled to max 50 points for compact JSON storage)
    pr_precisions, pr_recalls, pr_thresholds = precision_recall_curve(yt, probs_1)
    n_pts = len(pr_thresholds)
    if n_pts > 0:
        indices = np.linspace(0, n_pts - 1, min(25, n_pts), dtype=int)
        pr_curve_samples = [
            {
                "threshold": round(float(pr_thresholds[i]), 4),
                "precision": round(float(pr_precisions[i]), 4),
                "recall": round(float(pr_recalls[i]), 4),
            }
            for i in indices
        ]
    else:
        pr_curve_samples = []

    cm = confusion_matrix(yt, yp, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    metrics: dict[str, Any] = {
        "positive_class": "CONSISTENT (1)",
        "negative_class": "INCONSISTENT (0)",
        "decision_rule": "argmax",
        "calibration_status": CALIBRATION_STATUS,
        "total_examples": int(len(yt)),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "sensitivity_consistent_recall": round(sensitivity, 4),
        "specificity_inconsistent_recall": round(specificity, 4),
        "mcc": round(mcc, 4),
        "roc_auc": round(roc_auc, 4),
        "average_precision_pr_auc": round(pr_auc, 4),
        "confusion_matrix": {
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "per_class": {
            "inconsistent_0": {
                "precision": round(float(p_per[0]), 4),
                "recall": round(float(r_per[0]), 4),
                "f1": round(float(f1_per[0]), 4),
                "support": int(sup_per[0]),
            },
            "consistent_1": {
                "precision": round(float(p_per[1]), 4),
                "recall": round(float(r_per[1]), 4),
                "f1": round(float(f1_per[1]), 4),
                "support": int(sup_per[1]),
            },
        },
        "pr_curve_samples": pr_curve_samples,
    }
    if dev_loss is not None:
        metrics["dev_loss"] = round(float(dev_loss), 4)
    return metrics


def compute_majority_baseline_metrics(y_true: list[int] | np.ndarray) -> dict[str, Any]:
    """Compute metrics for the majority-class baseline (always predicts INCONSISTENT = 0)."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.zeros_like(yt)

    acc = float(accuracy_score(yt, yp))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    p_per, r_per, f1_per, sup_per = precision_recall_fscore_support(
        yt, yp, labels=[0, 1], zero_division=0
    )
    mcc = float(matthews_corrcoef(yt, yp))
    cm = confusion_matrix(yt, yp, labels=[0, 1])

    return {
        "baseline_name": "Majority-Class Baseline (Always INCONSISTENT=0)",
        "predicted_class": "INCONSISTENT (0)",
        "total_examples": int(len(yt)),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_precision": round(float(np.mean(p_per)), 4),
        "macro_recall": round(float(np.mean(r_per)), 4),
        "macro_f1": round(macro_f1, 4),
        "mcc": round(mcc, 4),
        "confusion_matrix": {
            "matrix": cm.tolist(),
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
        "per_class": {
            "inconsistent_0": {
                "precision": round(float(p_per[0]), 4),
                "recall": round(float(r_per[0]), 4),
                "f1": round(float(f1_per[0]), 4),
                "support": int(sup_per[0]),
            },
            "consistent_1": {
                "precision": round(float(p_per[1]), 4),
                "recall": round(float(r_per[1]), 4),
                "f1": round(float(f1_per[1]), 4),
                "support": int(sup_per[1]),
            },
        },
    }


def evaluate_heuristic_verifier(
    verifier: BiomedicalVerifier,
    pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate existing rule-based BiomedicalVerifier on identical BioNLI pairs.

    Mapping policy (Section 8):
    - label == 'entailment' and status == 'evaluated' -> CONSISTENT (1)
    - label == 'contradiction' and status == 'evaluated' -> INCONSISTENT (0)
    - label == 'neutral' or status != 'evaluated' -> ABSTENTION (None)
    Never forces neutral/insufficient predictions into binary classes.
    """
    total = len(pairs)
    raw_label_counts: dict[str, int] = {}
    raw_status_counts: dict[str, int] = {}

    covered_true: list[int] = []
    covered_pred: list[int] = []
    abstention_true_counts = {0: 0, 1: 0}
    abstention_by_category: dict[str, int] = {}
    covered_by_category: dict[str, dict[str, int]] = {}

    for rec in pairs:
        premise = rec["premise"]
        hypothesis = rec["hypothesis"]
        true_label = int(rec["label"])
        category = str(rec["perturbation_category"])
        ex_id = str(rec["example_id"])

        out = verifier.verify_biomedical_claim(
            claim=hypothesis,
            evidence=premise,
            source_id=ex_id,
        )
        raw_label_counts[out.label] = raw_label_counts.get(out.label, 0) + 1
        raw_status_counts[out.status] = raw_status_counts.get(out.status, 0) + 1

        if out.status == "evaluated" and out.label == "entailment":
            pred: int | None = 1
        elif out.status == "evaluated" and out.label == "contradiction":
            pred = 0
        else:
            pred = None

        if pred is None:
            abstention_true_counts[true_label] = abstention_true_counts.get(true_label, 0) + 1
            abstention_by_category[category] = abstention_by_category.get(category, 0) + 1
        else:
            covered_true.append(true_label)
            covered_pred.append(pred)
            cat_stats = covered_by_category.setdefault(
                category, {"covered": 0, "correct": 0, "incorrect": 0}
            )
            cat_stats["covered"] += 1
            if pred == true_label:
                cat_stats["correct"] += 1
            else:
                cat_stats["incorrect"] += 1

    evaluated_count = len(covered_true)
    abstention_count = total - evaluated_count
    coverage = float(evaluated_count / total) if total > 0 else 0.0

    result: dict[str, Any] = {
        "model_name": verifier.model_name,
        "calibration_status": CALIBRATION_STATUS,
        "mapping_policy": {
            "entailment": "CONSISTENT (1)",
            "contradiction": "INCONSISTENT (0)",
            "neutral_or_non_evaluated": "ABSTENTION (excluded from binary error; tracked via coverage)",
        },
        "total_examples": total,
        "evaluated_predictions": evaluated_count,
        "abstentions": abstention_count,
        "coverage": round(coverage, 4),
        "coverage_pct": round(coverage * 100, 2),
        "raw_canonical_label_counts": raw_label_counts,
        "raw_status_counts": raw_status_counts,
        "abstention_by_true_label": {
            "inconsistent_0": abstention_true_counts[0],
            "consistent_1": abstention_true_counts[1],
        },
        "abstention_by_category": dict(sorted(abstention_by_category.items())),
        "covered_by_category": dict(sorted(covered_by_category.items())),
    }

    if evaluated_count > 0:
        yt = np.asarray(covered_true, dtype=int)
        yp = np.asarray(covered_pred, dtype=int)
        sel_acc = float(accuracy_score(yt, yp))
        sel_bal_acc = float(balanced_accuracy_score(yt, yp)) if len(np.unique(yt)) > 1 else sel_acc
        sel_macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        p_per, r_per, f1_per, sup_per = precision_recall_fscore_support(
            yt, yp, labels=[0, 1], zero_division=0
        )
        cm = confusion_matrix(yt, yp, labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

        # Also compute end-to-end effective recall across all 12,806 items (abstentions treated as non-predicted)
        total_pos = sum(1 for r in pairs if int(r["label"]) == 1)
        total_neg = total - total_pos
        result["covered_metrics"] = {
            "selective_accuracy": round(sel_acc, 4),
            "selective_balanced_accuracy": round(sel_bal_acc, 4),
            "selective_macro_precision": round(float(np.mean(p_per)), 4),
            "selective_macro_recall": round(float(np.mean(r_per)), 4),
            "selective_macro_f1": round(sel_macro_f1, 4),
            "correct_count": int(tn + tp),
            "error_count": int(fp + fn),
            "confusion_matrix_covered": {
                "matrix": [[tn, fp], [fn, tp]],
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            },
            "per_class_covered": {
                "inconsistent_0": {
                    "precision": round(float(p_per[0]), 4),
                    "recall": round(float(r_per[0]), 4),
                    "f1": round(float(f1_per[0]), 4),
                    "support": int(sup_per[0]),
                },
                "consistent_1": {
                    "precision": round(float(p_per[1]), 4),
                    "recall": round(float(r_per[1]), 4),
                    "f1": round(float(f1_per[1]), 4),
                    "support": int(sup_per[1]),
                },
            },
            "effective_full_dataset_accuracy_with_abstention_as_error": round(
                float((tn + tp) / total), 4
            ),
            "effective_full_dataset_recall_inconsistent_0": round(float(tn / total_neg), 4)
            if total_neg > 0
            else 0.0,
            "effective_full_dataset_recall_consistent_1": round(float(tp / total_pos), 4)
            if total_pos > 0
            else 0.0,
        }
    else:
        result["covered_metrics"] = None

    return result


def compute_perturbation_subgroups(
    records: list[dict[str, Any]],
    small_sample_threshold: int = 100,
) -> dict[str, dict[str, Any]]:
    """Compute subgroup performance for every BioNLI perturbation category.

    Flags subgroups with support < small_sample_threshold as exploratory.
    Computes Precision/F1 only where mathematically defined (e.g., against full
    predicted class or within binary evaluation); single-class negative subgroups
    report subgroup recall/accuracy and explicitly note precision applicability.
    """
    df = pd.DataFrame(
        [
            {
                "category": str(r["perturbation_category"]),
                "y_true": int(r["true_label"]),
                "y_pred": int(r["predicted_label"]),
            }
            for r in records
        ]
    )

    total_pred_pos = int((df["y_pred"] == 1).sum())
    total_pred_neg = int((df["y_pred"] == 0).sum())

    subgroups: dict[str, dict[str, Any]] = {}
    for cat, group in df.groupby("category"):
        support = int(len(group))
        gt_label = int(group["y_true"].iloc[0])
        correct = int((group["y_true"] == group["y_pred"]).sum())
        incorrect = support - correct
        acc = float(correct / support) if support > 0 else 0.0
        # For a single-label category subgroup, class recall == subgroup accuracy
        recall = acc

        # Precision & F1: meaningful for 'pos' (all ground-truth 1s in dataset -> exact class-1 precision/F1).
        # For individual negative perturbation subgroups, negative predictions are shared across all negative categories,
        # so global class-0 precision does not isolate a single perturbation type; report null with explicit note.
        if cat == "pos":
            precision: float | None = float(correct / total_pred_pos) if total_pred_pos > 0 else 0.0
            f1_val: float | None = (
                float(2 * precision * recall / (precision + recall))
                if (precision + recall) > 0
                else 0.0
            )
            precision_note = "Exact binary class-1 (CONSISTENT) precision across full dev set."
        else:
            precision = None
            f1_val = None
            precision_note = (
                f"Subgroup contains only negative examples (ground_truth=0); global class-0 precision "
                f"is shared across {total_pred_neg} negative predictions."
            )

        subgroups[str(cat)] = {
            "support": support,
            "ground_truth_label": gt_label,
            "ground_truth_name": ID2LABEL[gt_label],
            "correct": correct,
            "incorrect": incorrect,
            "accuracy": round(acc, 4),
            "accuracy_pct": round(acc * 100, 2),
            "recall": round(recall, 4),
            "precision": round(precision, 4) if precision is not None else None,
            "f1": round(f1_val, 4) if f1_val is not None else None,
            "precision_note": precision_note,
            "exploratory_small_sample": support < small_sample_threshold,
        }

    return dict(sorted(subgroups.items(), key=lambda kv: kv[1]["support"], reverse=True))


def grouped_bootstrap_ci(
    records: list[dict[str, Any]],
    n_bootstrap: int = 1000,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Compute PMID-grouped bootstrap confidence intervals for Macro-F1 and Balanced Accuracy.

    Resamples unique PMID clusters with replacement to account for intra-abstract
    dependence across multiple perturbations derived from the same PubMed abstract.
    """
    clusters: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    grouped_rows: dict[int, list[tuple[int, int]]] = {}
    for rec in records:
        pmid = int(rec["pmid"])
        grouped_rows.setdefault(pmid, []).append(
            (int(rec["true_label"]), int(rec["predicted_label"]))
        )

    pmids = sorted(grouped_rows.keys())
    n_pmids = len(pmids)
    if n_pmids < 2:
        return {
            "status": "insufficient_clusters",
            "unique_pmids": n_pmids,
            "reason": "Need at least 2 unique PMIDs for grouped bootstrap.",
        }

    for pmid in pmids:
        arr = np.asarray(grouped_rows[pmid], dtype=int)
        clusters[pmid] = (arr[:, 0], arr[:, 1])

    rng = np.random.default_rng(seed)
    macro_f1_samples = np.empty(n_bootstrap, dtype=float)
    bal_acc_samples = np.empty(n_bootstrap, dtype=float)

    cluster_list = [clusters[p] for p in pmids]

    for i in range(n_bootstrap):
        sampled_idx = rng.integers(0, n_pmids, size=n_pmids)
        yt_parts = [cluster_list[idx][0] for idx in sampled_idx]
        yp_parts = [cluster_list[idx][1] for idx in sampled_idx]
        yt_boot = np.concatenate(yt_parts)
        yp_boot = np.concatenate(yp_parts)

        # Fast vectorized confusion matrix counts for binary labels {0, 1}
        tn = int(np.sum((yt_boot == 0) & (yp_boot == 0)))
        fp = int(np.sum((yt_boot == 0) & (yp_boot == 1)))
        fn = int(np.sum((yt_boot == 1) & (yp_boot == 0)))
        tp = int(np.sum((yt_boot == 1) & (yp_boot == 1)))

        f1_0 = (2.0 * tn) / (2.0 * tn + fp + fn) if (2 * tn + fp + fn) > 0 else 0.0
        f1_1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        macro_f1_samples[i] = 0.5 * (f1_0 + f1_1)

        rec_0 = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        rec_1 = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        bal_acc_samples[i] = 0.5 * (rec_0 + rec_1)

    alpha = (1.0 - confidence_level) / 2.0
    low_q = alpha * 100.0
    high_q = (1.0 - alpha) * 100.0

    return {
        "method": "PMID-clustered percentile bootstrap",
        "seed": seed,
        "n_bootstrap": n_bootstrap,
        "confidence_level": confidence_level,
        "unique_pmids": n_pmids,
        "total_observations": len(records),
        "macro_f1": {
            "mean": round(float(np.mean(macro_f1_samples)), 4),
            "std": round(float(np.std(macro_f1_samples, ddof=1)), 4),
            "ci_lower": round(float(np.percentile(macro_f1_samples, low_q)), 4),
            "ci_upper": round(float(np.percentile(macro_f1_samples, high_q)), 4),
        },
        "balanced_accuracy": {
            "mean": round(float(np.mean(bal_acc_samples)), 4),
            "std": round(float(np.std(bal_acc_samples, ddof=1)), 4),
            "ci_lower": round(float(np.percentile(bal_acc_samples, low_q)), 4),
            "ci_upper": round(float(np.percentile(bal_acc_samples, high_q)), 4),
        },
    }


def make_premise_excerpt(premise: str, max_chars: int = 400) -> str:
    """Create bounded premise excerpt for error-analysis export without modifying source."""
    if len(premise) <= max_chars:
        return premise
    return premise[:max_chars].rstrip() + " ... [truncated_excerpt]"


def export_jsonl_records(records: list[dict[str, Any]], output_path: Path) -> tuple[int, str]:
    """Write records to LF-delimited JSONL and return (size_bytes, sha256)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return output_path.stat().st_size, sha256_file(output_path)
