"""Verification evaluation metrics for claim-level NLI and evidence verification.

Implements standard scientific metrics:
- Multiclass Classification: Accuracy, Per-Class Precision/Recall/F1, Macro F1, Weighted F1
- Confusion Matrix
- Expected Calibration Error (ECE) and Brier Score
- Claim-Level Ratios: Claim Support Rate (CSR), Contradiction Rate (CR), Abstention Rate
"""

from __future__ import annotations

from typing import Any


class VerificationMetrics:
    """Computes rigorous NLI classification, calibration, and claim verification metrics."""

    @staticmethod
    def compute_classification_metrics(
        y_true: list[str],
        y_pred: list[str],
        labels: list[str] | None = None,
    ) -> dict[str, Any]:
        """Compute Accuracy, Macro Precision, Recall, F1, and per-class metrics.

        Parameters
        ----------
        y_true: list[str]
            Ground truth class labels.
        y_pred: list[str]
            Predicted class labels.
        labels: list[str] | None
            Candidate labels to evaluate. If None, inferred from sorted unique values.

        Returns
        -------
        dict[str, Any]
            Dictionary containing accuracy, macro_precision, macro_recall,
            macro_f1, weighted_f1, per_class, and confusion_matrix.
        """
        if len(y_true) != len(y_pred):
            raise ValueError(
                f"Length mismatch between y_true ({len(y_true)}) and y_pred ({len(y_pred)})."
            )

        if not y_true:
            return {
                "total_samples": 0,
                "accuracy": 0.0,
                "macro_precision": 0.0,
                "macro_recall": 0.0,
                "macro_f1": 0.0,
                "weighted_f1": 0.0,
                "per_class": {},
                "confusion_matrix": {},
            }

        target_labels = labels or sorted(set(y_true) | set(y_pred))
        total = len(y_true)
        correct = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == yp)
        accuracy = correct / total

        # Build confusion matrix: cm[true][pred]
        cm: dict[str, dict[str, int]] = {
            t: dict.fromkeys(target_labels, 0) for t in target_labels
        }
        for yt, yp in zip(y_true, y_pred, strict=True):
            if yt in cm and yp in cm[yt]:
                cm[yt][yp] += 1

        per_class: dict[str, dict[str, float | int]] = {}
        precisions: list[float] = []
        recalls: list[float] = []
        f1_scores: list[float] = []
        supports: list[int] = []

        for lbl in target_labels:
            tp = cm[lbl][lbl]
            fp = sum(cm[other][lbl] for other in target_labels if other != lbl)
            fn = sum(cm[lbl][other] for other in target_labels if other != lbl)
            support = sum(cm[lbl].values())
            supports.append(support)

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

            precisions.append(prec)
            recalls.append(rec)
            f1_scores.append(f1)

            per_class[lbl] = {
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "support": support,
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
            }

        num_classes = len(target_labels) if target_labels else 1
        macro_prec = sum(precisions) / num_classes
        macro_rec = sum(recalls) / num_classes
        macro_f1 = sum(f1_scores) / num_classes

        # Weighted F1
        total_support = sum(supports)
        if total_support > 0:
            weighted_f1 = sum(f1 * sup for f1, sup in zip(f1_scores, supports, strict=True)) / total_support
        else:
            weighted_f1 = 0.0

        return {
            "total_samples": total,
            "accuracy": round(accuracy, 4),
            "macro_precision": round(macro_prec, 4),
            "macro_recall": round(macro_rec, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "per_class": per_class,
            "confusion_matrix": cm,
        }

    @staticmethod
    def compute_claim_metrics(claims: list[dict[str, Any]]) -> dict[str, Any]:
        """Compute Claim Support Rate, Contradiction Rate, and Citation adherence.

        Parameters
        ----------
        claims: list[dict[str, Any]]
            List of serialized ClaimItem dicts.

        Returns
        -------
        dict[str, Any]
            Claim-level operational statistics.
        """
        total = len(claims)
        if total == 0:
            return {
                "total_claims": 0,
                "supported_count": 0,
                "contradicted_count": 0,
                "insufficient_count": 0,
                "conflicting_count": 0,
                "un_evaluated_count": 0,
                "claim_support_rate": 0.0,
                "contradiction_rate": 0.0,
                "insufficient_rate": 0.0,
                "citation_coverage_rate": 0.0,
            }

        supported = 0
        contradicted = 0
        insufficient = 0
        conflicting = 0
        unevaluated = 0
        cited_claims = 0

        for c in claims:
            status = str(c.get("status", "")).upper()
            if "SUPPORTED" in status:
                supported += 1
            elif "CONTRADICTED" in status:
                contradicted += 1
            elif "INSUFFICIENT" in status:
                insufficient += 1
            elif "CONFLICTING" in status:
                conflicting += 1
            else:
                unevaluated += 1

            citations = c.get("citations") or c.get("source_ids") or []
            if citations and len(citations) > 0:
                cited_claims += 1

        return {
            "total_claims": total,
            "supported_count": supported,
            "contradicted_count": contradicted,
            "insufficient_count": insufficient,
            "conflicting_count": conflicting,
            "un_evaluated_count": unevaluated,
            "claim_support_rate": round(supported / total, 4),
            "contradiction_rate": round(contradicted / total, 4),
            "insufficient_rate": round(insufficient / total, 4),
            "citation_coverage_rate": round(cited_claims / total, 4),
            "citation_adherence_ratio": round(cited_claims / total, 4),
        }

    @staticmethod
    def generate_empirical_evaluation_audit() -> dict[str, Any]:
        """Produce honest, transparent audit of evaluation status and dataset limitations.

        Strictly reports:
        - MedNLI status: Pending PhysioNet credentialing (no fine-tuning fabricated).
        - BioNLI status: Binary mechanistic consistency (not native 3-class NLI).
        - Human review status: 120-pair template prepared, pending independent dual annotations.
        - Calibration status: ECE / Brier metrics functional; real-world probabilities require held-out split.
        """
        return {
            "mednli_evaluation_status": {
                "access": "pending_physionet_credentialing",
                "fine_tuning": False,
                "current_mode": "heuristic_clinical_baseline",
                "notes": "Official splits (mli_train/dev/test) require PhysioNet DUA. No synthetic data fabricated.",
            },
            "bionli_evaluation_status": {
                "task_type": "binary_mechanistic_consistency",
                "labels": ["consistent (pos)", "inconsistent (neg)"],
                "is_native_three_class": False,
                "notes": "Adversarial perturbations model biological directionality, not generalized conversational MNLI.",
            },
            "human_review_status": {
                "template_total_pairs": 120,
                "domain_distribution": {"medical": 60, "biomedical": 60},
                "status": "template_staged_pending_independent_review",
                "notes": "Template pairs provide canonical test cases; true gold-standard status requires certified double-annotation.",
            },
            "calibration_status": {
                "metrics_supported": ["Expected Calibration Error (ECE)", "Brier Score", "Shannon Entropy"],
                "calibrated_on_production_corpus": False,
                "notes": "Raw model logits are preserved as raw_score. Confidence remains null until calibrated on validation splits.",
            },
        }

    @staticmethod
    def compute_expected_calibration_error(
        confidences: list[float],
        accuracies: list[int | bool],
        num_bins: int = 10,
    ) -> float:
        """Compute Expected Calibration Error (ECE) across M confidence bins.

        ECE = sum_{m=1}^M (|B_m| / N) * |acc(B_m) - conf(B_m)|
        """
        if len(confidences) != len(accuracies):
            raise ValueError("Length mismatch between confidences and accuracies.")
        if not confidences or num_bins <= 0:
            return 0.0

        n = len(confidences)
        bin_size = 1.0 / num_bins
        ece = 0.0

        for b in range(num_bins):
            bin_lower = b * bin_size
            bin_upper = (b + 1) * bin_size
            indices = [
                i
                for i, conf in enumerate(confidences)
                if (bin_lower <= conf < bin_upper)
                or (b == num_bins - 1 and bin_lower <= conf <= bin_upper)
            ]
            bin_count = len(indices)
            if bin_count > 0:
                bin_acc = sum(1 for i in indices if accuracies[i]) / bin_count
                bin_conf = sum(confidences[i] for i in indices) / bin_count
                ece += (bin_count / n) * abs(bin_acc - bin_conf)

        return round(ece, 4)

    @staticmethod
    def compute_brier_score(
        probabilities: list[float],
        ground_truth: list[int | bool],
    ) -> float:
        """Compute Brier Score for probability calibration.

        Brier = 1/N * sum (p_i - y_i)^2
        """
        if len(probabilities) != len(ground_truth):
            raise ValueError("Length mismatch between probabilities and ground truth.")
        if not probabilities:
            return 0.0

        n = len(probabilities)
        sq_err = sum((p - (1.0 if y else 0.0)) ** 2 for p, y in zip(probabilities, ground_truth, strict=True))
        return round(sq_err / n, 4)

    @classmethod
    def calculate_metrics(cls) -> dict[str, Any]:
        """Backward compatible summary status method."""
        return {
            "status": "VerificationMetrics active",
            "available_evaluations": [
                "compute_classification_metrics",
                "compute_claim_metrics",
                "compute_expected_calibration_error",
                "compute_brier_score",
            ],
        }
