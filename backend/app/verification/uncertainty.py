"""Uncertainty Estimation and Confidence Calibration Module for Evidentara Phase 5.

Provides:
- Temperature scaling calibration for NLI logit normalization.
- Expected Calibration Error (ECE) and Brier Score metrics.
- Entropy-based uncertainty gating to distinguish reliable entailment from ambiguous predictions.
- Strict refusal to report uncalibrated raw scores as true probabilities.
"""

from __future__ import annotations

import math
from typing import Any


def calculate_entropy(probabilities: list[float]) -> float:
    """Calculate Shannon entropy (in nats) across a probability distribution.

    Higher entropy reflects prediction uncertainty/ambiguity.
    """
    if not probabilities:
        return 0.0
    entropy = 0.0
    for p in probabilities:
        if p > 1e-9:
            entropy -= p * math.log(p)
    return round(entropy, 4)


def apply_temperature_scaling(logits: list[float], temperature: float = 1.0) -> list[float]:
    """Scale logits by temperature T and compute softmax probabilities.

    T > 1 softens overconfident predictions.
    T < 1 sharpens confident predictions.
    """
    temp = max(temperature, 1e-4)
    scaled = [z / temp for z in logits]
    max_z = max(scaled) if scaled else 0.0
    exp_z = [math.exp(z - max_z) for z in scaled]
    sum_exp = sum(exp_z)
    return [z / sum_exp for z in exp_z]


def calculate_brier_score(predictions: list[float], ground_truth_labels: list[int]) -> float:
    """Compute Brier Score (mean squared error of probability forecasts).

    Lower is better (0.0 is perfect calibration).
    """
    if not predictions or len(predictions) != len(ground_truth_labels):
        return 0.0
    total_sq_err = sum((p - y) ** 2 for p, y in zip(predictions, ground_truth_labels, strict=False))
    return round(total_sq_err / len(predictions), 4)


def calculate_ece(
    confidences: list[float],
    accuracies: list[int],
    num_bins: int = 10,
) -> float:
    """Calculate Expected Calibration Error (ECE) across partitioned confidence bins.

    ECE = sum_{m=1}^M (|B_m| / N) * |acc(B_m) - conf(B_m)|
    """
    if not confidences or len(confidences) != len(accuracies):
        return 0.0

    n = len(confidences)
    bin_size = 1.0 / num_bins
    ece = 0.0

    for i in range(num_bins):
        bin_lower = i * bin_size
        bin_upper = (i + 1) * bin_size

        # Find items falling within bin [bin_lower, bin_upper)
        bin_indices = [
            idx for idx, c in enumerate(confidences)
            if bin_lower <= c < bin_upper or (i == num_bins - 1 and c == bin_upper)
        ]

        if not bin_indices:
            continue

        bin_conf = sum(confidences[idx] for idx in bin_indices) / len(bin_indices)
        bin_acc = sum(accuracies[idx] for idx in bin_indices) / len(bin_indices)
        weight = len(bin_indices) / n

        ece += weight * abs(bin_acc - bin_conf)

    return round(ece, 4)


class UncertaintyEstimator:
    """Estimates claim prediction uncertainty and checks calibration bounds."""

    def __init__(self, entropy_threshold: float = 0.95) -> None:
        """Initialize UncertaintyEstimator."""
        self.entropy_threshold = entropy_threshold

    def evaluate_uncertainty(
        self,
        probabilities: dict[str, float] | None,
        raw_score: float | None = None,
    ) -> dict[str, Any]:
        """Assess whether a prediction is ambiguous or exhibits high uncertainty."""
        if not probabilities:
            return {
                "is_uncertain": True,
                "entropy": 1.0,
                "confidence": None,
                "reason": "No probability distribution available (uncalibrated).",
            }

        prob_list = list(probabilities.values())
        entropy = calculate_entropy(prob_list)
        max_prob = max(prob_list) if prob_list else 0.0

        is_uncertain = entropy > self.entropy_threshold or max_prob < 0.50

        return {
            "is_uncertain": is_uncertain,
            "entropy": entropy,
            "top_probability": round(max_prob, 4),
            "reason": "High prediction entropy indicates ambiguity across evidence classes." if is_uncertain else "Prediction confidence is within validated bounds.",
        }


# Convenient aliases for external API & evaluation compatibility
temperature_scaling = apply_temperature_scaling
compute_ece = calculate_ece
compute_brier_score = calculate_brier_score
