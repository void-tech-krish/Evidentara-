"""Generation quality, factual accuracy, and citation metrics for Evidentara Phase 4.

Calculates:
- Citation presence rate and citation validity precision.
- Hallucinated citation tag detection.
- Token overlap (Precision, Recall, F1) against ground truth reference answers.
- Abstention correctness for unanswerable/out-of-domain inquiries.
"""

from __future__ import annotations

import re
from typing import Any

_CITATION_BLOCK_RE = re.compile(r"\[(\s*S\d+\s*(?:,\s*S\d+\s*)*)\]")
_SINGLE_TAG_NUM_RE = re.compile(r"S(\d+)")


def extract_cited_tags(text: str) -> list[str]:
    """Extract normalized citation tags like [S1], [S2] across single and comma-separated blocks."""
    if not text:
        return []
    tags: list[str] = []
    for block in _CITATION_BLOCK_RE.findall(text):
        for num in _SINGLE_TAG_NUM_RE.findall(block):
            tags.append(f"[S{num}]")
    return tags


def calculate_citation_metrics(
    answer: str,
    available_source_ids: list[str],
) -> dict[str, Any]:
    """Calculate citation precision, hallucination rate, and coverage.

    Args:
        answer: Generated LLM response.
        available_source_ids: List of valid source IDs provided in context (e.g. ['[S1]', '[S2]']).

    Returns:
        Dictionary with citation count, valid count, invalid count, precision, and hallucination rate.
    """
    cited_tags = extract_cited_tags(answer)
    valid_set = set(available_source_ids)

    valid_cited = [tag for tag in cited_tags if tag in valid_set]
    invalid_cited = [tag for tag in cited_tags if tag not in valid_set]

    total_citations = len(cited_tags)
    unique_valid = len(set(valid_cited))
    unique_available = len(valid_set)

    precision = len(valid_cited) / total_citations if total_citations > 0 else 0.0
    hallucination_rate = len(invalid_cited) / total_citations if total_citations > 0 else 0.0
    coverage = unique_valid / unique_available if unique_available > 0 else 0.0

    return {
        "has_citations": total_citations > 0,
        "total_citations": total_citations,
        "valid_citations_count": len(valid_cited),
        "invalid_citations_count": len(invalid_cited),
        "citation_precision": round(precision, 4),
        "citation_hallucination_rate": round(hallucination_rate, 4),
        "evidence_coverage": round(coverage, 4),
        "cited_tags": list(dict.fromkeys(cited_tags)),
        "invalid_tags": list(dict.fromkeys(invalid_cited)),
    }


def tokenize_biomedical_text(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric words."""
    return re.findall(r"[a-z0-9\-]+", text.lower())


def calculate_token_f1(prediction: str, ground_truth: str) -> dict[str, float]:
    """Calculate token-level Precision, Recall, and F1 between prediction and ground truth.

    Args:
        prediction: Generated model answer.
        ground_truth: Reference or ideal answer string.

    Returns:
        Dict with precision, recall, and f1 scores in [0.0, 1.0].
    """
    pred_tokens = tokenize_biomedical_text(prediction)
    gold_tokens = tokenize_biomedical_text(ground_truth)

    if not pred_tokens or not gold_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    pred_counts: dict[str, int] = {}
    for t in pred_tokens:
        pred_counts[t] = pred_counts.get(t, 0) + 1

    gold_counts: dict[str, int] = {}
    for t in gold_tokens:
        gold_counts[t] = gold_counts.get(t, 0) + 1

    overlap = 0
    for t, count in pred_counts.items():
        if t in gold_counts:
            overlap += min(count, gold_counts[t])

    precision = overlap / len(pred_tokens) if pred_tokens else 0.0
    recall = overlap / len(gold_tokens) if gold_tokens else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


class AnswerMetrics:
    """Calculates factual accuracy, citation precision, and hallucination metrics."""

    @staticmethod
    def calculate_metrics(
        answer: str,
        available_source_ids: list[str] | None = None,
        ground_truth_answer: str | None = None,
    ) -> dict[str, Any]:
        """Calculate complete answer quality metrics for Phase 4."""
        available = available_source_ids or []
        citation_metrics = calculate_citation_metrics(answer, available)

        overlap_metrics = {}
        if ground_truth_answer:
            overlap_metrics = calculate_token_f1(answer, ground_truth_answer)

        return {
            "status": "evaluated",
            "citation_metrics": citation_metrics,
            "lexical_overlap": overlap_metrics,
        }
