"""Evidentara Evaluation and Benchmark Quality Assurance Package."""

from app.evaluation.leakage_checker import (
    audit_evaluation_leakage,
    generate_reproducible_splits,
    verify_split_isolation,
)
from app.evaluation.retrieval_metrics import (
    calculate_mrr,
    calculate_ndcg_at_k,
    calculate_precision_at_k,
    calculate_recall_at_k,
    run_biomedical_retrieval_benchmark,
)

__all__ = [
    "audit_evaluation_leakage",
    "calculate_mrr",
    "calculate_ndcg_at_k",
    "calculate_precision_at_k",
    "calculate_recall_at_k",
    "generate_reproducible_splits",
    "run_biomedical_retrieval_benchmark",
    "verify_split_isolation",
]
