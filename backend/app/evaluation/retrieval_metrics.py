"""Information Retrieval (IR) Evaluation Metrics and Benchmark Runner.

Provides mathematically rigorous implementations of:
- Recall@K
- Precision@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG@K)

Evaluates retrieval quality across BM25, Dense Semantic FAISS, and Reciprocal
Rank Fusion (Hybrid) methods using genuine ground-truth citations.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from app.core.logger import app_logger
from app.pipelines.biomedical_pipeline import BiomedicalPipeline


def calculate_recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str] | list[str],
    k: int = 5,
) -> float:
    """Compute Recall at rank cutoff K.

    Recall@K = |{Retrieved in top K} ∩ {Relevant}| / |{Relevant}|

    Args:
        retrieved_ids: Ranked list of retrieved document/entity IDs.
        relevant_ids: Collection of ground-truth relevant IDs.
        k: Cutoff rank (1-indexed).

    Returns:
        Recall score in range [0.0, 1.0]. Returns 0.0 if relevant_ids is empty.
    """
    rel_set = {str(r).strip() for r in relevant_ids if str(r).strip()}
    if not rel_set or k <= 0:
        return 0.0

    ret_top_k = {str(r).strip() for r in retrieved_ids[:k] if str(r).strip()}
    hits = len(ret_top_k & rel_set)
    return hits / len(rel_set)


def calculate_precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str] | list[str],
    k: int = 5,
) -> float:
    """Compute Precision at rank cutoff K.

    Precision@K = |{Retrieved in top K} ∩ {Relevant}| / K

    Args:
        retrieved_ids: Ranked list of retrieved document/entity IDs.
        relevant_ids: Collection of ground-truth relevant IDs.
        k: Cutoff rank (1-indexed).

    Returns:
        Precision score in range [0.0, 1.0].
    """
    if k <= 0:
        return 0.0
    rel_set = {str(r).strip() for r in relevant_ids if str(r).strip()}
    if not rel_set:
        return 0.0

    ret_top_k = {str(r).strip() for r in retrieved_ids[:k] if str(r).strip()}
    hits = len(ret_top_k & rel_set)
    return hits / k


def calculate_mrr(
    retrieved_ids: list[str],
    relevant_ids: set[str] | list[str],
    max_k: int | None = None,
) -> float:
    """Compute Reciprocal Rank (RR).

    RR = 1 / rank of first relevant retrieved document, or 0.0 if none found.

    Args:
        retrieved_ids: Ranked list of retrieved document/entity IDs.
        relevant_ids: Collection of ground-truth relevant IDs.
        max_k: Optional maximum rank boundary to search.

    Returns:
        Reciprocal rank in range [0.0, 1.0].
    """
    rel_set = {str(r).strip() for r in relevant_ids if str(r).strip()}
    if not rel_set:
        return 0.0

    candidates = retrieved_ids[:max_k] if max_k is not None else retrieved_ids
    for rank, doc_id in enumerate(candidates, start=1):
        if str(doc_id).strip() in rel_set:
            return 1.0 / rank

    return 0.0


def calculate_ndcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str] | list[str],
    k: int = 5,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at rank cutoff K (nDCG@K).

    Uses standard logarithmic discounting with binary relevance:
    DCG@K = sum_{i=1}^K (rel_i / log2(i + 1))
    IDCG@K = sum_{i=1}^{min(K, |Relevant|)} (1 / log2(i + 1))
    nDCG@K = DCG@K / IDCG@K

    Args:
        retrieved_ids: Ranked list of retrieved document/entity IDs.
        relevant_ids: Collection of ground-truth relevant IDs.
        k: Cutoff rank.

    Returns:
        nDCG score in range [0.0, 1.0].
    """
    rel_set = {str(r).strip() for r in relevant_ids if str(r).strip()}
    if not rel_set or k <= 0:
        return 0.0

    dcg = 0.0
    for i, doc_id in enumerate(retrieved_ids[:k], start=1):
        if str(doc_id).strip() in rel_set:
            dcg += 1.0 / math.log2(i + 1)

    # Ideal DCG with all relevant documents positioned at top ranks
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(rel_set)) + 1))

    return dcg / idcg if idcg > 0.0 else 0.0


def extract_pmids_from_bioasq_urls(doc_urls: list[str]) -> set[str]:
    """Extract numeric PubMed PMIDs from BioASQ document URL links."""
    pmids: set[str] = set()
    for url in doc_urls:
        clean = url.strip().rstrip("/")
        if clean:
            pmid = clean.split("/")[-1]
            if pmid.isdigit():
                pmids.add(pmid)
    return pmids


def load_bioasq_ground_truth(
    backend_root: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Load BioASQ sample questions and their annotated ground-truth PMIDs."""
    root = (
        Path(backend_root).resolve()
        if backend_root
        else Path(__file__).resolve().parent.parent.parent
    )
    raw_bioasq_file = (
        root / "data" / "raw" / "biomedical" / "bioasq" / "bioasq_task8b_public_sample.json"
    )

    questions_data: list[dict[str, Any]] = []

    if raw_bioasq_file.exists():
        with open(raw_bioasq_file, encoding="utf-8") as f:
            data = json.load(f)
            for item in data.get("questions", []):
                q_text = item.get("body", "").strip()
                doc_urls = item.get("documents", [])
                pmids = extract_pmids_from_bioasq_urls(doc_urls)
                if q_text and pmids:
                    questions_data.append(
                        {
                            "question": q_text,
                            "type": item.get("type", "unknown"),
                            "ground_truth_pmids": list(pmids),
                            "ground_truth_count": len(pmids),
                        }
                    )
    else:
        # Fallback to processed biomedical_qa.jsonl
        proc_file = root / "data" / "processed" / "biomedical" / "biomedical_qa.jsonl"
        if proc_file.exists():
            with open(proc_file, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        record = json.loads(line)
                        pmid = str(record.get("pmid", "")).strip()
                        pmids = [pmid] if pmid and pmid.isdigit() else []
                        questions_data.append(
                            {
                                "question": record.get("question", ""),
                                "type": record.get("question_type", "unknown"),
                                "ground_truth_pmids": pmids,
                                "ground_truth_count": len(pmids),
                            }
                        )

    return questions_data


def run_biomedical_retrieval_benchmark(
    backend_root: Path | str | None = None,
    top_k_eval: int = 10,
) -> dict[str, Any]:
    """Run empirical benchmark across BM25, Dense, and Hybrid on BioASQ.

    Args:
        backend_root: Path to backend root directory.
        top_k_eval: Maximum retrieval depth for evaluation (default: 10).

    Returns:
        Structured benchmark results dictionary comparing retrieval methods.
    """
    root = (
        Path(backend_root).resolve()
        if backend_root
        else Path(__file__).resolve().parent.parent.parent
    )
    pipeline = BiomedicalPipeline(backend_root=root)

    if not pipeline.is_index_built():
        return {
            "status": "error",
            "message": "Biomedical indexes are not built. Please run scripts/build_retrieval_indexes.py first.",
            "metrics": {},
        }

    pipeline.load_indexes()
    qa_set = load_bioasq_ground_truth(backend_root=root)

    if not qa_set:
        return {
            "status": "warning",
            "message": "No BioASQ ground-truth evaluation questions found.",
            "metrics": {},
        }

    methods = ["bm25", "dense", "hybrid"]
    benchmarks: dict[str, dict[str, float]] = {m: {} for m in methods}
    per_query_results: list[dict[str, Any]] = []

    for item in qa_set:
        question = item["question"]
        gt_pmids = set(item["ground_truth_pmids"])
        q_record: dict[str, Any] = {
            "question": question,
            "ground_truth_count": len(gt_pmids),
            "methods": {},
        }

        for method in methods:
            retrieved_chunks = pipeline.retrieve(query=question, method=method, top_k=top_k_eval)
            retrieved_pmids: list[str] = []
            seen_p: set[str] = set()
            for chunk in retrieved_chunks:
                pmid = str(chunk.get("pmid") or "").strip()
                ident = pmid if pmid else str(chunk.get("document_id", ""))
                if ident and ident not in seen_p:
                    seen_p.add(ident)
                    retrieved_pmids.append(ident)

            r_at_1 = calculate_recall_at_k(retrieved_pmids, gt_pmids, k=1)
            r_at_3 = calculate_recall_at_k(retrieved_pmids, gt_pmids, k=3)
            r_at_5 = calculate_recall_at_k(retrieved_pmids, gt_pmids, k=5)
            r_at_10 = calculate_recall_at_k(retrieved_pmids, gt_pmids, k=10)

            p_at_1 = calculate_precision_at_k(retrieved_pmids, gt_pmids, k=1)
            p_at_5 = calculate_precision_at_k(retrieved_pmids, gt_pmids, k=5)

            mrr = calculate_mrr(retrieved_pmids, gt_pmids, max_k=top_k_eval)
            ndcg_5 = calculate_ndcg_at_k(retrieved_pmids, gt_pmids, k=5)
            ndcg_10 = calculate_ndcg_at_k(retrieved_pmids, gt_pmids, k=10)

            scores = {
                "recall@1": r_at_1,
                "recall@3": r_at_3,
                "recall@5": r_at_5,
                "recall@10": r_at_10,
                "precision@1": p_at_1,
                "precision@5": p_at_5,
                "mrr": mrr,
                "ndcg@5": ndcg_5,
                "ndcg@10": ndcg_10,
            }
            q_record["methods"][method] = scores

        per_query_results.append(q_record)

    # Compute mean across questions
    num_queries = len(per_query_results)
    metric_keys = [
        "recall@1",
        "recall@3",
        "recall@5",
        "recall@10",
        "precision@1",
        "precision@5",
        "mrr",
        "ndcg@5",
        "ndcg@10",
    ]

    for method in methods:
        for k in metric_keys:
            vals = [q["methods"][method][k] for q in per_query_results]
            benchmarks[method][k] = round(sum(vals) / num_queries, 4) if num_queries > 0 else 0.0

    return {
        "status": "success",
        "evaluated_queries": num_queries,
        "corpus": "Biomedical (BioASQ 8B + PubMed)",
        "ground_truth_source": "BioASQ PubMed PMIDs",
        "summary_metrics": benchmarks,
        "per_query_results": per_query_results,
    }


def get_medical_evaluation_status() -> dict[str, Any]:
    """Provide scientifically honest status for Medical QA evaluation.

    Returns:
        Explanation that MedQuAD lacks multi-document ground truth relevance sets.
    """
    return {
        "status": "NOT EVALUATED",
        "domain": "medical",
        "corpus": "MedQuAD (NIH Clinical Guidelines)",
        "chunk_count": 22661,
        "evaluated_queries": 0,
        "reason": (
            "MedQuAD QA pairs lack multi-document relevance annotations across the 22,661 "
            "clinical corpus chunks. While each question maps to its origin document, exhaustive "
            "relevance judgments (qrels) across all other medical documents do not exist in the "
            "original NIH MedQuAD release. Reporting synthetic or self-retrieved relevance scores "
            "would violate research integrity."
        ),
    }


# Backwards compatibility class alias
class RetrievalMetrics:
    """Compatibility interface for Phase 2 scaffold."""

    @staticmethod
    def calculate_metrics() -> dict[str, Any]:
        """Return benchmark summary status."""
        return {
            "biomedical": run_biomedical_retrieval_benchmark(),
            "medical": get_medical_evaluation_status(),
        }


if __name__ == "__main__":
    import pprint

    app_logger.info("Running Biomedical Retrieval Benchmark on BioASQ Ground Truth...")
    results = run_biomedical_retrieval_benchmark()
    print("\n================== BIOMEDICAL RETRIEVAL BENCHMARK ==================")
    pprint.pprint(results["summary_metrics"])
    print("\n================== MEDICAL EVALUATION STATUS ======================")
    pprint.pprint(get_medical_evaluation_status())
