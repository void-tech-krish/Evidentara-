"""Hybrid Retrieval Engine using Reciprocal Rank Fusion (RRF) for Evidentara.

Combines lexical sparse BM25 retrieval with dense semantic FAISS vector retrieval.
Applies Reciprocal Rank Fusion: RRF_score(d) = SUM [1 / (k + rank(d))] with k=60.
Preserves individual constituent scores and ranks while preventing score scale bias.
"""

from __future__ import annotations

from typing import Any

from app.retrieval.bm25 import BM25Retriever
from app.retrieval.dense_retrieval import DenseRetriever

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    bm25_results: list[dict[str, Any]],
    dense_results: list[dict[str, Any]],
    k: int = DEFAULT_RRF_K,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Fuse BM25 and Dense retrieval candidate lists using Reciprocal Rank Fusion.

    Formula:
        RRF_score(d) = SUM [ 1 / (k + rank_m(d)) ] for m in {bm25, dense}

    Args:
        bm25_results: Ranked results list from BM25Retriever.
        dense_results: Ranked results list from DenseRetriever.
        k: Smoothing constant (default: 60).
        top_k: Number of fused results to return.

    Returns:
        Deduplicated, fused results ranked by descending RRF score.
    """
    scores: dict[str, float] = {}
    details: dict[str, dict[str, Any]] = {}

    # Accumulate BM25 contributions
    for r in bm25_results:
        cid = r["chunk_id"]
        bm25_rank = int(r.get("rank") or 1)
        bm25_score = float(r.get("score") or 0.0)

        scores[cid] = scores.get(cid, 0.0) + (1.0 / (k + bm25_rank))
        if cid not in details:
            details[cid] = dict(r)
        details[cid]["bm25_rank"] = bm25_rank
        details[cid]["bm25_score"] = bm25_score

    # Accumulate Dense contributions
    for r in dense_results:
        cid = r["chunk_id"]
        dense_rank = int(r.get("rank") or 1)
        dense_score = float(r.get("score") or 0.0)

        scores[cid] = scores.get(cid, 0.0) + (1.0 / (k + dense_rank))
        if cid not in details:
            details[cid] = dict(r)
        details[cid]["dense_rank"] = dense_rank
        details[cid]["dense_score"] = dense_score

    # Sort descending by fused RRF score
    ranked_chunk_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
    top_ids = ranked_chunk_ids[:top_k]

    fused_results: list[dict[str, Any]] = []
    for final_rank, cid in enumerate(top_ids, start=1):
        item = details[cid]
        fused_results.append(
            {
                "chunk_id": cid,
                "document_id": item.get("document_id") or item.get("parent_doc_id"),
                "domain": item.get("domain", "unknown"),
                "rank": final_rank,
                "score": round(scores[cid], 6),
                "bm25_score": item.get("bm25_score"),
                "bm25_rank": item.get("bm25_rank"),
                "dense_score": item.get("dense_score"),
                "dense_rank": item.get("dense_rank"),
                "title": item.get("title", ""),
                "snippet": item.get("snippet") or item.get("content", ""),
                "source_name": item.get("source_name", ""),
                "source_url": item.get("source_url", ""),
                "pmid": item.get("pmid"),
                "license": item.get("license", ""),
            }
        )

    return fused_results


class HybridRetriever:
    """Hybrid multi-method retriever combining BM25 and Dense FAISS via RRF."""

    def __init__(
        self,
        bm25_retriever: BM25Retriever | None = None,
        dense_retriever: DenseRetriever | None = None,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        """Initialize HybridRetriever.

        Args:
            bm25_retriever: Pre-loaded BM25Retriever instance.
            dense_retriever: Pre-loaded DenseRetriever instance.
            rrf_k: Reciprocal Rank Fusion smoothing parameter.
        """
        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_multiplier: int = 4,
    ) -> list[dict[str, Any]]:
        """Execute hybrid search using Reciprocal Rank Fusion.

        Args:
            query: User research inquiry.
            top_k: Number of final fused evidence chunks to return.
            candidate_multiplier: Pool expansion multiplier for candidates (default: 4x).
        """
        candidate_k = max(top_k * candidate_multiplier, 20)

        bm25_matches: list[dict[str, Any]] = []
        if self.bm25_retriever is not None:
            try:
                bm25_matches = self.bm25_retriever.search(query=query, top_k=candidate_k)
            except Exception:
                bm25_matches = []

        dense_matches: list[dict[str, Any]] = []
        if self.dense_retriever is not None:
            try:
                dense_matches = self.dense_retriever.search(query=query, top_k=candidate_k)
            except Exception:
                dense_matches = []

        return reciprocal_rank_fusion(
            bm25_results=bm25_matches,
            dense_results=dense_matches,
            k=self.rrf_k,
            top_k=top_k,
        )
