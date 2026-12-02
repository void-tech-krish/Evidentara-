"""Medical Domain Retrieval Pipeline for Evidentara.

Executes domain-isolated evidence search exclusively over the clinical MedQuAD
knowledge base. Supports BM25 keyword retrieval, dense semantic FAISS retrieval,
and Reciprocal Rank Fusion hybrid retrieval.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.logger import app_logger
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.dense_retrieval import DenseRetriever
from app.retrieval.hybrid_retrieval import HybridRetriever
from app.retrieval.manifest import load_and_verify_index_manifest


class MedicalPipeline:
    """Domain-isolated medical evidence retrieval pipeline."""

    def __init__(self, backend_root: Path | str | None = None) -> None:
        """Initialize MedicalPipeline.

        Args:
            backend_root: Path to backend root directory.
        """
        self.backend_root = (
            Path(backend_root).resolve()
            if backend_root
            else Path(__file__).resolve().parent.parent.parent
        )
        self.index_dir = self.backend_root / "storage" / "indexes" / "medical"
        self.domain = "medical"

        self.bm25: BM25Retriever | None = None
        self.dense: DenseRetriever | None = None
        self.hybrid: HybridRetriever | None = None
        self.is_initialized = False

    def is_index_built(self) -> bool:
        """Check if both BM25 and Dense FAISS indexes exist for medical domain."""
        bm25_file = self.index_dir / "bm25_metadata.json"
        dense_file = self.index_dir / "dense_faiss.index"
        manifest_file = self.index_dir / "index_manifest.json"
        return bm25_file.exists() and dense_file.exists() and manifest_file.exists()

    def load_indexes(self, force_reload: bool = False) -> None:
        """Load medical BM25 and Dense FAISS indexes into memory."""
        if self.is_initialized and not force_reload:
            return

        if not self.is_index_built():
            raise FileNotFoundError(
                f"Medical retrieval indexes not found in {self.index_dir}. "
                "Please build them using: python scripts/build_retrieval_indexes.py --domain medical"
            )

        manifest_file = self.index_dir / "index_manifest.json"
        manifest, is_valid, msg = load_and_verify_index_manifest(manifest_file, check_source_freshness=True)
        if not is_valid:
            app_logger.warning("Medical index freshness issue: {msg}", msg=msg)

        app_logger.info("Loading Medical retrieval indexes from {path}", path=self.index_dir)

        self.bm25 = BM25Retriever(domain="medical")
        self.bm25.load(self.index_dir)

        self.dense = DenseRetriever(domain="medical")
        self.dense.load(self.index_dir)

        self.hybrid = HybridRetriever(
            bm25_retriever=self.bm25,
            dense_retriever=self.dense,
            rrf_k=60,
        )
        self.is_initialized = True

    def retrieve(
        self,
        query: str,
        method: str = "hybrid",
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search medical evidence corpus using specified retrieval method.

        Args:
            query: Clinical medical inquiry.
            method: 'bm25', 'dense', or 'hybrid' (default: 'hybrid').
            top_k: Number of ranked evidence passages to return.

        Returns:
            Ranked list of medical evidence document chunks.
        """
        clean_q = query.strip()
        if not clean_q:
            return []

        if not self.is_initialized:
            self.load_indexes()

        clean_method = method.lower().strip()
        if clean_method == "bm25":
            if self.bm25 is None:
                raise RuntimeError("Medical BM25 retriever not loaded.")
            return self.bm25.search(clean_q, top_k=top_k)

        elif clean_method == "dense":
            if self.dense is None:
                raise RuntimeError("Medical dense retriever not loaded.")
            return self.dense.search(clean_q, top_k=top_k)

        elif clean_method == "hybrid":
            if self.hybrid is None:
                raise RuntimeError("Medical hybrid retriever not loaded.")
            return self.hybrid.search(clean_q, top_k=top_k)

        else:
            raise ValueError(
                f"Unsupported retrieval method '{method}'. Supported: 'bm25', 'dense', 'hybrid'."
            )

    def retrieve_and_rerank(
        self,
        query: str,
        method: str = "hybrid",
        retrieve_k: int = 20,
        rerank_top_k: int = 5,
        device: str = "cpu",
    ) -> list[dict[str, Any]]:
        """Retrieve initial candidates and apply Cross-Encoder reranking.

        Supports comparative query decomposition (e.g. 'difference between X and Y')
        to ensure balanced candidate representation across both comparative conditions.

        Args:
            query: Clinical medical inquiry.
            method: 'bm25', 'dense', or 'hybrid' (default: 'hybrid').
            retrieve_k: Initial candidates count to retrieve (default: 20).
            rerank_top_k: Top reranked passages to return (default: 5).
            device: 'cpu' or 'cuda' (default: 'cpu').

        Returns:
            Ranked list of medical passages with reranker_score.
        """
        from app.retrieval.comparative import (
            balanced_comparative_selection,
            decompose_comparative_query,
            is_stub_link_chunk,
        )
        from app.retrieval.query_understanding import analyze_query

        is_comp, e1, e2, sub_queries = decompose_comparative_query(query)
        if is_comp and e1 and e2:
            app_logger.info(
                "Detected comparative medical query between '{e1}' and '{e2}'. Decomposing into sub-queries.",
                e1=e1,
                e2=e2,
            )
            e1_exp = analyze_query(e1).expanded_query
            e2_exp = analyze_query(e2).expanded_query
            expanded_sub_queries = [analyze_query(sq).expanded_query for sq in sub_queries]
            pooled_cands: list[dict[str, Any]] = []
            seen_cids: set[str] = set()
            for sq in expanded_sub_queries:
                for cand in self.retrieve(query=sq, method=method, top_k=retrieve_k):
                    cid = str(cand.get("chunk_id") or cand.get("source_id") or id(cand))
                    snippet = str(cand.get("snippet", ""))
                    if cid not in seen_cids and not is_stub_link_chunk(snippet):
                        seen_cids.add(cid)
                        pooled_cands.append(cand)

            if not pooled_cands:
                return []

            from app.retrieval.reranker import rerank_medical

            reranked = rerank_medical(
                query=query,
                candidates=pooled_cands,
                top_k=len(pooled_cands),
                device=device,
            )
            e1_reranked = rerank_medical(
                query=f"What is {e1_exp}? Definition and clinical characteristics of {e1_exp}",
                candidates=pooled_cands,
                top_k=len(pooled_cands),
                device=device,
            )
            e2_reranked = rerank_medical(
                query=f"What is {e2_exp}? Definition and clinical characteristics of {e2_exp}",
                candidates=pooled_cands,
                top_k=len(pooled_cands),
                device=device,
            )
            e1_scores = {
                str(c.get("chunk_id") or c.get("source_id") or id(c)): float(c.get("reranker_score") or -999.0)
                for c in e1_reranked
            }
            e2_scores = {
                str(c.get("chunk_id") or c.get("source_id") or id(c)): float(c.get("reranker_score") or -999.0)
                for c in e2_reranked
            }
            return balanced_comparative_selection(
                reranked,
                e1=e1,
                e2=e2,
                top_k=rerank_top_k,
                e1_scores=e1_scores,
                e2_scores=e2_scores,
            )

        q_info = analyze_query(query)
        candidates: list[dict[str, Any]] = []
        seen_cids = set()
        search_queries = q_info.sub_queries if q_info.is_multipart else [q_info.expanded_query]
        if q_info.expanded_query != query.strip():
            search_queries = [query.strip(), *search_queries]
        for sq in search_queries:
            for cand in self.retrieve(query=sq, method=method, top_k=retrieve_k):
                cid = str(cand.get("chunk_id") or cand.get("source_id") or id(cand))
                if cid not in seen_cids and not is_stub_link_chunk(str(cand.get("snippet", ""))):
                    seen_cids.add(cid)
                    candidates.append(cand)
        if not candidates:
            return []

        from app.retrieval.reranker import rerank_medical

        return rerank_medical(
            query=query,
            candidates=candidates,
            top_k=rerank_top_k,
            device=device,
        )

    def get_evidence(
        self,
        query: str,
        method: str = "hybrid",
        retrieve_k: int = 20,
        rerank_top_k: int = 5,
        max_tokens: int = 1500,
        device: str = "cpu",
    ) -> list[dict[str, Any]]:
        """Retrieve, rerank, and select evidence adhering to token budget and deduplication."""
        reranked = self.retrieve_and_rerank(
            query=query,
            method=method,
            retrieve_k=retrieve_k,
            rerank_top_k=rerank_top_k,
            device=device,
        )
        if not reranked:
            return []

        from app.pipelines.evidence_selector import select_medical_evidence

        return select_medical_evidence(
            candidates=reranked,
            max_evidence=rerank_top_k,
            max_tokens=max_tokens,
        )

    def get_status(self) -> dict[str, Any]:
        """Return diagnostic status of the medical retrieval pipeline."""
        built = self.is_index_built()
        manifest_file = self.index_dir / "index_manifest.json"
        manifest_info: dict[str, Any] = {}
        if manifest_file.exists():
            manifest_info, _, _ = load_and_verify_index_manifest(manifest_file, check_source_freshness=False)

        return {
            "domain": "medical",
            "is_built": built,
            "is_loaded": self.is_initialized,
            "index_directory": str(self.index_dir),
            "manifest": manifest_info,
        }
