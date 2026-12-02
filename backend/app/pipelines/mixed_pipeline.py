"""Mixed Domain Retrieval Orchestrator for Evidentara.

Queries both Medical and Biomedical retrieval pipelines independently.
Strictly preserves domain transparency by clearly labeling every returned
evidence chunk with its origin domain rather than silently merging them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.pipelines.biomedical_pipeline import BiomedicalPipeline
from app.pipelines.medical_pipeline import MedicalPipeline


class MixedPipeline:
    """Orchestrates multi-domain inquiries across Medical and Biomedical pipelines."""

    def __init__(self, backend_root: Path | str | None = None) -> None:
        """Initialize MixedPipeline with medical and biomedical pipelines."""
        self.medical = MedicalPipeline(backend_root=backend_root)
        self.biomedical = BiomedicalPipeline(backend_root=backend_root)

    def retrieve(
        self,
        query: str,
        method: str = "hybrid",
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Execute cross-domain retrieval querying each pipeline independently.

        Args:
            query: Cross-cutting clinical/molecular inquiry.
            method: 'bm25', 'dense', or 'hybrid'.
            top_k: Number of evidence candidates per domain.

        Returns:
            Dictionary containing partitioned 'medical' and 'biomedical' results,
            plus a domain-labeled interleaved candidate list.
        """
        medical_results = self.medical.retrieve(query=query, method=method, top_k=top_k)
        biomedical_results = self.biomedical.retrieve(query=query, method=method, top_k=top_k)

        # Interleave results while strictly preserving origin domain labels
        interleaved: list[dict[str, Any]] = []
        max_len = max(len(medical_results), len(biomedical_results))
        rank = 1

        for i in range(max_len):
            if i < len(medical_results):
                item = dict(medical_results[i])
                item["interleaved_rank"] = rank
                interleaved.append(item)
                rank += 1
            if i < len(biomedical_results):
                item = dict(biomedical_results[i])
                item["interleaved_rank"] = rank
                interleaved.append(item)
                rank += 1

        return {
            "query": query,
            "method": method,
            "medical_results": medical_results,
            "biomedical_results": biomedical_results,
            "interleaved_results": interleaved,
            "total_candidates": len(interleaved),
        }

    def retrieve_and_rerank(
        self,
        query: str,
        method: str = "hybrid",
        retrieve_k: int = 20,
        rerank_top_k: int = 5,
        device: str = "cpu",
    ) -> dict[str, Any]:
        """Execute independent retrieve and rerank for medical and biomedical domains.

        Args:
            query: Cross-domain inquiry.
            method: 'bm25', 'dense', or 'hybrid'.
            retrieve_k: Candidates per domain before reranking.
            rerank_top_k: Top candidates per domain after reranking.
            device: 'cpu' or 'cuda'.

        Returns:
            Dictionary with medical_results, biomedical_results, and interleaved_results.
        """
        medical_reranked = self.medical.retrieve_and_rerank(
            query=query,
            method=method,
            retrieve_k=retrieve_k,
            rerank_top_k=rerank_top_k,
            device=device,
        )
        biomedical_reranked = self.biomedical.retrieve_and_rerank(
            query=query,
            method=method,
            retrieve_k=retrieve_k,
            rerank_top_k=rerank_top_k,
            device=device,
        )

        interleaved: list[dict[str, Any]] = []
        max_len = max(len(medical_reranked), len(biomedical_reranked))
        rank = 1
        for i in range(max_len):
            if i < len(medical_reranked):
                item = dict(medical_reranked[i])
                item["interleaved_rank"] = rank
                interleaved.append(item)
                rank += 1
            if i < len(biomedical_reranked):
                item = dict(biomedical_reranked[i])
                item["interleaved_rank"] = rank
                interleaved.append(item)
                rank += 1

        return {
            "query": query,
            "method": method,
            "medical_results": medical_reranked,
            "biomedical_results": biomedical_reranked,
            "interleaved_results": interleaved,
            "total_candidates": len(interleaved),
        }

    def get_evidence(
        self,
        query: str,
        method: str = "hybrid",
        retrieve_k: int = 20,
        rerank_top_k: int = 5,
        max_per_domain: int = 3,
        max_total_tokens: int = 2000,
        device: str = "cpu",
    ) -> list[dict[str, Any]]:
        """Retrieve, rerank, and select combined mixed-domain evidence passages.

        Args:
            query: Cross-domain inquiry.
            method: 'bm25', 'dense', or 'hybrid'.
            retrieve_k: Candidate pool per domain.
            rerank_top_k: Top reranked per domain.
            max_per_domain: Max evidence passages per domain.
            max_total_tokens: Context budget.
            device: 'cpu' or 'cuda'.

        Returns:
            List of selected evidence chunks labeled with their domain provenance.
        """
        medical_reranked = self.medical.retrieve_and_rerank(
            query=query,
            method=method,
            retrieve_k=retrieve_k,
            rerank_top_k=rerank_top_k,
            device=device,
        )
        biomedical_reranked = self.biomedical.retrieve_and_rerank(
            query=query,
            method=method,
            retrieve_k=retrieve_k,
            rerank_top_k=rerank_top_k,
            device=device,
        )

        from app.pipelines.evidence_selector import select_mixed_evidence

        return select_mixed_evidence(
            medical_candidates=medical_reranked,
            biomedical_candidates=biomedical_reranked,
            max_per_domain=max_per_domain,
            max_total_tokens=max_total_tokens,
        )

    def verify_mixed_answer(
        self,
        answer: str,
        sources: list[dict[str, Any]],
        medical_verifier: Any | None = None,
        biomedical_verifier: Any | None = None,
    ) -> Any:
        """Verify cross-domain answer claims routing each atomic claim to its evidence domain verifier.

        Ensures:
        - Medical claims are verified by Clinical verifier (ModernBERT-MedNLI or medical heuristic).
        - Biomedical claims are verified by Biomedical verifier (BioNLI-BiomedBERT or biomedical heuristic).
        - Distinct 3-way Medical and binary BioNLI output schemas are preserved without overwriting one another.
        - Domain citations, incompatible evidence, and unresolved conflicts are strictly preserved.
        """
        from app.verification.verification_engine import VerificationEngine

        engine = VerificationEngine(
            medical_verifier=medical_verifier,
            biomedical_verifier=biomedical_verifier,
        )
        return engine.verify_answer_claims(
            answer=answer,
            domain="mixed",
            sources=sources,
        )

    def get_status(self) -> dict[str, Any]:
        """Return operational status across both domain pipelines and verifiers."""
        from app.verification.biomedical_verifier import load_biomedical_verifier
        from app.verification.medical_verifier import load_medical_verifier

        med_v = load_medical_verifier()
        bio_v = load_biomedical_verifier()
        return {
            "domain": "mixed",
            "medical_pipeline": self.medical.get_status(),
            "biomedical_pipeline": self.biomedical.get_status(),
            "verifiers": {
                "medical": {"backend": med_v.backend, "model_name": med_v.model_name},
                "biomedical": {"backend": bio_v.backend, "model_name": bio_v.model_name},
            },
        }
