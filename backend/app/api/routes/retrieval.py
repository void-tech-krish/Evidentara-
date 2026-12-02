"""Evidence Retrieval API routes for Evidentara Phase 3."""

import time
from typing import Any

from fastapi import APIRouter, HTTPException, status

from app.core.logger import app_logger
from app.retrieval.manager import get_pipeline_manager
from app.schemas.common import DomainType
from app.schemas.retrieval import (
    DomainStatusDetail,
    RetrievalStatusResponse,
    RetrievedItem,
    RetrieveRequest,
    RetrieveResponse,
)

router = APIRouter(tags=["Retrieval"])


@router.post(
    "/retrieve",
    response_model=RetrieveResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve ranked domain-specific evidence chunks",
)
def retrieve_evidence(request: RetrieveRequest) -> RetrieveResponse:
    """Execute evidence search using BM25, Dense semantic, or Hybrid retrieval.

    Maintains strict physical and domain isolation between Medical and Biomedical corpora.
    Mixed domain inquiries query both pipelines independently and interleave domain-labeled results.
    """
    clean_query = request.query.strip()
    if not clean_query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query cannot be empty or whitespace.",
        )

    start_time = time.perf_counter()
    manager = get_pipeline_manager()
    domain_val = request.domain.value if hasattr(request.domain, "value") else str(request.domain).lower()
    method_val = request.method.lower().strip()

    app_logger.info(
        "Executing retrieval: query='{query}' | domain='{domain}' | method='{method}' | top_k={k}",
        query=clean_query[:80],
        domain=domain_val,
        method=method_val,
        k=request.top_k,
    )

    try:
        raw_items: list[dict[str, Any]] = []

        if domain_val == DomainType.MEDICAL:
            pipeline = manager.get_medical_pipeline()
            if not pipeline.is_index_built():
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Medical retrieval indexes are not built. Please run scripts/build_retrieval_indexes.py --domain medical.",
                )
            raw_items = pipeline.retrieve(query=clean_query, method=method_val, top_k=request.top_k)

        elif domain_val == DomainType.BIOMEDICAL:
            pipeline = manager.get_biomedical_pipeline()
            if not pipeline.is_index_built():
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Biomedical retrieval indexes are not built. Please run scripts/build_retrieval_indexes.py --domain biomedical.",
                )
            raw_items = pipeline.retrieve(query=clean_query, method=method_val, top_k=request.top_k)

        elif domain_val == DomainType.MIXED:
            mixed_pipe = manager.get_mixed_pipeline()
            med_built = mixed_pipe.medical.is_index_built()
            bio_built = mixed_pipe.biomedical.is_index_built()
            if not (med_built and bio_built):
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Indexes for both medical and biomedical domains must be built for mixed retrieval.",
                )
            mixed_output = mixed_pipe.retrieve(query=clean_query, method=method_val, top_k=request.top_k)
            raw_items = mixed_output.get("interleaved_results", [])

        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported domain '{request.domain}'. Supported domains: medical, biomedical, mixed.",
            )

        duration = round(time.perf_counter() - start_time, 4)

        results: list[RetrievedItem] = []
        for idx, item in enumerate(raw_items):
            results.append(
                RetrievedItem(
                    chunk_id=item.get("chunk_id", f"unknown_chunk_{idx}"),
                    document_id=item.get("document_id", "unknown_doc"),
                    domain=item.get("domain", domain_val),
                    rank=item.get("rank", idx + 1),
                    score=float(item.get("score", 0.0)),
                    title=item.get("title", ""),
                    snippet=item.get("snippet", item.get("text", "")),
                    source_name=item.get("source_name", ""),
                    source_url=item.get("source_url", ""),
                    pmid=item.get("pmid"),
                    method=method_val,
                    bm25_score=item.get("bm25_score"),
                    dense_score=item.get("dense_score"),
                    interleaved_rank=item.get("interleaved_rank"),
                )
            )

        return RetrieveResponse(
            query=clean_query,
            domain=domain_val,
            method=method_val,
            results=results,
            total_results=len(results),
            duration_seconds=duration,
            index_status="ready",
            status="success",
            notice="Evidence Retrieval Only: RAG answer generation is scheduled for Phase 4.",
        )

    except HTTPException:
        raise
    except Exception as e:
        app_logger.error("Error executing evidence retrieval: {err}", err=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Evidence retrieval failed: {e!s}",
        ) from e


@router.get(
    "/retrieval/status",
    response_model=RetrievalStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Diagnostic status of medical and biomedical retrieval indexes",
)
def retrieval_status() -> RetrievalStatusResponse:
    """Check index existence, document and chunk counts, models, and freshness."""
    manager = get_pipeline_manager()
    status_dict = manager.get_status()

    med_info = status_dict.get("medical", {})
    bio_info = status_dict.get("biomedical", {})

    med_status = DomainStatusDetail(
        domain="medical",
        is_built=med_info.get("is_built", False),
        is_loaded=med_info.get("is_loaded", False),
        chunk_count=med_info.get("chunk_count", 0),
        document_count=med_info.get("document_count", 0),
        embedding_model=med_info.get("embedding_model", ""),
        index_date=med_info.get("index_date", ""),
        manifest_valid=med_info.get("manifest_valid", False),
        index_path=med_info.get("index_path", ""),
    )

    bio_status = DomainStatusDetail(
        domain="biomedical",
        is_built=bio_info.get("is_built", False),
        is_loaded=bio_info.get("is_loaded", False),
        chunk_count=bio_info.get("chunk_count", 0),
        document_count=bio_info.get("document_count", 0),
        embedding_model=bio_info.get("embedding_model", ""),
        index_date=bio_info.get("index_date", ""),
        manifest_valid=bio_info.get("manifest_valid", False),
        index_path=bio_info.get("index_path", ""),
    )

    return RetrievalStatusResponse(
        status="success",
        active_device="cpu",
        medical=med_status,
        biomedical=bio_status,
    )
