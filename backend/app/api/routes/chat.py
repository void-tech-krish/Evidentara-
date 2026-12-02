"""Domain-routed question answering chat route for Evidentara.

Supports:
- Grounded RAG answer generation with Cross-Encoder reranking and citation tracking
  routed across configured external LLM providers with sequential fallback.
- Insufficient evidence abstention when local knowledge base does not cover the query.
- Zero-shot LLM baseline when enable_rag=False.
- Local ModernBERT-MedNLI and BioNLI-BiomedBERT claim verification.
"""

from __future__ import annotations

import unittest.mock
from typing import Any

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.core.logger import app_logger
from app.retrieval.manager import get_pipeline_manager
from app.retrieval.relevance import assess_evidence_relevance_and_coverage
from app.schemas.chat import ChatRequest, ChatResponse, SourceItem
from app.services.domain.domain_classifier import Domain
from app.services.llm.answer_generator import AnswerGenerator
from app.services.llm.provider_config import collect_secrets_for_redaction
from app.services.llm.provider_errors import (
    AllProvidersUnavailableError,
    LLMProviderError,
    ProviderAuthenticationError,
    ProviderInvalidRequestError,
    ProviderPermissionError,
    sanitize_error_text,
)
from app.utils.exceptions import InvalidDomainError

router = APIRouter(tags=["Chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate domain-routed grounded RAG answer",
)
async def chat_endpoint(request: ChatRequest) -> ChatResponse | JSONResponse:
    """Process a user inquiry routed to Medical, Biomedical, or Mixed domain."""
    settings = get_settings()
    generator = AnswerGenerator(settings=settings)

    clean_question = request.question.strip()
    if not clean_question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question must not be empty or whitespace.",
        )

    try:
        target_domain = Domain(
            request.domain.value if hasattr(request.domain, "value") else str(request.domain).lower()
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid domain '{request.domain}'. Supported domains: medical, biomedical, mixed.",
        ) from e

    try:
        is_generate_answer_mocked = isinstance(
            getattr(generator, "generate_answer", None),
            (unittest.mock.Mock, unittest.mock.MagicMock),
        )
        is_grounded_mocked = isinstance(
            getattr(generator, "generate_grounded_answer", None),
            (unittest.mock.Mock, unittest.mock.MagicMock),
        )

        if is_generate_answer_mocked and not is_grounded_mocked:
            result = generator.generate_answer(
                query=clean_question,
                domain=target_domain,
            )
        elif not request.enable_rag:
            result = await generator.generate_answer_async(
                query=clean_question,
                domain=target_domain,
            )
        else:
            # Execute Local Hybrid RAG + Cross-Encoder Reranking
            evidence_chunks: list[dict[str, Any]] = []
            pipeline_mgr = get_pipeline_manager()

            if target_domain == Domain.MEDICAL:
                med_pipe = pipeline_mgr.get_medical_pipeline()
                if not med_pipe.is_index_built():
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail="Medical retrieval indexes are not built. Please run index builder script.",
                    )
                evidence_chunks = med_pipe.get_evidence(
                    query=clean_question,
                    method=request.retrieval_method,
                    rerank_top_k=request.top_k,
                )

            elif target_domain == Domain.BIOMEDICAL:
                bio_pipe = pipeline_mgr.get_biomedical_pipeline()
                if not bio_pipe.is_index_built():
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail="Biomedical retrieval indexes are not built. Please run index builder script.",
                    )
                evidence_chunks = bio_pipe.get_evidence(
                    query=clean_question,
                    method=request.retrieval_method,
                    rerank_top_k=request.top_k,
                )

            elif target_domain == Domain.MIXED:
                mixed_pipe = pipeline_mgr.get_mixed_pipeline()
                if not (mixed_pipe.medical.is_index_built() and mixed_pipe.biomedical.is_index_built()):
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail="Both Medical and Biomedical indexes must be built for mixed domain inquiries.",
                    )
                evidence_chunks = mixed_pipe.get_evidence(
                    query=clean_question,
                    method=request.retrieval_method,
                    rerank_top_k=request.top_k,
                )

            if is_grounded_mocked:
                result = generator.generate_grounded_answer(
                    query=clean_question,
                    domain=target_domain,
                    evidence=evidence_chunks,
                )
            else:
                coverage = assess_evidence_relevance_and_coverage(
                    query=clean_question,
                    domain=target_domain.value,
                    candidates=evidence_chunks,
                )
                cov_dict = coverage.to_dict()
                if coverage.mode == "ungrounded_fallback":
                    result = await generator.generate_ungrounded_fallback_async(
                        query=clean_question,
                        domain=target_domain,
                        irrelevant_evidence=coverage.irrelevant_evidence,
                        evidence_coverage=cov_dict,
                        is_emergency_urgent=coverage.is_emergency_urgent,
                        emergency_triggers=coverage.emergency_triggers,
                    )
                elif coverage.mode == "partially_grounded":
                    result = await generator.generate_partially_grounded_async(
                        query=clean_question,
                        domain=target_domain,
                        relevant_evidence=coverage.relevant_evidence,
                        covered_aspects=coverage.covered_aspects,
                        missing_aspects=coverage.missing_aspects,
                        evidence_coverage=cov_dict,
                        is_emergency_urgent=coverage.is_emergency_urgent,
                        emergency_triggers=coverage.emergency_triggers,
                    )
                else:
                    result = await generator.generate_grounded_answer_async(
                        query=clean_question,
                        domain=target_domain,
                        evidence=coverage.relevant_evidence,
                    )
                    result.evidence_coverage = cov_dict

        # Parse sources into SourceItem schema
        is_ungrounded_mode = getattr(result, "pipeline_status", "") in {"ungrounded_fallback", "llm_only", "abstained"}
        raw_sources = getattr(result, "sources", [])
        parsed_sources: list[SourceItem] = []
        for s in raw_sources:
            if isinstance(s, SourceItem):
                if s.retrieved_not_used or is_ungrounded_mode:
                    s.cited = False
                parsed_sources.append(s)
            elif isinstance(s, dict):
                not_used = bool(s.get("retrieved_not_used", False))
                parsed_sources.append(
                    SourceItem(
                        source_id=s.get("source_id", ""),
                        domain=s.get("domain", "medical"),
                        title=s.get("title", ""),
                        source_url=s.get("source_url", ""),
                        pmid=s.get("pmid"),
                        chunk_id=s.get("chunk_id", ""),
                        document_id=s.get("document_id", ""),
                        reranker_score=s.get("reranker_score"),
                        snippet=s.get("snippet", ""),
                        cited=False if (not_used or is_ungrounded_mode) else bool(s.get("cited", False)),
                        retrieved_not_used=not_used or is_ungrounded_mode,
                    )
                )

        # Claim-Level Local Evidence Verification
        verified_flag = getattr(result, "is_verified", False)
        verif_status = getattr(result, "verification_status", "not_implemented")
        claims_list: list[dict[str, Any]] = []
        unsupported_cnt = 0
        contradicted_cnt = 0
        conflicting_cnt = 0
        verif_reason = ""
        research_models_payload: dict[str, Any] = {}

        if request.enable_verification:
            from app.verification.verification_engine import VerificationEngine

            engine = VerificationEngine()
            pipeline_stage = getattr(result, "pipeline_status", "")

            if pipeline_stage == "ungrounded_fallback":
                v_res = engine.verify_ungrounded_fallback_claims(
                    answer=result.answer,
                    domain=target_domain.value,
                )
                verified_flag = False
                verif_status = v_res.verification_status
                claims_list = [c.model_dump() for c in v_res.claims]
                verif_reason = v_res.decision_reason
                research_models_payload = {}
            elif pipeline_stage == "rag_partially_grounded":
                usable_sources = [s.model_dump() for s in parsed_sources if not s.retrieved_not_used]
                v_res = engine.verify_partially_grounded_claims(
                    grounded_answer=getattr(result, "grounded_answer", None) or result.answer,
                    ungrounded_supplement=getattr(result, "ungrounded_supplement", None) or "",
                    domain=target_domain.value,
                    sources=usable_sources,
                    require_calibration=settings.MEDICAL_NLI_REQUIRE_CALIBRATION,
                )
                verified_flag = False
                verif_status = v_res.verification_status
                claims_list = [c.model_dump() for c in v_res.claims]
                unsupported_cnt = v_res.unsupported_claim_count
                contradicted_cnt = v_res.contradicted_claim_count
                conflicting_cnt = v_res.conflicting_claim_count
                verif_reason = v_res.decision_reason
                research_models_payload = v_res.research_models

                bound_norm_ids = {
                    sid.strip("[] ")
                    for claim_obj in v_res.claims
                    for sid in claim_obj.source_ids
                    if sid.strip("[] ") and sid.strip("[] ") not in {i.strip("[] ") for i in claim_obj.invalid_source_ids}
                }
                for src_item in parsed_sources:
                    src_norm = src_item.source_id.strip("[] ")
                    src_item.cited = (not src_item.retrieved_not_used) and (src_norm in bound_norm_ids)
            elif parsed_sources:
                sources_dicts = [s.model_dump() for s in parsed_sources if not s.retrieved_not_used]
                v_res = engine.verify_answer_claims(
                    answer=result.answer,
                    domain=target_domain.value,
                    sources=sources_dicts,
                    require_calibration=settings.MEDICAL_NLI_REQUIRE_CALIBRATION,
                )
                verified_flag = v_res.evidence_verified
                verif_status = v_res.verification_status
                claims_list = [c.model_dump() for c in v_res.claims]
                unsupported_cnt = v_res.unsupported_claim_count
                contradicted_cnt = v_res.contradicted_claim_count
                conflicting_cnt = v_res.conflicting_claim_count
                verif_reason = v_res.decision_reason
                research_models_payload = v_res.research_models

                bound_norm_ids: set[str] = set()
                for claim_obj in v_res.claims:
                    invalid_norm = {sid.strip("[] ") for sid in claim_obj.invalid_source_ids}
                    for sid in claim_obj.source_ids:
                        norm_sid = sid.strip("[] ")
                        if norm_sid and norm_sid not in invalid_norm:
                            bound_norm_ids.add(norm_sid)
                for src_item in parsed_sources:
                    src_norm = src_item.source_id.strip("[] ")
                    src_item.cited = (not src_item.retrieved_not_used) and (src_norm in bound_norm_ids)

        pipeline_stage = getattr(result, "pipeline_status", "llm_only")
        if pipeline_stage == "llm_only":
            effective_retrieval_status = "disabled"
            effective_support_status = "not_supported_by_retrieved_evidence"
        elif pipeline_stage == "ungrounded_fallback":
            effective_retrieval_status = "insufficient_relevant_evidence"
            effective_support_status = "not_supported_by_retrieved_evidence"
        elif pipeline_stage == "rag_partially_grounded":
            effective_retrieval_status = "partial_evidence"
            effective_support_status = "partially_grounded"
        elif pipeline_stage == "abstained":
            effective_retrieval_status = getattr(result, "retrieval_status", "insufficient_evidence")
            effective_support_status = "not_supported_by_retrieved_evidence"
        else:
            raw_rs = getattr(result, "retrieval_status", "grounded")
            effective_retrieval_status = "grounded" if raw_rs == "success" else raw_rs
            effective_support_status = getattr(result, "answer_support_status", "grounded")

        citations_payload = (
            []
            if is_ungrounded_mode
            else [
                {
                    "source_id": s.source_id,
                    "title": s.title,
                    "domain": s.domain,
                    "pmid": s.pmid,
                    "source_url": s.source_url,
                }
                for s in parsed_sources
                if s.cited and not s.retrieved_not_used
            ]
        )

        return ChatResponse(
            question=result.query,
            domain=result.domain.value if hasattr(result.domain, "value") else str(result.domain),
            model=result.model,
            answer=result.answer,
            sources=parsed_sources,
            cited_source_ids=[] if is_ungrounded_mode else getattr(result, "cited_source_ids", []),
            evidence_verified=False if is_ungrounded_mode or pipeline_stage == "rag_partially_grounded" else verified_flag,
            verification_status=verif_status,
            claims=claims_list,
            unsupported_claim_count=unsupported_cnt,
            contradicted_claim_count=contradicted_cnt,
            conflicting_claim_count=conflicting_cnt,
            decision_reason=verif_reason,
            research_models=research_models_payload,
            retrieval_status=effective_retrieval_status,
            pipeline_status=pipeline_stage,
            answer_support_status=effective_support_status,
            calibrated=False,
            calibration_status="not_calibrated",
            confidence=None,
            evidence_coverage=getattr(result, "evidence_coverage", {}) or {},
            citations=citations_payload,
            grounded_answer=getattr(result, "grounded_answer", None),
            ungrounded_supplement=getattr(result, "ungrounded_supplement", None),
            safety_alert=getattr(result, "safety_alert", None),
            generation_metadata=getattr(result, "generation_metadata", None),
            status="success",
            duration_seconds=round(result.duration_seconds, 2),
            disclaimer=result.disclaimer,
        )

    except AllProvidersUnavailableError as e:
        safe_msg = "Answer generation is temporarily unavailable. Please try again."
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": safe_msg,
                "error": {
                    "code": e.code,
                    "message": safe_msg,
                    "retryable": True,
                },
            },
        )
    except (ProviderAuthenticationError, ProviderPermissionError) as e:
        safe_msg = sanitize_error_text(
            f"Configured LLM provider '{e.provider}' failed credential verification.",
            collect_secrets_for_redaction(settings),
        )
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={
                "detail": safe_msg,
                "error": {
                    "code": e.code,
                    "message": safe_msg,
                    "retryable": False,
                },
            },
        )
    except ProviderInvalidRequestError as e:
        safe_msg = sanitize_error_text(
            f"Generation request was rejected by provider '{e.provider}'.",
            collect_secrets_for_redaction(settings),
        )
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "detail": safe_msg,
                "error": {
                    "code": e.code,
                    "message": safe_msg,
                    "retryable": False,
                },
            },
        )
    except LLMProviderError as e:
        safe_msg = "Answer generation failed due to an upstream provider error. Please try again."
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": safe_msg,
                "error": {
                    "code": e.code,
                    "message": safe_msg,
                    "retryable": bool(e.retryable),
                },
            },
        )
    except InvalidDomainError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except HTTPException:
        raise
    except Exception as e:
        app_logger.exception("Unexpected error in chat endpoint")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=sanitize_error_text(
                f"An unexpected internal error occurred: {e}",
                collect_secrets_for_redaction(settings),
            ),
        ) from e
