"""Claim-Level Evidence Verification API routes for Evidentara Phase 5, 5.1, and 5.2E."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, HTTPException, status

from app.core.config import get_settings
from app.core.logger import app_logger
from app.verification.biomedical_verifier import load_biomedical_verifier
from app.verification.medical_verifier import load_medical_verifier
from app.verification.models.biomedical_nli_model import get_biomedical_nli_model
from app.verification.models.medical_nli_model import get_medical_nli_model
from app.verification.schemas import VerificationRequest, VerificationResponse
from app.verification.verification_engine import VerificationEngine

router = APIRouter(tags=["Verification"])


def _get_active_engine() -> VerificationEngine:
    """Build VerificationEngine reflecting current singleton verifiers and settings."""
    return VerificationEngine(
        medical_verifier=load_medical_verifier(),
        biomedical_verifier=load_biomedical_verifier(),
    )


@router.post(
    "/verify",
    response_model=VerificationResponse,
    status_code=status.HTTP_200_OK,
    summary="Verify atomic factual claims against cited evidence",
)
def verify_claims_endpoint(request: VerificationRequest) -> VerificationResponse:
    """Execute claim-level Natural Language Inference verification.

    1. Decomposes answer into atomic factual claims.
    2. Maps each claim to its cited retrieved evidence passages.
    3. Runs domain-isolated NLI models (Clinical ModernBERT vs BioNLI-BiomedBERT).
    4. Applies strict decision policy preserving native BioNLI binary vs 3-way medical semantics.
    5. Ensures uncalibrated BioNLI results never certify evidence_verified=true.
    """
    clean_answer = request.answer.strip()
    if not clean_answer:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Answer text must not be empty or whitespace.",
        )

    t0 = time.perf_counter()
    app_logger.info(
        "Received verification request | Domain: {domain} | Sources: {n}",
        domain=request.domain,
        n=len(request.sources),
    )

    try:
        settings = get_settings()
        engine = _get_active_engine()
        response = engine.verify_answer_claims(
            answer=clean_answer,
            domain=request.domain,
            sources=request.sources,
            require_calibration=settings.MEDICAL_NLI_REQUIRE_CALIBRATION,
        )
        response.duration_seconds = round(time.perf_counter() - t0, 4)
        return response
    except Exception as exc:
        app_logger.exception("Error executing claim verification")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Verification failed: {exc}",
        ) from exc


@router.get(
    "/verification/models",
    status_code=status.HTTP_200_OK,
    summary="Get status and metadata of active verification models",
)
def get_verification_models_status() -> dict[str, Any]:
    """Return runtime metadata and loading state for Medical and Biomedical NLI verifiers."""
    settings = get_settings()
    med_model = get_medical_nli_model()
    med_status = med_model.get_model_status()
    med_verifier = load_medical_verifier()

    bio_model = get_biomedical_nli_model()
    bio_status = bio_model.get_model_status()
    bio_verifier = load_biomedical_verifier()

    med_status["active_backend"] = med_verifier.backend
    bio_status["active_backend"] = bio_verifier.backend
    bio_status["enabled"] = bio_verifier.backend == "bionli_biomedbert"

    return {
        "active_backend": med_verifier.backend,
        "active_backends": {
            "medical": med_verifier.backend,
            "biomedical": bio_verifier.backend,
        },
        "device": med_verifier.device,
        "devices": {
            "medical": med_verifier.device,
            "biomedical": bio_verifier.device,
        },
        "calibration_required": settings.MEDICAL_NLI_REQUIRE_CALIBRATION,
        "calibration_status": "not_calibrated",
        "models": {
            "medical": med_status,
            "medical_heuristic": {
                "model_id": "Evidentara-Clinical-NLI-Baseline",
                "backend": "heuristic",
                "active": med_verifier.backend == "heuristic",
                "is_loaded": True,
                "is_calibrated": False,
                "calibration_status": "not_calibrated",
            },
            "biomedical": bio_status,
            "biomedical_heuristic": {
                "model_id": "Evidentara-BioMechanistic-Verifier",
                "backend": "heuristic",
                "active": bio_verifier.backend == "heuristic",
                "is_loaded": True,
                "is_calibrated": False,
                "calibration_status": "not_calibrated",
            },
        },
    }


@router.post(
    "/verification/models/medical/load",
    status_code=status.HTTP_200_OK,
    summary="Explicitly load the Medical ModernBERT NLI model into memory",
)
def load_medical_nli_endpoint() -> dict[str, Any]:
    """Load pretrained ModernBERT MedNLI model and tokenizer into memory."""
    try:
        med_model = get_medical_nli_model()
        med_model.load_model()
        return {
            "status": "success",
            "message": "Medical NLI model loaded successfully.",
            "details": med_model.get_model_status(),
        }
    except Exception as exc:
        app_logger.exception("Failed to load Medical NLI model via API")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load Medical NLI model: {exc}",
        ) from exc


@router.post(
    "/verification/models/medical/unload",
    status_code=status.HTTP_200_OK,
    summary="Unload the Medical ModernBERT NLI model from memory",
)
def unload_medical_nli_endpoint() -> dict[str, Any]:
    """Unload Medical NLI model from memory to reclaim system RAM/VRAM."""
    med_model = get_medical_nli_model()
    med_model.unload_model()
    return {
        "status": "success",
        "message": "Medical NLI model unloaded successfully.",
        "details": med_model.get_model_status(),
    }


@router.post(
    "/verification/models/biomedical/load",
    status_code=status.HTTP_200_OK,
    summary="Explicitly load the trained BioNLI-BiomedBERT model into memory",
)
def load_biomedical_nli_endpoint() -> dict[str, Any]:
    """Load trained BioNLI-BiomedBERT model and tokenizer into memory after SHA-256 verification."""
    try:
        bio_model = get_biomedical_nli_model()
        bio_model.load_model()
        return {
            "status": "success",
            "message": "Biomedical BioNLI-BiomedBERT model loaded successfully.",
            "details": bio_model.get_model_status(),
        }
    except Exception as exc:
        app_logger.exception("Failed to load Biomedical BioNLI model via API")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load Biomedical BioNLI model: {exc}",
        ) from exc


@router.post(
    "/verification/models/biomedical/unload",
    status_code=status.HTTP_200_OK,
    summary="Unload the Biomedical BioNLI-BiomedBERT model from memory",
)
def unload_biomedical_nli_endpoint() -> dict[str, Any]:
    """Unload BioNLI-BiomedBERT model from memory to reclaim system RAM."""
    bio_model = get_biomedical_nli_model()
    bio_model.unload_model()
    return {
        "status": "success",
        "message": "Biomedical BioNLI-BiomedBERT model unloaded successfully.",
        "details": bio_model.get_model_status(),
    }
