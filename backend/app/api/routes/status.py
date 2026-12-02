"""System status and diagnostics route."""

import platform

from fastapi import APIRouter

from app.core.config import get_settings
from app.schemas.response import StatusResponse
from app.services.dataset_service import (
    get_biomedical_sample_questions,
    get_dataset_statistics,
    get_gpu_diagnostics,
    get_rag_status_summary,
    get_sample_documents,
)
from app.services.llm.provider_config import get_provider_runtime_config
from app.services.llm.provider_manager import get_provider_manager

router = APIRouter(tags=["Status"])


@router.get("/status", response_model=StatusResponse, summary="Comprehensive system status")
def get_system_status() -> StatusResponse:
    """Return end-to-end system status for the dashboard diagnostics."""
    settings = get_settings()
    primary_id = settings.LLM_PRIMARY_PROVIDER.strip().lower()
    primary_cfg = get_provider_runtime_config(settings, primary_id)
    llm_gen_summary = get_provider_manager(settings).get_llm_generation_summary()

    return StatusResponse(
        backend_status="healthy",
        primary_provider=primary_id,
        configured_model=primary_cfg.model,
        python_version=platform.python_version(),
        app_name=settings.APP_NAME,
        environment=settings.APP_ENV,
        gpu_info=get_gpu_diagnostics(),
        dataset_statistics=get_dataset_statistics(),
        rag_status=get_rag_status_summary(),
        biomedical_sample_questions=get_biomedical_sample_questions(),
        sample_documents=get_sample_documents(),
        llm_generation=llm_gen_summary,
    )


@router.get("/llm/providers", summary="Sanitized LLM provider configuration and circuit status")
def get_llm_providers_status() -> dict:
    """Return safe, secret-free multi-provider LLM status diagnostics."""
    settings = get_settings()
    return get_provider_manager(settings).get_llm_generation_summary()
