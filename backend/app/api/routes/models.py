"""External LLM model inventory route."""

from fastapi import APIRouter

from app.core.config import get_settings
from app.schemas.response import ModelsResponse
from app.services.llm.provider_manager import get_provider_manager

router = APIRouter(tags=["Models"])


@router.get("/models", response_model=ModelsResponse, summary="List configured external LLM provider models")
def get_models() -> ModelsResponse:
    """Retrieve sanitized list of configured external provider models (never returns secrets)."""
    settings = get_settings()
    mgr = get_provider_manager(settings)
    summary = mgr.get_llm_generation_summary()
    providers = summary.get("providers", [])
    models = [p["model"] for p in providers if p.get("enabled") and p.get("configured") and p.get("model")]
    return ModelsResponse(
        models=models,
        count=len(models),
        primary_provider=summary.get("primary_provider", "gemini"),
        providers=providers,
    )
