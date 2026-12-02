"""API router registration for Evidentara."""

from fastapi import APIRouter

from app.api.routes.chat import router as chat_router
from app.api.routes.health import router as health_router
from app.api.routes.models import router as models_router
from app.api.routes.retrieval import router as retrieval_router
from app.api.routes.status import router as status_router
from app.api.routes.verification import router as verification_router

api_v1_router = APIRouter(prefix="/api/v1")

api_v1_router.include_router(health_router)
api_v1_router.include_router(models_router)
api_v1_router.include_router(status_router)
api_v1_router.include_router(chat_router)
api_v1_router.include_router(retrieval_router)
api_v1_router.include_router(verification_router)
