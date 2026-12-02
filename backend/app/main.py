"""FastAPI application entry point for Evidentara.

Configures CORS, middleware, routers with prefix /api/v1, and lifecycle events.
"""

import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

# Ensure backend directory is in sys.path for standalone or root-level imports
BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
for p in [str(BACKEND_DIR), str(REPO_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import api_v1_router
from app.core.config import get_settings
from app.core.logger import app_logger
from app.services.llm.provider_manager import get_provider_manager


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan context for startup and shutdown management."""
    settings = get_settings()
    mgr = get_provider_manager(settings)
    summary = mgr.get_llm_generation_summary()
    app_logger.info(
        "Starting Evidentara FastAPI Backend | Host: {host}:{port} | Primary Provider: {prim} | Configured Providers: {cnt}",
        host=settings.BACKEND_HOST,
        port=settings.BACKEND_PORT,
        prim=summary["primary_provider"],
        cnt=len(summary["configured_providers"]),
    )

    yield

    await mgr.registry.aclose()
    app_logger.info("Shutting down Evidentara FastAPI Backend.")


settings = get_settings()

app = FastAPI(
    title=f"{settings.APP_NAME} API",
    description=(
        "A Domain-Routed Retrieval-Augmented Generation Framework with Domain-Specific "
        "Evidence Verification for Reliable Medical and Biomedical Question Answering "
        "Using External Multi-Provider LLMs and Local NLI Verification."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Configure CORS using environment-driven origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register v1 router
app.include_router(api_v1_router)


@app.get("/", tags=["Root"])
def root_redirect():
    """Root endpoint with basic service info and link to docs."""
    return {
        "app": settings.APP_NAME,
        "title": "Medical & Biomedical AI Research Assistant",
        "version": "0.1.0",
        "docs": "/docs",
        "api_v1": "/api/v1/health",
    }
