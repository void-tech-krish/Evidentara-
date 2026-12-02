"""Convenience script to run the Evidentara FastAPI backend server."""

import sys
from pathlib import Path

# Add backend directory to path
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

import uvicorn

from app.core.config import get_settings

if __name__ == "__main__":
    settings = get_settings()
    print(f"Starting Evidentara Backend on {settings.BACKEND_HOST}:{settings.BACKEND_PORT}...")
    uvicorn.run(
        "app.main:app",
        host=settings.BACKEND_HOST,
        port=settings.BACKEND_PORT,
        reload=True,
    )
