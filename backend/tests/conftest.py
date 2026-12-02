"""Pytest configuration and environment initialization for Evidentara."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure backend directory is in sys.path
backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

# Pre-load faiss cleanly at session startup to initialize OpenMP DLL runtime on Windows
try:
    import faiss  # noqa: F401
except Exception:
    pass
