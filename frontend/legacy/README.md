# Frontend Legacy Notes

## Migration to React + TypeScript

The original Evidentara user interface was developed as a Python Streamlit application (`app.py`).

As part of the professional full-stack restructuring:
1. The monolithic Streamlit prototype was superseded by a React 18 + TypeScript + Vite + Tailwind CSS frontend.
2. The Streamlit Python source code has been archived safely at `backend/legacy/streamlit_app.py`.
3. The frontend now communicates exclusively via typed Axios requests to the FastAPI backend REST API (`/api/v1`).
