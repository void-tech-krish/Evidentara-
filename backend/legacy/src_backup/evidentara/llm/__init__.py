"""LLM package for Evidentara."""

from src.evidentara.llm.answer_generator import (
    BIOMEDICAL_SYSTEM_PROMPT,
    MEDICAL_SYSTEM_PROMPT,
    PHASE_1_DISCLAIMER,
    AnswerGenerator,
    GenerationResult,
)
from src.evidentara.llm.ollama_client import (
    OllamaClient,
    OllamaClientError,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaResponseError,
    OllamaTimeoutError,
)

__all__ = [
    "OllamaClient",
    "OllamaClientError",
    "OllamaConnectionError",
    "OllamaModelNotFoundError",
    "OllamaResponseError",
    "OllamaTimeoutError",
    "AnswerGenerator",
    "GenerationResult",
    "MEDICAL_SYSTEM_PROMPT",
    "BIOMEDICAL_SYSTEM_PROMPT",
    "PHASE_1_DISCLAIMER",
]
