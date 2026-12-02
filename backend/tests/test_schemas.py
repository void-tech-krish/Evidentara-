"""Unit tests for Pydantic request and response schemas."""

import pytest
from pydantic import ValidationError

from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.common import DomainType
from app.schemas.response import HealthResponse, ModelsResponse, StatusResponse


def test_chat_request_valid():
    """Verify valid ChatRequest instantiation."""
    req = ChatRequest(question="What causes myocardial infarction?", domain=DomainType.MEDICAL)
    assert req.question == "What causes myocardial infarction?"
    assert req.domain == DomainType.MEDICAL


def test_chat_request_empty_question_fails():
    """Verify empty or blank question raises ValidationError."""
    with pytest.raises(ValidationError):
        ChatRequest(question="   ", domain=DomainType.MEDICAL)

    with pytest.raises(ValidationError):
        ChatRequest(question="", domain=DomainType.BIOMEDICAL)


def test_chat_request_invalid_domain_fails():
    """Verify invalid domain string raises ValidationError."""
    with pytest.raises(ValidationError):
        ChatRequest(question="Valid question", domain="astronomy")  # type: ignore


def test_chat_response_schema():
    """Verify ChatResponse fields and default values."""
    res = ChatResponse(
        question="What is DNA?",
        domain="biomedical",
        model="gemini-2.5-flash",
        answer="DNA is deoxyribonucleic acid.",
        duration_seconds=1.2,
    )
    assert res.question == "What is DNA?"
    assert res.domain == "biomedical"
    assert res.evidence_verified is False
    assert res.sources == []
    assert res.pipeline_status == "llm_only"
    assert res.status == "success"


def test_health_response_schema():
    """Verify HealthResponse defaults."""
    res = HealthResponse()
    assert res.status == "healthy"
    assert res.app_name == "Evidentara"


def test_models_response_schema():
    """Verify ModelsResponse defaults and external provider metadata."""
    res = ModelsResponse(
        models=["gemini-2.5-flash"],
        count=1,
        primary_provider="gemini",
        providers=[{"provider": "gemini", "model": "gemini-2.5-flash", "configured": True}],
    )
    assert res.models == ["gemini-2.5-flash"]
    assert res.count == 1
    assert res.primary_provider == "gemini"
    assert not hasattr(res, "ollama_reachable")


def test_status_response_schema():
    """Verify StatusResponse schema."""
    res = StatusResponse(
        backend_status="healthy",
        primary_provider="gemini",
        configured_model="gemini-2.5-flash",
    )
    assert res.backend_status == "healthy"
    assert res.primary_provider == "gemini"
    assert res.configured_model == "gemini-2.5-flash"
    assert not hasattr(res, "ollama_connected")
