"""Unit tests for /api/v1/chat, /api/v1/models, and /api/v1/status endpoints."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import app
from app.services.domain.domain_classifier import Domain
from app.services.llm.answer_generator import GenerationResult
from app.services.llm.provider_errors import (
    AllProvidersUnavailableError,
    ProviderAuthenticationError,
    ProviderInvalidRequestError,
)
from app.services.llm.provider_manager import ProviderManager
from app.services.llm.provider_registry import ProviderRegistry

client = TestClient(app)


def test_chat_endpoint_medical_success():
    """Verify successful chat inquiry for Medical AI domain."""
    mock_result = GenerationResult(
        query="What are symptoms of hypertension?",
        domain=Domain.MEDICAL,
        answer="Hypertension often presents with headaches, dizziness, and fatigue.",
        model="gemini-2.5-flash",
        duration_seconds=1.15,
        is_verified=False,
        disclaimer="Phase 1 disclaimer",
        pipeline_status="llm_only",
    )

    with patch(
        "app.api.routes.chat.AnswerGenerator.generate_answer",
        return_value=mock_result,
    ):
        response = client.post(
            "/api/v1/chat",
            json={"question": "What are symptoms of hypertension?", "domain": "medical"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["domain"] == "medical"
        assert data["model"] == "gemini-2.5-flash"
        assert "headaches" in data["answer"]
        assert data["evidence_verified"] is False
        assert data["sources"] == []
        assert data["status"] == "success"


def test_chat_endpoint_biomedical_success():
    """Verify successful chat inquiry for Biomedical AI domain."""
    mock_result = GenerationResult(
        query="Explain p53 apoptotic pathway.",
        domain=Domain.BIOMEDICAL,
        answer="p53 upregulates BAX and activates caspases.",
        model="gemini-2.5-flash",
        duration_seconds=0.95,
        is_verified=False,
        disclaimer="Phase 1 disclaimer",
        pipeline_status="llm_only",
    )

    with patch(
        "app.api.routes.chat.AnswerGenerator.generate_answer",
        return_value=mock_result,
    ):
        response = client.post(
            "/api/v1/chat",
            json={"question": "Explain p53 apoptotic pathway.", "domain": "biomedical"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["domain"] == "biomedical"
        assert "p53" in data["answer"]


def test_chat_endpoint_mixed_domain_success():
    """Verify successful chat inquiry for Mixed domain."""
    mock_result = GenerationResult(
        query="Connect diabetes symptoms to GLUT4 transporter mechanics.",
        domain=Domain.MIXED,
        answer="Clinical hyperglycemia arises from impaired GLUT4 translocation.",
        model="gemini-2.5-flash",
        duration_seconds=1.4,
        is_verified=False,
        disclaimer="Phase 1 disclaimer",
        pipeline_status="llm_only",
    )

    with patch(
        "app.api.routes.chat.AnswerGenerator.generate_answer",
        return_value=mock_result,
    ):
        response = client.post(
            "/api/v1/chat",
            json={
                "question": "Connect diabetes symptoms to GLUT4 transporter mechanics.",
                "domain": "mixed",
            },
        )
        assert response.status_code == 200
        assert response.json()["domain"] == "mixed"


def test_chat_endpoint_empty_question():
    """Verify 422 error when question is empty."""
    response = client.post(
        "/api/v1/chat",
        json={"question": "   ", "domain": "medical"},
    )
    assert response.status_code == 422


def test_chat_endpoint_invalid_domain():
    """Verify 422 error when domain is invalid."""
    response = client.post(
        "/api/v1/chat",
        json={"question": "What is hypertension?", "domain": "finance"},
    )
    assert response.status_code == 422


def test_chat_endpoint_all_providers_unavailable_returns_503():
    """Verify 503 Service Unavailable when all external providers are unavailable."""
    with patch(
        "app.api.routes.chat.AnswerGenerator.generate_answer",
        side_effect=AllProvidersUnavailableError("All providers unavailable"),
    ):
        response = client.post(
            "/api/v1/chat",
            json={"question": "What is hypertension?", "domain": "medical"},
        )
        assert response.status_code == 503
        assert "unavailable" in response.json()["detail"].lower()


def test_chat_endpoint_provider_auth_error_returns_502():
    """Verify 502 Bad Gateway when an external provider rejects credentials."""
    with patch(
        "app.api.routes.chat.AnswerGenerator.generate_answer",
        side_effect=ProviderAuthenticationError("Invalid API key", provider="gemini"),
    ):
        response = client.post(
            "/api/v1/chat",
            json={"question": "What is hypertension?", "domain": "medical"},
        )
        assert response.status_code == 502
        assert "credential" in response.json()["detail"].lower()


def test_chat_endpoint_provider_invalid_request_returns_400():
    """Verify 400 Bad Request when provider rejects the payload."""
    with patch(
        "app.api.routes.chat.AnswerGenerator.generate_answer",
        side_effect=ProviderInvalidRequestError("Invalid model parameter", provider="gemini"),
    ):
        response = client.post(
            "/api/v1/chat",
            json={"question": "What is hypertension?", "domain": "medical"},
        )
        assert response.status_code == 400
        assert "rejected" in response.json()["detail"].lower()


def test_models_endpoint_success():
    """Verify /api/v1/models returns configured external provider models without Ollama."""
    settings = Settings(GEMINI_API_KEY="AIzaTestDummyKey123")
    mgr = ProviderManager(settings=settings, registry=ProviderRegistry(settings))
    with (
        patch("app.api.routes.models.get_settings", return_value=settings),
        patch("app.api.routes.models.get_provider_manager", return_value=mgr),
    ):
        response = client.get("/api/v1/models")
        assert response.status_code == 200
        data = response.json()
        assert settings.GEMINI_MODEL in data["models"]
        assert data["count"] >= 1
        assert data["primary_provider"] == settings.LLM_PRIMARY_PROVIDER
        assert len(data["providers"]) == 7
        assert "ollama_reachable" not in data
        assert "ollama" not in {p["provider"] for p in data["providers"]}


def test_status_endpoint_success():
    """Verify /api/v1/status returns comprehensive diagnostic status without Ollama fields."""
    settings = Settings(GEMINI_API_KEY="AIzaTestDummyKey123", LLM_PRIMARY_PROVIDER="gemini")
    mgr = ProviderManager(settings=settings, registry=ProviderRegistry(settings))
    with (
        patch("app.api.routes.status.get_settings", return_value=settings),
        patch("app.api.routes.status.get_provider_manager", return_value=mgr),
    ):
        response = client.get("/api/v1/status")
        assert response.status_code == 200
        data = response.json()
        assert data["backend_status"] == "healthy"
        assert data["primary_provider"] == "gemini"
        assert data["configured_model"] == settings.GEMINI_MODEL
        assert "ollama_connected" not in data
        assert len(data["llm_generation"]["providers"]) == 7
        assert "ollama" not in {p["provider"] for p in data["llm_generation"]["providers"]}
