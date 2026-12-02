"""Tests for ProviderManager fallback, Retry-After, circuit breakers, deadlines, and local RAG/NLI preservation."""

from __future__ import annotations

import time
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import app
from app.services.llm.circuit_breaker import CircuitState, InMemoryCircuitBreakerStore
from app.services.llm.context_budget import prepare_budgeted_evidence
from app.services.llm.provider_errors import (
    AllProvidersUnavailableError,
    ProviderAuthenticationError,
)
from app.services.llm.provider_manager import ProviderManager
from app.services.llm.provider_registry import ProviderRegistry
from app.services.llm.providers.base import StandardGenerationRequest
from app.services.llm.rate_limiter import ProviderRateLimiter
from app.verification.medical_verifier import MedicalVerifier

client = TestClient(app)


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "LLM_PRIMARY_PROVIDER": "gemini",
        "LLM_FALLBACK_ENABLED": True,
        "LLM_FALLBACK_ORDER": "groq,openrouter,zai,cohere,cloudflare,nvidia",
        "LLM_MAX_RETRIES_PER_PROVIDER": 1,
        "LLM_MAX_TOTAL_ATTEMPTS": 8,
        "LLM_TOTAL_DEADLINE_SECONDS": 30.0,
        "LLM_CIRCUIT_BREAKER_FAILURE_THRESHOLD": 2,
        "LLM_CIRCUIT_BREAKER_COOLDOWN_SECONDS": 60.0,
        "GEMINI_API_KEY": "AIzaTestGemini",
        "GROQ_API_KEY": "gsk_TestGroq",
        "OPENROUTER_API_KEY": "sk-or-TestOpenRouter",
        "ZAI_API_KEY": "zai_TestKey",
        "COHERE_API_KEY": "coh_TestKey",
        "CLOUDFLARE_ACCOUNT_ID": "cf_acct_test",
        "CLOUDFLARE_API_TOKEN": "cf_tok_test",
        "NVIDIA_NIM_API_KEY": "nvapi-TestNvidia",
    }
    base.update(overrides)
    return Settings(**base)


def _req() -> StandardGenerationRequest:
    return StandardGenerationRequest(
        question="What causes AIDS?",
        domain="medical",
        system_prompt="Cite [S1].",
        user_prompt="[S1] AIDS is caused by HIV.",
        evidence_ids=["[S1]"],
        request_id="mgr-req-1",
    )


def _ok_resp(pid: str, text: str = "AIDS is caused by HIV [S1].") -> httpx.Response:
    if pid == "gemini":
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})
    if pid == "cohere":
        return httpx.Response(200, json={"message": {"content": [{"type": "text", "text": text}]}})
    if pid == "cloudflare":
        return httpx.Response(200, json={"success": True, "result": {"response": text}})
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


@pytest.mark.anyio
async def test_primary_gemini_success_no_fallback_called() -> None:
    """1. Primary succeeds on first call without invoking fallback providers."""
    calls: list[str] = []

    def make_client(pid: str) -> httpx.AsyncClient:
        def h(req: httpx.Request) -> httpx.Response:
            calls.append(pid)
            return _ok_resp(pid)

        return httpx.AsyncClient(transport=httpx.MockTransport(h))

    settings = _settings()
    clients = {pid: make_client(pid) for pid in ("gemini", "groq", "openrouter")}
    mgr = ProviderManager(settings=settings, registry=ProviderRegistry(settings, http_clients=clients))

    resp, meta = await mgr.generate(_req())
    assert calls == ["gemini"]
    assert resp.provider == "gemini"
    assert resp.fallback_used is False
    assert resp.attempt_count == 1
    assert meta.fallback_used is False
    assert meta.fallback_sequence == ["gemini"]


@pytest.mark.anyio
async def test_gemini_429_then_groq_fallback_and_retry_after_budget() -> None:
    """2 & 14. Gemini 429 with large Retry-After exceeds retry budget -> immediate cooldown & Groq fallback."""
    calls: list[str] = []

    def gem_h(req: httpx.Request) -> httpx.Response:
        calls.append("gemini")
        return httpx.Response(429, headers={"Retry-After": "45"}, json={"error": {"message": "Rate limited"}})

    def groq_h(req: httpx.Request) -> httpx.Response:
        calls.append("groq")
        return _ok_resp("groq")

    settings = _settings()
    clients = {
        "gemini": httpx.AsyncClient(transport=httpx.MockTransport(gem_h)),
        "groq": httpx.AsyncClient(transport=httpx.MockTransport(groq_h)),
    }
    limiter = ProviderRateLimiter()
    mgr = ProviderManager(
        settings=settings,
        registry=ProviderRegistry(settings, http_clients=clients),
        rate_limiter=limiter,
    )

    resp, meta = await mgr.generate(_req())
    assert calls == ["gemini", "groq"]
    assert resp.provider == "groq"
    assert meta.fallback_used is True
    assert meta.fallback_sequence == ["gemini", "groq"]
    assert limiter.get_remaining_cooldown("gemini") > 0.0


@pytest.mark.anyio
async def test_retry_after_within_budget_retries_once_then_succeeds() -> None:
    """14b. Short Retry-After fits within request budget and succeeds on retry without fallback."""
    attempts = 0

    def gem_h(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0.02"}, json={"error": {"message": "Slow down"}})
        return _ok_resp("gemini")

    settings = _settings(LLM_MAX_RETRIES_PER_PROVIDER=1)
    clients = {"gemini": httpx.AsyncClient(transport=httpx.MockTransport(gem_h))}
    mgr = ProviderManager(settings=settings, registry=ProviderRegistry(settings, http_clients=clients))

    resp, meta = await mgr.generate(_req())
    assert attempts == 2
    assert resp.provider == "gemini"
    assert meta.fallback_used is False
    assert meta.retry_outcome == "primary_succeeded_after_retry"


@pytest.mark.anyio
async def test_gemini_timeout_then_openrouter_success() -> None:
    """3. Gemini timeout retries bounded times and falls back cleanly to OpenRouter."""
    calls: list[str] = []

    def gem_h(req: httpx.Request) -> httpx.Response:
        calls.append("gemini")
        raise httpx.ReadTimeout("timeout", request=req)

    def or_h(req: httpx.Request) -> httpx.Response:
        calls.append("openrouter")
        return _ok_resp("openrouter")

    settings = _settings(LLM_FALLBACK_ORDER="openrouter", LLM_MAX_RETRIES_PER_PROVIDER=0)
    clients = {
        "gemini": httpx.AsyncClient(transport=httpx.MockTransport(gem_h)),
        "openrouter": httpx.AsyncClient(transport=httpx.MockTransport(or_h)),
    }
    mgr = ProviderManager(settings=settings, registry=ProviderRegistry(settings, http_clients=clients))

    resp, meta = await mgr.generate(_req())
    assert calls == ["gemini", "openrouter"]
    assert resp.provider == "openrouter"
    assert meta.fallback_used is True


@pytest.mark.anyio
async def test_disabled_or_unconfigured_primary_skips_to_next_configured_provider() -> None:
    """4 & 5. Disabled or credential-missing primary skips cleanly to configured fallback."""
    calls: list[str] = []

    def groq_h(req: httpx.Request) -> httpx.Response:
        calls.append("groq")
        return _ok_resp("groq")

    # Case A: primary disabled
    s_disabled = _settings(GEMINI_ENABLED=False, LLM_FALLBACK_ORDER="groq")
    mgr_a = ProviderManager(
        settings=s_disabled,
        registry=ProviderRegistry(s_disabled, http_clients={"groq": httpx.AsyncClient(transport=httpx.MockTransport(groq_h))}),
    )
    resp_a, _ = await mgr_a.generate(_req())
    assert resp_a.provider == "groq"

    # Case B: primary missing credentials
    calls.clear()
    s_missing = _settings(GEMINI_API_KEY=None, LLM_FALLBACK_ORDER="groq")
    mgr_b = ProviderManager(
        settings=s_missing,
        registry=ProviderRegistry(s_missing, http_clients={"groq": httpx.AsyncClient(transport=httpx.MockTransport(groq_h))}),
    )
    resp_b, _ = await mgr_b.generate(_req())
    assert resp_b.provider == "groq"
    assert calls == ["groq"]


@pytest.mark.anyio
async def test_auth_error_does_not_trigger_endless_fallback_by_default() -> None:
    """6. HTTP 401 raises ProviderAuthenticationError immediately without calling fallback when LLM_FALLBACK_ON_AUTH_ERROR=False."""
    calls: list[str] = []

    def gem_h(req: httpx.Request) -> httpx.Response:
        calls.append("gemini")
        return httpx.Response(401, json={"error": {"message": "Invalid Gemini key"}})

    def groq_h(req: httpx.Request) -> httpx.Response:
        calls.append("groq")
        return _ok_resp("groq")

    settings = _settings(LLM_FALLBACK_ON_AUTH_ERROR=False)
    clients = {
        "gemini": httpx.AsyncClient(transport=httpx.MockTransport(gem_h)),
        "groq": httpx.AsyncClient(transport=httpx.MockTransport(groq_h)),
    }
    mgr = ProviderManager(settings=settings, registry=ProviderRegistry(settings, http_clients=clients))

    with pytest.raises(ProviderAuthenticationError):
        await mgr.generate(_req())
    assert calls == ["gemini"]


@pytest.mark.anyio
async def test_all_providers_fail_disabled_fallback_order_and_deduplication() -> None:
    """7, 10, 11, 12. Fallback disabled, configured order respected, duplicates prevented, and total failure normalized."""
    calls: list[str] = []

    def fail_503(pid: str):
        def h(req: httpx.Request) -> httpx.Response:
            calls.append(pid)
            return httpx.Response(503, text="down")

        return httpx.AsyncClient(transport=httpx.MockTransport(h))

    # 10. Fallback disabled -> only primary called
    s_no_fb = _settings(LLM_FALLBACK_ENABLED=False, LLM_MAX_RETRIES_PER_PROVIDER=0)
    mgr_no_fb = ProviderManager(
        settings=s_no_fb,
        registry=ProviderRegistry(s_no_fb, http_clients={"gemini": fail_503("gemini"), "groq": fail_503("groq")}),
    )
    with pytest.raises(AllProvidersUnavailableError):
        await mgr_no_fb.generate(_req())
    assert calls == ["gemini"]

    # 11 & 12. Order respected and duplicates prevented
    calls.clear()
    s_order = _settings(
        LLM_PRIMARY_PROVIDER="gemini",
        LLM_FALLBACK_ORDER="nvidia,gemini,cohere,nvidia",
        LLM_MAX_RETRIES_PER_PROVIDER=0,
        ZAI_ENABLED=False,
        GROQ_ENABLED=False,
        OPENROUTER_ENABLED=False,
        CLOUDFLARE_ENABLED=False,
    )
    mgr_ord = ProviderManager(
        settings=s_order,
        registry=ProviderRegistry(
            s_order,
            http_clients={
                "gemini": fail_503("gemini"),
                "nvidia": fail_503("nvidia"),
                "cohere": httpx.AsyncClient(transport=httpx.MockTransport(lambda r: (calls.append("cohere") or _ok_resp("cohere")))),
            },
        ),
    )
    resp, meta = await mgr_ord.generate(_req())
    assert calls == ["gemini", "nvidia", "cohere"]
    assert resp.provider == "cohere"
    assert meta.fallback_sequence == ["gemini", "nvidia", "cohere"]


@pytest.mark.anyio
async def test_circuit_breaker_skips_open_provider_and_recovers_after_cooldown() -> None:
    """8 & 9. Circuit breaker opens after threshold failures, skips OPEN provider, and allows HALF_OPEN recovery."""
    breaker = InMemoryCircuitBreakerStore(failure_threshold=2, cooldown_seconds=1.0)
    calls: list[str] = []

    def gem_h(req: httpx.Request) -> httpx.Response:
        calls.append("gemini")
        return httpx.Response(503, text="upstream down")

    def groq_h(req: httpx.Request) -> httpx.Response:
        calls.append("groq")
        return _ok_resp("groq")

    settings = _settings(LLM_FALLBACK_ORDER="groq", LLM_MAX_RETRIES_PER_PROVIDER=0)
    clients = {
        "gemini": httpx.AsyncClient(transport=httpx.MockTransport(gem_h)),
        "groq": httpx.AsyncClient(transport=httpx.MockTransport(groq_h)),
    }
    mgr = ProviderManager(
        settings=settings,
        registry=ProviderRegistry(settings, http_clients=clients),
        circuit_breaker=breaker,
    )

    # First two requests trip Gemini breaker -> Groq succeeds
    await mgr.generate(_req())
    await mgr.generate(_req())
    assert breaker.get_snapshot("gemini").state == CircuitState.OPEN

    # Third request must SKIP Gemini completely
    calls.clear()
    resp3, _ = await mgr.generate(_req())
    assert calls == ["groq"]
    assert resp3.provider == "groq"

    # Simulate cooldown expiry -> HALF_OPEN probe allowed and closes breaker on success
    breaker._states["gemini"].opened_at = time.monotonic() - 2.0
    mgr_recovered = ProviderManager(
        settings=settings,
        registry=ProviderRegistry(
            settings,
            http_clients={"gemini": httpx.AsyncClient(transport=httpx.MockTransport(lambda r: _ok_resp("gemini")))},
        ),
        circuit_breaker=breaker,
    )
    resp4, _ = await mgr_recovered.generate(_req())
    assert resp4.provider == "gemini"
    assert breaker.get_snapshot("gemini").state == CircuitState.CLOSED


@pytest.mark.anyio
async def test_total_deadline_stops_retry_loop() -> None:
    """13. Tight total deadline stops retrying and fails/falls back promptly."""
    calls = 0

    def slow_fail(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, text="busy")

    settings = _settings(
        LLM_FALLBACK_ENABLED=False,
        LLM_MAX_RETRIES_PER_PROVIDER=5,
        LLM_TOTAL_DEADLINE_SECONDS=1.0,
    )
    mgr = ProviderManager(
        settings=settings,
        registry=ProviderRegistry(settings, http_clients={"gemini": httpx.AsyncClient(transport=httpx.MockTransport(slow_fail))}),
    )
    with pytest.raises(AllProvidersUnavailableError):
        await mgr.generate(_req())
    assert calls == 1


def test_context_budget_preserves_citation_ids_and_reports_omissions() -> None:
    """Context budgeting trims only trailing low-priority passages and reports omitted IDs."""
    chunks = [
        {"chunk_id": "c1", "title": "Doc 1", "snippet": "word " * 120},
        {"chunk_id": "c2", "title": "Doc 2", "snippet": "word " * 120},
        {"chunk_id": "c3", "title": "Doc 3", "snippet": "word " * 120},
    ]
    res = prepare_budgeted_evidence(
        evidence_chunks=chunks,
        question="What is X?",
        system_prompt="System rules.",
        context_limit_tokens=1100,
        max_generation_tokens=200,
    )
    assert res.context_truncated is True
    assert "[S1]" in res.kept_evidence_ids
    assert len(res.omitted_evidence_ids) >= 1
    assert "[S1]" in res.formatted_context


def test_chat_endpoint_end_to_end_with_fallback_preserves_local_rag_and_local_nli() -> None:
    """POST /api/v1/chat routes local retrieval -> Gemini(503) -> Groq fallback -> local ModernBERT-MedNLI."""
    settings = _settings(LLM_FALLBACK_ORDER="groq", LLM_MAX_RETRIES_PER_PROVIDER=0)
    clients = {
        "gemini": httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(503, text="down"))),
        "groq": httpx.AsyncClient(transport=httpx.MockTransport(lambda r: _ok_resp("groq", "AIDS is caused by HIV [S1]."))),
    }
    mgr = ProviderManager(settings=settings, registry=ProviderRegistry(settings, http_clients=clients))

    mock_med_pipe = MagicMock()
    mock_med_pipe.is_index_built.return_value = True
    mock_med_pipe.get_evidence.return_value = [
        {
            "chunk_id": "c1",
            "document_id": "d1",
            "domain": "medical",
            "title": "AIDS Overview",
            "text": "AIDS is caused by HIV.",
            "reranker_score": 0.97,
        }
    ]
    mock_pipe_mgr = MagicMock()
    mock_pipe_mgr.get_medical_pipeline.return_value = mock_med_pipe

    med_v = MedicalVerifier(backend="modernbert_mednli")
    mock_nli = MagicMock()
    mock_nli.predict_pair.return_value = {
        "label": "entailment",
        "raw_score": 2.7,
        "raw_logits": {"entailment": 2.7, "neutral": -1.0, "contradiction": -1.8},
        "uncalibrated_probabilities": {"entailment": 0.95, "neutral": 0.03, "contradiction": 0.02},
        "confidence": None,
        "calibrated": False,
        "calibration_status": "not_calibrated",
        "model_name": "ygivenx/modernbert-base-mednli",
        "latency_ms": 14.0,
    }
    med_v._nli_model = mock_nli

    with (
        patch("app.api.routes.chat.get_settings", return_value=settings),
        patch("app.services.llm.generation_service.get_provider_manager", return_value=mgr),
        patch("app.api.routes.chat.get_pipeline_manager", return_value=mock_pipe_mgr),
        patch("app.verification.verification_engine.load_medical_verifier", return_value=med_v),
    ):
        resp = client.post(
            "/api/v1/chat",
            json={
                "question": "What causes AIDS?",
                "domain": "medical",
                "enable_rag": True,
                "enable_verification": True,
                "top_k": 3,
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "AIDS is caused by HIV [S1]."
    assert body["generation_metadata"]["provider"] == "groq"
    assert body["generation_metadata"]["fallback_used"] is True
    assert body["generation_metadata"]["calibrated"] is False
    assert body["evidence_verified"] is False
    assert body["claims"][0]["status"] == "supported"
    assert body["claims"][0]["calibrated"] is False
    assert body["claims"][0]["confidence"] is None
    assert body["sources"][0]["cited"] is True
    mock_nli.predict_pair.assert_called_once()


def test_chat_endpoint_returns_sanitized_503_when_all_providers_fail() -> None:
    """When all configured providers fail, /api/v1/chat returns normalized sanitized 503 error."""
    settings = _settings(GEMINI_API_KEY=None, GROQ_API_KEY=None, OPENROUTER_API_KEY=None, ZAI_API_KEY=None, COHERE_API_KEY=None, CLOUDFLARE_API_TOKEN=None, NVIDIA_NIM_API_KEY=None)
    mgr = ProviderManager(settings=settings, registry=ProviderRegistry(settings))

    mock_med_pipe = MagicMock()
    mock_med_pipe.is_index_built.return_value = True
    mock_med_pipe.get_evidence.return_value = [
        {"chunk_id": "c1", "document_id": "d1", "domain": "medical", "title": "AIDS", "text": "AIDS is caused by HIV."}
    ]
    mock_pipe_mgr = MagicMock()
    mock_pipe_mgr.get_medical_pipeline.return_value = mock_med_pipe

    with (
        patch("app.api.routes.chat.get_settings", return_value=settings),
        patch("app.services.llm.generation_service.get_provider_manager", return_value=mgr),
        patch("app.api.routes.chat.get_pipeline_manager", return_value=mock_pipe_mgr),
    ):
        resp = client.post(
            "/api/v1/chat",
            json={"question": "What causes AIDS?", "domain": "medical", "enable_rag": True},
        )

    assert resp.status_code == 503
    data = resp.json()
    assert data["error"]["code"] == "LLM_PROVIDERS_UNAVAILABLE"
    assert data["error"]["retryable"] is True
    assert "temporarily unavailable" in data["detail"].lower()
