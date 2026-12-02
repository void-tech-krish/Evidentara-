"""Comprehensive unit tests for all seven external LLM provider adapters."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from app.core.config import Settings
from app.services.llm.provider_errors import (
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderInvalidRequestError,
    ProviderPermissionError,
    ProviderQuotaExceededError,
    ProviderRateLimitError,
    ProviderResponseParseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from app.services.llm.providers import (
    CloudflareProvider,
    CohereProvider,
    GeminiProvider,
    GroqProvider,
    NvidiaProvider,
    OpenRouterProvider,
    StandardGenerationRequest,
    ZaiProvider,
)

PROVIDER_SPECS = [
    ("gemini", GeminiProvider, "GEMINI_API_KEY", "GEMINI_MODEL", "gemini-2.5-flash"),
    ("groq", GroqProvider, "GROQ_API_KEY", "GROQ_MODEL", "llama-3.3-70b-versatile"),
    ("openrouter", OpenRouterProvider, "OPENROUTER_API_KEY", "OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct"),
    ("zai", ZaiProvider, "ZAI_API_KEY", "ZAI_MODEL", "glm-4.7"),
    ("cohere", CohereProvider, "COHERE_API_KEY", "COHERE_MODEL", "command-a-03-2025"),
    ("cloudflare", CloudflareProvider, "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_MODEL", "@cf/meta/llama-3.1-8b-instruct"),
    ("nvidia", NvidiaProvider, "NVIDIA_NIM_API_KEY", "NVIDIA_NIM_MODEL", "meta/llama-3.3-70b-instruct"),
]


def _make_settings(provider_id: str, model_override: str | None = None) -> Settings:
    kwargs: dict[str, Any] = {
        "GEMINI_API_KEY": "AIzaSecretGeminiKey12345",
        "GROQ_API_KEY": "gsk_SecretGroqKey12345",
        "OPENROUTER_API_KEY": "sk-or-v1-SecretOpenRouterKey12345",
        "ZAI_API_KEY": "zai_SecretKey12345",
        "COHERE_API_KEY": "coh_SecretKey12345",
        "CLOUDFLARE_ACCOUNT_ID": "cf_acct_1234567890",
        "CLOUDFLARE_API_TOKEN": "cf_token_Secret12345",
        "NVIDIA_NIM_API_KEY": "nvapi-SecretNvidiaKey12345",
    }
    if model_override:
        model_field = {
            "gemini": "GEMINI_MODEL",
            "groq": "GROQ_MODEL",
            "openrouter": "OPENROUTER_MODEL",
            "zai": "ZAI_MODEL",
            "cohere": "COHERE_MODEL",
            "cloudflare": "CLOUDFLARE_MODEL",
            "nvidia": "NVIDIA_NIM_MODEL",
        }[provider_id]
        kwargs[model_field] = model_override
    return Settings(**kwargs)


def _sample_request() -> StandardGenerationRequest:
    return StandardGenerationRequest(
        question="What causes AIDS?",
        domain="medical",
        system_prompt="Use only evidence [S1].",
        user_prompt="EVIDENCE PASSAGES:\n[S1] AIDS is caused by HIV.\n\nQUESTION:\nWhat causes AIDS?",
        evidence_ids=["[S1]"],
        temperature=0.2,
        max_tokens=512,
        timeout_seconds=15.0,
        request_id="test-req-1",
    )


def _success_payload(provider_id: str, include_usage: bool = True) -> dict[str, Any]:
    if provider_id == "gemini":
        data: dict[str, Any] = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"thought": True, "text": "Internal reasoning"},
                            {"text": "AIDS is caused by HIV [S1]."},
                        ]
                    },
                    "finishReason": "STOP",
                }
            ]
        }
        if include_usage:
            data["usageMetadata"] = {"promptTokenCount": 32, "candidatesTokenCount": 9}
        return data

    if provider_id == "cohere":
        data = {
            "id": "coh-1",
            "finish_reason": "COMPLETE",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "AIDS is caused by HIV [S1]."}]},
        }
        if include_usage:
            data["usage"] = {"tokens": {"input_tokens": 32, "output_tokens": 9}}
        return data

    if provider_id == "cloudflare":
        result: dict[str, Any] = {"response": "AIDS is caused by HIV [S1]."}
        if include_usage:
            result["usage"] = {"prompt_tokens": 32, "completion_tokens": 9}
        return {"success": True, "errors": [], "result": result}

    data = {
        "id": f"{provider_id}-1",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "AIDS is caused by HIV [S1]."}}],
    }
    if include_usage:
        data["usage"] = {"prompt_tokens": 32, "completion_tokens": 9}
    return data


@pytest.mark.anyio
@pytest.mark.parametrize("provider_id,cls,_k,_m,default_model", PROVIDER_SPECS)
async def test_provider_auth_payload_model_and_success_parsing(
    provider_id: str,
    cls: type,
    _k: str,
    _m: str,
    default_model: str,
) -> None:
    """Verify exact auth headers, URL, payload format, model override, and usage parsing."""
    captured: dict[str, Any] = {}
    custom_model = f"{default_model}-custom"
    settings = _make_settings(provider_id, model_override=custom_model)

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = {k.lower(): v for k, v in request.headers.items()}
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json=_success_payload(provider_id, include_usage=True))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = cls(settings=settings, http_client=client)
        assert provider.is_configured() is True
        resp = await provider.generate(_sample_request())

    assert resp.answer == "AIDS is caused by HIV [S1]."
    assert resp.provider == provider_id
    assert resp.model == custom_model
    assert resp.input_tokens == 32
    assert resp.output_tokens == 9

    # Provider-specific request & auth checks
    if provider_id == "gemini":
        assert captured["headers"]["x-goog-api-key"] == "AIzaSecretGeminiKey12345"
        assert "key=" not in captured["url"]
        assert f"/models/{custom_model}:generateContent" in captured["url"]
        assert "system_instruction" in captured["body"]
        assert captured["body"]["generationConfig"]["maxOutputTokens"] == 512
    elif provider_id == "cloudflare":
        assert captured["headers"]["authorization"] == "Bearer cf_token_Secret12345"
        assert f"/accounts/cf_acct_1234567890/ai/run/{custom_model}" in captured["url"]
        assert captured["body"]["messages"][0]["role"] == "system"
    elif provider_id == "cohere":
        assert captured["headers"]["authorization"] == "Bearer coh_SecretKey12345"
        assert captured["url"].endswith("/v2/chat")
        assert captured["body"]["model"] == custom_model
    elif provider_id == "openrouter":
        assert captured["headers"]["authorization"] == "Bearer sk-or-v1-SecretOpenRouterKey12345"
        assert captured["headers"]["x-title"] == "Evidentara"
        assert captured["url"].endswith("/chat/completions")
    else:
        assert captured["headers"]["authorization"].startswith("Bearer ")
        assert captured["url"].endswith("/chat/completions")
        assert captured["body"]["model"] == custom_model


@pytest.mark.anyio
@pytest.mark.parametrize("provider_id,cls,_k,_m,_d", PROVIDER_SPECS)
async def test_provider_missing_usage_empty_and_malformed_responses(
    provider_id: str,
    cls: type,
    _k: str,
    _m: str,
    _d: str,
) -> None:
    """Handle missing usage cleanly (None), and reject empty or malformed JSON responses."""
    settings = _make_settings(provider_id)

    # 1. Missing usage metadata succeeds with None tokens
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_success_payload(provider_id, include_usage=False)))
    ) as client:
        resp = await cls(settings=settings, http_client=client).generate(_sample_request())
        assert resp.input_tokens is None
        assert resp.output_tokens is None

    # 2. Empty answer payload raises ProviderResponseParseError
    empty_payload = (
        {"candidates": [{"content": {"parts": [{"text": ""}]}}]}
        if provider_id == "gemini"
        else {"message": {"content": []}}
        if provider_id == "cohere"
        else {"success": True, "result": {"response": "   "}}
        if provider_id == "cloudflare"
        else {"choices": [{"message": {"content": ""}}]}
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=empty_payload))
    ) as client:
        with pytest.raises(ProviderResponseParseError):
            await cls(settings=settings, http_client=client).generate(_sample_request())

    # 3. Malformed non-JSON response raises ProviderResponseParseError
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text="<html>bad gateway</html>"))
    ) as client:
        with pytest.raises(ProviderResponseParseError):
            await cls(settings=settings, http_client=client).generate(_sample_request())


@pytest.mark.anyio
@pytest.mark.parametrize("provider_id,cls,_k,_m,_d", PROVIDER_SPECS)
async def test_provider_http_errors_timeouts_and_connections(
    provider_id: str,
    cls: type,
    _k: str,
    _m: str,
    _d: str,
) -> None:
    """Classify HTTP 400/401/403/429/5xx, timeouts, and network errors uniformly."""
    settings = _make_settings(provider_id)

    cases = [
        (httpx.Response(400, json={"error": {"message": "Bad payload"}}), ProviderInvalidRequestError),
        (httpx.Response(401, json={"error": {"message": "Invalid API key"}}), ProviderAuthenticationError),
        (httpx.Response(403, json={"error": {"message": "Permission denied"}}), ProviderPermissionError),
        (httpx.Response(429, headers={"Retry-After": "4"}, json={"error": {"message": "Rate limit"}}), ProviderRateLimitError),
        (httpx.Response(429, json={"error": {"code": "insufficient_quota", "message": "Quota exceeded"}}), ProviderQuotaExceededError),
        (httpx.Response(500, json={"error": {"message": "Internal error"}}), ProviderUnavailableError),
        (httpx.Response(502, text="Bad Gateway"), ProviderUnavailableError),
        (httpx.Response(503, text="Service Unavailable"), ProviderUnavailableError),
        (httpx.Response(504, text="Gateway Timeout"), ProviderUnavailableError),
    ]
    for mock_resp, expected_exc in cases:
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req, r=mock_resp: r)) as client:
            with pytest.raises(expected_exc) as exc_info:
                await cls(settings=settings, http_client=client).generate(_sample_request())
            if expected_exc is ProviderRateLimitError:
                assert exc_info.value.retry_after_seconds == 4.0

    # Timeout failure
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as client:
        with pytest.raises(ProviderTimeoutError):
            await cls(settings=settings, http_client=client).generate(_sample_request())

    # Connection failure
    def conn_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(conn_handler)) as client:
        with pytest.raises(ProviderConnectionError):
            await cls(settings=settings, http_client=client).generate(_sample_request())
