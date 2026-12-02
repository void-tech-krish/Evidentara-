"""Shared base interfaces and normalized payloads for Evidentara LLM providers."""

from __future__ import annotations

import asyncio
import json
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from typing import Any

import httpx
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.services.llm.provider_config import ProviderRuntimeConfig, get_provider_runtime_config
from app.services.llm.provider_errors import (
    ProviderConfigurationError,
    ProviderConnectionError,
    ProviderResponseParseError,
    ProviderTimeoutError,
    classify_http_error,
    sanitize_error_text,
)


class StandardGenerationRequest(BaseModel):
    """Normalized internal generation request passed to every provider adapter."""

    question: str = Field(..., min_length=1)
    domain: str = Field(default="medical")
    system_prompt: str = Field(default="")
    user_prompt: str = Field(..., min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=1, le=32768)
    timeout_seconds: float | None = Field(default=None, ge=1.0, le=600.0)
    request_id: str = Field(default="")
    conversation_context: list[dict[str, str]] = Field(default_factory=list)


class StandardGenerationResponse(BaseModel):
    """Normalized internal generation response emitted by every provider adapter."""

    answer: str
    provider: str
    model: str
    request_id: str = ""
    latency_ms: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    fallback_used: bool = False
    attempt_count: int = 1
    finish_reason: str | None = None
    upstream_provider: str | None = None


def strip_reasoning_tags(text: str) -> str:
    """Remove accidental <think>...</think> reasoning blocks if emitted by a model."""
    if not text:
        return ""
    cleaned = text
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def build_chat_messages(request: StandardGenerationRequest) -> list[dict[str, str]]:
    """Construct ordered system, bounded conversation history, and user messages."""
    messages: list[dict[str, str]] = []
    if request.system_prompt and request.system_prompt.strip():
        messages.append({"role": "system", "content": request.system_prompt.strip()})
    for turn in request.conversation_context:
        role = str(turn.get("role", "")).strip().lower()
        content = str(turn.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": request.user_prompt.strip()})
    return messages


def parse_openai_compatible_response(
    *,
    provider_id: str,
    model: str,
    data: dict[str, Any],
    request_id: str,
    latency_ms: float,
) -> StandardGenerationResponse:
    """Parse standard OpenAI-compatible chat completion JSON response safely."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderResponseParseError(
            f"{provider_id} returned empty or missing 'choices' array.",
            provider=provider_id,
        )

    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    raw_content = message.get("content")
    if isinstance(raw_content, list):
        # Some providers return content parts list
        raw_content = "".join(
            str(part.get("text", ""))
            for part in raw_content
            if isinstance(part, dict) and part.get("type", "text") == "text"
        )
    answer = strip_reasoning_tags(str(raw_content or ""))
    if not answer:
        raise ProviderResponseParseError(
            f"{provider_id} returned an empty answer payload.",
            provider=provider_id,
        )

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    in_tok = usage.get("prompt_tokens")
    out_tok = usage.get("completion_tokens")

    return StandardGenerationResponse(
        answer=answer,
        provider=provider_id,
        model=str(data.get("model") or model),
        request_id=request_id,
        latency_ms=round(latency_ms, 2),
        input_tokens=int(in_tok) if isinstance(in_tok, (int, float)) else None,
        output_tokens=int(out_tok) if isinstance(out_tok, (int, float)) else None,
        finish_reason=str(first.get("finish_reason")) if first.get("finish_reason") else None,
        upstream_provider=str(data.get("provider")) if data.get("provider") else None,
    )


class BaseLLMProvider(ABC):
    """Abstract base class implemented by every external and local LLM provider adapter."""

    provider_id: str = "base"

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self._injected_client = http_client
        self._loop_clients: dict[int, httpx.AsyncClient] = {}

    @property
    def runtime_config(self) -> ProviderRuntimeConfig:
        """Return sanitized runtime config for this provider."""
        return get_provider_runtime_config(self.settings, self.provider_id)

    def is_enabled(self) -> bool:
        """Return True if this provider (and external generation if external) is enabled."""
        return self.runtime_config.enabled

    def is_configured(self) -> bool:
        """Return True if credentials and model identifiers are present."""
        return self.runtime_config.configured

    def _secrets_to_redact(self) -> Iterable[str]:
        """Return raw secrets owned by this adapter for error sanitization only."""
        return ()

    async def _get_client(self, timeout_seconds: float) -> httpx.AsyncClient:
        if self._injected_client is not None:
            return self._injected_client
        loop_id = id(asyncio.get_running_loop())
        client = self._loop_clients.get(loop_id)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    connect=min(10.0, timeout_seconds),
                    read=timeout_seconds,
                    write=min(10.0, timeout_seconds),
                    pool=min(5.0, timeout_seconds),
                ),
            )
            self._loop_clients[loop_id] = client
        return client

    async def aclose(self) -> None:
        """Close managed HTTP clients cleanly."""
        for client in list(self._loop_clients.values()):
            if not client.is_closed:
                await client.aclose()
        self._loop_clients.clear()

    async def _post_json(
        self,
        *,
        url: str,
        headers: Mapping[str, str],
        payload: dict[str, Any],
        timeout_seconds: float,
    ) -> tuple[dict[str, Any], float]:
        """Execute HTTP POST JSON request with normalized error classification and redaction."""
        if not self.is_enabled():
            raise ProviderConfigurationError(
                f"{self.provider_id} provider is disabled.",
                provider=self.provider_id,
            )
        if not self.is_configured():
            raise ProviderConfigurationError(
                f"{self.provider_id} provider is missing required credentials or model configuration.",
                provider=self.provider_id,
            )

        client = await self._get_client(timeout_seconds)
        req_timeout = httpx.Timeout(
            connect=min(10.0, timeout_seconds),
            read=timeout_seconds,
            write=min(10.0, timeout_seconds),
            pool=min(5.0, timeout_seconds),
        )
        secrets = tuple(self._secrets_to_redact())
        t0 = time.perf_counter()

        try:
            response = await client.post(
                url,
                headers=dict(headers),
                json=payload,
                timeout=req_timeout,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                sanitize_error_text(f"{self.provider_id} request timed out after {timeout_seconds}s.", secrets),
                provider=self.provider_id,
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderConnectionError(
                sanitize_error_text(f"{self.provider_id} network connection failed: {exc}", secrets),
                provider=self.provider_id,
            ) from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        if response.status_code != 200:
            raise classify_http_error(
                provider=self.provider_id,
                status_code=response.status_code,
                body_text=response.text,
                headers=response.headers,
                secrets_to_redact=secrets,
            )

        try:
            data = response.json()
        except json.JSONDecodeError as exc:
            raise ProviderResponseParseError(
                f"{self.provider_id} returned invalid JSON response.",
                provider=self.provider_id,
                status_code=response.status_code,
            ) from exc

        if not isinstance(data, dict):
            raise ProviderResponseParseError(
                f"{self.provider_id} returned non-object JSON payload.",
                provider=self.provider_id,
                status_code=response.status_code,
            )
        return data, latency_ms

    @abstractmethod
    async def generate(self, request: StandardGenerationRequest) -> StandardGenerationResponse:
        """Generate grounded answer for the given normalized request."""

    async def health_check(self) -> dict[str, Any]:
        """Lightweight non-billing configuration readiness check."""
        cfg = self.runtime_config
        return {
            "provider": cfg.provider_id,
            "enabled": cfg.enabled,
            "configured": cfg.configured,
            "model": cfg.model,
            "status": "configured" if (cfg.enabled and cfg.configured) else ("disabled" if not cfg.enabled else "unavailable"),
        }
