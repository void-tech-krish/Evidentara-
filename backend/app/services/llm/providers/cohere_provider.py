"""Cohere API v2 provider adapter (/v2/chat)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from app.services.llm.provider_config import extract_secret
from app.services.llm.provider_errors import ProviderResponseParseError
from app.services.llm.providers.base import (
    BaseLLMProvider,
    StandardGenerationRequest,
    StandardGenerationResponse,
    build_chat_messages,
    strip_reasoning_tags,
)


class CohereProvider(BaseLLMProvider):
    """Adapter for Cohere v2 Chat API (POST /v2/chat)."""

    provider_id = "cohere"

    def _secrets_to_redact(self) -> Iterable[str]:
        key = extract_secret(self.settings.COHERE_API_KEY)
        return (key,) if key else ()

    async def generate(self, request: StandardGenerationRequest) -> StandardGenerationResponse:
        cfg = self.runtime_config
        api_key = extract_secret(self.settings.COHERE_API_KEY)
        url = f"{cfg.base_url}/chat"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        payload: dict[str, Any] = {
            "model": cfg.model,
            "messages": build_chat_messages(request),
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": False,
        }
        timeout = float(request.timeout_seconds or cfg.timeout_seconds)
        data, latency_ms = await self._post_json(
            url=url,
            headers=headers,
            payload=payload,
            timeout_seconds=timeout,
        )

        message = data.get("message")
        if not isinstance(message, dict):
            raise ProviderResponseParseError(
                "cohere returned missing 'message' object.",
                provider=self.provider_id,
            )

        content_blocks = message.get("content")
        text_parts: list[str] = []
        if isinstance(content_blocks, list):
            for block in content_blocks:
                if isinstance(block, dict) and block.get("type", "text") == "text" and block.get("text"):
                    text_parts.append(str(block["text"]))
        elif isinstance(content_blocks, str):
            text_parts.append(content_blocks)

        answer = strip_reasoning_tags("".join(text_parts))
        if not answer:
            raise ProviderResponseParseError(
                "cohere returned an empty answer.",
                provider=self.provider_id,
            )

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        tokens = usage.get("tokens") if isinstance(usage.get("tokens"), dict) else {}
        if not tokens and isinstance(usage.get("billed_units"), dict):
            tokens = usage["billed_units"]
        in_tok = tokens.get("input_tokens")
        out_tok = tokens.get("output_tokens")

        return StandardGenerationResponse(
            answer=answer,
            provider=self.provider_id,
            model=cfg.model,
            request_id=request.request_id,
            latency_ms=round(latency_ms, 2),
            input_tokens=int(in_tok) if isinstance(in_tok, (int, float)) else None,
            output_tokens=int(out_tok) if isinstance(out_tok, (int, float)) else None,
            finish_reason=str(data.get("finish_reason")) if data.get("finish_reason") else None,
        )
