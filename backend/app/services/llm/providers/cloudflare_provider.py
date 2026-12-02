"""Cloudflare Workers AI REST API provider adapter."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from app.services.llm.provider_config import extract_secret
from app.services.llm.provider_errors import ProviderResponseParseError, classify_http_error
from app.services.llm.providers.base import (
    BaseLLMProvider,
    StandardGenerationRequest,
    StandardGenerationResponse,
    build_chat_messages,
    parse_openai_compatible_response,
    strip_reasoning_tags,
)


class CloudflareProvider(BaseLLMProvider):
    """Adapter for Cloudflare Workers AI REST endpoint (/accounts/{account_id}/ai/run/{model})."""

    provider_id = "cloudflare"

    def _secrets_to_redact(self) -> Iterable[str]:
        acct = extract_secret(self.settings.CLOUDFLARE_ACCOUNT_ID)
        token = extract_secret(self.settings.CLOUDFLARE_API_TOKEN)
        return tuple(v for v in (acct, token) if v)

    async def generate(self, request: StandardGenerationRequest) -> StandardGenerationResponse:
        cfg = self.runtime_config
        account_id = extract_secret(self.settings.CLOUDFLARE_ACCOUNT_ID)
        api_token = extract_secret(self.settings.CLOUDFLARE_API_TOKEN)
        url = f"{cfg.base_url}/accounts/{account_id}/ai/run/{cfg.model}"
        headers = {
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "messages": build_chat_messages(request),
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        timeout = float(request.timeout_seconds or cfg.timeout_seconds)
        data, latency_ms = await self._post_json(
            url=url,
            headers=headers,
            payload=payload,
            timeout_seconds=timeout,
        )

        if data.get("success") is False:
            raise classify_http_error(
                provider=self.provider_id,
                status_code=400,
                body_text=json.dumps(data),
                secrets_to_redact=self._secrets_to_redact(),
            )

        result = data.get("result")
        if not isinstance(result, dict):
            raise ProviderResponseParseError(
                "cloudflare returned missing 'result' object.",
                provider=self.provider_id,
            )

        # Some Cloudflare models return OpenAI-style `choices` inside `result`; others return `result.response`
        if isinstance(result.get("choices"), list) and result["choices"]:
            return parse_openai_compatible_response(
                provider_id=self.provider_id,
                model=cfg.model,
                data=result,
                request_id=request.request_id,
                latency_ms=latency_ms,
            )

        raw_response = result.get("response")
        answer = strip_reasoning_tags(str(raw_response or ""))
        if not answer:
            raise ProviderResponseParseError(
                "cloudflare returned an empty 'result.response' payload.",
                provider=self.provider_id,
            )

        usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
        in_tok = usage.get("prompt_tokens")
        out_tok = usage.get("completion_tokens")

        return StandardGenerationResponse(
            answer=answer,
            provider=self.provider_id,
            model=cfg.model,
            request_id=request.request_id,
            latency_ms=round(latency_ms, 2),
            input_tokens=int(in_tok) if isinstance(in_tok, (int, float)) else None,
            output_tokens=int(out_tok) if isinstance(out_tok, (int, float)) else None,
        )
