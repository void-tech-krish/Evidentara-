"""Z.ai GLM API provider adapter."""

from __future__ import annotations

from collections.abc import Iterable

from app.services.llm.provider_config import extract_secret
from app.services.llm.provider_errors import classify_http_error
from app.services.llm.providers.base import (
    BaseLLMProvider,
    StandardGenerationRequest,
    StandardGenerationResponse,
    build_chat_messages,
    parse_openai_compatible_response,
)


class ZaiProvider(BaseLLMProvider):
    """Adapter for Z.ai GLM API (/api/paas/v4/chat/completions)."""

    provider_id = "zai"

    def _secrets_to_redact(self) -> Iterable[str]:
        key = extract_secret(self.settings.ZAI_API_KEY)
        return (key,) if key else ()

    async def generate(self, request: StandardGenerationRequest) -> StandardGenerationResponse:
        cfg = self.runtime_config
        api_key = extract_secret(self.settings.ZAI_API_KEY)
        url = f"{cfg.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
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

        # Handle Z.ai inline JSON error payloads returned inside HTTP 200 envelopes if any
        if isinstance(data.get("error"), dict):
            import json

            raise classify_http_error(
                provider=self.provider_id,
                status_code=429 if str(data["error"].get("code")) in {"1113", "1302"} else 400,
                body_text=json.dumps(data),
                secrets_to_redact=self._secrets_to_redact(),
            )

        return parse_openai_compatible_response(
            provider_id=self.provider_id,
            model=cfg.model,
            data=data,
            request_id=request.request_id,
            latency_ms=latency_ms,
        )
