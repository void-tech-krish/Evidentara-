"""Google Gemini API provider adapter (generateContent REST v1beta)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from app.services.llm.provider_config import extract_secret
from app.services.llm.provider_errors import ProviderInvalidRequestError, ProviderResponseParseError
from app.services.llm.providers.base import (
    BaseLLMProvider,
    StandardGenerationRequest,
    StandardGenerationResponse,
    strip_reasoning_tags,
)


class GeminiProvider(BaseLLMProvider):
    """Adapter for Google Gemini REST API using x-goog-api-key header authentication."""

    provider_id = "gemini"

    def _secrets_to_redact(self) -> Iterable[str]:
        key = extract_secret(self.settings.GEMINI_API_KEY)
        return (key,) if key else ()

    async def generate(self, request: StandardGenerationRequest) -> StandardGenerationResponse:
        cfg = self.runtime_config
        api_key = extract_secret(self.settings.GEMINI_API_KEY)
        url = f"{cfg.base_url}/models/{cfg.model}:generateContent"
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }

        contents: list[dict[str, Any]] = []
        for turn in request.conversation_context:
            role = "model" if str(turn.get("role", "")).lower() == "assistant" else "user"
            txt = str(turn.get("content", "")).strip()
            if txt:
                contents.append({"role": role, "parts": [{"text": txt}]})
        contents.append({"role": "user", "parts": [{"text": request.user_prompt.strip()}]})

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": request.temperature,
                "maxOutputTokens": request.max_tokens,
            },
        }
        if request.system_prompt and request.system_prompt.strip():
            payload["system_instruction"] = {"parts": [{"text": request.system_prompt.strip()}]}

        timeout = float(request.timeout_seconds or cfg.timeout_seconds)
        data, latency_ms = await self._post_json(
            url=url,
            headers=headers,
            payload=payload,
            timeout_seconds=timeout,
        )

        prompt_feedback = data.get("promptFeedback")
        if isinstance(prompt_feedback, dict) and prompt_feedback.get("blockReason"):
            raise ProviderInvalidRequestError(
                f"gemini blocked prompt with reason: {prompt_feedback.get('blockReason')}",
                provider=self.provider_id,
                status_code=400,
                invalid_model=False,
            )

        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ProviderResponseParseError(
                "gemini returned empty or missing 'candidates' list.",
                provider=self.provider_id,
            )

        first = candidates[0] if isinstance(candidates[0], dict) else {}
        content = first.get("content") if isinstance(first.get("content"), dict) else {}
        parts = content.get("parts") if isinstance(content.get("parts"), list) else []

        text_segments: list[str] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            # Exclude internal thinking blocks on Gemini 2.5 reasoning variants if flagged
            if part.get("thought") is True:
                continue
            if "text" in part and part["text"]:
                text_segments.append(str(part["text"]))

        answer = strip_reasoning_tags("".join(text_segments))
        if not answer:
            raise ProviderResponseParseError(
                "gemini returned an empty text candidate.",
                provider=self.provider_id,
            )

        usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
        in_tok = usage.get("promptTokenCount")
        out_tok = usage.get("candidatesTokenCount")

        return StandardGenerationResponse(
            answer=answer,
            provider=self.provider_id,
            model=cfg.model,
            request_id=request.request_id,
            latency_ms=round(latency_ms, 2),
            input_tokens=int(in_tok) if isinstance(in_tok, (int, float)) else None,
            output_tokens=int(out_tok) if isinstance(out_tok, (int, float)) else None,
            finish_reason=str(first.get("finishReason")) if first.get("finishReason") else None,
        )
