"""Normalized LLM provider exception hierarchy, HTTP error classification, and sanitization."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

from app.utils.exceptions import EvidentaraException

# Patterns matching common credential formats and file paths for defense-in-depth redaction
_SECRET_PATTERNS = (
    re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"(x-goog-api-key[:=]\s*)[A-Za-z0-9\-._~+/]+", re.IGNORECASE),
    re.compile(r"([?&]key=)[A-Za-z0-9\-._~+/]+", re.IGNORECASE),
    re.compile(r"\b(?:sk-or-v1-|sk-or-|sk-|gsk_|nvapi-|AIza)[A-Za-z0-9\-_]{8,}\b"),
    re.compile(r"[A-Za-z]:\\[^\s\"']+"),
)


def sanitize_error_text(text: str, secrets_to_redact: Iterable[str] = ()) -> str:
    """Redact API keys, auth headers, and local filesystem paths from error strings."""
    if not text:
        return ""
    cleaned = str(text)
    for secret in secrets_to_redact:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _SECRET_PATTERNS[0].sub(r"\1[REDACTED]", cleaned)
    cleaned = _SECRET_PATTERNS[1].sub(r"\1[REDACTED]", cleaned)
    cleaned = _SECRET_PATTERNS[2].sub(r"\1[REDACTED]", cleaned)
    cleaned = _SECRET_PATTERNS[3].sub("[REDACTED]", cleaned)
    cleaned = _SECRET_PATTERNS[4].sub("[PATH_REDACTED]", cleaned)
    return cleaned.strip()


class LLMProviderError(EvidentaraException):
    """Normalized base exception for all external/local LLM provider failures."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "unknown",
        code: str = "LLM_PROVIDER_ERROR",
        status_code: int | None = None,
        retryable: bool = False,
        fallback_eligible: bool = True,
        retry_after_seconds: float | None = None,
        error_category: str = "provider_error",
    ) -> None:
        super().__init__(sanitize_error_text(message))
        self.provider = provider
        self.code = code
        self.message = sanitize_error_text(message)
        self.status_code = status_code
        self.retryable = retryable
        self.fallback_eligible = fallback_eligible
        self.retry_after_seconds = retry_after_seconds
        self.error_category = error_category


class ProviderAuthenticationError(LLMProviderError):
    """HTTP 401 or invalid credential failure (does not fallback by default)."""

    def __init__(self, message: str, *, provider: str, status_code: int | None = 401) -> None:
        super().__init__(
            message,
            provider=provider,
            code="PROVIDER_AUTH_ERROR",
            status_code=status_code,
            retryable=False,
            fallback_eligible=False,
            error_category="authentication_error",
        )


class ProviderPermissionError(LLMProviderError):
    """HTTP 403 permission/scope error (does not fallback by default)."""

    def __init__(self, message: str, *, provider: str, status_code: int | None = 403) -> None:
        super().__init__(
            message,
            provider=provider,
            code="PROVIDER_PERMISSION_ERROR",
            status_code=status_code,
            retryable=False,
            fallback_eligible=False,
            error_category="permission_error",
        )


class ProviderRateLimitError(LLMProviderError):
    """HTTP 429 temporary rate limit (supports bounded retry with Retry-After and fallback)."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = 429,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            code="PROVIDER_RATE_LIMITED",
            status_code=status_code,
            retryable=True,
            fallback_eligible=True,
            retry_after_seconds=retry_after_seconds,
            error_category="rate_limit",
        )


class ProviderQuotaExceededError(LLMProviderError):
    """Quota/billing/credit exhaustion (skip waiting retries, move directly to fallback)."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = 429,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            code="PROVIDER_QUOTA_EXCEEDED",
            status_code=status_code,
            retryable=False,
            fallback_eligible=True,
            retry_after_seconds=retry_after_seconds,
            error_category="quota_exceeded",
        )


class ProviderTimeoutError(LLMProviderError):
    """HTTP 408 or socket/read timeout."""

    def __init__(self, message: str, *, provider: str, status_code: int | None = 408) -> None:
        super().__init__(
            message,
            provider=provider,
            code="PROVIDER_TIMEOUT",
            status_code=status_code,
            retryable=True,
            fallback_eligible=True,
            error_category="timeout",
        )


class ProviderConnectionError(LLMProviderError):
    """Network, DNS, TLS, or socket connection failure."""

    def __init__(self, message: str, *, provider: str) -> None:
        super().__init__(
            message,
            provider=provider,
            code="PROVIDER_CONNECTION_ERROR",
            status_code=None,
            retryable=True,
            fallback_eligible=True,
            error_category="connection_error",
        )


class ProviderUnavailableError(LLMProviderError):
    """Upstream 5xx error or open circuit breaker."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = 503,
        retryable: bool = True,
        error_category: str = "upstream_unavailable",
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            code="PROVIDER_UNAVAILABLE",
            status_code=status_code,
            retryable=retryable,
            fallback_eligible=True,
            error_category=error_category,
        )


class ProviderInvalidRequestError(LLMProviderError):
    """Malformed request or invalid model identifier (HTTP 400/404)."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = 400,
        invalid_model: bool = False,
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            code="PROVIDER_INVALID_MODEL" if invalid_model else "PROVIDER_INVALID_REQUEST",
            status_code=status_code,
            retryable=False,
            fallback_eligible=invalid_model,
            error_category="invalid_model" if invalid_model else "invalid_request",
        )
        self.invalid_model = invalid_model


class ProviderResponseParseError(LLMProviderError):
    """Empty, blocked, or malformed response body from a provider."""

    def __init__(self, message: str, *, provider: str, status_code: int | None = 200) -> None:
        super().__init__(
            message,
            provider=provider,
            code="PROVIDER_RESPONSE_PARSE_ERROR",
            status_code=status_code,
            retryable=False,
            fallback_eligible=True,
            error_category="response_parse_error",
        )


class ProviderConfigurationError(LLMProviderError):
    """Disabled provider or missing credentials/model configuration."""

    def __init__(self, message: str, *, provider: str) -> None:
        super().__init__(
            message,
            provider=provider,
            code="PROVIDER_NOT_CONFIGURED",
            status_code=None,
            retryable=False,
            fallback_eligible=True,
            error_category="configuration_error",
        )


class AllProvidersUnavailableError(LLMProviderError):
    """Raised when every eligible configured provider fails or none are configured."""

    def __init__(
        self,
        message: str = "Answer generation is temporarily unavailable. Please try again.",
        *,
        provider: str = "manager",
        attempt_errors: list[dict[str, Any]] | None = None,
        status_code: int = 503,
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            code="LLM_PROVIDERS_UNAVAILABLE",
            status_code=status_code,
            retryable=True,
            fallback_eligible=False,
            error_category="all_providers_unavailable",
        )
        self.attempt_errors = attempt_errors or []


def _parse_duration_token(raw_value: str) -> float | None:
    """Parse duration headers such as '5', '7.66s', '500ms', '1m30s' into seconds."""
    val = (raw_value or "").strip()
    if not val:
        return None
    try:
        return max(0.0, float(val))
    except ValueError:
        pass

    # Compound duration like 1m30s or 7.66s or 500ms
    total = 0.0
    matched = False
    for amount_str, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)", val.lower()):
        matched = True
        amt = float(amount_str)
        if unit == "ms":
            total += amt / 1000.0
        elif unit == "s":
            total += amt
        elif unit == "m":
            total += amt * 60.0
        elif unit == "h":
            total += amt * 3600.0
    if matched:
        return max(0.0, total)

    # HTTP-date format
    try:
        dt = parsedate_to_datetime(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = (dt - datetime.now(UTC)).total_seconds()
        return max(0.0, delta)
    except Exception:
        return None


def parse_retry_after(headers: Mapping[str, str] | None) -> float | None:
    """Extract wait duration in seconds from standard Retry-After or rate-limit reset headers."""
    if not headers:
        return None
    lower_headers = {str(k).lower(): str(v) for k, v in headers.items()}
    for key in (
        "retry-after",
        "x-ratelimit-reset-requests",
        "x-ratelimit-reset-tokens",
        "ratelimit-reset",
    ):
        if key in lower_headers:
            parsed = _parse_duration_token(lower_headers[key])
            if parsed is not None:
                return parsed
    return None


def _extract_api_error_details(body_text: str) -> tuple[str, str]:
    """Extract (error_code, error_message) from structured provider JSON error payloads."""
    if not body_text:
        return "", ""
    try:
        payload = json.loads(body_text)
    except Exception:
        return "", body_text[:300]

    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            code = str(err.get("code") or err.get("status") or err.get("type") or "")
            msg = str(err.get("message") or "")
            return code, msg
        if isinstance(err, str):
            return "", err
        errors_list = payload.get("errors")
        if isinstance(errors_list, list) and errors_list and isinstance(errors_list[0], dict):
            code = str(errors_list[0].get("code") or "")
            msg = str(errors_list[0].get("message") or "")
            return code, msg
        msg = str(payload.get("message") or payload.get("detail") or "")
        code = str(payload.get("code") or payload.get("type") or "")
        return code, msg
    return "", body_text[:300]


def classify_http_error(
    *,
    provider: str,
    status_code: int,
    body_text: str = "",
    headers: Mapping[str, str] | None = None,
    secrets_to_redact: Iterable[str] = (),
) -> LLMProviderError:
    """Map real HTTP status codes and API error bodies onto normalized provider exceptions."""
    api_code, api_msg = _extract_api_error_details(body_text)
    safe_msg = sanitize_error_text(api_msg or f"HTTP {status_code}", secrets_to_redact)
    combined = f"{api_code} {api_msg}".lower()
    retry_after = parse_retry_after(headers)

    if status_code == 401:
        return ProviderAuthenticationError(
            f"{provider} authentication failed (HTTP 401): {safe_msg}",
            provider=provider,
            status_code=401,
        )

    if status_code == 403:
        return ProviderPermissionError(
            f"{provider} permission denied (HTTP 403): {safe_msg}",
            provider=provider,
            status_code=403,
        )

    if status_code == 402 or (
        status_code == 429
        and any(
            kw in combined
            for kw in ("insufficient_quota", "quota_exceeded", "insufficient balance", "credit", "billing", "1113")
        )
    ):
        return ProviderQuotaExceededError(
            f"{provider} quota/billing exhausted (HTTP {status_code}): {safe_msg}",
            provider=provider,
            status_code=status_code,
            retry_after_seconds=retry_after,
        )

    if status_code == 429:
        return ProviderRateLimitError(
            f"{provider} rate limit exceeded (HTTP 429): {safe_msg}",
            provider=provider,
            status_code=429,
            retry_after_seconds=retry_after,
        )

    if status_code == 408:
        return ProviderTimeoutError(
            f"{provider} request timed out (HTTP 408): {safe_msg}",
            provider=provider,
            status_code=408,
        )

    if status_code in {400, 404, 422}:
        is_invalid_model = status_code == 404 or any(
            kw in combined
            for kw in ("model_not_found", "unknown model", "invalid model", "model does not exist", "not_found")
        )
        return ProviderInvalidRequestError(
            f"{provider} rejected request (HTTP {status_code}): {safe_msg}",
            provider=provider,
            status_code=status_code,
            invalid_model=is_invalid_model,
        )

    if status_code >= 500:
        return ProviderUnavailableError(
            f"{provider} upstream server error (HTTP {status_code}): {safe_msg}",
            provider=provider,
            status_code=status_code,
            retryable=True,
        )

    return LLMProviderError(
        f"{provider} returned unexpected HTTP {status_code}: {safe_msg}",
        provider=provider,
        status_code=status_code,
        retryable=False,
        fallback_eligible=True,
    )
