"""Safe backend-only provider configuration descriptors and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import SecretStr

from app.core.config import Settings

EXTERNAL_PROVIDER_IDS: tuple[str, ...] = (
    "gemini",
    "groq",
    "openrouter",
    "zai",
    "cohere",
    "cloudflare",
    "nvidia",
)
ALL_PROVIDER_IDS: tuple[str, ...] = EXTERNAL_PROVIDER_IDS

PROVIDER_DISPLAY_NAMES: dict[str, str] = {
    "gemini": "Google Gemini",
    "groq": "GroqCloud",
    "openrouter": "OpenRouter",
    "zai": "Z.ai GLM",
    "cohere": "Cohere",
    "cloudflare": "Cloudflare Workers AI",
    "nvidia": "NVIDIA NIM",
}


def extract_secret(val: SecretStr | str | None) -> str:
    """Safely extract raw secret string for internal backend HTTP header construction only."""
    if val is None:
        return ""
    if isinstance(val, SecretStr):
        return val.get_secret_value().strip()
    return str(val).strip()


@dataclass(frozen=True)
class ProviderRuntimeConfig:
    """Resolved non-secret runtime settings for a single LLM provider."""

    provider_id: str
    display_name: str
    enabled: bool
    configured: bool
    model: str
    base_url: str
    timeout_seconds: float
    max_retries: int
    context_limit_tokens: int
    is_external: bool = True


def get_provider_runtime_config(settings: Settings, provider_id: str) -> ProviderRuntimeConfig:
    """Build sanitized runtime configuration metadata for a provider without exposing secrets."""
    pid = provider_id.strip().lower()
    default_timeout = float(settings.LLM_REQUEST_TIMEOUT_SECONDS)
    default_retries = int(settings.LLM_MAX_RETRIES_PER_PROVIDER)
    ext_allowed = bool(settings.LLM_EXTERNAL_GENERATION_ENABLED)

    if pid == "gemini":
        configured = bool(extract_secret(settings.GEMINI_API_KEY) and settings.GEMINI_MODEL.strip())
        return ProviderRuntimeConfig(
            provider_id="gemini",
            display_name=PROVIDER_DISPLAY_NAMES["gemini"],
            enabled=bool(settings.GEMINI_ENABLED and ext_allowed),
            configured=configured,
            model=settings.GEMINI_MODEL.strip(),
            base_url=settings.GEMINI_BASE_URL,
            timeout_seconds=float(settings.GEMINI_TIMEOUT_SECONDS or default_timeout),
            max_retries=settings.GEMINI_MAX_RETRIES if settings.GEMINI_MAX_RETRIES is not None else default_retries,
            context_limit_tokens=settings.GEMINI_CONTEXT_LIMIT_TOKENS,
        )

    if pid == "groq":
        configured = bool(extract_secret(settings.GROQ_API_KEY) and settings.GROQ_MODEL.strip())
        return ProviderRuntimeConfig(
            provider_id="groq",
            display_name=PROVIDER_DISPLAY_NAMES["groq"],
            enabled=bool(settings.GROQ_ENABLED and ext_allowed),
            configured=configured,
            model=settings.GROQ_MODEL.strip(),
            base_url=settings.GROQ_BASE_URL,
            timeout_seconds=float(settings.GROQ_TIMEOUT_SECONDS or default_timeout),
            max_retries=settings.GROQ_MAX_RETRIES if settings.GROQ_MAX_RETRIES is not None else default_retries,
            context_limit_tokens=settings.GROQ_CONTEXT_LIMIT_TOKENS,
        )

    if pid == "openrouter":
        configured = bool(extract_secret(settings.OPENROUTER_API_KEY) and settings.OPENROUTER_MODEL.strip())
        return ProviderRuntimeConfig(
            provider_id="openrouter",
            display_name=PROVIDER_DISPLAY_NAMES["openrouter"],
            enabled=bool(settings.OPENROUTER_ENABLED and ext_allowed),
            configured=configured,
            model=settings.OPENROUTER_MODEL.strip(),
            base_url=settings.OPENROUTER_BASE_URL,
            timeout_seconds=float(settings.OPENROUTER_TIMEOUT_SECONDS or default_timeout),
            max_retries=(
                settings.OPENROUTER_MAX_RETRIES if settings.OPENROUTER_MAX_RETRIES is not None else default_retries
            ),
            context_limit_tokens=settings.OPENROUTER_CONTEXT_LIMIT_TOKENS,
        )

    if pid == "zai":
        configured = bool(extract_secret(settings.ZAI_API_KEY) and settings.ZAI_MODEL.strip())
        return ProviderRuntimeConfig(
            provider_id="zai",
            display_name=PROVIDER_DISPLAY_NAMES["zai"],
            enabled=bool(settings.ZAI_ENABLED and ext_allowed),
            configured=configured,
            model=settings.ZAI_MODEL.strip(),
            base_url=settings.ZAI_BASE_URL,
            timeout_seconds=float(settings.ZAI_TIMEOUT_SECONDS or default_timeout),
            max_retries=settings.ZAI_MAX_RETRIES if settings.ZAI_MAX_RETRIES is not None else default_retries,
            context_limit_tokens=settings.ZAI_CONTEXT_LIMIT_TOKENS,
        )

    if pid == "cohere":
        configured = bool(extract_secret(settings.COHERE_API_KEY) and settings.COHERE_MODEL.strip())
        return ProviderRuntimeConfig(
            provider_id="cohere",
            display_name=PROVIDER_DISPLAY_NAMES["cohere"],
            enabled=bool(settings.COHERE_ENABLED and ext_allowed),
            configured=configured,
            model=settings.COHERE_MODEL.strip(),
            base_url=settings.COHERE_BASE_URL,
            timeout_seconds=float(settings.COHERE_TIMEOUT_SECONDS or default_timeout),
            max_retries=settings.COHERE_MAX_RETRIES if settings.COHERE_MAX_RETRIES is not None else default_retries,
            context_limit_tokens=settings.COHERE_CONTEXT_LIMIT_TOKENS,
        )

    if pid == "cloudflare":
        configured = bool(
            extract_secret(settings.CLOUDFLARE_ACCOUNT_ID)
            and extract_secret(settings.CLOUDFLARE_API_TOKEN)
            and settings.CLOUDFLARE_MODEL.strip()
        )
        return ProviderRuntimeConfig(
            provider_id="cloudflare",
            display_name=PROVIDER_DISPLAY_NAMES["cloudflare"],
            enabled=bool(settings.CLOUDFLARE_ENABLED and ext_allowed),
            configured=configured,
            model=settings.CLOUDFLARE_MODEL.strip(),
            base_url=settings.CLOUDFLARE_BASE_URL,
            timeout_seconds=float(settings.CLOUDFLARE_TIMEOUT_SECONDS or default_timeout),
            max_retries=(
                settings.CLOUDFLARE_MAX_RETRIES if settings.CLOUDFLARE_MAX_RETRIES is not None else default_retries
            ),
            context_limit_tokens=settings.CLOUDFLARE_CONTEXT_LIMIT_TOKENS,
        )

    if pid == "nvidia":
        configured = bool(extract_secret(settings.NVIDIA_NIM_API_KEY) and settings.NVIDIA_NIM_MODEL.strip())
        return ProviderRuntimeConfig(
            provider_id="nvidia",
            display_name=PROVIDER_DISPLAY_NAMES["nvidia"],
            enabled=bool(settings.NVIDIA_NIM_ENABLED and ext_allowed),
            configured=configured,
            model=settings.NVIDIA_NIM_MODEL.strip(),
            base_url=settings.NVIDIA_NIM_BASE_URL,
            timeout_seconds=float(settings.NVIDIA_NIM_TIMEOUT_SECONDS or default_timeout),
            max_retries=(
                settings.NVIDIA_NIM_MAX_RETRIES if settings.NVIDIA_NIM_MAX_RETRIES is not None else default_retries
            ),
            context_limit_tokens=settings.NVIDIA_NIM_CONTEXT_LIMIT_TOKENS,
        )

    raise ValueError(f"Unsupported LLM provider identifier: '{provider_id}'")


def get_ordered_provider_chain(settings: Settings) -> list[str]:
    """Build deduplicated provider execution sequence from primary + configured fallback order."""
    primary = settings.LLM_PRIMARY_PROVIDER.strip().lower()
    chain: list[str] = []
    if primary in ALL_PROVIDER_IDS:
        chain.append(primary)

    if settings.LLM_FALLBACK_ENABLED:
        for item in settings.LLM_FALLBACK_ORDER.split(","):
            pid = item.strip().lower()
            if pid in ALL_PROVIDER_IDS and pid not in chain:
                chain.append(pid)

    return chain


def collect_secrets_for_redaction(settings: Settings) -> tuple[str, ...]:
    """Collect configured non-empty secret strings solely for error/log sanitization."""
    raw = (
        extract_secret(settings.GEMINI_API_KEY),
        extract_secret(settings.GROQ_API_KEY),
        extract_secret(settings.OPENROUTER_API_KEY),
        extract_secret(settings.ZAI_API_KEY),
        extract_secret(settings.COHERE_API_KEY),
        extract_secret(settings.CLOUDFLARE_ACCOUNT_ID),
        extract_secret(settings.CLOUDFLARE_API_TOKEN),
        extract_secret(settings.NVIDIA_NIM_API_KEY),
    )
    return tuple(s for s in raw if s)


def build_safe_provider_status_entry(
    *,
    cfg: ProviderRuntimeConfig,
    role: str,
    fallback_position: int | None,
    circuit_state: str,
    cooldown_remaining: float,
    last_error: str | None,
) -> dict[str, Any]:
    """Return strictly non-secret status metadata for API responses and diagnostics."""
    if not cfg.enabled:
        status_label = "disabled"
    elif not cfg.configured:
        status_label = "unavailable"
    elif cooldown_remaining > 0:
        status_label = "rate_limited"
    elif circuit_state == "open":
        status_label = "circuit_open"
    else:
        status_label = "configured"

    return {
        "provider": cfg.provider_id,
        "display_name": cfg.display_name,
        "enabled": cfg.enabled,
        "configured": cfg.configured,
        "model": cfg.model,
        "status": status_label,
        "role": role,
        "fallback_position": fallback_position,
        "circuit_state": circuit_state,
        "cooldown_remaining_seconds": round(cooldown_remaining, 2) if cooldown_remaining > 0 else 0.0,
        "last_error": last_error,
        "is_external": cfg.is_external,
    }
