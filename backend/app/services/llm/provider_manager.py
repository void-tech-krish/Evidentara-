"""Centralized LLM ProviderManager handling primary routing, ordered fallback, retries, and breakers."""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

from app.core.config import Settings, get_settings
from app.core.logger import app_logger
from app.services.llm.circuit_breaker import CircuitState, InMemoryCircuitBreakerStore
from app.services.llm.generation_metadata import GenerationMetadata, log_generation_provenance
from app.services.llm.provider_config import (
    ALL_PROVIDER_IDS,
    build_safe_provider_status_entry,
    collect_secrets_for_redaction,
    get_ordered_provider_chain,
    get_provider_runtime_config,
)
from app.services.llm.provider_errors import (
    AllProvidersUnavailableError,
    LLMProviderError,
    ProviderAuthenticationError,
    ProviderPermissionError,
    ProviderQuotaExceededError,
    ProviderRateLimitError,
    sanitize_error_text,
)
from app.services.llm.provider_registry import ProviderRegistry
from app.services.llm.providers.base import StandardGenerationRequest, StandardGenerationResponse
from app.services.llm.rate_limiter import ProviderRateLimiter
from app.services.llm.retry_handler import compute_retry_delay_seconds


class ProviderManager:
    """Backend-only orchestrator selecting primary and fallback LLM providers safely."""

    def __init__(
        self,
        settings: Settings | None = None,
        registry: ProviderRegistry | None = None,
        circuit_breaker: InMemoryCircuitBreakerStore | None = None,
        rate_limiter: ProviderRateLimiter | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.registry = registry or ProviderRegistry(self.settings)
        self.circuit_breaker = circuit_breaker or InMemoryCircuitBreakerStore(
            failure_threshold=self.settings.LLM_CIRCUIT_BREAKER_FAILURE_THRESHOLD,
            cooldown_seconds=self.settings.LLM_CIRCUIT_BREAKER_COOLDOWN_SECONDS,
        )
        self.rate_limiter = rate_limiter or ProviderRateLimiter(
            max_concurrent_per_provider=self.settings.LLM_MAX_CONCURRENT_PER_PROVIDER
        )

    def _safe_error(self, msg: str) -> str:
        return sanitize_error_text(msg, collect_secrets_for_redaction(self.settings))

    async def generate(
        self,
        request: StandardGenerationRequest,
        *,
        evidence_ids: list[str] | None = None,
        omitted_evidence_ids: list[str] | None = None,
    ) -> tuple[StandardGenerationResponse, GenerationMetadata]:
        """Execute generation using primary provider and ordered fallback chain on eligible failures."""
        req_id = request.request_id or f"gen-{uuid.uuid4().hex[:12]}"
        req = request.model_copy(update={"request_id": req_id})

        primary_id = self.settings.LLM_PRIMARY_PROVIDER.strip().lower()
        chain = get_ordered_provider_chain(self.settings)
        if not chain:
            raise AllProvidersUnavailableError(
                "No valid primary or fallback LLM provider configured.",
                attempt_errors=[],
            )

        deadline = time.monotonic() + float(self.settings.LLM_TOTAL_DEADLINE_SECONDS)
        max_total_attempts = int(self.settings.LLM_MAX_TOTAL_ATTEMPTS)
        total_attempts = 0
        attempted_providers: list[str] = []
        attempt_errors: list[dict[str, Any]] = []
        t_start = time.perf_counter()

        for pid in chain:
            if total_attempts >= max_total_attempts or time.monotonic() >= deadline:
                break

            provider = self.registry.get(pid)
            cfg = get_provider_runtime_config(self.settings, pid)
            if provider is None or not cfg.enabled or not cfg.configured:
                attempt_errors.append(
                    {
                        "provider": pid,
                        "category": "disabled" if not cfg.enabled else "not_configured",
                        "message": f"{pid} skipped ({'disabled' if not cfg.enabled else 'not configured'}).",
                    }
                )
                continue

            if self.rate_limiter.get_remaining_cooldown(pid) > 0:
                attempt_errors.append(
                    {
                        "provider": pid,
                        "category": "rate_limit_cooldown",
                        "message": f"{pid} skipped (429 cooldown active).",
                    }
                )
                continue

            if not self.circuit_breaker.allow_request(pid):
                attempt_errors.append(
                    {
                        "provider": pid,
                        "category": "circuit_open",
                        "message": f"{pid} skipped (circuit breaker OPEN).",
                    }
                )
                continue

            attempted_providers.append(pid)
            max_retries = max(0, int(cfg.max_retries))
            is_primary = pid == primary_id

            for retry_idx in range(max_retries + 1):
                if total_attempts >= max_total_attempts:
                    break
                remaining_secs = deadline - time.monotonic()
                if remaining_secs <= 0.5:
                    break

                total_attempts += 1
                per_call_timeout = min(float(req.timeout_seconds or cfg.timeout_seconds), remaining_secs)
                scoped_req = req.model_copy(update={"timeout_seconds": max(1.0, per_call_timeout)})

                try:
                    async with self.rate_limiter.acquire(pid):
                        resp = await provider.generate(scoped_req)

                    self.circuit_breaker.record_success(pid)
                    self.rate_limiter.clear_cooldown(pid)
                    total_latency = round((time.perf_counter() - t_start) * 1000.0, 2)
                    fallback_used = not is_primary
                    resp.fallback_used = fallback_used
                    resp.attempt_count = total_attempts
                    resp.latency_ms = total_latency

                    outcome = (
                        "fallback_succeeded"
                        if fallback_used
                        else ("primary_succeeded_after_retry" if retry_idx > 0 else "primary_succeeded")
                    )
                    last_err_cat = attempt_errors[-1]["category"] if attempt_errors else None

                    meta = GenerationMetadata(
                        provider=resp.provider,
                        model=resp.model,
                        request_id=req_id,
                        domain=req.domain,
                        primary_provider=primary_id,
                        fallback_used=fallback_used,
                        fallback_sequence=list(attempted_providers),
                        attempt_count=total_attempts,
                        latency_ms=total_latency,
                        input_tokens=resp.input_tokens,
                        output_tokens=resp.output_tokens,
                        retry_outcome=outcome,
                        error_category=last_err_cat,
                        evidence_ids=list(evidence_ids or req.evidence_ids),
                        omitted_evidence_ids=list(omitted_evidence_ids or []),
                    )
                    log_generation_provenance(meta)
                    return resp, meta

                except LLMProviderError as exc:
                    safe_err_msg = self._safe_error(exc.message)
                    attempt_errors.append(
                        {
                            "provider": pid,
                            "category": exc.error_category,
                            "status_code": exc.status_code,
                            "message": safe_err_msg,
                        }
                    )
                    app_logger.warning(
                        "LLM provider attempt failed | req={req} | provider={pid} | cat={cat} | status={st} | msg={msg}",
                        req=req_id,
                        pid=pid,
                        cat=exc.error_category,
                        st=exc.status_code,
                        msg=safe_err_msg,
                    )

                    # Auth/permission errors must NOT silently cascade across providers unless explicitly opted in
                    if isinstance(exc, (ProviderAuthenticationError, ProviderPermissionError)):
                        self.circuit_breaker.record_failure(pid, safe_err_msg)
                        if not self.settings.LLM_FALLBACK_ON_AUTH_ERROR:
                            raise
                        break

                    # Record cooldown on 429 rate-limit or quota exhaustion
                    if isinstance(exc, ProviderRateLimitError):
                        cooldown_secs = float(exc.retry_after_seconds or 15.0)
                        if retry_idx < max_retries:
                            wait_secs = compute_retry_delay_seconds(
                                error=exc,
                                attempt_index=retry_idx,
                                deadline_monotonic=deadline,
                            )
                            if wait_secs is not None:
                                await asyncio.sleep(wait_secs)
                                continue
                        # Cannot wait or retries exhausted -> set cooldown & fallback
                        self.rate_limiter.set_cooldown(pid, cooldown_secs)
                        self.circuit_breaker.record_failure(pid, safe_err_msg)
                        break

                    if isinstance(exc, ProviderQuotaExceededError):
                        self.rate_limiter.set_cooldown(pid, float(exc.retry_after_seconds or 60.0))
                        self.circuit_breaker.record_failure(pid, safe_err_msg)
                        break

                    # Non-fallback malformed client request stops immediately without hitting other providers
                    if not exc.fallback_eligible:
                        raise

                    # Eligible transient error (timeout, connection, 5xx)
                    if exc.retryable and retry_idx < max_retries:
                        wait_secs = compute_retry_delay_seconds(
                            error=exc,
                            attempt_index=retry_idx,
                            deadline_monotonic=deadline,
                        )
                        if wait_secs is not None:
                            await asyncio.sleep(wait_secs)
                            continue

                    self.circuit_breaker.record_failure(pid, safe_err_msg)
                    break

        app_logger.error(
            "All LLM providers failed or unavailable | req={req} | attempted={att}",
            req=req_id,
            att=attempted_providers,
        )
        raise AllProvidersUnavailableError(
            "Answer generation is temporarily unavailable. Please try again.",
            attempt_errors=attempt_errors,
        )

    def get_all_provider_statuses(self) -> list[dict[str, Any]]:
        """Return strictly sanitized non-secret operational metadata for every registered provider."""
        primary = self.settings.LLM_PRIMARY_PROVIDER.strip().lower()
        fallback_list = [
            p.strip().lower()
            for p in self.settings.LLM_FALLBACK_ORDER.split(",")
            if p.strip()
        ]
        entries: list[dict[str, Any]] = []
        for pid in ALL_PROVIDER_IDS:
            cfg = get_provider_runtime_config(self.settings, pid)
            snap = self.circuit_breaker.get_snapshot(pid)
            cooldown = self.rate_limiter.get_remaining_cooldown(pid)
            role = (
                "primary"
                if pid == primary
                else ("fallback" if pid in fallback_list else "standby")
            )
            fb_pos = fallback_list.index(pid) + 1 if pid in fallback_list else None
            entries.append(
                build_safe_provider_status_entry(
                    cfg=cfg,
                    role=role,
                    fallback_position=fb_pos,
                    circuit_state=snap.state.value if isinstance(snap.state, CircuitState) else str(snap.state),
                    cooldown_remaining=cooldown,
                    last_error=snap.last_error,
                )
            )
        return entries

    def get_llm_generation_summary(self) -> dict[str, Any]:
        """Return safe summary payload compatible with /api/v1/status."""
        statuses = self.get_all_provider_statuses()
        configured = [s["provider"] for s in statuses if s["enabled"] and s["configured"]]
        status_map = {s["provider"]: s["status"] for s in statuses}
        return {
            "primary_provider": self.settings.LLM_PRIMARY_PROVIDER.strip().lower(),
            "external_generation_enabled": self.settings.LLM_EXTERNAL_GENERATION_ENABLED,
            "fallback_enabled": self.settings.LLM_FALLBACK_ENABLED,
            "fallback_order": [
                p.strip().lower()
                for p in self.settings.LLM_FALLBACK_ORDER.split(",")
                if p.strip()
            ],
            "configured_providers": configured,
            "provider_status": status_map,
            "providers": statuses,
        }


_cached_manager: ProviderManager | None = None


def get_provider_manager(settings: Settings | None = None) -> ProviderManager:
    """Return shared singleton ProviderManager instance (rebuilt if settings object changed)."""
    global _cached_manager
    cfg = settings or get_settings()
    if _cached_manager is None or _cached_manager.settings is not cfg:
        _cached_manager = ProviderManager(settings=cfg)
    return _cached_manager
