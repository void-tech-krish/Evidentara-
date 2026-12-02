"""Bounded exponential backoff and deadline-aware retry handler."""

from __future__ import annotations

import random
import time

from app.services.llm.provider_errors import LLMProviderError


def compute_retry_delay_seconds(
    *,
    error: LLMProviderError,
    attempt_index: int,
    deadline_monotonic: float,
    base_delay: float = 0.5,
    max_wait_per_retry: float = 8.0,
) -> float | None:
    """Compute bounded sleep duration if retrying fits safely inside the request deadline.

    Returns None when waiting would exceed `deadline_monotonic` or `max_wait_per_retry`
    so the caller immediately transitions to the next fallback provider.
    """
    remaining_budget = deadline_monotonic - time.monotonic()
    # Reserve at least 1.5s to allow the actual retry HTTP call to execute
    if remaining_budget <= 1.5:
        return None

    if error.retry_after_seconds is not None:
        wait_seconds = float(error.retry_after_seconds)
        if wait_seconds > max_wait_per_retry or wait_seconds >= (remaining_budget - 1.0):
            return None
        return max(0.0, wait_seconds)

    jitter = random.uniform(0.0, 0.25)
    wait_seconds = min(max_wait_per_retry, base_delay * (2**attempt_index) + jitter)
    if wait_seconds >= (remaining_budget - 1.0):
        return None
    return max(0.0, wait_seconds)
