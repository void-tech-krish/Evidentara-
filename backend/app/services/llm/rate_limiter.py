"""Per-provider async concurrency guard and 429 cooldown tracker."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager


class ProviderRateLimiter:
    """Manages per-provider concurrency limits and HTTP 429 cooldown windows.

    Semaphores are keyed by `(provider_id, id(running_loop))` so FastAPI TestClient
    across multiple event loops never fails with cross-loop semaphore binding errors.
    """

    def __init__(self, max_concurrent_per_provider: int = 5) -> None:
        self.max_concurrent_per_provider = max(1, int(max_concurrent_per_provider))
        self._lock = threading.Lock()
        self._semaphores: dict[tuple[str, int], asyncio.Semaphore] = {}
        self._cooldown_until: dict[str, float] = {}

    def _get_semaphore(self, provider_id: str) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        key = (provider_id, id(loop))
        with self._lock:
            sem = self._semaphores.get(key)
            if sem is None:
                sem = asyncio.Semaphore(self.max_concurrent_per_provider)
                self._semaphores[key] = sem
            return sem

    def set_cooldown(self, provider_id: str, seconds: float) -> None:
        """Record cooldown until `now + seconds` for a rate-limited provider."""
        if seconds <= 0:
            return
        with self._lock:
            new_until = time.monotonic() + float(seconds)
            existing = self._cooldown_until.get(provider_id, 0.0)
            if new_until > existing:
                self._cooldown_until[provider_id] = new_until

    def clear_cooldown(self, provider_id: str) -> None:
        """Clear active cooldown after successful recovery."""
        with self._lock:
            self._cooldown_until.pop(provider_id, None)

    def get_remaining_cooldown(self, provider_id: str) -> float:
        """Return seconds remaining in active 429 cooldown (0.0 if clear)."""
        with self._lock:
            until = self._cooldown_until.get(provider_id, 0.0)
        rem = until - time.monotonic()
        return rem if rem > 0.0 else 0.0

    @asynccontextmanager
    async def acquire(self, provider_id: str) -> AsyncIterator[None]:
        """Acquire per-provider concurrency slot."""
        sem = self._get_semaphore(provider_id)
        async with sem:
            yield
