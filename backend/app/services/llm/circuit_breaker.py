"""Per-provider circuit breaker (CLOSED / OPEN / HALF_OPEN) with extensible store contract."""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class CircuitState(StrEnum):
    """Circuit breaker operational states."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class BreakerSnapshot:
    """Point-in-time state snapshot for a provider circuit breaker."""

    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    opened_at: float | None = None
    half_open_in_flight: bool = False
    last_error: str | None = None


class BaseCircuitBreakerStore(ABC):
    """Abstract store interface so an in-memory store can later be swapped for Redis."""

    @abstractmethod
    def allow_request(self, provider_id: str) -> bool:
        """Return True if a request is permitted right now."""

    @abstractmethod
    def record_success(self, provider_id: str) -> None:
        """Reset failure tracking and close circuit after successful call."""

    @abstractmethod
    def record_failure(self, provider_id: str, reason: str) -> CircuitState:
        """Increment failure counter and open circuit if threshold exceeded."""

    @abstractmethod
    def get_snapshot(self, provider_id: str) -> BreakerSnapshot:
        """Inspect current state safely."""


class InMemoryCircuitBreakerStore(BaseCircuitBreakerStore):
    """Thread-safe in-memory per-provider circuit breaker for single-instance deployment."""

    def __init__(
        self,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
    ) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(1.0, float(cooldown_seconds))
        self._lock = threading.Lock()
        self._states: dict[str, BreakerSnapshot] = {}

    def _ensure(self, provider_id: str) -> BreakerSnapshot:
        snap = self._states.get(provider_id)
        if snap is None:
            snap = BreakerSnapshot()
            self._states[provider_id] = snap
        return snap

    def allow_request(self, provider_id: str) -> bool:
        with self._lock:
            snap = self._ensure(provider_id)
            if snap.state == CircuitState.CLOSED:
                return True
            if snap.state == CircuitState.OPEN:
                elapsed = time.monotonic() - (snap.opened_at or 0.0)
                if elapsed >= self.cooldown_seconds:
                    snap.state = CircuitState.HALF_OPEN
                    snap.half_open_in_flight = True
                    return True
                return False
            # HALF_OPEN: permit only a single probe call at a time
            if not snap.half_open_in_flight:
                snap.half_open_in_flight = True
                return True
            return False

    def record_success(self, provider_id: str) -> None:
        with self._lock:
            snap = self._ensure(provider_id)
            snap.state = CircuitState.CLOSED
            snap.failure_count = 0
            snap.opened_at = None
            snap.half_open_in_flight = False
            snap.last_error = None

    def record_failure(self, provider_id: str, reason: str) -> CircuitState:
        with self._lock:
            snap = self._ensure(provider_id)
            snap.last_error = reason
            if snap.state == CircuitState.HALF_OPEN:
                snap.state = CircuitState.OPEN
                snap.opened_at = time.monotonic()
                snap.half_open_in_flight = False
                snap.failure_count = self.failure_threshold
                return snap.state

            snap.failure_count += 1
            if snap.failure_count >= self.failure_threshold:
                snap.state = CircuitState.OPEN
                snap.opened_at = time.monotonic()
                snap.half_open_in_flight = False
            return snap.state

    def get_snapshot(self, provider_id: str) -> BreakerSnapshot:
        with self._lock:
            snap = self._ensure(provider_id)
            state = snap.state
            if state == CircuitState.OPEN and snap.opened_at is not None:
                if (time.monotonic() - snap.opened_at) >= self.cooldown_seconds:
                    state = CircuitState.HALF_OPEN
            return BreakerSnapshot(
                state=state,
                failure_count=snap.failure_count,
                opened_at=snap.opened_at,
                half_open_in_flight=snap.half_open_in_flight,
                last_error=snap.last_error,
            )

    def reset_all(self) -> None:
        """Clear all breaker states (useful for isolated tests)."""
        with self._lock:
            self._states.clear()

    def to_dict(self, provider_id: str) -> dict[str, Any]:
        snap = self.get_snapshot(provider_id)
        return {
            "state": snap.state.value,
            "failure_count": snap.failure_count,
            "last_error": snap.last_error,
        }
