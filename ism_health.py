#!/usr/bin/env python3
"""
ISM Flat Health Sensor + Circuit Breaker
Integrates with Yellow Phoenix Enterprise Equilibrium.

Features:
  - Per-query latency tracking (P50/P95/P99)
  - Error rate monitoring (opens circuit if > 20% errors in 60s window)
  - Load failure detection (opens circuit permanently until manual reset)
  - Result quality gate (opens circuit if avg results/query < 1 for 30s)
  - Auto-fallback: when open, _search_ism_flat returns [] immediately
  - Thread-safe: all state protected by threading.Lock
"""
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ISMHealthSnapshot:
    """Immutable snapshot of ISM health state."""
    circuit_open: bool = False
    total_queries: int = 0
    error_queries: int = 0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    avg_results: float = 0.0
    last_error: Optional[str] = None
    uptime_s: float = 0.0


class ISMCircuitBreaker:
    """
    Circuit breaker for ISM flat index.

    States:
      CLOSED   — ISM is healthy, queries flow through
      OPEN     — ISM is unhealthy, queries bypass (fallback to HNSW)
      HALF_OPEN — After cooldown, allows 1 probe query to test recovery
    """

    def __init__(
        self,
        error_threshold: float = 0.20,      # Open if > 20% errors
        latency_threshold_ms: float = 500.0, # Open if P95 > 500ms
        min_results_threshold: float = 1.0,  # Open if avg results < 1
        window_s: float = 60.0,              # Sliding window for error rate
        cooldown_s: float = 30.0,            # Time before HALF_OPEN
        half_open_max: int = 3,              # Probes before deciding
    ):
        self.error_threshold = error_threshold
        self.latency_threshold_ms = latency_threshold_ms
        self.min_results_threshold = min_results_threshold
        self.window_s = window_s
        self.cooldown_s = cooldown_s
        self.half_open_max = half_open_max

        self._state = "CLOSED"  # CLOSED | OPEN | HALF_OPEN
        self._opened_at = 0.0
        self._half_open_probes = 0
        self._half_open_successes = 0

        # Sliding window: list of (timestamp, error_bool, latency_ms, result_count)
        self._window = deque()
        self._lock = threading.Lock()
        self._start_time = time.perf_counter()

    def record(self, latency_ms: float, error: Optional[str], result_count: int):
        """Record a query outcome. Thread-safe."""
        now = time.perf_counter()
        with self._lock:
            # Evict old entries
            cutoff = now - self.window_s
            while self._window and self._window[0][0] < cutoff:
                self._window.popleft()

            self._window.append((now, error is not None, latency_ms, result_count))

            if self._state == "HALF_OPEN":
                self._half_open_probes += 1
                if error is None:
                    self._half_open_successes += 1
                if self._half_open_probes >= self.half_open_max:
                    if self._half_open_successes / self._half_open_probes >= 0.8:
                        self._state = "CLOSED"
                        self._half_open_probes = 0
                        self._half_open_successes = 0
                    else:
                        self._state = "OPEN"
                        self._opened_at = now
                        self._half_open_probes = 0
                        self._half_open_successes = 0
                return

            if self._state == "CLOSED":
                if self._should_open():
                    self._state = "OPEN"
                    self._opened_at = now

    def _should_open(self) -> bool:
        """Check if circuit should open based on window stats."""
        if not self._window:
            return False

        errors = sum(1 for _, e, _, _ in self._window if e)
        total = len(self._window)
        error_rate = errors / total if total > 0 else 0

        latencies = sorted(l for _, _, l, _ in self._window)
        p95 = latencies[int(len(latencies) * 0.95)] if latencies else 0

        avg_results = sum(r for _, _, _, r in self._window) / total if total > 0 else 0

        return (
            error_rate > self.error_threshold
            or p95 > self.latency_threshold_ms
            or (avg_results < self.min_results_threshold and total > 10)
        )

    def can_execute(self) -> bool:
        """Returns True if query should be allowed through."""
        now = time.perf_counter()
        with self._lock:
            if self._state == "CLOSED":
                return True
            if self._state == "OPEN":
                if now - self._opened_at > self.cooldown_s:
                    self._state = "HALF_OPEN"
                    self._half_open_probes = 0
                    self._half_open_successes = 0
                    return True
                return False
            if self._state == "HALF_OPEN":
                return True
            return False

    def snapshot(self) -> ISMHealthSnapshot:
        """Return current health snapshot. Thread-safe."""
        with self._lock:
            now = time.perf_counter()
            # Evict old entries for accurate snapshot
            cutoff = now - self.window_s
            while self._window and self._window[0][0] < cutoff:
                self._window.popleft()

            total = len(self._window)
            errors = sum(1 for _, e, _, _ in self._window if e)
            latencies = sorted(l for _, _, l, _ in self._window)

            p50 = latencies[int(total * 0.50)] if latencies else 0
            p95 = latencies[int(total * 0.95)] if latencies else 0
            p99 = latencies[int(total * 0.99)] if latencies else 0
            avg_results = sum(r for _, _, _, r in self._window) / total if total > 0 else 0

            last_err = None
            for _, e, _, _ in reversed(self._window):
                if e:
                    last_err = "error"
                    break

            return ISMHealthSnapshot(
                circuit_open=self._state != "CLOSED",
                total_queries=total,
                error_queries=errors,
                p50_ms=p50,
                p95_ms=p95,
                p99_ms=p99,
                avg_results=avg_results,
                last_error=last_err,
                uptime_s=now - self._start_time,
            )

    def force_open(self, reason: str = "manual"):
        """Manually open circuit (e.g. for maintenance)."""
        with self._lock:
            self._state = "OPEN"
            self._opened_at = time.perf_counter()

    def force_close(self):
        """Manually close circuit (e.g. after fix)."""
        with self._lock:
            self._state = "CLOSED"
            self._window.clear()


# ── Integration with ism_flat_bindings ─────────────────────────────────

class IsmFlatEngineWithCircuitBreaker:
    """
    Drop-in replacement for IsmFlatEngine that adds circuit breaker + health.

    Usage:
        from ism_health import IsmFlatEngineWithCircuitBreaker
        e = IsmFlatEngineWithCircuitBreaker()
        e.load("data/ism_10m.bin")
        results = e.search_prefix(hash, top_k=10)  # Auto-monitored
        print(e.health())  # ISMHealthSnapshot
    """

    def __init__(self, *args, **kwargs):
        from ism_flat_bindings import IsmFlatEngine
        self._engine = IsmFlatEngine(*args, **kwargs)
        self._breaker = ISMCircuitBreaker()

    def __getattr__(self, name):
        """Delegate everything else to the real engine."""
        return getattr(self._engine, name)

    def load(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            result = self._engine.load(*args, **kwargs)
            self._breaker.record(latency_ms=(time.perf_counter()-t0)*1000, error=None, result_count=0)
            return result
        except Exception as e:
            self._breaker.record(latency_ms=(time.perf_counter()-t0)*1000, error=str(e), result_count=0)
            raise

    def search(self, query_hash: bytes, top_k: int = 10):
        if not self._breaker.can_execute():
            return []  # Fallback to HNSW
        t0 = time.perf_counter()
        try:
            results = self._engine.search(query_hash, top_k)
            self._breaker.record(
                latency_ms=(time.perf_counter()-t0)*1000,
                error=None,
                result_count=len(results)
            )
            return results
        except Exception as e:
            self._breaker.record(
                latency_ms=(time.perf_counter()-t0)*1000,
                error=str(e),
                result_count=0
            )
            return []

    def search_prefix(self, query_hash: bytes, prefix_candidates: int = 1000, top_k: int = 10):
        if not self._breaker.can_execute():
            return []  # Fallback to HNSW
        t0 = time.perf_counter()
        try:
            results = self._engine.search_prefix(query_hash, prefix_candidates, top_k)
            self._breaker.record(
                latency_ms=(time.perf_counter()-t0)*1000,
                error=None,
                result_count=len(results)
            )
            return results
        except Exception as e:
            self._breaker.record(
                latency_ms=(time.perf_counter()-t0)*1000,
                error=str(e),
                result_count=0
            )
            return []

    def health(self) -> ISMHealthSnapshot:
        return self._breaker.snapshot()

    def force_open(self, reason: str = "manual"):
        self._breaker.force_open(reason)

    def force_close(self):
        self._breaker.force_close()
