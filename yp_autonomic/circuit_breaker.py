"""
Enterprise Circuit Breaker
Isolates unhealthy bridges to prevent cascade failures.
States: CLOSED (normal), OPEN (isolated), HALF_OPEN (probing recovery)
"""
import time
import threading
from typing import Callable, Any, Dict


class CircuitBreakerOpen(Exception):
    pass


class CircuitBreaker:
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"

    def __init__(self, name: str, failure_threshold: int = 5,
                 base_timeout: float = 60.0, max_backoff: float = 1800.0):
        self.name = name
        self.failure_threshold = failure_threshold
        self.base_timeout = base_timeout
        self.max_backoff = max_backoff
        self.state = self.CLOSED
        self.failures = 0
        self.last_failure_time = 0.0
        self.half_open_attempts = 0
        self._lock = threading.RLock()

    def call(self, fn: Callable, *args, **kwargs) -> Any:
        with self._lock:
            if self.state == self.OPEN:
                if self._should_attempt_reset():
                    self.state = self.HALF_OPEN
                    self.half_open_attempts += 1
                else:
                    raise CircuitBreakerOpen(f"{self.name}: circuit OPEN")
        try:
            result = fn(*args, **kwargs)
            self._on_success()
            return result
        except Exception:
            self._on_failure()
            raise

    def _on_success(self):
        with self._lock:
            self.failures = 0
            self.last_failure_time = 0.0
            self.half_open_attempts = 0
            self.state = self.CLOSED

    def _on_failure(self):
        with self._lock:
            self.failures += 1
            self.last_failure_time = time.time()
            if self.state == self.HALF_OPEN:
                self.state = self.OPEN
            elif self.failures >= self.failure_threshold:
                self.state = self.OPEN

    def _should_attempt_reset(self) -> bool:
        elapsed = time.time() - self.last_failure_time
        backoff = min(
            self.base_timeout * (2 ** min(self.half_open_attempts, 5)),
            self.max_backoff
        )
        return elapsed >= backoff

    def get_state(self) -> str:
        with self._lock:
            return self.state

    def force_reset(self):
        with self._lock:
            self.state = self.CLOSED
            self.failures = 0
            self.last_failure_time = 0.0
            self.half_open_attempts = 0


class CircuitBreakerRegistry:
    def __init__(self):
        self._breakers: Dict[str, CircuitBreaker] = {}
        self._lock = threading.RLock()

    def get(self, name: str) -> CircuitBreaker:
        with self._lock:
            if name not in self._breakers:
                self._breakers[name] = CircuitBreaker(name)
            return self._breakers[name]

    def reset(self, name: str):
        with self._lock:
            if name in self._breakers:
                self._breakers[name].force_reset()

    def states(self) -> Dict[str, str]:
        with self._lock:
            return {n: b.get_state() for n, b in self._breakers.items()}


REGISTRY = CircuitBreakerRegistry()
