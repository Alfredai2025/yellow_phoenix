"""Cortex-facing PredictivePreemption wrapper (Phase 1)."""
import time
import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger("yp.autonomic.cortex.preemption")


class PredictivePreemption:
    """Predict query/resource storms from recent query-rate history."""

    def __init__(self, window_size: int = 10, threshold_slope: float = 1.0):
        self.window_size = window_size
        self.threshold_slope = threshold_slope
        self._history: List[float] = []

    def check(self, query_rate_history: Optional[List[float]] = None) -> Dict[str, Any]:
        history = query_rate_history or []
        if len(history) < 3:
            return {"throttle": False}

        # Keep a rolling window
        self._history = (self._history + history)[-self.window_size:]
        if len(self._history) < 3:
            return {"throttle": False}

        # Simple linear trend on the last window
        n = len(self._history)
        x = list(range(n))
        mean_x = sum(x) / n
        mean_y = sum(self._history) / n
        num = sum((x[i] - mean_x) * (self._history[i] - mean_y) for i in range(n))
        den = sum((x[i] - mean_x) ** 2 for i in range(n))
        slope = num / den if den else 0.0

        if slope > self.threshold_slope and self._history[-1] > 10:
            sleep_ms = min(500, int(50 + slope * 20))
            logger.warning(f"[PREEMPT] Query storm predicted (slope={slope:.2f}), throttling {sleep_ms}ms")
            return {"throttle": True, "sleep_ms": sleep_ms, "slope": slope}
        return {"throttle": False, "slope": slope}
