"""Release memory pressure actuator."""

import gc
import logging
from typing import Dict, Any
from yp_autonomic.actuators import Actuator

logger = logging.getLogger("yp.autonomic.actuators.release_memory")


class ReleaseMemoryActuator(Actuator):
    """Respond to memory_pressure / oom_risk by clearing caches and forcing GC."""

    def __init__(self):
        self.name = "release_memory"

    def execute(self, context: Dict[str, Any], *args: Any, **kwargs: Any) -> Dict[str, Any]:
        # 2026-12-01 fix-chart: dispatcher passes extra positional args; the
        # narrow signature crashed every call since wave-1 (54/54 "failures").
        if not isinstance(context, dict):
            context = {}  # 2026-12-02: one dispatch path passes a bare string
        severity = context.get("severity", "MEDIUM")
        reason = context.get("reason", "memory_pressure")
        logger.warning(f"[RELEASE_MEMORY] Triggered: {reason} (severity={severity})")

        # 1. Force Python GC
        collected = gc.collect()
        logger.info(f"[RELEASE_MEMORY] gc.collect() freed {collected} objects")

        # 2. Clear result cache if engine exposes it
        engine = context.get("engine")
        if engine and hasattr(engine, "_result_cache") and engine._result_cache:
            try:
                engine._result_cache.clear()
                logger.info("[RELEASE_MEMORY] Result cache cleared")
            except Exception as e:
                logger.warning(f"[RELEASE_MEMORY] Cache clear failed: {e}")

        # 3. Drop warm embeddings if present (re-loadable)
        if engine and hasattr(engine, "_unison") and engine._unison:
            try:
                engine._unison._embeddings = None
                logger.info("[RELEASE_MEMORY] Unison embeddings dropped")
            except Exception as e:
                logger.warning(f"[RELEASE_MEMORY] Embedding drop failed: {e}")

        return {
            "success": True,
            "action": "release_memory",
            "gc_freed": collected,
            "severity": severity,
        }
