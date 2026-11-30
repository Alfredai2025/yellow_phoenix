"""
⚡ Reflex Arc — Phase 1 Immune System
Immediate, unthinking response to resource pressure.
Skips sensor cycles, extends sleep, disables heavy sensors, forces GC.
"""
import os
import gc
import json
import time
import logging
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger("yp.autonomic.immune.reflex")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))
REFLEX_STATE_PATH = BASE_DIR / ".phoenix_state" / "reflex_state.json"
REFLEX_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)


class ReflexArc:
    """Hardware immune reflex — immediate response without deliberation."""

    def __init__(self):
        self._triggered = False

    def start(self):
        logger.info("⚡ ReflexArc started")

    def stop(self):
        logger.info("⚡ ReflexArc stopped")

    def trigger(self, reflex_name: str, actions: Dict[str, Any]) -> Dict[str, Any]:
        """Write reflex state for the agent to pick up on next tick."""
        state = {
            "reflex": reflex_name,
            "actions": actions,
            "triggered_at": time.time(),
        }
        try:
            tmp = REFLEX_STATE_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(state))
            tmp.rename(REFLEX_STATE_PATH)
            self._triggered = True
            logger.warning(f"⚡ Reflex '{reflex_name}' triggered: {actions}")
            return {"success": True, "reflex": reflex_name}
        except Exception as e:
            logger.error(f"Reflex trigger failed: {e}")
            return {"success": False, "error": str(e)}

    def read_and_clear(self) -> Optional[Dict[str, Any]]:
        """Agent calls this every tick. One-shot read."""
        if not REFLEX_STATE_PATH.exists():
            return None
        try:
            state = json.loads(REFLEX_STATE_PATH.read_text())
            REFLEX_STATE_PATH.unlink()
            self._triggered = False
            return state
        except Exception as e:
            logger.debug(f"Reflex read failed: {e}")
            return None

    def is_triggered(self) -> bool:
        return self._triggered or REFLEX_STATE_PATH.exists()

    @staticmethod
    def cpu_critical() -> Dict[str, Any]:
        """Pre-built reflex for CPU pressure."""
        return {
            "skip_cycles": 3,
            "sleep_multiplier": 2.0,
            "disable_sensors": ["system_hygiene", "encoder_drift", "improvement"],
            "pause_experience_extractor": True,
            "force_gc": True,
        }

    @staticmethod
    def memory_critical() -> Dict[str, Any]:
        """Pre-built reflex for memory pressure."""
        return {
            "skip_cycles": 5,
            "sleep_multiplier": 3.0,
            "disable_sensors": ["system_hygiene", "encoder_drift", "improvement", "database_health"],
            "pause_experience_extractor": True,
            "force_gc": True,
            "trim_neural_graph": True,
        }

    @staticmethod
    def disk_critical() -> Dict[str, Any]:
        """Pre-built reflex for disk pressure."""
        return {
            "skip_cycles": 2,
            "sleep_multiplier": 1.5,
            "disable_sensors": ["system_hygiene", "improvement"],
            "pause_experience_extractor": True,
        }
