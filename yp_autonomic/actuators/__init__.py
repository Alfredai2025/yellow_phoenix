"""
🔧 Yellow Phoenix Autonomic Actuators
"""
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any

logger = logging.getLogger("yp.autonomic.actuators")


class Actuator(ABC):
    name: str = "base"

    @abstractmethod
    def execute(self, target: str, context: Dict[str, Any]) -> Dict[str, Any]:
        pass


class DummyActuator(Actuator):
    """Smoke-test actuator that logs and returns success."""
    name = "dummy"

    def execute(self, target: str, context: Dict[str, Any]) -> Dict[str, Any]:
        action_type = context.get("action_type", "unknown")
        logger.info(f"[DUMMY ACTUATOR] {action_type} on {target}")
        return {
            "success": True,
            "message": f"Dummy executed {action_type} on {target}",
            "before_state": {"target": target},
            "after_state": {"executed": True},
        }


from .process import ProcessActuator
from .database import DatabaseActuator
from .notify import NotifyActuator
from .experiment import ExperimentActuator
from .rebuild_hnsw import RebuildHNSWActuator

__all__ = ["Actuator", "DummyActuator", "ProcessActuator", "DatabaseActuator", "NotifyActuator", "ExperimentActuator", "RebuildHNSWActuator", "AutoRewireActuator", "CoolActuator", "CleanDiskActuator", "ReleaseMemoryActuator", "ThrottleActuator"]

from .auto_rewire import AutoRewireActuator
from .cool import CoolActuator
from .clean_disk import CleanDiskActuator
from .release_memory import ReleaseMemoryActuator
from .throttle import ThrottleActuator
