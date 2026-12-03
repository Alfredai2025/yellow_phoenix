"""
🔭 Yellow Phoenix Autonomic Sensors
"""
import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Any

logger = logging.getLogger("yp.autonomic.sensors")


class Sensor(ABC):
    """Base class for all autonomic sensors."""
    name: str = "base"
    interval_seconds: int = 60

    @abstractmethod
    def sense(self) -> List[Dict[str, Any]]:
        """Return list of findings. Each finding must have 'severity' and 'type'."""
        pass


class DummySensor(Sensor):
    """Smoke-test sensor that always reports a finding."""
    name = "dummy"
    interval_seconds = 10

    def __init__(self, severity: str = "LOW", finding_type: str = "dummy_check"):
        self.severity = severity
        self.finding_type = finding_type
        self._cycle = 0

    def sense(self) -> List[Dict[str, Any]]:
        self._cycle += 1
        if self._cycle % 3 == 0:
            return []
        return [{
            "severity": self.severity,
            "category": "test",
            "type": self.finding_type,
            "message": f"Dummy sensor cycle {self._cycle}",
            "auto_fixable": True,
            "target": "dummy_target",
        }]

# --- Submodule sensors (auto-wired) ---
from .wiring_health import WiringHealthSensor
from .geometric_health import GeometricHealthSensor
from .database_health import DatabaseHealthSensor
from .encoder_drift import EncoderDriftSensor
from .event_driven import (EventDrivenSensor, FileSystemSensor,
                           WalWatchSensor, FailedUnitsSensor)
from .growth import GrowthSensor
from .improvement import ImprovementSensor
from .lid_sensor import LidSensor
from .module_discovery import ModuleDiscoverySensor
from .prevention import PreventionSensor
from .query_load import QueryLoadSensor
from .resource_pressure import ResourcePressureSensor
from .safety_guardian import SafetyGuardianSensor
from .service_health import ServiceHealthSensor
from .system_hygiene import SystemHygieneSensor
from .disk_pressure import DiskPressureSensor

__all__ = [
    "Sensor", "DummySensor",
    "WiringHealthSensor", "GeometricHealthSensor", "DatabaseHealthSensor",
    "EncoderDriftSensor", "EventDrivenSensor", "FileSystemSensor",
    "WalWatchSensor", "FailedUnitsSensor",
    "GrowthSensor", "ImprovementSensor", "LidSensor",
    "ModuleDiscoverySensor", "PreventionSensor", "QueryLoadSensor",
    "ResourcePressureSensor", "SafetyGuardianSensor",
    "ServiceHealthSensor", "SystemHygieneSensor", "DiskPressureSensor",
]
