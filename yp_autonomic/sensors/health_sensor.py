"""
Health sensor: monitor system vitals and emit alerts.
"""

import os
import time
import psutil
from typing import Dict, List, Optional


class HealthSensor:
    def __init__(self, cpu_threshold: float = 90.0, memory_threshold: float = 90.0, disk_threshold: float = 90.0):
        self.cpu_threshold = cpu_threshold
        self.memory_threshold = memory_threshold
        self.disk_threshold = disk_threshold

    def sample(self) -> Dict[str, float]:
        """Sample current system vitals."""
        return {
            "timestamp": time.time(),
            "cpu_percent": psutil.cpu_percent(interval=0.1),
            "memory_percent": psutil.virtual_memory().percent,
            "disk_percent": psutil.disk_usage("/").percent,
        }

    def check_thresholds(self) -> List[str]:
        """Check vitals against thresholds and return alerts."""
        metrics = self.sample()
        alerts = []
        if metrics["cpu_percent"] > self.cpu_threshold:
            alerts.append(f"CPU {metrics['cpu_percent']:.1f}% > {self.cpu_threshold}%")
        if metrics["memory_percent"] > self.memory_threshold:
            alerts.append(f"Memory {metrics['memory_percent']:.1f}% > {self.memory_threshold}%")
        if metrics["disk_percent"] > self.disk_threshold:
            alerts.append(f"Disk {metrics['disk_percent']:.1f}% > {self.disk_threshold}%")
        return alerts
