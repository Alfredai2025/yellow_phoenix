"""
🔭 Resource Pressure Sensor
Monitors CPU, RAM, disk, and YP process memory usage.
"""
import os
import time
import logging
import subprocess
import json
import math
from pathlib import Path
from typing import Dict, List, Any, Optional

from yp_autonomic.sensors import Sensor

logger = logging.getLogger("yp.autonomic.sensors.resource_pressure")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))
STATS_FILE = BASE_DIR / "data" / "resource_pressure_stats.json"
HYSTERESIS_FILE = BASE_DIR / "data" / "resource_pressure_hysteresis.json"
TREND_FILE = BASE_DIR / "data" / "resource_pressure_trend.json"
TREND_WINDOW = 5
MIN_SAMPLES = 30
Z_THRESHOLD = 3.0


class ResourcePressureSensor(Sensor):

    def _is_yellow_workload(self):
        """Check if high resource usage is from known Yellow benchmark/training."""
        try:
            import psutil
            yellow_keywords = ["benchmark", "train", "embed", "ingest", "arxiv", "hnsw_build"]
            for proc in psutil.process_iter(["pid", "name", "cmdline"]):
                try:
                    cmd = " ".join(proc.info["cmdline"] or [])
                    if any(k in cmd.lower() for k in yellow_keywords):
                        return True
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            return False
        except Exception:
            return False

    name = "resource_pressure"
    interval_seconds = 60

    def __init__(self):
        self._last_cpu_check = 0
        self._cpu_percent = 0.0
        self._stats = self._load_stats()
        self._hysteresis_state = self._load_hysteresis_state()
        self._trend_data = self._load_trend()

    def _load_stats(self) -> Dict[str, Dict[str, float]]:
        """Load per-metric Welford accumulators from JSON sidecar."""
        try:
            if STATS_FILE.exists():
                with open(STATS_FILE, "r") as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"Could not load resource pressure stats: {e}")
        return {
            "cpu": {"count": 0, "mean": 0.0, "M2": 0.0},
            "memory": {"count": 0, "mean": 0.0, "M2": 0.0},
            "disk": {"count": 0, "mean": 0.0, "M2": 0.0},
            "rss": {"count": 0, "mean": 0.0, "M2": 0.0},
        }

    def _save_stats(self):
        """Persist current Welford accumulators."""
        try:
            STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(STATS_FILE, "w") as f:
                json.dump(self._stats, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not save resource pressure stats: {e}")

    def _load_hysteresis_state(self) -> Dict[str, bool]:
        """Load hysteresis failing state from JSON sidecar."""
        try:
            if HYSTERESIS_FILE.exists():
                with open(HYSTERESIS_FILE, "r") as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"Could not load hysteresis state: {e}")
        return {"cpu": False, "memory": False, "disk": False, "rss": False}

    def _save_hysteresis_state(self):
        """Persist current hysteresis failing state."""
        try:
            HYSTERESIS_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(HYSTERESIS_FILE, "w") as f:
                json.dump(self._hysteresis_state, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not save hysteresis state: {e}")

    def _load_trend(self) -> Dict[str, List[float]]:
        """Load per-metric recent pressure readings from JSON sidecar."""
        try:
            if TREND_FILE.exists():
                with open(TREND_FILE, "r") as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"Could not load pressure trend data: {e}")
        return {}

    def _save_trend(self):
        """Persist current trend data."""
        try:
            TREND_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(TREND_FILE, "w") as f:
                json.dump(self._trend_data, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not save pressure trend data: {e}")

    def _update_trend(self, metric: str, value: float):
        """Record a new pressure reading for *metric*, keeping the last TREND_WINDOW values."""
        if metric not in self._trend_data:
            self._trend_data[metric] = []
        self._trend_data[metric].append(value)
        if len(self._trend_data[metric]) > TREND_WINDOW:
            self._trend_data[metric] = self._trend_data
