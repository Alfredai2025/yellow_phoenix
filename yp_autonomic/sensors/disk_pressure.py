"""Disk pressure sensor with autonomic throttle signal."""
import shutil
import os
from typing import Dict, Any


class DiskPressureSensor:
    def __init__(self, path: str = "/Users/mac", threshold_pct: float = 80.0, critical_pct: float = 90.0):
        self.path = path
        self.threshold_pct = threshold_pct
        self.critical_pct = critical_pct

    def read(self) -> Dict[str, Any]:
        try:
            usage = shutil.disk_usage(self.path)
            total, used, free = usage.total, usage.used, usage.free
            pct = (used / total) * 100.0 if total > 0 else 0.0
            return {
                "total_gb": round(total / (1024**3), 2),
                "used_gb": round(used / (1024**3), 2),
                "free_gb": round(free / (1024**3), 2),
                "pct": round(pct, 2),
                "pressure": "critical" if pct >= self.critical_pct else ("high" if pct >= self.threshold_pct else "normal"),
                "throttle": pct >= self.threshold_pct,
                "ok": True,
            }
        except Exception as e:
            return {"ok": False, "error": str(e), "pct": 0.0, "pressure": "unknown", "throttle": False}

    def throttle_advice(self) -> Dict[str, Any]:
        """Return advice dict for the autonomic loop."""
        state = self.read()
        return {
            "sensor": "disk_pressure",
            "throttle": state.get("throttle", False),
            "pressure": state.get("pressure", "unknown"),
            "pct": state.get("pct", 0.0),
            "free_gb": state.get("free_gb", 0.0),
            "action": "skip_ingest" if state.get("pressure") == "critical" else ("reduce_batch" if state.get("throttle") else "normal"),
        }
