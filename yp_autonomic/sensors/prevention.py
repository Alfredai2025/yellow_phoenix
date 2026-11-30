"""
🔭 Prevention Sensor
Monitors system-wide safety: event hard cap, DB size, restart storms.
"""
import os
import time
import logging
from pathlib import Path
from typing import Dict, List, Any

from yp_autonomic.sensors import Sensor
from yp_autonomic.memory import AutonomicMemory, _get_conn

logger = logging.getLogger("yp.autonomic.sensors.prevention")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))


class PreventionSensor(Sensor):
    name = "prevention"
    interval_seconds = 60

    def __init__(self):
        self._memory = AutonomicMemory()
        self._event_cap = 500
        self._db_size_cap_mb = 3000
        self._restart_storm_window = 300
        self._restart_storm_threshold = 3

    def sense(self) -> List[Dict[str, Any]]:
        findings = []
        findings.extend(self._check_event_cap())
        findings.extend(self._check_db_size())
        findings.extend(self._check_restart_storm())
        return findings

    def _check_event_cap(self) -> List[Dict]:
        findings = []
        try:
            stats = self._memory.get_stats()
            open_count = stats.get("open_events", 0)
            if open_count > self._event_cap * 0.9:
                severity = "CRITICAL" if open_count > self._event_cap else "HIGH"
                findings.append({
                    "severity": severity,
                    "category": "prevention",
                    "type": "event_hard_cap",
                    "message": f"Open events: {open_count}/{self._event_cap}",
                    "target": "autonomic_memory",
                    "auto_fixable": True,
                    "open_events": open_count,
                    "cap": self._event_cap,
                })
        except Exception as e:
            logger.debug(f"Event cap check failed: {e}")
        return findings

    def _check_db_size(self) -> List[Dict]:
        findings = []
        try:
            db_path = BASE_DIR / "data" / "yp_autonomic.db"
            if db_path.exists():
                size_mb = db_path.stat().st_size / (1024 * 1024)
                if size_mb > self._db_size_cap_mb:
                    findings.append({
                        "severity": "HIGH",
                        "category": "prevention",
                        "type": "db_size_critical",
                        "message": f"Autonomic DB size: {size_mb:.1f} MB (cap: {self._db_size_cap_mb} MB)",
                        "target": str(db_path),
                        "auto_fixable": True,
                        "size_mb": round(size_mb, 1),
                        "cap_mb": self._db_size_cap_mb,
                    })
        except Exception as e:
            logger.debug(f"DB size check failed: {e}")
        return findings

    def _check_restart_storm(self) -> List[Dict]:
        findings = []
        try:
            from datetime import datetime, timedelta
            cutoff = (datetime.now() - timedelta(seconds=self._restart_storm_window)).isoformat()
            with _get_conn() as conn:
                restart_count = conn.execute(
                    "SELECT COUNT(*) FROM actions WHERE action_type = 'restart' AND timestamp > ?",
                    (cutoff,),
                ).fetchone()[0]
            if restart_count >= self._restart_storm_threshold:
                findings.append({
                    "severity": "CRITICAL",
                    "category": "prevention",
                    "type": "restart_storm",
                    "message": f"Restart storm: {restart_count} restarts in {self._restart_storm_window}s",
                    "target": "autonomic_agent",
                    "auto_fixable": False,
                    "restart_count": restart_count,
                    "window_seconds": self._restart_storm_window,
                })
        except Exception as e:
            logger.debug(f"Restart storm check failed: {e}")
        return findings
