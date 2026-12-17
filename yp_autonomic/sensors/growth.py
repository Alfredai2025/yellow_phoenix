"""
🌱 Yellow Phoenix Growth Engine
Adaptive capability expansion — faithful Crystal port.

Logic (identical to Crystal):
1. Read last 30 events from SQLite
2. Extract finding.type from each
3. Compare against known set
4. If novel types found, emit capability_request finding
"""
import os
import json
import time
import logging
from pathlib import Path
from typing import Dict, List, Any, Set

from yp_autonomic.sensors import Sensor

logger = logging.getLogger("yp.autonomic.sensors.growth")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))
GROWTH_STATE_PATH = BASE_DIR / "data" / "growth_state.json"

# Known finding types — same concept as Crystal's `known` set
KNOWN = {
    "anomaly", "distress", "failure", "resource_request",
    "stale_pid", "temp_bloat", "log_bloat",
    "wal_bloat", "corruption", "db_bloat",
    "api_down", "api_unresponsive", "hnsw_missing", "hnsw_stale", "hnsw_corrupt",
    "cpu_critical", "cpu_pressure", "memory_critical", "memory_pressure",
    "disk_critical", "disk_pressure", "python_rss_high",
    "hash_quality_drop", "latency_regression", "embedding_shift",
    "cascade_miss_pattern", "threshold_drift",
    "unauthorized_patch", "self_mod_proposed", "dangerous_code", "syntax_error",
    "hardware_change",
    "event_hard_cap", "db_size_critical", "restart_storm",
    "hnsw_internal_corruption", "spectral_drift", "mesh_empty", "mesh_degraded", "stale_snapshot",
}


class GrowthSensor(Sensor):
    """Same function as CrystalGrowthEngine — adapted to SQLite events table."""

    name = "growth"
    interval_seconds = 60  # Same as Crystal: 60s sleep

    def __init__(self):
        self.known = set(KNOWN)
        self._load_state()
        logger.info("🌱 Growth Engine: Active")

    def _load_state(self):
        """Load previously learned types from disk."""
        try:
            if GROWTH_STATE_PATH.exists():
                state = json.loads(GROWTH_STATE_PATH.read_text())
                learned = set(state.get("learned_types", []))
                self.known.update(learned)
            else:
                self._save_state()
                logger.info("growth: soft-unknown (no baseline)")
        except Exception:
            self._save_state()
            logger.info("growth: soft-unknown (no baseline)")

    def _save_state(self):
        """Persist learned types to disk."""
        learned = self.known - KNOWN
        try:
            GROWTH_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
            GROWTH_STATE_PATH.write_text(json.dumps({
                "learned_types": sorted(learned),
                "total_known": len(self.known),
                "updated_at": time.time(),
            }, indent=2))
        except Exception:
            pass

    def sense(self) -> List[Dict[str, Any]]:
        """
        Same logic as Crystal.growth_loop() — minus the while True and time.sleep.
        The AutonomicAgent's 10s tick calls this every 60s (interval_seconds).
        """
        findings = []

        # Step 1: Read last 30 events from SQLite (same as Redis lrange)
        recent = self._read_distress_queue(limit=30)

        # Step 2: Extract finding.type from each (same as signal.type)
        signal_types = set()
        for item in recent:
            try:
                finding = json.loads(item.get("finding_json", "{}"))
                sig_type = finding.get("type", "unknown")
                signal_types.add(sig_type)
            except Exception:
                continue

        # Step 3: Compare against known set (SAME as Crystal)
        new_types = signal_types - self.known

        # Step 4: If novel types found, emit capability_request (SAME as Crystal publish)
        if new_types:
            logger.info("🆕 New signal types: " + str(new_types))
            for new_type in new_types:
                findings.append({
                    "severity": "MEDIUM",
                    "category": "growth",
                    "type": "capability_request",
                    "message": f"Novel signal type detected: '{new_type}'",
                    "target": new_type,
                    "auto_fixable": True,
                    "capability": new_type,
                    "source": "GROWTH_ENGINE",
                    "timestamp": time.time(),
                })
                # Add to known so we don't re-alert
                self.known.add(new_type)

            self._save_state()

        return findings

    def _read_distress_queue(self, limit: int = 30) -> List[Dict]:
        """Same as Redis lrange('mesh:distress_queue', 0, 30) — reads recent events."""
        try:
            from yp_autonomic.memory import _get_conn
            with _get_conn() as conn:
                rows = conn.execute(
                    "SELECT finding_json FROM events ORDER BY timestamp DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            logger.debug(f"Read distress queue failed: {e}")
            return []
