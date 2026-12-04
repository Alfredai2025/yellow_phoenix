"""
Query Load Sensor
Detects active query traffic and signals the agent to throttle non-critical sensors.
"""
import json
import logging
import time
import os
from pathlib import Path
from typing import List, Dict, Any

from yp_autonomic.sensors import Sensor

BASE = Path(os.getenv("YP_BASE_DIR", str(Path.home() / "yellow_phoenix")))

logger = logging.getLogger(__name__)


class QueryLoadSensor(Sensor):
    name = "query_load"
    interval_seconds = 10  # Check every 10s

    def __init__(self):
        self.log_path = BASE / "data" / "query_log.jsonl"
        self.last_count = 0
        self.last_check = 0.0
        self._unknown_logged = False  # ensure "unknown" reason is logged once per run

    def sense(self) -> List[Dict[str, Any]]:
        findings = []
        now = time.time()

        # Count queries in last 30s from query_log.jsonl
        recent = 0
        if self.log_path.exists():
            try:
                with open(self.log_path, "r") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                            ts = entry.get("timestamp", 0)
                            if now - ts < 30:
                                recent += 1
                        except Exception:
                            pass
            except Exception as e:
                return findings  # Can't read log; stay silent

        # Also check if a benchmark PID file exists
        bench_running = any(
            (BASE / f).exists()
            for f in [".pid_bench_unified", ".pid_bench_10k", ".pid_bench_para"]
        )

        qps = recent / 30.0
        # Clamp score to a bounded [0, 1] range (10 qps → score 1.0)
        score = min(1.0, max(0.0, qps / 10.0))

        if recent == 0:
            # Emit a neutral "unknown" status when no queries are seen
            findings.append({
                "severity": "UNKNOWN",
                "category": "query_load",
                "type": "unknown",
                "message": "No queries detected in the last 30s; load status unknown.",
                "auto_fixable": False,
                "target": "soak",
                "meta": {"qps": qps, "bench_running": bench_running, "score": score},
            })
            if not self._unknown_logged:
                logger.info("Query load unknown: no queries in the last 30s. Reason logged once per run.")
                self._unknown_logged = True
        elif qps > 5.0 or bench_running:
            findings.append({
                "severity": "MEDIUM",
                "category": "query_load",
                "type": "high_qps",
                "message": f"High query load: {qps:.1f} qps, bench_running={bench_running}",
                "auto_fixable": True,
                "target": "soak",
                "meta": {"qps": qps, "bench_running": bench_running, "score": score},
            })

        self.last_count = recent
        self.last_check = now

        return findings
