"""Cortex-facing event-driven sensor wrapper (Phase 5)."""
import os
import time
import logging
from pathlib import Path
from typing import Dict, Any, List

logger = logging.getLogger("yp.autonomic.cortex.event_sensor")


class EventDrivenSensor:
    """Poll filesystem paths for changes and emit events."""

    def __init__(self, watch_paths: List[str], cooldown_sec: float = 5.0):
        self.watch_paths = [Path(p) for p in watch_paths]
        self.cooldown_sec = cooldown_sec
        self._last_mtime: Dict[str, float] = {}
        self._last_scan = 0.0

    def _scan(self) -> List[Dict[str, Any]]:
        events = []
        now = time.time()
        for base_path in self.watch_paths:
            if not base_path.exists():
                continue
            for root, _dirs, files in os.walk(base_path):
                for f in files:
                    p = Path(root) / f
                    try:
                        mtime = p.stat().st_mtime
                    except OSError:
                        continue
                    key = str(p)
                    if key in self._last_mtime and self._last_mtime[key] != mtime:
                        events.append({
                            "type": "file_change",
                            "path": key,
                            "mtime": mtime,
                        })
                    self._last_mtime[key] = mtime
        self._last_scan = now
        return events

    def poll(self) -> List[Dict[str, Any]]:
        # Rate-limit scans
        if time.time() - self._last_scan < self.cooldown_sec:
            return []
        return self._scan()
