"""Lid state sensor for thermal protection on macOS."""

import logging
import subprocess
import time
from typing import List, Dict

logger = logging.getLogger("yp.autonomic.sensors.lid")


class LidSensor:
    """Monitor MacBook lid state. CRITICAL when closed (thermal protection)."""

    def __init__(self, name: str = "lid_state"):
        self.name = name
        self.interval_seconds = 30
        self._last_state = None
        self._check_interval = 30.0
        self._last_check = 0.0

    def sense(self) -> List[Dict]:
        # 2026-12-01: headless servers have no clamshell - stay quiet (was 868 ioreg errors)
        import sys as _sys
        if _sys.platform != "darwin":
            return []
        now = time.time()
        if now - self._last_check < self._check_interval:
            return []
        self._last_check = now

        try:
            result = subprocess.run(
                ["ioreg", "-r", "-k", "AppleClamshellState"],
                capture_output=True, text=True, timeout=5
            )
            closed = "AppleClamshellState = Yes" in result.stdout

            if closed != self._last_state:
                self._last_state = closed
                if closed:
                    logger.warning("LID CLOSED — thermal protection triggered")
                    return [{
                        "severity": "CRITICAL",
                        "type": "thermal_closed",
                        "message": "Lid closed - thermal protection active",
                        "category": "thermal",
                        "lid_closed": True,
                    }]
                else:
                    logger.info("LID OPENED — resuming normal operation")
                    return [{
                        "severity": "LOW",
                        "type": "thermal_open",
                        "message": "Lid opened - resuming normal operation",
                        "category": "thermal",
                        "lid_closed": False,
                    }]
            return []
        except Exception as e:
            logger.warning(f"Lid sensor error: {e}")
            return []
