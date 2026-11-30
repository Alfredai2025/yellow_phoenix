"""
💾 Disk Pressure Immunity — Phase 6B Immune System
Monitors disk space and pauses ingestion when critical.
"""
import os
import time
import logging
import subprocess
from pathlib import Path
from typing import Dict, Any, List

logger = logging.getLogger("yp.autonomic.immune.disk")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))


class DiskPressureImmunity:
    """Monitors disk and creates halt flag when critical."""

    def __init__(self):
        self._last_check = 0
        self._check_interval = 60
        self._halt_flag = BASE_DIR / ".halt_ingestion"

    def start(self):
        logger.info("💾 DiskPressureImmunity started")

    def stop(self):
        logger.info("💾 DiskPressureImmunity stopped")

    def check(self) -> List[Dict[str, Any]]:
        """Return findings if disk pressure detected."""
        now = time.time()
        if now - self._last_check < self._check_interval:
            return []
        self._last_check = now

        findings = []
        try:
            result = subprocess.run(
                ["df", "-h", str(BASE_DIR)],
                capture_output=True, text=True, timeout=5
            )
            lines = result.stdout.strip().splitlines()
            if len(lines) >= 2:
                parts = lines[1].split()
                if len(parts) >= 5:
                    used = int(parts[4].rstrip("%"))
                    available_gb = self._parse_size(parts[3])

                    if used > 95 or (available_gb is not None and available_gb < 2):
                        findings.append({
                            "severity": "CRITICAL",
                            "category": "resource",
                            "type": "disk_critical",
                            "message": f"Disk critical: {used}% used, {available_gb:.1f} GB free",
                            "target": str(BASE_DIR),
                            "auto_fixable": True,
                            "disk_percent": used,
                            "available_gb": round(available_gb, 1) if available_gb else None,
                        })
                        self._halt_flag.write_text(f"Disk critical at {time.time()}")
                    elif used > 90:
                        findings.append({
                            "severity": "HIGH",
                            "category": "resource",
                            "type": "disk_pressure",
                            "message": f"Disk pressure: {used}% used",
                            "target": str(BASE_DIR),
                            "auto_fixable": False,
                            "disk_percent": used,
                        })
                    elif used > 85:
                        findings.append({
                            "severity": "MEDIUM",
                            "category": "resource",
                            "type": "disk_warning",
                            "message": f"Disk warning: {used}% used",
                            "target": str(BASE_DIR),
                            "auto_fixable": False,
                            "disk_percent": used,
                        })
        except Exception as e:
            logger.debug(f"Disk check failed: {e}")
        return findings

    def _parse_size(self, size_str: str) -> float:
        """Parse df size string to GB."""
        size_str = size_str.strip()
        # macOS df -h reports Gi/Mi; Linux reports G/M. Normalize.
        if size_str.endswith("Gi"):
            return float(size_str[:-2])
        elif size_str.endswith("G"):
            return float(size_str[:-1])
        elif size_str.endswith("Ti"):
            return float(size_str[:-2]) * 1024
        elif size_str.endswith("T"):
            return float(size_str[:-1]) * 1024
        elif size_str.endswith("Mi"):
            return float(size_str[:-2]) / 1024
        elif size_str.endswith("M"):
            return float(size_str[:-1]) / 1024
        return 0.0

    def clear_halt(self):
        """Remove halt flag if disk recovers."""
        if self._halt_flag.exists():
            self._halt_flag.unlink()
            logger.info("💾 DiskPressureImmunity: halt flag cleared")
