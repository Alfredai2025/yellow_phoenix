"""Disk cleanup actuator — purge old logs and temp files."""

import logging
import shutil
import time
from pathlib import Path
from typing import Dict, Any
from yp_autonomic.actuators import Actuator

logger = logging.getLogger("yp.autonomic.actuators.clean_disk")


class CleanDiskActuator(Actuator):
    """Respond to disk_pressure by cleaning ephemeral files."""

    def __init__(self):
        self.name = "clean_disk"

    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        severity = context.get("severity", "MEDIUM")
        reason = context.get("reason", "disk_pressure")
        base_dir = Path(context.get("project_root", "."))
        logger.warning(f"[CLEAN_DISK] Triggered: {reason} (severity={severity})")

        freed_mb = 0.0
        cleaned = []

        # 1. Old soak logs (>7 days)
        logs_dir = base_dir / "logs" / "soak" / "old"
        if logs_dir.exists():
            cutoff = time.time() - 7 * 86400
            for f in logs_dir.iterdir():
                if f.is_file() and f.stat().st_mtime < cutoff:
                    size = f.stat().st_size
                    f.unlink()
                    freed_mb += size / (1024 * 1024)
                    cleaned.append(str(f.name))

        # 2. .bak files older than 3 days
        for bak in base_dir.rglob("*.bak.*"):
            if bak.is_file() and time.time() - bak.stat().st_mtime > 3 * 86400:
                size = bak.stat().st_size
                bak.unlink()
                freed_mb += size / (1024 * 1024)
                cleaned.append(str(bak.name))

        # 3. Temp benchmark outputs
        tmp_dir = base_dir / "data" / "tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(exist_ok=True)
            logger.info("[CLEAN_DISK] tmp/ cleared")

        logger.info(f"[CLEAN_DISK] Freed {freed_mb:.1f} MB, removed {len(cleaned)} files")
        return {
            "success": True,
            "action": "clean_disk",
            "freed_mb": round(freed_mb, 2),
            "files_removed": len(cleaned),
            "severity": severity,
        }
