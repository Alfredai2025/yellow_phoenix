"""Disk cleanup actuator — purge old logs, rotated backups, and sandbox temp files."""

import logging
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Any, Optional
from yp_autonomic.actuators import Actuator

logger = logging.getLogger("yp.autonomic.actuators.clean_disk")


class CleanDiskActuator(Actuator):
    """Respond to disk_pressure by cleaning ephemeral files.

    Safety invariants (2026-12-16 diskfix):
    - Never touches live files; only `*.bak.*`, old soak logs, `data/tmp`, `/tmp/yp_evo_*`.
    - Always keeps the newest 2 `.bak.*` copies per base file, and only deletes
      backups beyond those 2 that are older than 3 days.
    """

    name = "clean_disk"

    def execute(self, target: str = "", context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ctx = context or {}
        severity = ctx.get("severity", "MEDIUM")
        reason = ctx.get("reason") or ctx.get("type", "disk_pressure")
        base_dir = Path(
            ctx.get("project_root")
            or os.getenv("YP_BASE_DIR", str(Path.home() / "yellow_phoenix"))
        )
        logger.warning(f"[CLEAN_DISK] Triggered: {reason} (severity={severity}, root={base_dir})")

        now = time.time()
        freed_mb = 0.0
        cleaned = []

        def _remove(path: Path):
            nonlocal freed_mb
            try:
                size = path.stat().st_size
                path.unlink()
                freed_mb += size / (1024 * 1024)
                cleaned.append(str(path))
            except OSError as e:
                logger.warning(f"[CLEAN_DISK] Could not remove {path}: {e}")

        if base_dir.exists():
            # 1. Old soak logs (>7 days)
            logs_dir = base_dir / "logs" / "soak" / "old"
            if logs_dir.exists():
                cutoff = now - 7 * 86400
                for f in logs_dir.iterdir():
                    if f.is_file() and not f.is_symlink() and f.stat().st_mtime < cutoff:
                        _remove(f)

            # 2. Rotated .bak.* files: keep newest 2 per base file; prune older (>3 days)
            groups = defaultdict(list)
            for bak in base_dir.rglob("*.bak.*"):
                if not bak.is_file() or bak.is_symlink():
                    continue
                base_name = bak.name.split(".bak.", 1)[0]
                groups[(bak.parent, base_name)].append(bak)

            bak_cutoff = now - 3 * 86400
            for group_files in groups.values():
                group_files.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
                for old_bak in group_files[2:]:
                    if old_bak.stat().st_mtime < bak_cutoff:
                        _remove(old_bak)

            # 3. Temp benchmark outputs
            tmp_dir = base_dir / "data" / "tmp"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
                tmp_dir.mkdir(exist_ok=True)
                logger.info("[CLEAN_DISK] data/tmp/ cleared")

        # 4. Detached evolution sandbox tempdirs in /tmp (>24h old)
        tmp_root = Path("/tmp")
        evo_cutoff = now - 86400
        for evo in tmp_root.glob("yp_evo_*"):
            try:
                if evo.is_symlink() or not evo.is_dir():
                    continue
                if evo.stat().st_mtime < evo_cutoff:
                    size_b = sum(f.stat().st_size for f in evo.rglob("*") if f.is_file())
                    shutil.rmtree(evo)
                    freed_mb += size_b / (1024 * 1024)
                    cleaned.append(str(evo))
            except OSError as e:
                logger.warning(f"[CLEAN_DISK] Could not remove {evo}: {e}")

        logger.info(f"[CLEAN_DISK] Freed {freed_mb:.1f} MB, removed {len(cleaned)} files")
        return {
            "success": True,
            "action": "clean_disk",
            "freed_mb": round(freed_mb, 2),
            "files_removed": len(cleaned),
            "severity": severity,
        }
