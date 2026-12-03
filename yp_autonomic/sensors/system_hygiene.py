"""
🔭 System Hygiene Sensor
Detects stale processes, temp file bloat, and old log files.
"""
import os
import time
import json
import hashlib
import logging
import subprocess
from pathlib import Path
from typing import Dict, List, Any

from yp_autonomic.sensors import Sensor

logger = logging.getLogger("yp.autonomic.sensors.system_hygiene")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))
LEDGER_FILE = BASE_DIR / "data" / "system_hygiene_ledger.json"


class SystemHygieneSensor(Sensor):
    name = "system_hygiene"
    interval_seconds = 60

    def __init__(self):
        self._stale_threshold_seconds = 3600  # 1 hour
        self._ledger_file = LEDGER_FILE
        self._ledger = self._load_ledger()

    def _load_ledger(self) -> Dict[str, Dict]:
        """Load the persistent finding ledger from disk."""
        if self._ledger_file.exists():
            try:
                with open(self._ledger_file, "r") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning("Failed to load hygiene ledger: %s", e)
        return {}

    def _save_ledger(self):
        """Persist the current ledger to disk."""
        try:
            self._ledger_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self._ledger_file, "w") as f:
                json.dump(self._ledger, f, indent=2)
        except Exception as e:
            logger.error("Failed to save hygiene ledger: %s", e)

    def _finding_hash(self, finding: Dict) -> str:
        """Return a stable hash for a finding based on its identity fields."""
        # Use the same signature as before: (type, target, severity)
        sig = (finding.get("type"), finding.get("target"), finding.get("severity"))
        return hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()

    def sense(self) -> List[Dict[str, Any]]:
        findings = []
        findings.extend(self._check_stale_processes())
        findings.extend(self._check_temp_files())
        findings.extend(self._check_old_logs())

        new_findings = []
        seen_hashes = set()

        for f in findings:
            h = self._finding_hash(f)
            seen_hashes.add(h)

            if h in self._ledger:
                # Recurrence: increment suppressed counter and emit status "ok"
                self._ledger[h]["suppressed"] += 1
                suppressed = self._ledger[h]["suppressed"]
                logger.info(
                    "Suppressed duplicate hygiene finding %s (count: %d)",
                    h,
                    suppressed,
                )
                ok_finding = f.copy()
                ok_finding["severity"] = "OK"
                ok_finding["status"] = "ok"
                ok_finding["suppressed_count"] = suppressed
                ok_finding["message"] = f"[SUPPRESSED x{suppressed}] {f['message']}"
                new_findings.append(ok_finding)
            else:
                # First occurrence: record and emit as-is
                self._ledger[h] = {
                    "suppressed": 0,
                    "first_seen": time.time(),
                    "signature": (f.get("type"), f.get("target"), f.get("severity")),
                }
                f["status"] = "new"
                new_findings.append(f)

        # Forget findings that disappeared so they can be re-emitted later
        for h in list(self._ledger.keys()):
            if h not in seen_hashes:
                del self._ledger[h]

        self._save_ledger()
        return new_findings

    def _check_stale_processes(self) -> List[Dict]:
        findings = []
        try:
            result = subprocess.run(
                ["pgrep", "-f", "python.*yellow_phoenix"],
                capture_output=True, text=True, timeout=10
            )
            if result.returncode == 0:
                pids = [p.strip() for p in result.stdout.strip().split("\n") if p.strip()]
                my_pid = str(os.getpid())
                for pid in pids:
                    if pid == my_pid:
                        continue
                    try:
                        # Check process age via ps
                        ps_result = subprocess.run(
                            ["ps", "-p", pid, "-o", "etime="],
                            capture_output=True, text=True, timeout=4
                        )
                        etime = ps_result.stdout.strip()
                        # Simple heuristic: if etime contains '-' it's days old
                        if "-" in etime or etime.count(":") >= 2:
                            findings.append({
                                "severity": "MEDIUM",
                                "category": "hygiene",
                                "type": "stale_pid",
                                "message": f"Stale YP process PID {pid} running for {etime}",
                                "target": pid,
                                "auto_fixable": True,
                            })
                    except Exception:
                        pass
        except Exception as e:
            logger.debug(f"Stale process check failed: {e}")
        return findings

    def _check_temp_files(self) -> List[Dict]:
        findings = []
        temp_dirs = [Path("/tmp"), BASE_DIR / "tmp", BASE_DIR / "data" / "tmp"]
        for temp_dir in temp_dirs:
            if not temp_dir.exists():
                continue
            try:
                total_size = 0
                file_count = 0
                for f in temp_dir.iterdir():
                    if f.is_file():
                        try:
                            age = time.time() - f.stat().st_mtime
                            if age > 86400:  # older than 1 day
                                total_size += f.stat().st_size
                                file_count += 1
                        except Exception:
                            pass
                if total_size > 100 * 1024 * 1024:  # 100 MB
                    findings.append({
                        "severity": "HIGH",
                        "category": "hygiene",
                        "type": "temp_bloat",
                        "message": f"Temp files in {temp_dir}: {file_count} files, {total_size / (1024*1024):.1f} MB",
                        "target": str(temp_dir),
                        "auto_fixable": True,
                        "file_count": file_count,
                        "size_mb": round(total_size / (1024 * 1024), 1),
                    })
            except Exception as e:
                logger.debug(f"Temp check failed for {temp_dir}: {e}")
        return findings

    def _check_old_logs(self) -> List[Dict]:
        findings = []
        log_dir = BASE_DIR / "logs"
        if not log_dir.exists():
            return findings
        try:
            total_size = 0
            old_count = 0
            for f in log_dir.iterdir():
                if f.is_file() and f.suffix == ".log":
                    age_days = (time.time() - f.stat().st_mtime) / 86400
                    size = f.stat().st_size
                    if age_days > 7:
                        total_size += size
                        old_count += 1
            if total_size > 500 * 1024 * 1024:  # 500 MB
                findings.append({
                    "severity": "MEDIUM",
                    "category": "hygiene",
                    "type": "log_bloat",
                    "message": f"Old log files: {old_count} files, {total_size / (1024*1024):.1f} MB",
                    "target": str(log_dir),
                    "auto_fixable": True,
                    "file_count": old_count,
                    "size_mb": round(total_size / (1024 * 1024), 1),
                })
        except Exception as e:
            logger.debug(f"Log check failed: {e}")
        return findings
