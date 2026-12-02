"""
🔭 Resource Pressure Sensor
Monitors CPU, RAM, disk, and YP process memory usage.
"""
import os
import time
import logging
import subprocess
from pathlib import Path
from typing import Dict, List, Any

from yp_autonomic.sensors import Sensor

logger = logging.getLogger("yp.autonomic.sensors.resource_pressure")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))


class ResourcePressureSensor(Sensor):

    def _is_yellow_workload(self):
        """Check if high resource usage is from known Yellow benchmark/training."""
        try:
            import psutil
            yellow_keywords = ["benchmark", "train", "embed", "ingest", "arxiv", "hnsw_build"]
            for proc in psutil.process_iter(["pid", "name", "cmdline"]):
                try:
                    cmd = " ".join(proc.info["cmdline"] or [])
                    if any(k in cmd.lower() for k in yellow_keywords):
                        return True
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            return False
        except Exception:
            return False

    name = "resource_pressure"
    interval_seconds = 60

    def __init__(self):
        self._last_cpu_check = 0
        self._cpu_percent = 0.0

    def sense(self) -> List[Dict[str, Any]]:
        findings = []
        findings.extend(self._check_cpu())
        findings.extend(self._check_memory())
        findings.extend(self._check_disk())
        findings.extend(self._check_process_rss())
        return findings

    def _check_cpu(self) -> List[Dict]:
        findings = []
        try:
            # Use top for 1-second sample (macOS compatible)
            result = subprocess.run(
                ["top", "-l", "2", "-n", "0", "-s", "1"],
                capture_output=True, text=True, timeout=5
            )
            lines = result.stdout.splitlines()
            for line in lines:
                if "CPU usage" in line:
                    parts = line.split()
                    user = float(parts[2].rstrip("%"))
                    sys = float(parts[4].rstrip("%"))
                    total = user + sys
                    if total > 90:
                        findings.append({
                            "severity": "HIGH",
                            "category": "resource",
                            "type": "cpu_critical",
                            "message": f"CPU usage: {total:.1f}% (user={user:.1f}%, sys={sys:.1f}%)",
                            "target": "cpu",
                            "auto_fixable": False,
                            "cpu_percent": round(total, 1),
                        })
                    elif total > 70:
                        findings.append({
                            "severity": "MEDIUM",
                            "category": "resource",
                            "type": "cpu_pressure",
                            "message": f"CPU usage: {total:.1f}%",
                            "target": "cpu",
                            "auto_fixable": False,
                            "cpu_percent": round(total, 1),
                        })
                    break
        except Exception as e:
            logger.debug(f"CPU check failed: {e}")
        return findings

    def _check_memory(self) -> List[Dict]:
        findings = []
        try:
            result = subprocess.run(
                ["vm_stat"],
                capture_output=True, text=True, timeout=5
            )
            lines = result.stdout.splitlines()
            page_size = 4096  # macOS default
            free_pages = 0
            active_pages = 0
            inactive_pages = 0
            wired_pages = 0
            for line in lines:
                if "page size of" in line:
                    page_size = int(line.split("page size of ")[1].split()[0])
                elif "Pages free:" in line:
                    free_pages = int(line.split(":")[1].strip().rstrip("."))
                elif "Pages active:" in line:
                    active_pages = int(line.split(":")[1].strip().rstrip("."))
                elif "Pages inactive:" in line:
                    inactive_pages = int(line.split(":")[1].strip().rstrip("."))
                elif "Pages wired down:" in line:
                    wired_pages = int(line.split(":")[1].strip().rstrip("."))

            total_pages = free_pages + active_pages + inactive_pages + wired_pages
            used_pages = active_pages + inactive_pages + wired_pages
            if total_pages > 0:
                used_percent = (used_pages / total_pages) * 100
                if used_percent > 95:
                    findings.append({
                        "severity": "CRITICAL",
                        "category": "resource",
                        "type": "memory_critical",
                        "message": f"Memory usage: {used_percent:.1f}%",
                        "target": "memory",
                        "auto_fixable": False,
                        "memory_percent": round(used_percent, 1),
                    })
                elif used_percent > 85:
                    findings.append({
                        "severity": "HIGH",
                        "category": "resource",
                        "type": "memory_pressure",
                        "message": f"Memory usage: {used_percent:.1f}%",
                        "target": "memory",
                        "auto_fixable": False,
                        "memory_percent": round(used_percent, 1),
                    })
        except Exception as e:
            logger.debug(f"Memory check failed: {e}")
        return findings

    def _check_disk(self) -> List[Dict]:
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
                    used_percent_str = parts[4].rstrip("%")
                    try:
                        used_percent = int(used_percent_str)
                        if used_percent > 95:
                            findings.append({
                                "severity": "CRITICAL",
                                "category": "resource",
                                "type": "disk_critical",
                                "message": f"Disk usage: {used_percent}%",
                                "target": str(BASE_DIR),
                                "auto_fixable": False,
                                "disk_percent": used_percent,
                            })
                        elif used_percent > 85:
                            findings.append({
                                "severity": "HIGH",
                                "category": "resource",
                                "type": "disk_pressure",
                                "message": f"Disk usage: {used_percent}%",
                                "target": str(BASE_DIR),
                                "auto_fixable": False,
                                "disk_percent": used_percent,
                            })
                    except ValueError:
                        pass
        except Exception as e:
            logger.debug(f"Disk check failed: {e}")
        return findings

    def _check_process_rss(self) -> List[Dict]:
        findings = []
        try:
            result = subprocess.run(
                ["ps", "-o", "rss=", "-p", str(os.getpid())],
                capture_output=True, text=True, timeout=2
            )
            rss_kb = int(result.stdout.strip())
            rss_mb = rss_kb / 1024
            if rss_mb > 768:
                findings.append({
                    "severity": "HIGH",
                    "category": "resource",
                    "type": "python_rss_high",
                    "message": f"YP process RSS: {rss_mb:.1f} MB",
                    "target": f"pid_{os.getpid()}",
                    "auto_fixable": False,
                    "rss_mb": round(rss_mb, 1),
                })
            elif rss_mb > 384:
                findings.append({
                    "severity": "MEDIUM",
                    "category": "resource",
                    "type": "python_rss_high",
                    "message": f"YP process RSS: {rss_mb:.1f} MB",
                    "target": f"pid_{os.getpid()}",
                    "auto_fixable": False,
                    "rss_mb": round(rss_mb, 1),
                })
        except Exception as e:
            logger.debug(f"Process RSS check failed: {e}")
        return findings
