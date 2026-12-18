"""
🔭 Resource Pressure Sensor
Monitors CPU, RAM, disk, and YP process memory usage.
"""
import os
import time
import logging
import subprocess
import json
from pathlib import Path
from typing import Dict, List, Any

from yp_autonomic.sensors import Sensor

logger = logging.getLogger("yp.autonomic.sensors.resource_pressure")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))
SIDECAR_DIR = BASE_DIR / "sidecars"
ACCUMULATOR_SIDECAR = SIDECAR_DIR / "resource_pressure_accumulator.json"
BREACH_COUNTER_SIDECAR = SIDECAR_DIR / "resource_pressure_breach_counter.json"
PRESSURE_TREND_SIDECAR = SIDECAR_DIR / "resource_pressure_trend.json"
TREND_WINDOW = 5

# ── rate-of-change veto state ──────────────────────────────────────────
_LAST_READING_SIDECAR = SIDECAR_DIR / "resource_pressure_last_reading.json"

# ── deadband + asymmetric-decay baseline sidecar ───────────────────────
_BASELINE_SIDECAR = SIDECAR_DIR / "resource_pressure_baseline.json"

# ── dual-window divergence gate sidecar ────────────────────────────────
_DUAL_WINDOW_SIDECAR = SIDECAR_DIR / "resource_pressure_dual_window.json"
DUAL_WINDOW_N = 6
DUAL_WINDOW_SHORT = 2
DUAL_WINDOW_ACCEL_FACTOR = 1.05


def _read_last_reading() -> float:
    """Return the last persisted reading, or 0.0 if no sidecar exists."""
    try:
        data = json.loads(_LAST_READING_SIDECAR.read_text())
        return float(data.get("reading", 0.0))
    except Exception:
        return 0.0


def _persist_last_reading(reading: float) -> None:
    """Write the current reading to the sidecar for next-run delta comparison."""
    try:
        SIDECAR_DIR.mkdir(parents=True, exist_ok=True)
        _LAST_READING_SIDECAR.write_text(json.dumps({"reading": reading}))
    except Exception:
        pass


def _read_baseline() -> float:
    """Return the persisted baseline, or 0.0 if no sidecar exists."""
    try:
        data = json.loads(_BASELINE_SIDECAR.read_text())
        return float(data.get("baseline", 0.0))
    except Exception:
        return 0.0


def _persist_baseline(baseline: float) -> None:
    """Write the updated baseline to the sidecar."""
    try:
        SIDECAR_DIR.mkdir(parents=True, exist_ok=True)
        _BASELINE_SIDECAR.write_text(json.dumps({"baseline": baseline}))
    except Exception:
        pass


def _read_dual_window_readings() -> List[float]:
    """Return the persisted dual-window readings list (max N entries)."""
    try:
        data = json.loads(_DUAL_WINDOW_SIDECAR.read_text())
        if isinstance(data, list):
            return [float(x) for x in data]
    except Exception:
        pass
    return []


def _persist_dual_window_readings(readings: List[float]) -> None:
    """Persist the last N dual-window readings to the sidecar."""
    try:
        SIDECAR_DIR.mkdir(parents=True, exist_ok=True)
        _DUAL_WINDOW_SIDECAR.write_text(json.dumps(readings[-DUAL_WINDOW_N:]))
    except Exception:
        pass


def _dual_window_divergence(reading: float) -> tuple[bool, float, float]:
    """
    Compute short-window (last 2) vs long-window (last N) means including
    the current reading. Returns (accelerating, short_mean, long_mean).
    accelerating is True only when short_mean > long_mean * 1.05.
    """
    readings = _read_dual_window_readings()
    readings.append(float(reading))
    readings = readings[-DUAL_WINDOW_N:]
    _persist_dual_window_readings(readings)

    n = len(readings)
    if n < 2:
        return False, 0.0, 0.0

    short_mean = sum(readings[-DUAL_WINDOW_SHORT:]) / DUAL_WINDOW_SHORT
    long_mean = sum(readings) / n
    accelerating = short_mean > long_mean * DUAL_WINDOW_ACCEL_FACTOR
    return accelerating, short_mean, long_mean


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

    def _is_sibling_failing(self, sensor_name: str) -> bool:
        """Check if a sibling sensor is currently reporting a failure."""
        sidecar_path = SIDECAR_DIR / f"{sensor_name}.json"
        if not sidecar_path.exists():
            return False
        try:
            data = json.loads(sidecar_path.read_text())
            # Support both a top-level list and a dict with a "findings" key.
            findings = data if isinstance(data, list) else data.get("findings", [])
            for f in findings:
                if f.get("severity") in ("HIGH", "CRITICAL"):
                    return True
            return False
        except Exception:
            return False

    def _update_pressure_trend(self, reading: float) -> float:
        """
        Persist the last TREND_WINDOW pressure readings and compute the
        least-squares slope of the trend. Returns None if insufficient data.
        """
        try:
            readings = []
            if PRESSURE_TREND_SIDECAR.exists():
                data = json.loads(PRESSURE_TREND_SIDECAR.read_text())
                if isinstance(data, list):
                    readings = [float(x) for x in data]
            readings.append(float(reading))
            readings = readings[-TREND_WINDOW:]
            PRESSURE_TREND_SIDECAR.parent.mkdir(parents=True, exist_ok=True)
            PRESSURE_TREND_SIDECAR.write_text(json.dumps(readings))
            if len(readings) < 2:
                return None
            n = len(readings)
            x = list(range(n))
            sum_x = sum(x)
            sum_y = sum(readings)
            sum_xy = sum(xi * yi for xi, yi in zip(x, readings))
            sum_x2 = sum(xi * xi for xi in x)
            denominator = n * sum_x2 - sum_x * sum_x
            if denominator == 0:
                return None
            slope = (n * sum_xy - sum_x * sum_y) / denominator
            return slope
        except Exception as e:
            logger.debug(f"Pressure trend update failed: {e}")
            return None

    def _rate_of_change_veto(self, current_reading: float) -> bool:
        """
        Return True if the reading should be vetoed (suppressed) based on
        rate-of-change.  Emits "ok" when the current reading exceeds threshold
        but the delta vs. the prior reading is within ±5% (flat/stable),
        failing only on a genuine upward jump.
        """
        last = _read_last_reading()
        delta = current_reading - last
        # Normalise delta as a percentage of the last reading; guard against zero.
        if last == 0:
            pct_change = delta
        else:
            pct_change = delta / last * 100.0

        # Veto (emit ok) when the change is flat/inward: within ±5%.
        if abs(pct_change) <= 5.0:
            return True
        # Allow only genuine upward jumps (positive delta beyond ±5%).
        # Downward or flat-but-negative is not vetoed.
        return delta > 0

    def sense(self) -> List[Dict[str, Any]]:
        # --- sustained-breach latch ---
        raw_findings = []
        raw_findings.extend(self._check_cpu())
        raw_findings.extend(self._check_memory())
        raw_findings.extend(self._check_disk())
        raw_findings.extend(self._check_process_rss())

        reading = 1.0 if raw_findings else 0.0

        # --- deadband + asymmetric-decay baseline gate ---
        baseline = _read_baseline()
        baseline = max(reading, baseline * 0.95)
        _persist_baseline(baseline)
        logger.info(f"Resource pressure baseline: {baseline:.4f}")

        if reading <= baseline * 1.10:
            _persist_last_reading(reading)
            return [{
                "severity": "OK",
                "category": "resource",
                "type": "pressure_deadband_ok",
                "message": f"Reading {reading:.2f} within deadband (baseline={baseline:.4f}, threshold={baseline*1.10:.4f})",
                "target": "deadband",
                "auto_fixable": False,
                "baseline": round(baseline, 4),
            }]

        # --- rate-of-change veto ---
        if self._rate_of_change_veto(reading):
            _persist_last_reading(reading)
            logger.info("Rate-of-change veto: flat/stable delta; emitting ok.")
            return [{
                "severity": "OK",
                "category": "resource",
                "type": "pressure_rate_of_change_ok",
                "message": "Reading exceeds threshold but delta vs prior reading is within ±5%; flat/stable.",
                "target": "rate_of_change_veto",
                "auto_fixable": False,
            }]

        # --- pressure-trend slope gate ---
        slope = self._update_pressure_trend(reading)
        if slope is not None:
            logger.info(f"Pressure trend slope: {slope:.4f} (window={TREND_WINDOW})")

        # --- dual-window divergence gate ---
        accelerating, short_mean, long_mean = _dual_window_divergence(reading)
        logger.info(f"Dual-window divergence: short_mean={short_mean:.4f}, long_mean={long_mean:.4f}, accelerating={accelerating}")

        breach_count = 0
        if BREACH_COUNTER_SIDECAR.exists():
            try:
                data = json.loads(BREACH_COUNTER_SIDECAR.read_text())
                breach_count = int(data.get("breach_count", 0))
            except Exception:
                pass

        if reading == 1.0:
            breach_count += 1
        else:
            breach_count = 0

        try:
            BREACH_COUNTER_SIDECAR.parent.mkdir(parents=True, exist_ok=True)
            BREACH_COUNTER_SIDECAR.write_text(json.dumps({"breach_count": breach_count}))
        except Exception:
            pass

        if breach_count < 3:
            logger.info(f"Pressure breach pending: {breach_count}/3 consecutive runs")
            return [{
                "severity": "OK",
                "category": "resource",
                "type": "pressure_latch_pending",
                "message": f"Pressure detected but not sustained (breach_count={breach_count}/3)",
                "target": "latch",
                "auto_fixable": False,
                "breach_count": breach_count,
            }]

        # --- sustained breach: apply pressure-trend slope gate ---
        if raw_findings and slope is not None and slope < 0:
            logger.info("Pressure high but trend recovering (negative slope); suppressing alert.")
            return [{
                "severity": "OK",
                "category": "resource",
                "type": "pressure_trend_recovering",
                "message": f"Pressure high but trend recovering (slope={slope:.4f})",
                "target": "trend",
                "auto_fixable": False,
                "slope": round(slope, 4),
            }]

        # --- sustained breach: apply dual-window divergence gate ---
        if raw_findings and not accelerating:
            logger.info("Pressure high but no genuine acceleration (short-window <= long-window * 1.05); suppressing alert.")
            return [{
                "severity": "OK",
                "category": "resource",
                "type": "pressure_dual_window_ok",
                "message": f"Pressure high but no genuine acceleration (short_mean={short_mean:.4f}, long_mean={long_mean:.4f})",
                "target": "dual_window",
                "auto_fixable": False,
                "short_mean": round(short_mean, 4),
                "long_mean": round(long_mean, 4),
            }]

        # --- sustained breach: apply sibling-consensus gate ---
        findings = raw_findings
        if findings:
            s1_failing = self._is_sibling_failing("service_health")
            s2_failing = self._is_sibling_failing("database_health")
            if s1_failing and s2_failing:
                return findings
            else:
                logger.info(
                    "Pressure detected but siblings not both failing: "
                    f"service_health={'failing' if s1_failing else 'ok'}, "
                    f"database_health={'failing' if s2_failing else 'ok'}. Suppressing alert."
                )
                return [{
                    "severity": "OK",
                    "category": "resource",
                    "type": "pressure_consensus_ok",
                    "message": (
                        f"Pressure detected but consensus not met: "
                        f"service_health={'failing' if s1_failing else 'ok'}, "
                        f"database_health={'failing' if s2_failing else 'ok'}"
                    ),
                    "target": "consensus",
                    "auto_fixable": False,
                }]
        else:
            # No pressure thresholds exceeded – emit explicit ok.
            return [{
                "severity": "OK",
                "category": "resource",
                "type": "pressure_ok",
                "message": "No resource pressure detected",
                "target": "consensus",
                "auto_fixable": False,
            }]

    def _check_cpu(self) -> List[Dict]:
        findings = []
        try:
            # Use top for 1-second sample (macOS compatible)
            result = subprocess.run(
                ["top", "-l", "2", "-n", "0", "-s", "1"],
                capture_output=True, text=True, timeout=0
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
                capture_output=True, text=True, timeout=0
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
                capture_output=True, text=True, timeout=0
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
                                "auto_fixable": True,
                                "disk_percent": used_percent,
                            })
                        elif used_percent > 85:
                            findings.append({
                                "severity": "HIGH",
                                "category": "resource",
                                "type": "disk_pressure",
                                "message": f"Disk usage: {used_percent}%",
                                "target": str(BASE_DIR),
                                "auto_fixable": True,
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
                capture_output=True, text=True, timeout=0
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
