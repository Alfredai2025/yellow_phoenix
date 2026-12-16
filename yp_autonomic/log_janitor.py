#!/usr/bin/env python3
"""
log_janitor.py — Intelligent, thermal-aware log retention for constitutional soak

Adaptive rules:
  • Full log on anomalies/heartbeat; compact log on quiet ticks
  • MessagePack when available, JSON fallback
  • Rotates logs by size/time
  • Compresses warm/cold tiers
  • Prunes oldest when disk pressure exceeds threshold
  • Preserves anomaly windows for forensic audit
  • Defers heavy I/O during thermal distress

Wired into soak_24h.py main loop.
"""

import os
import gzip
import json
import shutil
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

# Optional binary serialization
MSGPACK_AVAILABLE = False
try:
    import msgpack

    MSGPACK_AVAILABLE = True
except Exception:  # pragma: no cover
    pass


class IntelligentLogJanitor:
    """
    Autonomic log retention. Breathes with system state.
    """

    # Tier thresholds
    HOT_MAX_BYTES = 25 * 1024 * 1024      # 25 MB raw hot
    WARM_MAX_BYTES = 50 * 1024 * 1024     # 50 MB warm (rollups + compressed hot)
    COLD_MAX_BYTES = 100 * 1024 * 1024    # 100 MB cold
    ARCHIVE_MAX_BYTES = 200 * 1024 * 1024  # 200 MB archive
    DISK_PRESSURE_GB = 20                 # Free-space panic threshold
    THERMAL_DEFER_C = 70.0                # Skip heavy I/O above this

    # Delta thresholds: log full event if any metric changes more than this
    DELTA_P50_PCT = 0.20
    DELTA_TEMP_C = 5.0
    DELTA_AUTOPOIESIS = 0.05

    def __init__(
        self,
        log_file: Path,
        state_dir: Path,
        thermal_sensor: Optional[Callable[[], float]] = None,
        disk_sensor: Optional[Callable[[], float]] = None,
    ):
        self.log_file = Path(log_file)
        self.state_dir = Path(state_dir)
        self.thermal_sensor = thermal_sensor
        self.disk_sensor = disk_sensor

        # Tier directories
        self.hot_dir = self.state_dir / "logs" / "hot"
        self.warm_dir = self.state_dir / "logs" / "warm"
        self.cold_dir = self.state_dir / "logs" / "cold"
        self.archive_dir = self.state_dir / "logs" / "archive"
        self.incident_dir = self.state_dir / "logs" / "incidents"

        for d in [
            self.hot_dir,
            self.warm_dir,
            self.cold_dir,
            self.archive_dir,
            self.incident_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)

        # Anomaly tracking for forensic windows
        self.anomaly_buffer: deque = deque(maxlen=1000)
        self.last_full_state: Dict = {}
        self.window_events: List[Dict] = []
        self.last_janitor_run = 0

    # -------------------------------------------------------------------------
    # Sensors
    # -------------------------------------------------------------------------
    def _free_gb(self) -> float:
        if self.disk_sensor:
            return self.disk_sensor()
        try:
            st = shutil.disk_usage(self.state_dir)
            return st.free / (1024 ** 3)
        except Exception:
            return 100.0

    def _temp_c(self) -> float:
        if self.thermal_sensor:
            return self.thermal_sensor()
        return 50.0

    def _should_defer(self) -> bool:
        """Defer heavy I/O if thermal distress or critical disk space."""
        if self._temp_c() > self.THERMAL_DEFER_C:
            return True
        if self._free_gb() < 5.0:
            return True
        return False

    # -------------------------------------------------------------------------
    # Encoding
    # -------------------------------------------------------------------------
    def _encode(self, obj: Dict) -> bytes:
        if MSGPACK_AVAILABLE:
            return msgpack.packb(obj, use_bin_type=True, default=str)
        return json.dumps(obj, default=str, separators=(",", ":")).encode("utf-8")

    @staticmethod
    def _ext() -> str:
        return "mpack" if MSGPACK_AVAILABLE else "jsonl"

    # -------------------------------------------------------------------------
    # Ingestion
    # -------------------------------------------------------------------------
    def _is_anomaly(self, event: Dict) -> bool:
        """Determine whether this tick deserves a full log."""
        tick = event.get("tick", 0)
        if tick % 60 == 0:
            return True  # heartbeat

        if event.get("adversarial", {}).get("scar_triggered"):
            return True
        if event.get("drift", {}).get("degraded"):
            return True
        if event.get("memory_distressed"):
            return True
        if event.get("cpu_temp", 0.0) > self.THERMAL_DEFER_C - 2.0:
            return True

        # Delta detection against last full event
        if not self.last_full_state:
            return True

        last = self.last_full_state
        p50 = event.get("p50_ms", 0.0)
        temp = event.get("cpu_temp", 0.0)
        aps = event.get("autopoiesis_score", 0.0)
        ovr = event.get("override_level", 0)

        if last.get("p50_ms", 0.0) > 0 and p50 / last.get("p50_ms", 1.0) - 1.0 > self.DELTA_P50_PCT:
            return True
        if abs(temp - last.get("cpu_temp", 0.0)) > self.DELTA_TEMP_C:
            return True
        if abs(aps - last.get("autopoiesis_score", 0.0)) > self.DELTA_AUTOPOIESIS:
            return True
        if ovr != last.get("override_level", 0):
            return True

        return False

    def _compact(self, event: Dict) -> Dict:
        """Quiet-tick compact representation."""
        return {
            "t": event.get("tick"),
            "ts": event.get("timestamp"),
            "p50": event.get("p50_ms"),
            "tmp": event.get("cpu_temp"),
            "ovr": event.get("override_level"),
            "aps": event.get("autopoiesis_score"),
        }

    def ingest(self, event: Dict):
        """Call this instead of raw log_event() in the soak loop."""
        self.anomaly_buffer.append(event)
        self.window_events.append(event)

        # Detect anomaly: scar triggered
        if event.get("adversarial", {}).get("scar_triggered"):
            tick = event.get("tick", 0)
            self._freeze_incident(tick)

        full = self._is_anomaly(event)
        payload = event if full else self._compact(event)
        if full:
            self.last_full_state = event

        # Write to hot log (append-only, fast)
        with open(self.log_file, 'ab') as f:
            f.write(self._encode(payload) + b"\n")

        # Emit warm rollup every 60 ticks
        if event.get("tick", 0) % 60 == 0 and self.window_events:
            self._emit_rollup(event.get("tick", 0))

    def _freeze_incident(self, tick: int):
        """Preserve the last 1000 events around a scar as forensic evidence."""
        suffix = self._ext()
        incident_path = (
            self.incident_dir / f"incident_{tick}_{int(time.time())}.{suffix}"
        )
        with open(incident_path, 'wb') as f:
            for ev in self.anomaly_buffer:
                f.write(self._encode(ev) + b"\n")
        print(f"[LogJanitor] 🚨 Incident frozen: {incident_path}")

    def _emit_rollup(self, tick: int):
        """Write a 60-tick summary to the warm tier."""
        window = self.window_events
        p50s = [e.get("p50_ms", 0.0) for e in window]
        temps = [e.get("cpu_temp", 0.0) for e in window]
        overrides = [e.get("override_level", 0) for e in window]
        scars = sum(1 for e in window if e.get("adversarial", {}).get("scar_triggered"))
        drifts = sum(1 for e in window if e.get("drift", {}).get("degraded"))

        rollup = {
            "tick_end": tick,
            "count": len(window),
            "p50_mean": round(sum(p50s) / len(p50s), 2) if p50s else 0.0,
            "p50_max": round(max(p50s), 2) if p50s else 0.0,
            "temp_max": round(max(temps), 1) if temps else 0.0,
            "override_max": max(overrides) if overrides else 0,
            "scars": scars,
            "drift_degradations": drifts,
        }

        suffix = self._ext()
        warm_path = self.warm_dir / f"rollup_{tick}.{suffix}"
        with open(warm_path, 'ab') as f:
            f.write(self._encode(rollup) + b"\n")

        self.window_events = []

    # -------------------------------------------------------------------------
    # Maintenance
    # -------------------------------------------------------------------------
    def run_maintenance(self, tick: int):
        """Call every 60 ticks (every minute). Rotates, compresses, prunes."""
        now = time.time()
        if now - self.last_janitor_run < 30:
            return
        self.last_janitor_run = now

        if self._should_defer():
            print(
                f"[{tick}] [LogJanitor] ⏸️  Deferred: "
                f"thermal={self._temp_c():.1f}°C disk={self._free_gb():.1f}GB"
            )
            return

        self._rotate_hot_if_needed()
        self._compress_hot_to_warm()
        self._age_warm_to_cold()
        self._age_cold_to_archive()
        self._prune_if_disk_pressure()
        self._enforce_caps()

    def _rotate_hot_if_needed(self):
        if not self.log_file.exists():
            return
        size = self.log_file.stat().st_size
        age = time.time() - self.log_file.stat().st_mtime

        if size > self.HOT_MAX_BYTES or age > 3600:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            rotated = self.hot_dir / f"soak_{timestamp}.{self._ext()}"
            shutil.move(str(self.log_file), str(rotated))
            self.log_file.touch()
            print(f"[LogJanitor] Rotated hot log -> {rotated.name}")

    def _compress_hot_to_warm(self):
        """Compress hot logs older than 1 hour into warm tier."""
        cutoff = time.time() - 3600
        for f in self.hot_dir.iterdir():
            if not f.is_file() or f.suffix == ".gz":
                continue
            if f.stat().st_mtime < cutoff:
                warm_file = self.warm_dir / (f.name + ".gz")
                with open(f, 'rb') as src, gzip.open(warm_file, 'wb') as dst:
                    dst.write(src.read())
                f.unlink()
                print(f"[LogJanitor] Compressed {f.name} -> warm")

    def _age_warm_to_cold(self):
        """Move warm logs older than 24 hours to cold tier."""
        cutoff = time.time() - 86400
        for f in self.warm_dir.glob("*.gz"):
            if f.stat().st_mtime < cutoff:
                cold_file = self.cold_dir / f.name
                shutil.move(str(f), str(cold_file))
                print(f"[LogJanitor] Aged {f.name} -> cold")

    def _age_cold_to_archive(self):
        """Move cold logs older than 3 days to archive tier."""
        cutoff = time.time() - 3 * 86400
        for f in self.cold_dir.glob("*.gz"):
            if f.stat().st_mtime < cutoff:
                archive_file = self.archive_dir / f.name
                shutil.move(str(f), str(archive_file))
                print(f"[LogJanitor] Aged {f.name} -> archive")

    def _prune_if_disk_pressure(self):
        if os.environ.get("YP_LOG_JANITOR_PRUNE", "0") != "1":
            return  # Option C (2026-12-16): autonomous file deletion disabled
        free = self._free_gb()
        if free > self.DISK_PRESSURE_GB:
            return

        archives = sorted(
            self.archive_dir.glob("*.gz"), key=lambda p: p.stat().st_mtime
        )
        freed = 0
        target = (self.DISK_PRESSURE_GB - free) * 1024 * 1024 * 1024

        for f in archives:
            if freed >= target:
                break
            freed += f.stat().st_size
            f.unlink()
            print(f"[LogJanitor] 🗑️  Pruned archive {f.name}")

        if self._free_gb() < self.DISK_PRESSURE_GB:
            cold_files = sorted(
                self.cold_dir.glob("*.gz"), key=lambda p: p.stat().st_mtime
            )
            for f in cold_files:
                if freed >= target:
                    break
                freed += f.stat().st_size
                f.unlink()
                print(f"[LogJanitor] 🗑️  Pruned cold {f.name}")

    def _enforce_caps(self):
        """Hard size caps per tier. Oldest first. Incidents never pruned."""
        if os.environ.get("YP_LOG_JANITOR_PRUNE", "0") != "1":
            return  # Option C (2026-12-16): cap-prune disabled; rotate/compress/move only
        for tier_dir, max_bytes in [
            (self.hot_dir, self.HOT_MAX_BYTES),
            (self.warm_dir, self.WARM_MAX_BYTES),
            (self.cold_dir, self.COLD_MAX_BYTES),
            (self.archive_dir, self.ARCHIVE_MAX_BYTES),
        ]:
            files = sorted(
                (f for f in tier_dir.iterdir() if f.is_file()),
                key=lambda p: p.stat().st_mtime,
            )
            total = sum(f.stat().st_size for f in files)
            while total > max_bytes and files:
                oldest = files.pop(0)
                total -= oldest.stat().st_size
                oldest.unlink()
                print(f"[LogJanitor] Cap prune: {oldest.name}")


# =============================================================================
# WIRING
# =============================================================================


def wire_log_janitor(
    log_file: Path,
    state_dir: Path,
    thermal_sensor: Optional[Callable[[], float]] = None,
    disk_sensor: Optional[Callable[[], float]] = None,
):
    """Call once at startup. Returns janitor to pass into soak loop."""
    return IntelligentLogJanitor(log_file, state_dir, thermal_sensor, disk_sensor)
