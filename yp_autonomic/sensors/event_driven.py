"""Event-driven sensors — wake on actual system events instead of polling."""

import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger("yp.autonomic.sensors.event_driven")


class EventDrivenSensor:
    """Base class for sensors that trigger on events rather than polling."""

    def __init__(self, name: str, cooldown_sec: float = 5.0):
        self.name = name
        self.cooldown_sec = cooldown_sec
        self._last_trigger = 0.0
        self._callback: Optional[Callable[[str, dict], None]] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def register(self, callback: Callable[[str, dict], None]):
        self._callback = callback

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._watch, name=f"ev-{self.name}", daemon=True)
        self._thread.start()
        logger.info(f"Event sensor {self.name} started")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def _watch(self):
        raise NotImplementedError

    def _trigger(self, finding: dict):
        now = time.time()
        if now - self._last_trigger < self.cooldown_sec:
            return
        self._last_trigger = now
        if self._callback:
            try:
                self._callback(self.name, finding)
            except Exception as e:
                logger.warning(f"Event sensor {self.name} callback error: {e}")


class FileSystemSensor(EventDrivenSensor):
    """Watch for filesystem changes."""

    def __init__(self, path: str, cooldown_sec: float = 5.0):
        super().__init__(f"fs_{os.path.basename(path)}", cooldown_sec)
        self.path = path

    def _watch(self):
        try:
            from watchdog.observers import Observer
            from watchdog.events import FileSystemEventHandler
        except ImportError:
            logger.warning("watchdog not installed, using poll fallback")
            self._poll_fallback()
            return

        class Handler(FileSystemEventHandler):
            def __init__(self, sensor):
                self.sensor = sensor
            def on_any_event(self, event):
                if event.is_directory:
                    return
                self.sensor._trigger({
                    "severity": "LOW",
                    "message": f"{event.event_type}: {event.src_path}",
                    "category": "filesystem",
                })

        observer = Observer()
        observer.schedule(Handler(self), self.path, recursive=True)
        observer.start()
        while self._running:
            time.sleep(1)
        observer.stop()
        observer.join()

    def _poll_fallback(self):
        last_mtime = {}
        while self._running:
            try:
                current = {}
                for root, dirs, files in os.walk(self.path):
                    for f in files:
                        p = os.path.join(root, f)
                        try:
                            current[p] = os.path.getmtime(p)
                        except OSError:
                            pass
                for p, mtime in current.items():
                    if p not in last_mtime or abs(last_mtime[p] - mtime) > 0.1:
                        self._trigger({
                            "severity": "LOW",
                            "message": f"modified: {p}",
                            "category": "filesystem",
                        })
                last_mtime = current
            except Exception as e:
                logger.warning(f"FS poll error: {e}")
            time.sleep(self.cooldown_sec)


class WalWatchSensor(EventDrivenSensor):
    """Event-driven WAL watchdog for database_health (fluid-5, 2026-12-03).

    The poll-side DatabaseHealthSensor checks WAL size on its sweep cadence;
    this watcher stats the -wal file every few seconds and fires the SAME
    wal_bloat finding (same threshold: 50 MB, same finding shape) the moment
    it crosses — the constitution's designed consolidate path just gets
    there faster. Hysteresis: re-arms only after the WAL shrinks below half
    the threshold; the base-class cooldown rate-limits triggers.
    """

    def __init__(self, db_path: str, threshold_mb: float = 50.0,
                 poll_sec: float = 5.0, cooldown_sec: float = 300.0):
        super().__init__("database_health", cooldown_sec)
        self.db_path = Path(db_path)
        self.wal_path = self.db_path.with_suffix(".db-wal")
        self.threshold_mb = threshold_mb
        self.poll_sec = poll_sec
        self._armed = True

    def _watch(self):
        while self._running:
            try:
                size_mb = (self.wal_path.stat().st_size / (1024 * 1024)
                           if self.wal_path.exists() else 0.0)
                if self._armed and size_mb > self.threshold_mb:
                    self._armed = False
                    self._trigger({
                        "severity": "MEDIUM",
                        "category": "database",
                        "type": "wal_bloat",
                        "message": (f"WAL file for {self.db_path.name} is "
                                    f"{size_mb:.1f} MB (event-driven)"),
                        "target": str(self.db_path),
                        "auto_fixable": True,
                        "wal_size_mb": round(size_mb, 1),
                        "db_name": self.db_path.name,
                        "via": "wal_watch",
                    })
                elif not self._armed and size_mb < self.threshold_mb / 2:
                    self._armed = True
            except Exception as e:
                logger.warning(f"WalWatch error: {e}")
            time.sleep(self.poll_sec)


class FailedUnitsSensor(EventDrivenSensor):
    """Failed-organ watcher (fluid-5, 2026-12-03): fires the moment a yp-*
    systemd unit ENTERS the failed set (edge-triggered — the poll sweeps
    only see it on their next pass, and the 6h mirror even later).

    Quiet by design: the failed set is BASELINED at arm (pre-existing
    failures are the mirror's job, not news), only NEW entries fire, one
    finding per unit per entry, base-class cooldown caps bursts. Finding
    maps to service_health/unit_failed -> notify (surface, never
    auto-restart — auto-restart loops are the F2 work order's territory).
    """

    def __init__(self, pattern: str = "yp-*", poll_sec: float = 30.0,
                 cooldown_sec: float = 30.0):
        super().__init__("service_health", cooldown_sec)
        self.pattern = pattern
        self.poll_sec = poll_sec
        self._failed = None  # None = not yet baselined

    def _parse(self, out: str) -> set:
        prefix = self.pattern.rstrip("*")
        units = set()
        for line in out.splitlines():
            parts = line.replace("●", " ").split()
            if parts and parts[0].startswith(prefix):
                units.add(parts[0])
        return units

    @staticmethod
    def _unit_error_tail(unit: str) -> str:
        try:
            j = subprocess.run(["journalctl", "-u", unit, "-n", "12", "--no-pager"],
                               capture_output=True, text=True, timeout=8).stdout
            for line in reversed(j.splitlines()):
                low = line.lower()
                if any(k in low for k in ("error", "exception", "traceback", "raise", "failed")):
                    if "failed with result" in low or "main process exited" in low:
                        continue
                    return line.split("]: ", 1)[-1][:160]
        except Exception:
            pass
        return ""

    def _watch(self):
        while self._running:
            try:
                out = subprocess.run(
                    ["systemctl", "list-units", "--failed", "--no-legend",
                     "--no-pager", self.pattern],
                    capture_output=True, text=True, timeout=10).stdout
                cur = self._parse(out)
                if self._failed is None:
                    self._failed = cur  # baseline: pre-existing failures are old news
                else:
                    for unit in sorted(cur - self._failed):
                        why = self._unit_error_tail(unit)
                        msg = f"systemd unit {unit} entered failed state" + (f": {why}" if why else "")
                        self._trigger({
                            "severity": "HIGH" if unit.startswith("camp-") else "MEDIUM",
                            "category": "service",
                            "type": "unit_failed",
                            "message": msg,
                            "target": unit,
                            "auto_fixable": False,
                            "via": "failed_units_watch",
                        })
                        # camp-worker is transient (systemd-run); NotifyActuator only writes
                        # operator_inbox.txt and unit_failed is not SAFE_AUTO — bridge to the
                        # phone-push audit bus so a worker crash is never silent.
                        if unit.startswith("camp-"):
                            try:
                                import json as _json, time as _time
                                from pathlib import Path as _Path
                                audit = _Path("/root/yellow_phoenix/data/reading_room/audit.log")
                                audit.parent.mkdir(parents=True, exist_ok=True)
                                with audit.open("a") as f:
                                    f.write(_json.dumps({
                                        "action": "UNIT_FAILED", "reason": msg,
                                        "source": "failed_units_sensor", "severity": "HIGH",
                                        "ts": _time.strftime("%Y-%m-%dT%H:%M:%S"),
                                    }) + "\n")
                            except Exception:
                                pass
                    self._failed = cur
            except Exception as e:
                logger.warning(f"FailedUnitsWatch error: {e}")
            time.sleep(self.poll_sec)
