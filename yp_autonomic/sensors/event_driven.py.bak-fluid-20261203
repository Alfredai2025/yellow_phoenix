"""Event-driven sensors — wake on actual system events instead of polling."""

import logging
import os
import threading
import time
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
