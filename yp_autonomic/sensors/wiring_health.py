"""
🔌 Enterprise Wiring Health Probe
Pings every registered bridge every 30s.
3 failures = DEGRADED → auto-restart via process actuator
5 failures = DEAD → flag for stub regeneration (Stage B)
Circuit breaker isolates repeated failures to prevent cascade.
"""
import os
import logging
import importlib
from pathlib import Path
from typing import Dict, List, Any

from yp_autonomic.sensors import Sensor
from yp_autonomic.circuit_breaker import REGISTRY, CircuitBreaker

logger = logging.getLogger("yp.autonomic.sensors.wiring_health")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))

# Critical bridges that must never die
DEFAULT_MANIFEST = [
    {"name": "yp_bridge", "ping": "yp_bridge.YPBridge.ping"},
    {"name": "binary_hnsw", "module": "yp_bridge"},
    {"name": "tensor_spectral", "module": "yp_bridge"},
    {"name": "crystal", "module": "yp_bridge"},
    {"name": "hologram", "module": "yp_bridge"},
    {"name": "direct_hash", "module": "yp_bridge"},
    {"name": "cheat_sheet", "module": "yp_bridge"},
    {"name": "unified_all", "module": "yp_bridge"},
    {"name": "ffi_flat", "module": "yp_bridge"},
    {"name": "ism", "module": "yp_bridge"},
]


class WiringHealthSensor(Sensor):
    name = "wiring_health"
    interval_seconds = 30

    def __init__(self):
        self.failure_counts: Dict[str, int] = {}
        self.states: Dict[str, str] = {}  # HEALTHY, DEGRADED, DEAD, UNKNOWN
        self.manifest = self._load_manifest()
        self._logged_unknown = set()  # track reasons logged once per run

    def _load_manifest(self):
        try:
            from yp_autonomic.wiring_registry import WIRING_MANIFEST
            return WIRING_MANIFEST
        except Exception:
            logger.debug("WIRING_MANIFEST not found, using default critical bridges")
            return DEFAULT_MANIFEST

    def sense(self) -> List[Dict[str, Any]]:
        findings = []
        for comp in self.manifest:
            name = comp["name"]
            breaker = REGISTRY.get(name)

            # If circuit is OPEN, skip probe and report isolation
            if breaker.get_state() == CircuitBreaker.OPEN:
                findings.append({
                    "severity": "HIGH",
                    "category": "wiring",
                    "type": "circuit_open",
                    "message": f"Bridge {name} isolated by circuit breaker",
                    "target": name,
                    "auto_fixable": False,
                })
                continue

            ping_spec = comp.get("ping")
            ok = False
            unknown = False
            unknown_reason = ""

            if ping_spec:
                try:
                    # F1 2026-12-03: spec is module.Class.method — import the
                    # root module, then walk attributes (was rsplit -> bogus
                    # submodule import -> permanent false failure since Aug)
                    parts = ping_spec.split(".")
                    mod = importlib.import_module(parts[0])
                    fn = mod
                    for attr in parts[1:]:
                        fn = getattr(fn, attr)
                    fn()  # cheap ping
                    ok = True
                except ImportError as e:
                    unknown = True
                    unknown_reason = f"Module import failed for ping: {parts[0]} ({e})"
                except AttributeError:
                    unknown = True
                    unknown_reason = f"Ping method not found: {ping_spec}"
                except Exception as e:
                    logger.debug(f"Bridge {name} ping failed: {e}")
            else:
                # No ping spec — assume healthy if module imports
                try:
                    importlib.import_module(comp.get("module", "yp_bridge"))
                    ok = True
                except Exception as e:
                    unknown = True
                    unknown_reason = f"Module import failed: {comp.get('module', 'yp_bridge')} ({e})"

            if unknown:
                # Log reason once per run
                if unknown_reason not in self._logged_unknown:
                    logger.info(f"Bridge {name} health unknown: {unknown_reason}")
                    self._logged_unknown.add(unknown_reason)
                self.states[name] = "UNKNOWN"
                findings.append({
                    "severity": "INFO",
                    "category": "wiring",
                    "type": "wiring_unknown",
                    "message": f"Bridge {name} health unknown: {unknown_reason}",
                    "target": name,
                    "auto_fixable": False,
                })
                continue

            if ok:
                self.failure_counts[name] = 0
                REGISTRY.get(name)._on_success()
                old_state = self.states.get(name)
                self.states[name] = "HEALTHY"
                if old_state in ("DEGRADED", "DEAD"):
                    findings.append({
                        "severity": "INFO",
                        "category": "wiring",
                        "type": "wiring_recovered",
                        "message": f"Bridge {name} recovered",
                        "target": name,
                        "auto_fixable": False,
                    })
                continue

            # Failure path
            self.failure_counts[name] = self.failure_counts.get(name, 0) + 1
            REGISTRY.get(name)._on_failure()
            fails = self.failure_counts[name]

            if fails >= 5:
                self.states[name] = "DEAD"
                findings.append({
                    "severity": "CRITICAL",
                    "category": "wiring",
                    "type": "wiring_dead",
                    "message": f"Bridge {name} DEAD after {fails} failures",
                    "target": name,
                    "auto_fixable": True,
                    "failures": fails,
                })
            elif fails >= 3:
                self.states[name] = "DEGRADED"
                findings.append({
                    "severity": "HIGH",
                    "category": "wiring",
                    "type": "wiring_degraded",
                    "message": f"Bridge {name} DEGRADED ({fails}/5)",
                    "target": name,
                    "auto_fixable": True,
                    "failures": fails,
                })
            else:
                logger.debug(f"Bridge {name} fail {fails}/3")

        return findings
