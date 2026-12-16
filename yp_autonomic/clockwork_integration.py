#!/usr/bin/env python3
"""
Yellow Phoenix — Constitutional Clockwork Python Integration
Connects the Rust clockwork to the existing YP Python infrastructure.
"""

import ctypes
import os
from pathlib import Path

# Load the shared library
YP_ROOT = Path(os.environ.get("YP_ROOT", "/Users/mac/yellow_phoenix"))
_RELEASE = YP_ROOT / "target" / "release"
LIB_PATH = next((p for p in (_RELEASE / "libpams.so", _RELEASE / "libpams.dylib") if p.exists()),
                _RELEASE / "libpams.so")

_lib = ctypes.CDLL(str(LIB_PATH))

# FFI signatures
_lib.yp_clockwork_init.restype = ctypes.c_int

_lib.yp_golden_hash_tick.restype = ctypes.c_ulonglong

_lib.yp_golden_hash_adjudicate.argtypes = [
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
]
_lib.yp_golden_hash_adjudicate.restype = ctypes.c_int

_lib.yp_itf_filter.argtypes = [
    ctypes.c_ulonglong,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_ulonglong),
]
_lib.yp_itf_filter.restype = ctypes.c_int

_lib.yp_exm_check.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_lib.yp_exm_check.restype = ctypes.c_int

_lib.yp_exm_stats.argtypes = [
    ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_ulonglong),
]
_lib.yp_exm_stats.restype = ctypes.c_int

_lib.yp_memory_distressed.restype = ctypes.c_int
_lib.yp_query_timeout_ms.restype = ctypes.c_ulonglong


class ConstitutionalEngine:
    """Python interface to the constitutional clockwork."""

    def __init__(self):
        rc = _lib.yp_clockwork_init()
        if rc != 0:
            raise RuntimeError(f"clockwork_init failed: {rc}")
        self._tick = 0

    def tick(self) -> int:
        """Advance the Golden Hash sovereign cycle."""
        self._tick = _lib.yp_golden_hash_tick()
        return self._tick

    def trinity_status(self) -> dict:
        """Passive read-only Trinity wallet status (wire-9). Fail-soft if libpams lacks trinity feature."""
        try:
            fn = getattr(_lib, "yp_trinity_wallet_status", None)
            init = getattr(_lib, "yp_trinity_init", None)
            if fn is None or init is None:
                return {"available": False}
            init.restype = ctypes.c_void_p
            fn.restype = ctypes.c_char_p
            init()
            raw = fn()
            import json as _json
            return {"available": True, "wallets": _json.loads(raw.decode("utf-8")) if raw else {}}
        except Exception as e:
            return {"available": False, "error": repr(e)[:120]}

    def adjudicate(self, telemetry: dict) -> tuple:
        """
        Run constitutional adjudication.
        Returns: (override_level, target_gear_id)
        """
        level = ctypes.c_int()
        gear = ctypes.c_int()
        rc = _lib.yp_golden_hash_adjudicate(
            telemetry.get("p50_ms", 4.0),
            telemetry.get("p99_ms", 10.0),
            telemetry.get("r1", 0.85),
            telemetry.get("r5", 0.95),
            telemetry.get("cpu_temp", 45.0),
            telemetry.get("memory_pct", 50.0),
            telemetry.get("autopoiesis", 1.0),
            1 if telemetry.get("exam_violation") else 0,
            telemetry.get("git_violations", 0),
            telemetry.get("circuit_trips", 0),
            ctypes.byref(level),
            ctypes.byref(gear),
        )
        if rc != 0:
            raise RuntimeError(f"adjudicate failed: {rc}")
        return level.value, gear.value

    def itf_filter(self, telemetry: dict) -> tuple:
        """
        Run ITF telemetry filter.
        Returns: (alert_count, alert_word)
        """
        count = ctypes.c_int()
        word = ctypes.c_ulonglong()
        rc = _lib.yp_itf_filter(
            self._tick,
            telemetry.get("p50_ms", 4.0),
            telemetry.get("p99_ms", 10.0),
            telemetry.get("r1", 0.85),
            telemetry.get("r5", 0.95),
            telemetry.get("cpu_temp", 45.0),
            telemetry.get("memory_pct", 50.0),
            telemetry.get("autopoiesis", 1.0),
            1 if telemetry.get("exam_violation") else 0,
            telemetry.get("git_violations", 0),
            telemetry.get("circuit_trips", 0),
            ctypes.byref(count),
            ctypes.byref(word),
        )
        if rc != 0:
            raise RuntimeError(f"itf_filter failed: {rc}")
        return count.value, word.value

    def check_exm_boundary(self, content: bytes) -> bool:
        """Check if content is in the exam set. Returns True if blocked."""
        return _lib.yp_exm_check(content, len(content)) == 1

    def exm_stats(self) -> tuple:
        """Return (blocks, false_positives) from EXM."""
        blocks = ctypes.c_ulonglong()
        fps = ctypes.c_ulonglong()
        rc = _lib.yp_exm_stats(ctypes.byref(blocks), ctypes.byref(fps))
        if rc != 0:
            raise RuntimeError(f"exm_stats failed: {rc}")
        return blocks.value, fps.value

    def memory_distressed(self) -> bool:
        """Check if memory sentinel is distressed."""
        result = _lib.yp_memory_distressed()
        return result == 1

    def query_timeout_ms(self) -> int:
        """Return the hard query timeout limit in milliseconds."""
        return _lib.yp_query_timeout_ms()


# Singleton instance
_engine = None


def get_engine() -> ConstitutionalEngine:
    global _engine
    if _engine is None:
        _engine = ConstitutionalEngine()
    return _engine


# Integration with existing soak loop
def constitutional_tick(telemetry: dict) -> dict:
    """
    Call this from enterprise_soak.py main loop.
    Returns dict with override decisions.
    """
    engine = get_engine()
    tick = engine.tick()
    level, gear = engine.adjudicate(telemetry)
    alert_count, alert_word = engine.itf_filter(telemetry)
    return {
        "tick": tick,
        "override_level": level,
        "target_gear": gear,
        "alert_count": alert_count,
        "alert_word": alert_word,
        "memory_distressed": engine.memory_distressed(),
    }


if __name__ == "__main__":
    # Quick sanity check when run directly.
    engine = ConstitutionalEngine()
    print(f"tick: {engine.tick()}")
    print(f"normal: {engine.adjudicate({})}")
    print(f"thermal: {engine.adjudicate({'cpu_temp': 80.0})}")
    print(f"timeout ms: {engine.query_timeout_ms()}")
