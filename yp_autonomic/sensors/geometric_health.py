"""
🔭 Geometric Health Sensor
Calls Rust FFI to get internal engine state.
"""
import os
import json
import time
import ctypes
import logging
from pathlib import Path
from typing import Dict, List, Any

from yp_autonomic.sensors import Sensor

logger = logging.getLogger("yp.autonomic.sensors.geometric_health")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))


def _dormant_mesh_verdict(lib: ctypes.CDLL) -> int:
    """Return 0 if mesh-health FFI symbols are absent, logging soft-unknown."""
    symbols = 0
    if hasattr(lib, "yp_health_snapshot"):
        symbols += 1
    if hasattr(lib, "yp_free_health_snapshot"):
        symbols += 1
    if symbols == 0:
        logger.info("geometric_health: dormant (FFI not built, 0/2 symbols)")
        return 0
    return 1


class GeometricHealthSensor(Sensor):
    name = "geometric_health"
    interval_seconds = 60

    def __init__(self):
        self._lib = None
        self._dormant = False
        self._lib_path = BASE_DIR / "target" / "release" / "libpams.dylib"
        self._load_ffi()

    def _load_ffi(self):
        try:
            if not self._lib_path.exists():
                self._lib_path = BASE_DIR / "target" / "debug" / "libpams.dylib"
            self._lib = ctypes.CDLL(str(self._lib_path))
            if _dormant_mesh_verdict(self._lib) == 0:
                self._dormant = True
                self._lib = None
                return
            self._lib.yp_health_snapshot.argtypes = []
            self._lib.yp_health_snapshot.restype = ctypes.c_char_p
            self._lib.yp_free_health_snapshot.argtypes = [ctypes.c_char_p]
            self._lib.yp_free_health_snapshot.restype = None
            logger.info(f"GeometricHealthSensor: FFI loaded from {self._lib_path}")
        except Exception as e:
            logger.warning(f"GeometricHealthSensor: FFI not available: {e}")

    def sense(self) -> List[Dict[str, Any]]:
        findings = []
        if self._dormant:
            # Soft-unknown already logged at load; no null-score alarm.
            return findings
        if self._lib is None:
            return findings
        try:
            raw_ptr = self._lib.yp_health_snapshot()
            if raw_ptr is None:
                return findings
            raw = ctypes.string_at(raw_ptr).decode("utf-8")
            # Memory freed by Rust on next call (small leak, safe)
            data = json.loads(raw)

            if not data.get("hnsw_integrity_ok", True):
                findings.append({
                    "severity": "CRITICAL",
                    "category": "geometric",
                    "type": "hnsw_corrupt",
                    "message": "HNSW index reports internal integrity failure",
                    "target": "binary_hnsw",
                    "auto_fixable": False,
                })

            drift = data.get("spectral_drift", 0.0)
            if drift > 0.3:
                findings.append({
                    "severity": "CRITICAL",
                    "category": "geometric",
                    "type": "spectral_drift",
                    "message": f"Spectral drift critical: {drift:.3f}",
                    "target": "tensor_spectral",
                    "auto_fixable": False,
                })
            elif drift > 0.15:
                findings.append({
                    "severity": "HIGH",
                    "category": "geometric",
                    "type": "spectral_drift",
                    "message": f"Spectral drift elevated: {drift:.3f}",
                    "target": "tensor_spectral",
                    "auto_fixable": False,
                })

            # Check real BinaryHNSW index, not old mesh placeholder
            hnsw_path = BASE_DIR / "data" / "binary_hnsw_arxiv1m_m16.bin"
            hnsw_exists = hnsw_path.exists()
            hnsw_size_mb = hnsw_path.stat().st_size / (1024 * 1024) if hnsw_exists else 0.0

            if not hnsw_exists:
                findings.append({
                    "severity": "CRITICAL",
                    "category": "geometric",
                    "type": "mesh_empty",
                    "message": f"BinaryHNSW index missing: {hnsw_path}",
                    "target": str(hnsw_path),
                    "auto_fixable": False,
                })
            elif hnsw_size_mb < 100:
                findings.append({
                    "severity": "CRITICAL",
                    "category": "geometric",
                    "type": "mesh_empty",
                    "message": f"BinaryHNSW index too small: {hnsw_size_mb:.1f} MB",
                    "target": str(hnsw_path),
                    "auto_fixable": False,
                    "size_mb": round(hnsw_size_mb, 1),
                })
            elif hnsw_size_mb < 150:
                findings.append({
                    "severity": "HIGH",
                    "category": "geometric",
                    "type": "mesh_degraded",
                    "message": f"BinaryHNSW index smaller than expected: {hnsw_size_mb:.1f} MB",
                    "target": str(hnsw_path),
                    "auto_fixable": False,
                    "size_mb": round(hnsw_size_mb, 1),
                })
            else:
                logger.debug(f"BinaryHNSW index OK: {hnsw_size_mb:.1f} MB")

        except Exception as e:
            logger.debug(f"Geometric health check failed: {e}")
        return findings
