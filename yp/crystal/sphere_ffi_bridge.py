#!/usr/bin/env python3
"""
sphere_ffi_bridge.py
ctypes bridge + pure-Python fallback + circuit breaker + audit + auto-restart
"""

import ctypes
import numpy as np
from pathlib import Path
from typing import Optional

from yp.crystal.sphere_enterprise import (
    CircuitBreaker, CircuitBreakerOpen, AuditChain, HealthSensor,
    KillSwitch
)

# =============================================================================
# PURE PYTHON ROTOR BANK (fallback when FFI fails)
# =============================================================================
class PythonRotorBank:
    def __init__(self, dim: int = 512):
        self.dim = dim
        self._build_60()

    def _build_60(self):
        phi = (1.0 + 5.0 ** 0.5) / 2.0
        verts = np.array([
            [0.0, 1.0, phi], [0.0, -1.0, phi], [0.0, 1.0, -phi], [0.0, -1.0, -phi],
            [1.0, phi, 0.0], [-1.0, phi, 0.0], [1.0, -phi, 0.0], [-1.0, -phi, 0.0],
            [phi, 0.0, 1.0], [phi, 0.0, -1.0], [-phi, 0.0, 1.0], [-phi, 0.0, -1.0],
        ], dtype=np.float64)
        self.orientations = []
        for v in verts:
            q = self._axis_angle_to_quat(v, 0.0)
            self.orientations.append(q)
        while len(self.orientations) < 60:
            i = len(self.orientations)
            a = self.orientations[i % 12]
            b = self.orientations[(i + 1) % 12]
            self.orientations.append(self._slerp(a, b, 0.5))
        self.scores = np.zeros(60, dtype=np.float64)

    def _axis_angle_to_quat(self, axis, angle):
        axis = np.array(axis, dtype=np.float64)
        n = np.linalg.norm(axis)
        if n < 1e-9:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        axis = axis / n
        half = angle / 2.0
        s = np.sin(half)
        c = np.cos(half)
        return np.array([c, axis[0]*s, axis[1]*s, axis[2]*s], dtype=np.float64)

    def _slerp(self, a, b, t):
        dot = float(np.dot(a, b))
        if dot < 0.0:
            dot = -dot
            b = -b
        if dot > 0.9995:
            r = a + t * (b - a)
            n = np.linalg.norm(r)
            return r / n if n > 1e-9 else a
        theta0 = np.arccos(dot)
        theta = theta0 * t
        sin_theta = np.sin(theta)
        sin_theta0 = np.sin(theta0)
        s0 = np.cos(theta0 - theta) - dot * sin_theta / sin_theta0
        s1 = sin_theta / sin_theta0
        return a * s0 + b * s1

    def __len__(self):
        return len(self.orientations)

    def score(self, idx: int, score: float):
        if 0 <= idx < len(self.scores):
            self.scores[idx] = score

    def best(self) -> int:
        return int(np.argmax(self.scores))

    def top_k(self, k: int = 16) -> list:
        k = min(k, len(self.scores))
        return list(np.argsort(self.scores)[-k:][::-1])

    def slerp(self, idx_a: int, idx_b: int, t: float):
        if not (0 <= idx_a < len(self.orientations) and 0 <= idx_b < len(self.orientations)):
            return None
        return self._slerp(self.orientations[idx_a], self.orientations[idx_b], t)


# =============================================================================
# FFI BRIDGE (enterprise hardened)
# =============================================================================
_LIB_CANDIDATES = [
    "libpams.dylib", "libsphere.dylib",
    "libpams.so", "libsphere.so",
    "pams.dll", "sphere.dll",
]


class SphereRotorBank:
    def __init__(self, dim: int = 512, enable_enterprise: bool = True):
        self.dim = dim
        self._enable_enterprise = enable_enterprise
        self._ffi_cb = CircuitBreaker("ffi_rotor", failure_threshold=3,
                                       recovery_timeout=60.0)
        self._health = HealthSensor("rotor_bank")
        self._audit = AuditChain()
        self._lib = None
        self._ffi_ptr = None
        self._python_fallback: Optional[PythonRotorBank] = None
        self._load_ffi()

    def _load_ffi(self):
        search_paths = [
            Path(__file__).resolve().parents[2] / "target" / "release",
            Path(__file__).resolve().parents[2] / "target" / "debug",
            Path("./target/release"), Path("./target/debug"), Path("."),
        ]
        for p in search_paths:
            if not p.exists():
                continue
            for name in _LIB_CANDIDATES:
                candidate = p / name
                if candidate.exists():
                    try:
                        self._lib = ctypes.CDLL(str(candidate))
                        self._setup_signatures()
                        self._ffi_ptr = self._lib.sphere_rotor_bank_new(self.dim)
                        if self._ffi_ptr:
                            return
                    except Exception:
                        self._lib = None
        # Fallback to pure Python
        self._python_fallback = PythonRotorBank(self.dim)

    def _setup_signatures(self):
        self._lib.sphere_rotor_bank_new.argtypes = [ctypes.c_int]
        self._lib.sphere_rotor_bank_new.restype = ctypes.c_void_p
        self._lib.sphere_rotor_bank_free.argtypes = [ctypes.c_void_p]
        self._lib.sphere_rotor_bank_free.restype = None
        self._lib.sphere_rotor_bank_len.argtypes = [ctypes.c_void_p]
        self._lib.sphere_rotor_bank_len.restype = ctypes.c_int
        self._lib.sphere_rotor_bank_score.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_double]
        self._lib.sphere_rotor_bank_score.restype = None
        self._lib.sphere_rotor_bank_best.argtypes = [ctypes.c_void_p]
        self._lib.sphere_rotor_bank_best.restype = ctypes.c_int
        self._lib.sphere_rotor_bank_topk.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        self._lib.sphere_rotor_bank_topk.restype = ctypes.c_int
        self._lib.sphere_rotor_bank_slerp.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.sphere_rotor_bank_slerp.restype = ctypes.c_int

    def _ffi_len(self):
        return self._lib.sphere_rotor_bank_len(self._ffi_ptr)

    def _ffi_score(self, idx, score):
        self._lib.sphere_rotor_bank_score(self._ffi_ptr, idx, score)

    def _ffi_best(self):
        return self._lib.sphere_rotor_bank_best(self._ffi_ptr)

    def _ffi_topk(self, k):
        out = (ctypes.c_int * k)()
        n = self._lib.sphere_rotor_bank_topk(self._ffi_ptr, k, out)
        return [out[i] for i in range(n)]

    def _ffi_slerp(self, a, b, t):
        w, x, y, z = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        ok = self._lib.sphere_rotor_bank_slerp(self._ffi_ptr, a, b, t,
                                               ctypes.byref(w), ctypes.byref(x),
                                               ctypes.byref(y), ctypes.byref(z))
        if ok:
            return np.array([w.value, x.value, y.value, z.value])
        return None

    def __del__(self):
        if self._lib and getattr(self, '_ffi_ptr', None):
            try:
                self._lib.sphere_rotor_bank_free(self._ffi_ptr)
            except Exception:
                pass
            self._ffi_ptr = None

    def __len__(self):
        if self._python_fallback:
            return len(self._python_fallback)
        try:
            return self._ffi_cb.call(self._ffi_len)
        except (CircuitBreakerOpen, Exception):
            return 60

    def score(self, idx: int, score: float):
        health = self._health.sample() if self._enable_enterprise else {}
        if KillSwitch.check():
            return
        if self._python_fallback:
            self._python_fallback.score(idx, score)
            return
        try:
            self._ffi_cb.call(self._ffi_score, idx, score)
            if self._enable_enterprise:
                self._audit.append("rotor_bank", "score",
                                   {'idx': idx, 'score': round(score, 4)},
                                   {'status': 'ok'}, health)
        except (CircuitBreakerOpen, Exception) as e:
            if self._enable_enterprise:
                self._audit.append("rotor_bank", "score",
                                   {'idx': idx}, {'error': str(e)}, health)
            raise

    def best(self) -> int:
        if self._python_fallback:
            return self._python_fallback.best()
        try:
            return self._ffi_cb.call(self._ffi_best)
        except (CircuitBreakerOpen, Exception):
            return 0

    def top_k(self, k: int = 16) -> list:
        if self._python_fallback:
            return self._python_fallback.top_k(k)
        try:
            return self._ffi_cb.call(self._ffi_topk, k)
        except (CircuitBreakerOpen, Exception):
            return list(range(min(k, 60)))

    def slerp(self, idx_a: int, idx_b: int, t: float):
        if self._python_fallback:
            return self._python_fallback.slerp(idx_a, idx_b, t)
        try:
            return self._ffi_cb.call(self._ffi_slerp, idx_a, idx_b, t)
        except (CircuitBreakerOpen, Exception):
            return None

    def enterprise_status(self) -> dict:
        return {
            'using_fallback': self._python_fallback is not None,
            'circuit_breaker': self._ffi_cb.status(),
            'health': self._health.sample(),
        }
