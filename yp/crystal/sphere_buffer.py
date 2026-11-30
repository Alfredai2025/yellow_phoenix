#!/usr/bin/env python3
"""
sphere_buffer.py  —  Enterprise Crystal Sphere Field Buffer
Wiener + coherence + tensor archive + circuit breaker + kill switch + audit
"""

import time
import math
import statistics
import random
from collections import deque
from typing import Optional, List, Tuple, Dict, Any
import numpy as np

from yp.crystal.sphere_enterprise import (
    CircuitBreaker, CircuitBreakerOpen, AtomicState, AuditChain,
    HealthSensor, KillSwitch
)


class WienerFilter:
    def __init__(self, window_size: int = 64, noise_power: float = 0.1):
        self.window_size = window_size
        self.noise_power = noise_power
        self._history = deque(maxlen=window_size * 4)

    def filter_scalar(self, value: float) -> float:
        self._history.append(value)
        if len(self._history) < 4:
            return value
        window = list(self._history)[-self.window_size:]
        mean = statistics.mean(window)
        var = statistics.variance(window) if len(window) > 1 else 1e-6
        signal_power = max(0.0, var - self.noise_power)
        denom = signal_power + self.noise_power
        gain = signal_power / denom if denom > 0 else 0.5
        return mean + gain * (value - mean)

    def filter_vector(self, vec: np.ndarray) -> np.ndarray:
        out = np.zeros_like(vec)
        for i in range(len(vec)):
            self._history.append(float(vec[i]))
            out[i] = self.filter_scalar(float(vec[i]))
        return out


class CoherenceDetector:
    def __init__(self, max_history: int = 1440):
        self.history = deque(maxlen=max_history)

    def sample(self, field_magnitude: float, queue_depth: int = 0):
        self.history.append({
            'timestamp': time.time(),
            'field': field_magnitude,
            'queue_depth': queue_depth,
        })

    def detect(self) -> Dict[str, Any]:
        if len(self.history) < 60:
            return {'status': 'WARMUP', 'cycle': None,
                    'oscillating': False, 'growing': False}
        fields = [s['field'] for s in self.history]
        depths = [s['queue_depth'] for s in self.history]
        result = {
            'status': 'STABLE',
            'cycle': self._detect_cycle(fields),
            'oscillating': self._detect_oscillation(depths),
            'growing': self._detect_growth(depths),
        }
        if result['oscillating']:
            result['status'] = 'OSCILLATING'
        elif result['growing']:
            result['status'] = 'GROWING'
        elif result['cycle']:
            result['status'] = f"CYCLIC_{result['cycle']}"
        return result

    def _detect_oscillation(self, series: List[float]) -> bool:
        if len(series) < 20:
            return False
        recent = series[-20:]
        if len(recent) < 2:
            return False
        return statistics.variance(recent) > 100.0

    def _detect_growth(self, series: List[float]) -> bool:
        if len(series) < 30:
            return False
        half = len(series) // 2
        return statistics.mean(series[half:]) > statistics.mean(series[:half]) * 2.0

    def _detect_cycle(self, series: List[float]) -> Optional[str]:
        if len(series) < 60:
            return None
        n = len(series)
        mean_d = statistics.mean(series)
        normalized = [d - mean_d for d in series]
        best_lag = None
        best_corr = 0.0
        for lag in [30, 60, 120, 240, 480, 720, 1440]:
            if lag >= n:
                continue
            c = sum(normalized[i] * normalized[i - lag] for i in range(lag, n))
            correlation = c / (n - lag) if (n - lag) > 0 else 0
            if abs(correlation) > best_corr and abs(correlation) > 0.3:
                best_corr = abs(correlation)
                best_lag = lag
        if best_lag is None:
            return None
        names = {30: "30MIN", 60: "1HR", 120: "2HR", 240: "4HR",
                 480: "8HR", 720: "12HR"}
        return names.get(best_lag, "DAILY")


class TensorNetworkBuffer:
    def __init__(self, physical_dim: int = 2, bond_dim: int = 16):
        self.d = physical_dim
        self.chi = bond_dim
        self.snapshots: List[Dict] = []

    def _vector_to_mps(self, vector: np.ndarray) -> List[np.ndarray]:
        target_len = 2 ** int(np.ceil(np.log2(max(len(vector), 2))))
        if len(vector) != target_len:
            vector = np.pad(vector, (0, target_len - len(vector)))
        N = int(np.log2(target_len))
        tensor = vector.reshape([self.d] * N)
        tensors = []
        remaining = tensor
        for n in range(N - 1):
            remaining = remaining.reshape(-1, self.d ** (N - n - 1))
            U, S, Vh = np.linalg.svd(remaining, full_matrices=False)
            chi_eff = min(self.chi, len(S))
            U, S, Vh = U[:, :chi_eff], S[:chi_eff], Vh[:chi_eff, :]
            tensors.append(U.reshape(-1, self.d, chi_eff))
            remaining = np.diag(S) @ Vh
        tensors.append(remaining.reshape(-1, self.d, 1))
        return tensors

    def store(self, vector: np.ndarray, label: str):
        mps = self._vector_to_mps(vector)
        self.snapshots.append({
            'mps': mps, 'label': label,
            'original_size': len(vector),
            'compressed_size': sum(t.size for t in mps),
        })

    def _mps_inner_product(self, mps1, mps2) -> float:
        result = np.ones((1, 1))
        for t1, t2 in zip(mps1, mps2):
            result = np.einsum('ab,bic,dje->acdj', result, t1, t2)
            result = result.reshape(result.shape[0] * result.shape[1], -1)
        return float(np.trace(result))

    def retrieve(self, query: np.ndarray, top_k: int = 3):
        query_mps = self._vector_to_mps(query)
        sims = []
        for snap in self.snapshots:
            sims.append((snap['label'],
                         self._mps_inner_product(query_mps, snap['mps'])))
        sims.sort(key=lambda x: x[1], reverse=True)
        return sims[:top_k]


class SphereBuffer:
    def __init__(self, field_dim: int = 512, backprop_batch: int = 32,
                 enable_enterprise: bool = True,
                 state_path: str = "data/sphere_buffer_state.npz"):
        self.field_dim = field_dim
        self.backprop_batch = backprop_batch
        self._enable_enterprise = enable_enterprise

        self.wiener = WienerFilter(window_size=64)
        self.live_buffer: deque = deque(maxlen=backprop_batch * 4)
        self.coherence = CoherenceDetector(max_history=1440)
        self.tn_archive = TensorNetworkBuffer(bond_dim=16)

        # Enterprise
        self._drift_cb = CircuitBreaker("buffer_drift", failure_threshold=5)
        self._mps_cb = CircuitBreaker("buffer_mps", failure_threshold=3)
        self._health = HealthSensor("buffer")
        self._audit = AuditChain()
        self._atomic = AtomicState()
        self._state_path = state_path
        self.tick = 0

    def drift_step(self, raw_field: np.ndarray, queue_depth: int = 0) -> np.ndarray:
        if KillSwitch.check():
            return raw_field

        health = self._health.sample() if self._enable_enterprise else {}

        # Circuit breaker around the whole drift step
        def _do_drift():
            cleaned = self.wiener.filter_vector(raw_field)
            mag = float(np.linalg.norm(cleaned))
            self.coherence.sample(mag, queue_depth)
            diag = self.coherence.detect()

            if diag['status'].startswith('CYCLIC'):
                self.wiener.window_size = min(512, self.wiener.window_size + 10)
            elif diag['oscillating']:
                self.wiener.window_size = max(16, self.wiener.window_size - 5)
            elif diag['growing']:
                self.wiener.noise_power *= 1.1

            self.live_buffer.append(cleaned.copy())

            # MPS archive under circuit breaker
            def _do_archive():
                if self.tick % 10 == 0:
                    self.tn_archive.store(cleaned, label=f"tick_{self.tick}")
            try:
                self._mps_cb.call(_do_archive)
            except CircuitBreakerOpen:
                pass  # Skip archive, keep live buffer

            self.tick += 1
            return cleaned

        try:
            result = self._drift_cb.call(_do_drift)
            if self._enable_enterprise:
                self._audit.append("buffer", "drift",
                                   {'tick': self.tick, 'queue_depth': queue_depth},
                                   {'status': 'ok'}, health)
            return result
        except (CircuitBreakerOpen, Exception) as e:
            if self._enable_enterprise:
                self._audit.append("buffer", "drift",
                                   {'tick': self.tick}, {'error': str(e)}, health)
            return raw_field  # Graceful fallback: pass through unfiltered

    def get_backprop_batch(self, batch_size: Optional[int] = None) -> np.ndarray:
        bs = batch_size or self.backprop_batch
        recent = list(self.live_buffer)[-bs:]
        if not recent:
            return np.zeros((1, self.field_dim))
        return np.stack(recent)

    def retrieve_similar(self, query: np.ndarray, top_k: int = 3):
        return self.tn_archive.retrieve(query, top_k=top_k)

    def save(self):
        if not self._enable_enterprise:
            return
        self._atomic.save(self._state_path, {
            'live_buffer': np.array(list(self.live_buffer)),
            'tick': np.array([self.tick]),
            'wiener_window': np.array([self.wiener.window_size]),
            'wiener_noise': np.array([self.wiener.noise_power]),
        }, meta={'version': '1.0', 'module': 'sphere_buffer'})

    def load(self) -> bool:
        if not self._enable_enterprise:
            return False
        arrays, meta = self._atomic.load(self._state_path)
        if arrays is None:
            return False
        if 'live_buffer' in arrays and arrays['live_buffer'].size:
            self.live_buffer.clear()
            for row in arrays['live_buffer']:
                self.live_buffer.append(row)
        self.tick = int(arrays.get('tick', [0])[0])
        self.wiener.window_size = int(arrays.get('wiener_window', [64])[0])
        self.wiener.noise_power = float(arrays.get('wiener_noise', [0.1])[0])
        return True

    def diagnostics(self) -> Dict[str, Any]:
        return {
            'coherence': self.coherence.detect(),
            'archive_size': len(self.tn_archive.snapshots),
            'live_buffer_size': len(self.live_buffer),
            'wiener_window': self.wiener.window_size,
            'tick': self.tick,
            'circuit_breaker': self._drift_cb.status() if self._enable_enterprise else {},
            'health': self._health.sample() if self._enable_enterprise else {},
        }
