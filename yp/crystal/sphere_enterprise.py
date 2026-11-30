#!/usr/bin/env python3
"""
sphere_enterprise.py
Enterprise safety layer: atomic state, circuit breaker, health sensors,
audit chain, kill switch, graceful degradation.
"""

import hashlib
import json
import os
import time
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable, Tuple
import numpy as np


# =============================================================================
# 1. ATOMIC STATE — checksum-protected save/load (matches DynamicHolographicMemory)
# =============================================================================
class AtomicState:
    def save(self, path: str, arrays: Dict[str, np.ndarray],
             meta: Optional[Dict] = None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp_base = path + ".tmp"
        tmp_path = tmp_base + ".npz"
        payload = dict(arrays)
        if meta:
            payload['_meta_json'] = np.frombuffer(
                json.dumps(meta, ensure_ascii=False).encode('utf-8'),
                dtype=np.uint8)
        np.savez(tmp_base, allow_pickle=False, **payload)
        os.sync()
        with open(tmp_path, 'rb') as f:
            h = hashlib.blake2b(f.read()).hexdigest()
        with open(tmp_base + '.hash', 'w') as f:
            f.write(h)
        bak = path + '.bak'
        if os.path.exists(path):
            if os.path.exists(bak):
                os.remove(bak)
            os.rename(path, bak)
        os.rename(tmp_path, path)
        os.rename(tmp_base + '.hash', path + '.hash')

    def load(self, path: str) -> Tuple[Optional[Dict[str, np.ndarray]],
                                        Optional[Dict]]:
        for p in [path, path + '.bak']:
            if not os.path.exists(p):
                continue
            hp = p + '.hash'
            if not os.path.exists(hp):
                continue
            with open(p, 'rb') as f:
                expected = hashlib.blake2b(f.read()).hexdigest()
            with open(hp, 'r') as f:
                stored = f.read().strip()
            if expected != stored:
                continue
            data = np.load(p, allow_pickle=False)
            arrays = {k: v for k, v in data.items()
                      if not k.startswith('_')}
            meta = None
            if '_meta_json' in data:
                meta = json.loads(data['_meta_json'].tobytes().decode('utf-8'))
            return arrays, meta
        return None, None


# =============================================================================
# 2. CIRCUIT BREAKER — tri-state with recovery timeout
# =============================================================================
class CircuitBreakerOpen(Exception):
    pass


class CircuitBreaker:
    CLOSED = 'CLOSED'
    OPEN = 'OPEN'
    HALF_OPEN = 'HALF_OPEN'

    def __init__(self, name: str, failure_threshold: int = 5,
                 recovery_timeout: float = 30.0, half_open_max: int = 3):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max = half_open_max
        self.state = self.CLOSED
        self.failures = 0
        self.last_failure_time = 0.0
        self.half_open_attempts = 0
        self._lock = threading.Lock()
        self.metrics = {'successes': 0, 'failures': 0, 'rejects': 0}

    def call(self, fn: Callable, *args, **kwargs):
        with self._lock:
            if self.state == self.OPEN:
                if time.time() - self.last_failure_time >= self.recovery_timeout:
                    self.state = self.HALF_OPEN
                    self.half_open_attempts = 0
                else:
                    self.metrics['rejects'] += 1
                    raise CircuitBreakerOpen(f"{self.name} is OPEN")

            if self.state == self.HALF_OPEN and self.half_open_attempts >= self.half_open_max:
                self.metrics['rejects'] += 1
                raise CircuitBreakerOpen(f"{self.name} HALF_OPEN limit reached")

            if self.state == self.HALF_OPEN:
                self.half_open_attempts += 1

        try:
            result = fn(*args, **kwargs)
            self._record_success()
            return result
        except Exception:
            self._record_failure()
            raise

    def _record_success(self):
        with self._lock:
            self.failures = 0
            if self.state == self.HALF_OPEN:
                self.state = self.CLOSED
                self.half_open_attempts = 0
            self.metrics['successes'] += 1

    def _record_failure(self):
        with self._lock:
            self.failures += 1
            self.last_failure_time = time.time()
            if self.state == self.HALF_OPEN:
                self.state = self.OPEN
            elif self.failures >= self.failure_threshold:
                self.state = self.OPEN
            self.metrics['failures'] += 1

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                'name': self.name,
                'state': self.state,
                'failures': self.failures,
                'metrics': self.metrics.copy(),
            }


# =============================================================================
# 3. HEALTH SENSOR — thermal + memory + latency (psutil optional)
# =============================================================================
class HealthSensor:
    def __init__(self, name: str, thermal_limit_c: float = 85.0,
                 memory_limit_gb: float = 14.0, sample_ttl: float = 1.0):
        self.name = name
        self.thermal_limit = thermal_limit_c
        self.memory_limit_gb = memory_limit_gb
        self.sample_ttl = sample_ttl
        self._has_psutil = False
        self._cached = None
        self._cached_at = 0.0
        try:
            import psutil
            self._has_psutil = True
            self._psutil = psutil
            # Prime non-blocking cpu_percent baseline
            self._psutil.cpu_percent(interval=None)
        except ImportError:
            pass

    def sample(self) -> Dict[str, Any]:
        now = time.time()
        if self._cached is not None and (now - self._cached_at) < self.sample_ttl:
            return self._cached

        result = {
            'timestamp': now,
            'thermal_status': 'UNKNOWN',
            'cpu_percent': 0.0,
            'memory_gb': 0.0,
            'memory_limit_gb': self.memory_limit_gb,
            'thermal_limit_c': self.thermal_limit,
        }
        if self._has_psutil:
            try:
                # Non-blocking: compares to previous call
                result['cpu_percent'] = self._psutil.cpu_percent(interval=None)
                mem = self._psutil.virtual_memory()
                result['memory_gb'] = mem.used / (1024 ** 3)
                temps = self._psutil.sensors_temperatures()
                if temps:
                    max_temp = max(
                        max(s.current for s in sensors if s.current is not None)
                        for sensors in temps.values() if sensors
                    )
                    result['max_temp_c'] = max_temp
                    if max_temp >= self.thermal_limit:
                        result['thermal_status'] = 'CRITICAL'
                    elif max_temp >= self.thermal_limit * 0.85:
                        result['thermal_status'] = 'WARNING'
                    else:
                        result['thermal_status'] = 'OK'
            except Exception:
                pass
        self._cached = result
        self._cached_at = now
        return result

    def is_thermal_critical(self) -> bool:
        return self.sample().get('thermal_status') == 'CRITICAL'


# =============================================================================
# 4. AUDIT CHAIN — tamper-evident append-only log
# =============================================================================
class AuditChain:
    def __init__(self, path: str = "data/sphere_audit.log"):
        self.path = path
        self._lock = threading.Lock()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._last_hash = self._load_last_hash()

    def _load_last_hash(self) -> str:
        if not os.path.exists(self.path):
            return '0' * 64
        try:
            with open(self.path, 'r') as f:
                lines = f.readlines()
                if lines:
                    return json.loads(lines[-1]).get('hash', '0' * 64)
        except Exception:
            pass
        return '0' * 64

    def append(self, module: str, action: str, params: Dict,
               outcome: Any, health: Optional[Dict] = None):
        record = {
            'timestamp': time.time(),
            'module': module,
            'action': action,
            'params_hash': hashlib.blake2b(
                json.dumps(params, sort_keys=True, default=str).encode()
            ).hexdigest()[:16],
            'outcome_hash': hashlib.blake2b(
                json.dumps(outcome, sort_keys=True, default=str).encode()
            ).hexdigest()[:16],
            'prev_hash': self._last_hash,
            'health': health or {},
        }
        payload = json.dumps(record, sort_keys=True, default=str)
        record['hash'] = hashlib.blake2b(
            (self._last_hash + payload).encode()).hexdigest()
        self._last_hash = record['hash']
        with self._lock:
            with open(self.path, 'a') as f:
                f.write(json.dumps(record, default=str) + '\n')
                f.flush()
                os.fsync(f.fileno())

    def verify(self) -> Tuple[bool, int]:
        if not os.path.exists(self.path):
            return True, 0
        prev_hash = '0' * 64
        count = 0
        with open(self.path, 'r') as f:
            for line in f:
                stored = json.loads(line)
                rec_copy = {k: v for k, v in stored.items() if k != 'hash'}
                payload = json.dumps(rec_copy, sort_keys=True, default=str)
                expected = hashlib.blake2b(
                    (prev_hash + payload).encode()).hexdigest()
                if stored['hash'] != expected:
                    return False, count
                prev_hash = stored['hash']
                count += 1
        return True, count


# =============================================================================
# 5. KILL SWITCH — global safe mode
# =============================================================================
class KillSwitch:
    DEFAULT_PATH = "data/SPHERE_KILL_SWITCH"

    @classmethod
    def check(cls, path: str = DEFAULT_PATH) -> bool:
        return os.path.exists(path)

    @classmethod
    def engage(cls, path: str = DEFAULT_PATH, reason: str = ""):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            f.write(f"{time.time()}: {reason}\n")

    @classmethod
    def disengage(cls, path: str = DEFAULT_PATH):
        if os.path.exists(path):
            os.remove(path)

    @classmethod
    def reason(cls, path: str = DEFAULT_PATH) -> str:
        if not os.path.exists(path):
            return ""
        try:
            with open(path, 'r') as f:
                return f.read().strip()
        except Exception:
            return ""


# =============================================================================
# 6. GRACEFUL DEGRADATION — primary + fallback with circuit breaker
# =============================================================================
class GracefulDegradation:
    def __init__(self, primary: Callable, fallback: Callable,
                 circuit_breaker: CircuitBreaker):
        self.primary = primary
        self.fallback = fallback
        self.cb = circuit_breaker

    def __call__(self, *args, **kwargs):
        try:
            return self.cb.call(self.primary, *args, **kwargs)
        except (CircuitBreakerOpen, Exception):
            return self.fallback(*args, **kwargs)
