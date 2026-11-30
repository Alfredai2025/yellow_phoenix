#!/usr/bin/env python3
"""Enterprise smoke tests for Crystal Sphere."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import os
import time
import tempfile

from yp.crystal.sphere_enterprise import (
    AtomicState, CircuitBreaker, AuditChain, KillSwitch,
    HealthSensor, CircuitBreakerOpen
)
from yp.crystal.sphere_buffer import SphereBuffer
from yp.crystal.sphere_phase_conjugate import SpherePhaseConjugate
from yp.crystal.sphere_adaptation_loop import SphereAdaptationLoop
from yp.crystal.sphere_ffi_bridge import SphereRotorBank


def test_atomic_state():
    with tempfile.TemporaryDirectory() as td:
        a = AtomicState()
        path = os.path.join(td, "state.npz")
        a.save(path, {'x': np.array([1, 2, 3])}, meta={'v': 1})
        arrays, meta = a.load(path)
        assert np.array_equal(arrays['x'], [1, 2, 3])
        assert meta['v'] == 1
        # Corrupt and verify fallback
        with open(path, 'wb') as f:
            f.write(b'garbage')
        arrays2, meta2 = a.load(path)
        assert arrays2 is None
    print("test_atomic_state PASSED")


def test_circuit_breaker():
    cb = CircuitBreaker("test", failure_threshold=2, recovery_timeout=0.5)
    def fail():
        raise RuntimeError("boom")
    cb.call(lambda: 42)  # success
    try:
        cb.call(fail)
    except RuntimeError:
        pass
    try:
        cb.call(fail)
    except RuntimeError:
        pass
    assert cb.state == cb.OPEN
    try:
        cb.call(lambda: 42)
        assert False, "should be open"
    except CircuitBreakerOpen:
        pass
    time.sleep(0.6)
    cb.call(lambda: 42)  # half-open recovery
    assert cb.state == cb.CLOSED
    print("test_circuit_breaker PASSED")


def test_kill_switch():
    assert not KillSwitch.check()
    KillSwitch.engage(reason="test")
    assert KillSwitch.check()
    assert "test" in KillSwitch.reason()
    KillSwitch.disengage()
    assert not KillSwitch.check()
    print("test_kill_switch PASSED")


def test_audit_chain():
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "audit.log")
        ac = AuditChain(path)
        ac.append("mod", "act", {'p': 1}, "ok")
        ac.append("mod", "act2", {'p': 2}, "ok")
        ok, count = ac.verify()
        assert ok and count == 2
        # Tamper
        with open(path, 'a') as f:
            f.write('{"hash": "bad"}\n')
        ok2, count2 = ac.verify()
        assert not ok2
    print("test_audit_chain PASSED")


def test_rotor_bank_enterprise():
    bank = SphereRotorBank(dim=64)
    assert len(bank) == 60
    for i in range(len(bank)):
        bank.score(i, float(i) * 0.1)
    assert bank.best() == 59
    assert bank.top_k(5) == [59, 58, 57, 56, 55]
    s = bank.slerp(0, 1, 0.5)
    assert s is not None and s.shape == (4,)
    status = bank.enterprise_status()
    assert 'circuit_breaker' in status
    print("test_rotor_bank_enterprise PASSED")


def test_buffer_enterprise():
    buf = SphereBuffer(field_dim=64, enable_enterprise=True,
                       state_path="data/test_buf.npz")
    for i in range(100):
        raw = np.random.randn(64).astype(np.float32) * 0.1
        cleaned = buf.drift_step(raw, queue_depth=i % 20)
    diag = buf.diagnostics()
    assert diag['live_buffer_size'] == 100
    buf.save()
    assert buf.load()
    diag2 = buf.diagnostics()
    assert diag2['tick'] == 100
    print("test_buffer_enterprise PASSED")


def test_phase_enterprise():
    pc = SpherePhaseConjugate(field_dim=64, enable_enterprise=True)
    field = np.random.randn(64).astype(np.float32)
    ref = np.random.randn(64).astype(np.float32)
    conj = pc.process(field, ref)
    assert conj.shape == (64,)
    candidates = [{'idx': i, 'score': float(i)} for i in range(8)]
    sel = pc.select_rotor(candidates, score_fn=lambda c: c['score'])
    assert 0 <= sel['idx'] < 8
    print("test_phase_enterprise PASSED")


def test_adaptation_enterprise():
    loop = SphereAdaptationLoop(param_dim=64, enable_enterprise=True,
                                state_path="data/test_loop.npz")
    for _ in range(5):
        diag = loop.step()
    assert diag['step'] == 5
    loop.save()
    assert loop.load()
    assert loop.step_count == 5
    print("test_adaptation_enterprise PASSED")


def test_kill_switch_propagation():
    KillSwitch.engage(reason="soak_test")
    buf = SphereBuffer(field_dim=8, enable_enterprise=True)
    raw = np.ones(8)
    out = buf.drift_step(raw)
    assert np.array_equal(out, raw)  # pass-through in safe mode
    pc = SpherePhaseConjugate(field_dim=8, enable_enterprise=True)
    assert np.array_equal(pc.process(raw, raw), raw)
    loop = SphereAdaptationLoop(param_dim=8, enable_enterprise=True)
    r = loop.step()
    assert r['status'] == 'KILL_SWITCH'
    KillSwitch.disengage()
    print("test_kill_switch_propagation PASSED")


if __name__ == "__main__":
    test_atomic_state()
    test_circuit_breaker()
    test_kill_switch()
    test_audit_chain()
    test_rotor_bank_enterprise()
    test_buffer_enterprise()
    test_phase_enterprise()
    test_adaptation_enterprise()
    test_kill_switch_propagation()
    print("\nAll enterprise smoke tests passed.")
