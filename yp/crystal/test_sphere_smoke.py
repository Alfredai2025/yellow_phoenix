#!/usr/bin/env python3
"""Smoke tests for Crystal Sphere modules."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from yp.crystal.sphere_buffer import SphereBuffer
from yp.crystal.sphere_phase_conjugate import SpherePhaseConjugate
from yp.crystal.sphere_adaptation_loop import SphereAdaptationLoop
from yp.crystal.sphere_ffi_bridge import SphereRotorBank


def test_rotor_bank():
    bank = SphereRotorBank(dim=512)
    assert len(bank) == 60
    for i in range(len(bank)):
        bank.score(i, float(i) * 0.1)
    assert bank.best() == 59
    assert bank.top_k(5) == [59, 58, 57, 56, 55]
    slerp = bank.slerp(0, 1, 0.5)
    assert slerp is not None
    assert slerp.shape == (4,)
    print("test_rotor_bank PASSED")


def test_sphere_buffer():
    buf = SphereBuffer(field_dim=64)
    for i in range(100):
        raw = np.random.randn(64) * 0.1
        cleaned = buf.drift_step(raw, queue_depth=i % 20)
    diag = buf.diagnostics()
    assert diag['archive_size'] == 10
    assert diag['live_buffer_size'] == 100
    print("test_sphere_buffer PASSED")


def test_phase_conjugate():
    pc = SpherePhaseConjugate(field_dim=64)
    field = np.random.randn(64)
    ref = np.random.randn(64)
    conj = pc.process(field, ref)
    assert conj.shape == (64,)
    candidates = [{'idx': i, 'score': float(i)} for i in range(8)]
    selected = pc.select_rotor(candidates, score_fn=lambda c: c['score'])
    assert 0 <= selected['idx'] < 8
    print("test_phase_conjugate PASSED")


def test_adaptation_loop():
    loop = SphereAdaptationLoop(param_dim=64)
    for _ in range(5):
        diag = loop.step()
    assert diag['step'] == 5
    assert diag['accepted'] is True
    print("test_adaptation_loop PASSED")


if __name__ == "__main__":
    test_rotor_bank()
    test_sphere_buffer()
    test_phase_conjugate()
    test_adaptation_loop()
    print("\nAll Crystal Sphere smoke tests passed.")
