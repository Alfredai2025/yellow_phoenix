#!/usr/bin/env python3
"""
sphere_phase_conjugate.py
Phase conjugation + quantum-inspired amplification + enterprise safety
"""

import math
import random
from typing import List, Callable, Dict, Any
import numpy as np

from yp.crystal.sphere_enterprise import (
    CircuitBreaker, CircuitBreakerOpen, AuditChain,
    HealthSensor, KillSwitch
)


class PhaseConjugator:
    def __init__(self, dim: int = 512):
        self.dim = dim

    def conjugate(self, field: np.ndarray, reference: np.ndarray) -> np.ndarray:
        Ff = np.fft.fft(field)
        Fr = np.fft.fft(reference)
        phase_align = np.conj(Fr) * Ff / (np.abs(Fr) + 1e-9)
        return np.real(np.fft.ifft(phase_align))

    def amplify_resonance(self, field: np.ndarray, resonance_freq: float,
                          bandwidth: float = 0.05) -> np.ndarray:
        spectrum = np.fft.fft(field)
        freqs = np.fft.fftfreq(len(field))
        mask = np.exp(-((freqs - resonance_freq) ** 2) / (2 * bandwidth ** 2))
        return np.real(np.fft.ifft(spectrum * (1.0 + mask)))


class PhaseConjugateAmplifier:
    def __init__(self, num_hypotheses: int = 16):
        self.K = num_hypotheses
        self.reset()

    def reset(self):
        self.amplitudes = np.ones(self.K) / np.sqrt(self.K)

    def amplify(self, rewards: np.ndarray) -> int:
        if len(rewards) != self.K:
            # Pad with neutral mean
            mean_r = rewards.mean() if len(rewards) else 0.0
            rewards = np.concatenate([
                rewards,
                np.full(self.K - len(rewards), mean_r)
            ])
        mean_reward = np.mean(rewards)
        for k in range(self.K):
            if rewards[k] > mean_reward:
                self.amplitudes[k] *= 1.2
            else:
                self.amplitudes[k] *= 0.8
        norm = np.linalg.norm(self.amplitudes)
        if norm > 1e-9:
            self.amplitudes /= norm
        probs = np.abs(self.amplitudes) ** 2
        probs /= probs.sum()
        return int(np.random.choice(self.K, p=probs))


class QuantumAnnealingSelector:
    def select(self, candidates: List, energy_fn: Callable) -> int:
        T = 1.0
        current_idx = 0
        current_energy = energy_fn(candidates[0])
        for _ in range(100):
            new_idx = random.randint(0, len(candidates) - 1)
            new_energy = energy_fn(candidates[new_idx])
            delta_E = new_energy - current_energy
            if delta_E < 0:
                current_idx = new_idx
                current_energy = new_energy
            else:
                tunnel_prob = math.exp(-delta_E / T) if T > 1e-9 else 0.0
                if random.random() < tunnel_prob:
                    current_idx = new_idx
                    current_energy = new_energy
            T *= 0.95
        return current_idx


class SpherePhaseConjugate:
    def __init__(self, field_dim: int = 512, top_k: int = 16,
                 enable_enterprise: bool = True):
        self.field_dim = field_dim
        self.top_k = top_k
        self._enable_enterprise = enable_enterprise

        self.conjugator = PhaseConjugator(dim=field_dim)
        self.amplifier = PhaseConjugateAmplifier(num_hypotheses=top_k)
        self.annealer = QuantumAnnealingSelector()

        # Enterprise
        self._fft_cb = CircuitBreaker("phase_fft", failure_threshold=5)
        self._select_cb = CircuitBreaker("phase_select", failure_threshold=5)
        self._health = HealthSensor("phase_conjugate")
        self._audit = AuditChain()

    def process(self, field: np.ndarray, reference: np.ndarray) -> np.ndarray:
        if KillSwitch.check():
            return field

        health = self._health.sample() if self._enable_enterprise else {}

        def _do_fft():
            return self.conjugator.conjugate(field, reference)

        try:
            result = self._fft_cb.call(_do_fft)
            if self._enable_enterprise:
                self._audit.append("phase", "conjugate",
                                   {'field_norm': round(float(np.linalg.norm(field)), 2)},
                                   {'status': 'ok'}, health)
            return result
        except (CircuitBreakerOpen, Exception) as e:
            if self._enable_enterprise:
                self._audit.append("phase", "conjugate", {},
                                   {'error': str(e)}, health)
            return field  # Graceful fallback: identity

    def select_rotor(self, candidates: List[Dict], score_fn: Callable) -> Dict:
        if KillSwitch.check():
            return candidates[0] if candidates else {}

        health = self._health.sample() if self._enable_enterprise else {}

        def _do_select():
            if len(candidates) <= self.top_k:
                top = candidates
            else:
                scored = [(c, score_fn(c)) for c in candidates]
                scored.sort(key=lambda x: x[1], reverse=True)
                top = [c for c, _ in scored[:self.top_k]]

            rewards = np.array([score_fn(c) for c in top])
            if rewards.std() < 1e-3:
                idx = self.annealer.select(top, lambda c: -score_fn(c))
                return top[idx]

            amp_idx = self.amplifier.amplify(rewards)
            return top[min(amp_idx, len(top) - 1)]

        try:
            result = self._select_cb.call(_do_select)
            if self._enable_enterprise:
                self._audit.append("phase", "select_rotor",
                                   {'candidates': len(candidates)},
                                   {'selected_idx': result.get('idx', -1)}, health)
            return result
        except (CircuitBreakerOpen, Exception) as e:
            if self._enable_enterprise:
                self._audit.append("phase", "select_rotor",
                                   {'candidates': len(candidates)},
                                   {'error': str(e)}, health)
            return candidates[0] if candidates else {}  # Fallback to first
