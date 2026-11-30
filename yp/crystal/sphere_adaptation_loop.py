#!/usr/bin/env python3
"""
sphere_adaptation_loop.py
Forward → Evaluate → Backward → Update
With stagnation detection, annealing, VQE fallback, and enterprise safety.
"""

import math
import random
from collections import deque
from typing import Callable, Optional, Dict, Any
import numpy as np

from yp.crystal.sphere_enterprise import (
    CircuitBreaker, CircuitBreakerOpen, AtomicState, AuditChain,
    HealthSensor, KillSwitch
)


class StagnationMonitor:
    def __init__(self, history_len: int = 50, variance_threshold: float = 100.0):
        self.fitness_history = deque(maxlen=history_len)
        self.stagnation_counter = 0
        self.variance_threshold = variance_threshold

    def push(self, fitness: float) -> str:
        self.fitness_history.append(fitness)
        if len(self.fitness_history) < 10:
            return 'WARMUP'
        mean_f = sum(self.fitness_history) / len(self.fitness_history)
        variance = sum((x - mean_f) ** 2 for x in self.fitness_history) / len(self.fitness_history)
        is_stagnant = (variance < self.variance_threshold and
                       len(self.fitness_history) == self.fitness_history.maxlen)
        if is_stagnant:
            self.stagnation_counter += 1
            if self.stagnation_counter > 3:
                return 'SHOCK'
            return 'STAGNANT'
        else:
            self.stagnation_counter = max(0, self.stagnation_counter - 1)
            return 'CONVERGING' if self.stagnation_counter == 0 else 'RECOVERING'


class AnnealingGate:
    def __init__(self, start_temp: float = 1.0, cooling_rate: float = 0.995):
        self.temperature = start_temp
        self.cooling_rate = cooling_rate
        self.momentum = 0.0

    def accept(self, current_score: float, proposed_score: float) -> bool:
        if proposed_score > current_score:
            self.momentum = 0.9 * self.momentum + 0.1 * (proposed_score - current_score)
            self.temperature *= self.cooling_rate
            return True
        delta = proposed_score - current_score
        prob = math.exp(delta / self.temperature) if self.temperature > 1e-9 else 0.0
        self.temperature *= self.cooling_rate
        return random.random() < prob


class VQEUpdate:
    def __init__(self, num_params: int, lr: float = 0.01):
        self.n = num_params
        self.params = np.random.randn(self.n) * 0.01
        self.lr = lr

    def step(self, cost_fn: Callable[[np.ndarray], float]) -> np.ndarray:
        gradients = np.zeros(self.n)
        shift = math.pi / 2
        for i in range(self.n):
            p_plus = self.params.copy()
            p_plus[i] += shift
            p_minus = self.params.copy()
            p_minus[i] -= shift
            gradients[i] = (cost_fn(p_plus) - cost_fn(p_minus)) / 2.0
        self.params -= self.lr * gradients
        self.lr *= 0.995
        return self.params


class SphereAdaptationLoop:
    def __init__(self, param_dim: int = 512, use_vqe_fallback: bool = True,
                 enable_enterprise: bool = True,
                 state_path: str = "data/sphere_loop_state.npz"):
        self.param_dim = param_dim
        self.current_params = np.random.randn(param_dim) * 0.01
        self.current_score = -1e9
        self.step_count = 0

        self.stagnation = StagnationMonitor(history_len=50)
        self.annealing = AnnealingGate(start_temp=1.0)
        self.vqe = VQEUpdate(num_params=param_dim) if use_vqe_fallback else None
        self.use_vqe_fallback = use_vqe_fallback
        self.perturb_fn: Optional[Callable] = None

        # Enterprise
        self._enable_enterprise = enable_enterprise
        self._step_cb = CircuitBreaker("adaptation_step", failure_threshold=5,
                                        recovery_timeout=60.0)
        self._health = HealthSensor("adaptation_loop")
        self._audit = AuditChain()
        self._atomic = AtomicState()
        self._state_path = state_path

    def forward(self, params: Optional[np.ndarray] = None) -> np.ndarray:
        p = params if params is not None else self.current_params
        return p

    def evaluate(self, state: np.ndarray) -> float:
        return -float(np.linalg.norm(state))

    def backward(self, state: np.ndarray) -> np.ndarray:
        eps = 1e-4
        grad = np.zeros_like(state)
        base = self.evaluate(state)
        for i in range(len(state)):
            s = state.copy()
            s[i] += eps
            grad[i] = (self.evaluate(s) - base) / eps
        return grad

    def inject_topological_perturbation(self):
        if self.perturb_fn:
            self.perturb_fn(self)
        else:
            self.current_params += np.random.randn(self.param_dim) * 0.1

    def _do_step(self) -> Dict[str, Any]:
        # Thermal critical check
        if self._enable_enterprise and self._health.is_thermal_critical():
            return {
                'step': self.step_count,
                'score': self.current_score,
                'status': 'THERMAL_SKIP',
                'accepted': False,
                'temperature': self.annealing.temperature,
                'momentum': self.annealing.momentum,
            }

        proposed = self.forward()
        score = self.evaluate(proposed)
        status = self.stagnation.push(score)

        if status == 'SHOCK':
            self.inject_topological_perturbation()
            proposed = self.forward()
            score = self.evaluate(proposed)

        gradient = self.backward(proposed)
        accepted = False

        if self.annealing.accept(self.current_score, score):
            self.current_params = proposed - 0.01 * gradient
            self.current_score = score
            accepted = True
        elif self.use_vqe_fallback and self.vqe is not None:
            def cost_fn(p):
                return -self.evaluate(self.forward(p))
            self.vqe.params = self.current_params.copy()
            new_params = self.vqe.step(cost_fn)
            new_score = self.evaluate(self.forward(new_params))
            if new_score > self.current_score:
                self.current_params = new_params
                self.current_score = new_score
                accepted = True

        self.step_count += 1
        return {
            'step': self.step_count,
            'score': self.current_score,
            'status': status,
            'accepted': accepted,
            'temperature': self.annealing.temperature,
            'momentum': self.annealing.momentum,
        }

    def step(self) -> Dict[str, Any]:
        if KillSwitch.check():
            return {
                'step': self.step_count,
                'score': self.current_score,
                'status': 'KILL_SWITCH',
                'accepted': False,
                'temperature': 0.0,
                'momentum': 0.0,
            }

        health = self._health.sample() if self._enable_enterprise else {}

        try:
            result = self._step_cb.call(self._do_step)
            if self._enable_enterprise:
                self._audit.append("adaptation", "step",
                                   {'step': result['step']},
                                   result, health)
            return result
        except (CircuitBreakerOpen, Exception) as e:
            # Graceful fallback: greedy ascent without annealing
            proposed = self.forward()
            score = self.evaluate(proposed)
            accepted = score > self.current_score
            if accepted:
                self.current_params = proposed
                self.current_score = score
            self.step_count += 1
            fallback_result = {
                'step': self.step_count,
                'score': self.current_score,
                'status': 'FALLBACK_GREEDY',
                'accepted': accepted,
                'temperature': 0.0,
                'momentum': 0.0,
                'error': str(e),
            }
            if self._enable_enterprise:
                self._audit.append("adaptation", "step",
                                   {'step': self.step_count},
                                   fallback_result, health)
            return fallback_result

    def save(self):
        if not self._enable_enterprise:
            return
        self._atomic.save(self._state_path, {
            'current_params': self.current_params,
            'current_score': np.array([self.current_score]),
            'step_count': np.array([self.step_count]),
            'annealing_temp': np.array([self.annealing.temperature]),
        }, meta={'version': '1.0', 'module': 'sphere_adaptation_loop'})

    def load(self) -> bool:
        if not self._enable_enterprise:
            return False
        arrays, meta = self._atomic.load(self._state_path)
        if arrays is None:
            return False
        self.current_params = arrays['current_params']
        self.current_score = float(arrays['current_score'][0])
        self.step_count = int(arrays['step_count'][0])
        self.annealing.temperature = float(arrays['annealing_temp'][0])
        return True

    def enterprise_status(self) -> Dict[str, Any]:
        return {
            'circuit_breaker': self._step_cb.status() if self._enable_enterprise else {},
            'health': self._health.sample() if self._enable_enterprise else {},
        }
