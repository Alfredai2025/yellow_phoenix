#!/usr/bin/env python3
"""
sphere_query_router.py
Crystal Sphere query router — wires sphere into live YP retrieval path.
Policy: REINFORCE over 60 rotor keys × 4 tiers.
"""

import math
import random
from typing import Dict, List, Callable, Tuple, Optional, Any
import numpy as np

from yp.crystal.sphere_enterprise import (
    AtomicState, AuditChain, HealthSensor, KillSwitch
)
from yp.crystal.sphere_buffer import SphereBuffer
from yp.crystal.sphere_phase_conjugate import SpherePhaseConjugate
from yp.crystal.sphere_ffi_bridge import SphereRotorBank


class SphereQueryRouter:
    """
    Routes queries through the Crystal Sphere before hitting YP retrieval.

    Policy parameters:
      - rotor_keys: (60, embed_dim) learned modulation vectors
      - tier_logits: (4,) learned tier selection logits

    Actions:
      - rotor_idx ∈ [0, 59]
      - tier_idx ∈ [0, 3]    (beacon, keyword, ISM, BinaryHNSW)

    Reward: R@1 = 1.0 if ground_truth_pid == top-1 result, else 0.0
    """

    TIER_NAMES = ['beacon', 'keyword', 'ism', 'binary_hnsw']

    def __init__(
        self,
        embed_dim: int = 512,
        search_fns: Optional[Dict[str, Callable]] = None,
        buffer: Optional[SphereBuffer] = None,
        phase: Optional[SpherePhaseConjugate] = None,
        rotor_bank: Optional[SphereRotorBank] = None,
        enable_enterprise: bool = True,
        state_path: str = "data/sphere_router_state.npz",
        lr: float = 0.001,
        baseline_decay: float = 0.99,
    ):
        self.embed_dim = embed_dim
        self.search_fns = search_fns or {}
        self.buffer = buffer
        self.phase = phase
        self.rotor_bank = rotor_bank or SphereRotorBank(dim=embed_dim)
        self._enable_enterprise = enable_enterprise
        self._state_path = state_path
        self.lr = 0.0002  # lowered from 0.001 to prevent overshoot
        self.baseline_decay = baseline_decay

        # Policy parameters — unit-normalized random vectors on the sphere.
        # Normalization is required so the VSA perturbation scale (25.0) below
        # produces a predictable ~20% bit-flip rate.
        self.rotor_keys = np.random.randn(60, embed_dim).astype(np.float32)
        norms = np.linalg.norm(self.rotor_keys, axis=1, keepdims=True)
        self.rotor_keys = self.rotor_keys / (norms + 1e-9)
        self.tier_logits = np.zeros(4, dtype=np.float32)

        # Baseline for variance reduction
        self.baseline = 0.0

        # ── Resonant REINFORCE (hybrid A+B) ──
        self.use_continuous_policy = True
        self.orientation_proj = np.random.randn(3, embed_dim).astype(np.float32) * 0.01
        self.key_directions = self._init_key_directions()
        self.curvature_lambda = 0.2
        self.exploration_steps = 500
        self.last_curvature = 0.0

        # Enterprise
        self._audit = AuditChain()
        self._health = HealthSensor("query_router")
        self._atomic = AtomicState()
        self.step_count = 0

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        e = np.exp(logits - np.max(logits))
        return e / (e.sum() + 1e-12)

    # ── Resonant REINFORCE helpers ──
    def _init_key_directions(self):
        """Golden ratio spiral on S² for 60 keys."""
        n = 60
        phi = (1 + 5**0.5) / 2
        directions = []
        for i in range(n):
            y = 1 - (i / (n - 1)) * 2
            radius = (1 - y*y)**0.5
            theta = 2 * math.pi * i / phi
            x = math.cos(theta) * radius
            z = math.sin(theta) * radius
            directions.append([x, y, z])
        return np.array(directions, dtype=np.float32)

    def sample_orientation(self, query_embedding: np.ndarray) -> np.ndarray:
        """Continuous orientation on S² from policy."""
        direction = self.orientation_proj @ query_embedding  # (3,)
        norm = np.linalg.norm(direction)
        if norm > 1e-9:
            direction = direction / norm
        # Tangent-space Gaussian noise for exploration
        noise = np.random.randn(3).astype(np.float32) * 0.15
        noise -= np.dot(noise, direction) * direction  # orthogonalize
        direction = direction + noise
        norm = np.linalg.norm(direction)
        if norm > 1e-9:
            direction = direction / norm
        return direction

    def _nearest_key_indices(self, orientation: np.ndarray, k: int = 3):
        """Find k nearest rotor keys by direction cosine."""
        dots = self.key_directions @ orientation  # (60,)
        topk = np.argsort(dots)[-k:][::-1]
        weights = np.exp((dots[topk] - 1.0) * 10)  # sharp softmax near 1
        weights /= weights.sum() + 1e-12
        return topk, weights

    def _neighbors_of(self, idx: int, k: int = 3) -> list:
        """Find k nearest keys in direction space (excluding self)."""
        direction = self.key_directions[idx]
        dots = self.key_directions @ direction
        # argsort ascending; take last k+1, drop last (self), reverse
        neighbors = np.argsort(dots)[-(k + 1):-1][::-1]
        return [int(n) for n in neighbors]

    def policy(self, query_embedding: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute policy probabilities for rotor and tier selection.
        Returns: (rotor_probs, tier_probs)
        """
        # Rotor logits: dot product between query and each rotor key
        rotor_logits = np.dot(self.rotor_keys, query_embedding)
        rotor_probs = self._softmax(rotor_logits)

        # Tier logits: independent (could be made query-dependent later)
        tier_probs = self._softmax(self.tier_logits)

        return rotor_probs, tier_probs

    def sample_action(self, query_embedding: np.ndarray) -> Tuple[int, int, np.ndarray]:
        """Sample rotor_idx, tier_idx, and continuous orientation."""
        rotor_probs, tier_probs = self.policy(query_embedding)
        rotor_idx = int(np.random.choice(60, p=rotor_probs))
        tier_idx = int(np.random.choice(4, p=tier_probs))

        orientation = None
        if self.use_continuous_policy:
            orientation = self.sample_orientation(query_embedding)

        return rotor_idx, tier_idx, orientation

    def modulate_query(
        self,
        query_embedding: np.ndarray,
        rotor_idx: int = None,
        orientation: np.ndarray = None,
    ) -> np.ndarray:
        """
        Apply spherical modulation.
        Continuous orientation → SLERP blend of top-3 nearest keys.
        Discrete rotor_idx → legacy single-key modulation.
        """
        q = query_embedding.copy()

        if self.buffer is not None:
            q = self.buffer.drift_step(q)

        # Phase conjugate with buffer history instead of dummy reference
        if self.phase is not None:
            ref = np.ones_like(q) * 0.1
            if self.buffer is not None:
                hist = self.buffer.get_backprop_batch(batch_size=1)
                if hist.size > 0 and np.linalg.norm(hist[0]) > 0.1:
                    ref = hist[0]
            q = self.phase.process(q, ref)

        if orientation is not None and self.use_continuous_policy:
            # Continuous spherical policy: blend 3 nearest keys
            topk_idx, weights = self._nearest_key_indices(orientation, k=3)
            key = np.zeros(self.embed_dim, dtype=np.float32)
            for idx, w in zip(topk_idx, weights):
                key += w * self.rotor_keys[idx]
        elif rotor_idx is not None:
            key = self.rotor_keys[rotor_idx]
        else:
            key = self.rotor_keys[0]

        # Superposition modulation (thresholded)
        modulated = np.sign(q + 25.0 * key)

        return modulated.astype(np.float32)

    def search(
        self,
        modulated_query: np.ndarray,
        tier_idx: int,
        k: int = 10,
    ) -> List[Tuple[Any, float]]:
        """
        Execute search via the selected tier.
        Returns list of (pid, score) tuples.
        """
        tier_name = self.TIER_NAMES[tier_idx]
        fn = self.search_fns.get(tier_name)
        if fn is None:
            return []

        try:
            results = fn(modulated_query, k=k)
            if isinstance(results, dict):
                return list(zip(results.get('ids', []), results.get('scores', [])))
            return list(results)
        except Exception as e:
            if self._enable_enterprise:
                self._audit.append("router", "search",
                                   {'tier': tier_name, 'k': k},
                                   {'error': str(e)})
            return []

    def compute_reward(
        self,
        results: List[Tuple[Any, float]],
        ground_truth_pid: Any,
    ) -> float:
        """R@1 reward: 1.0 if ground truth is top-1, else 0.0."""
        if not results:
            return 0.0
        top1_pid = results[0][0]
        return 1.0 if str(top1_pid) == str(ground_truth_pid) else 0.0

    def route(
        self,
        query_embedding: np.ndarray,
        ground_truth_pid: Optional[Any] = None,
        k: int = 10,
        deterministic: bool = False,
    ) -> Dict[str, Any]:
        """
        Full route: policy → action → modulation → search → reward.
        If deterministic=True, use argmax policy (no sampling).
        """
        if KillSwitch.check():
            default_fn = self.search_fns.get('binary_hnsw')
            results = default_fn(query_embedding, k=k) if default_fn else []
            return {
                'results': results,
                'rotor_idx': 0,
                'tier_idx': 3,
                'reward': 0.0,
                'status': 'KILL_SWITCH',
            }

        health = self._health.sample() if self._enable_enterprise else {}

        rotor_probs, tier_probs = self.policy(query_embedding)

        if deterministic:
            rotor_idx = int(np.argmax(rotor_probs))
            tier_idx = int(np.argmax(tier_probs))
            orientation = None
        else:
            rotor_idx, tier_idx, orientation = self.sample_action(query_embedding)

        if self.rotor_bank is not None:
            for i in range(60):
                self.rotor_bank.score(i, float(rotor_probs[i]))

        modulated = self.modulate_query(
            query_embedding, rotor_idx=rotor_idx, orientation=orientation
        )
        results = self.search(modulated, tier_idx, k=k)

        reward = 0.0
        self.last_curvature = 0.0
        if ground_truth_pid is not None:
            reward = self.compute_reward(results, ground_truth_pid)
            # Field curvature bonus during exploration phase
            if self.use_continuous_policy and self.curvature_lambda > 0 and self.step_count < self.exploration_steps:
                random_idx = np.random.choice(60, 3, replace=False)
                scores = []
                for ridx in random_idx:
                    mod = self.modulate_query(query_embedding, rotor_idx=int(ridx))
                    res = self.search(mod, tier_idx, k=10)
                    scores.append(self.compute_reward(res, ground_truth_pid))
                curvature = float(np.std(scores))
                self.last_curvature = curvature
                reward += self.curvature_lambda * curvature

        if self._enable_enterprise:
            self._audit.append("router", "route",
                               {'rotor_idx': rotor_idx, 'tier': self.TIER_NAMES[tier_idx]},
                               {'reward': reward, 'results_count': len(results)},
                               health)

        self.step_count += 1

        return {
            'results': results,
            'rotor_idx': rotor_idx,
            'tier_idx': tier_idx,
            'tier_name': self.TIER_NAMES[tier_idx],
            'rotor_probs': rotor_probs,
            'tier_probs': tier_probs,
            'reward': reward,
            'status': 'OK',
        }

    def train_step(
        self,
        query_embeddings: np.ndarray,
        ground_truth_pids: List[Any],
    ) -> Dict[str, Any]:
        """
        One REINFORCE update over a batch of queries.
        query_embeddings: (batch_size, embed_dim)
        ground_truth_pids: list of length batch_size
        """
        batch_size = len(query_embeddings)
        if batch_size == 0:
            return {'loss': 0.0, 'mean_reward': 0.0}

        rewards = []
        selected_rotors = []
        selected_tiers = []

        # Forward pass: sample actions and collect rewards
        field_residuals = []
        for i in range(batch_size):
            q = query_embeddings[i]
            gt = ground_truth_pids[i]

            rotor_probs, tier_probs = self.policy(q)
            rotor_idx, tier_idx, orientation = self.sample_action(q)

            modulated = self.modulate_query(q, rotor_idx=rotor_idx, orientation=orientation)
            results = self.search(modulated, tier_idx, k=10)
            reward = self.compute_reward(results, gt)

            rewards.append(reward)
            selected_rotors.append(rotor_idx)
            selected_tiers.append(tier_idx)

            # Compute field residual from phase conjugator
            if self.phase is not None:
                q_drifted = self.buffer.drift_step(q) if self.buffer is not None else q.copy()
                ref = np.ones_like(q) * 0.1
                if self.buffer is not None:
                    hist = self.buffer.get_backprop_batch(batch_size=1)
                    if hist.size > 0 and np.linalg.norm(hist[0]) > 0.1:
                        ref = hist[0]
                residual = self.phase.conjugator.conjugate(q_drifted, ref)
            else:
                residual = np.zeros_like(q)
            field_residuals.append(residual)

        rewards = np.array(rewards, dtype=np.float32)
        mean_reward = rewards.mean()

        # Baseline update
        self.baseline = self.baseline_decay * self.baseline + (1 - self.baseline_decay) * mean_reward

        # Advantage
        advantages = rewards - self.baseline

        # REINFORCE gradient for rotor keys + field residual nudge
        rotor_grad = np.zeros_like(self.rotor_keys)
        for i in range(batch_size):
            q = query_embeddings[i]
            adv = advantages[i]
            rotor_idx = selected_rotors[i]
            rotor_probs, _ = self.policy(q)

            # Standard REINFORCE
            rotor_grad[rotor_idx] += adv * (1.0 - rotor_probs[rotor_idx]) * q
            for j in range(60):
                if j == rotor_idx:
                    continue
                rotor_grad[j] += adv * (-rotor_probs[j]) * q

            # Hybrid: phase conjugate residual nudge
            residual = field_residuals[i]
            rotor_grad[rotor_idx] += 0.01 * residual
            # Geometric smoothing to neighbors on the spherical manifold
            for neighbor in self._neighbors_of(rotor_idx, k=3):
                rotor_grad[neighbor] += 0.003 * residual

        # REINFORCE gradient for tier logits
        tier_grad = np.zeros_like(self.tier_logits)
        for i in range(batch_size):
            adv = advantages[i]
            tier_idx = selected_tiers[i]
            tier_probs = self._softmax(self.tier_logits)

            tier_grad[tier_idx] += adv * (1.0 - tier_probs[tier_idx])
            for t in range(4):
                if t == tier_idx:
                    continue
                tier_grad[t] += adv * (-tier_probs[t])

        # Apply gradients
        self.rotor_keys += self.lr * rotor_grad / batch_size
        self.tier_logits += self.lr * tier_grad / batch_size

        # Keep keys bounded (not normalized — bounded prevents explosion)
        self.rotor_keys = np.clip(self.rotor_keys, -5.0, 5.0)

        self.step_count += 1

        return {
            'mean_reward': mean_reward,
            'baseline': self.baseline,
            'advantage_std': float(advantages.std()),
            'rotor_entropy': float(-(rotor_probs * np.log(rotor_probs + 1e-12)).sum()),
            'tier_entropy': float(-(tier_probs * np.log(tier_probs + 1e-12)).sum()),
        }

    def save(self):
        if not self._enable_enterprise:
            return
        self._atomic.save(self._state_path, {
            'rotor_keys': self.rotor_keys,
            'tier_logits': self.tier_logits,
            'baseline': np.array([self.baseline]),
            'step_count': np.array([self.step_count]),
            'orientation_proj': self.orientation_proj,
        }, meta={'version': '2.1', 'module': 'sphere_query_router'})

    def load(self) -> bool:
        if not self._enable_enterprise:
            return False
        arrays, meta = self._atomic.load(self._state_path)
        if arrays is None:
            return False
        self.rotor_keys = arrays['rotor_keys']
        self.tier_logits = arrays['tier_logits']
        self.baseline = float(arrays['baseline'][0])
        self.step_count = int(arrays['step_count'][0])
        self.orientation_proj = arrays.get('orientation_proj', np.random.randn(3, self.embed_dim).astype(np.float32) * 0.01)
        return True
