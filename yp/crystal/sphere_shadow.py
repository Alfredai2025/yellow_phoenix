#!/usr/bin/env python3
"""
sphere_shadow.py
Shadow-mode training harness for Crystal Sphere query router.

Runs the sphere policy in parallel with production search, collects R@1
rewards, and trains the router in the background without changing user-facing
results.
"""

import os
import time
import json
import threading
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import numpy as np

from yp.crystal.sphere_enterprise import AtomicState, AuditChain, KillSwitch
from yp.crystal.sphere_query_router import SphereQueryRouter


class SphereShadow:
    """
    Shadow trainer for SphereQueryRouter.

    Usage:
        shadow = SphereShadow(router, train_every_n_queries=50)
        shadow.search(original_search_fn, query_embedding, ground_truth_pid, k=10)
    """

    def __init__(
        self,
        router: SphereQueryRouter,
        train_every_n_queries: int = 50,
        batch_size: int = 32,
        log_path: str = "data/sphere_shadow.log",
        checkpoint_path: str = "data/sphere_shadow_state.npz",
    ):
        self.router = router
        self.train_every_n_queries = train_every_n_queries
        self.batch_size = batch_size
        self.log_path = log_path
        self.checkpoint_path = checkpoint_path

        self.query_count = 0
        self.queries_since_train = 0
        self.recent_rewards = deque(maxlen=1000)
        self.pending_embeddings = []
        self.pending_pids = []
        self.last_train_metrics = {}

        self._audit = AuditChain("data/sphere_shadow_audit.log")
        self._atomic = AtomicState()
        self._lock = threading.Lock()

        Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    def search(
        self,
        original_search_fn: Callable,
        query_embedding: np.ndarray,
        ground_truth_pid: Any,
        k: int = 10,
    ) -> Dict[str, Any]:
        """
        Run production search, then shadow-route through sphere for training.
        Returns production results unchanged.
        """
        if KillSwitch.check():
            return original_search_fn(query_embedding, k=k)

        # Production result (unchanged)
        prod_results = original_search_fn(query_embedding, k=k)

        try:
            # Shadow route through sphere policy
            shadow_result = self.router.route(
                query_embedding,
                ground_truth_pid=ground_truth_pid,
                k=k,
                deterministic=False,
            )

            reward = shadow_result['reward']
            rotor_idx = shadow_result['rotor_idx']
            tier_name = shadow_result['tier_name']

            with self._lock:
                self.query_count += 1
                self.queries_since_train += 1
                self.recent_rewards.append(reward)
                self.pending_embeddings.append(query_embedding)
                self.pending_pids.append(ground_truth_pid)

                # Train every N labeled queries
                if self.queries_since_train >= self.train_every_n_queries:
                    self._train_pending()
                    self.queries_since_train = 0

            self._log(reward, rotor_idx, tier_name)

        except Exception as e:
            # Shadow failure must never break production
            self._audit.append("shadow", "search",
                               {'query_count': self.query_count},
                               {'error': str(e)})

        return prod_results

    def _train_pending(self):
        """Run one REINFORCE step on accumulated labeled queries."""
        if len(self.pending_embeddings) < self.batch_size:
            return

        # Sample a batch (could use all pending; sampling keeps variance lower)
        n = min(self.batch_size, len(self.pending_embeddings))
        indices = np.random.choice(len(self.pending_embeddings), n, replace=False)

        batch_emb = np.stack([self.pending_embeddings[i] for i in indices])
        batch_pids = [self.pending_pids[i] for i in indices]

        metrics = self.router.train_step(batch_emb, batch_pids)
        self.last_train_metrics = metrics

        self._audit.append("shadow", "train",
                           {'query_count': self.query_count, 'batch_size': n},
                           metrics)

        # Save router checkpoint
        self.router.save()

        # Trim pending buffer to avoid unbounded growth
        keep = self.train_every_n_queries * 2
        self.pending_embeddings = self.pending_embeddings[-keep:]
        self.pending_pids = self.pending_pids[-keep:]

        self._checkpoint_trainer()

    def _checkpoint_trainer(self):
        """Persist shadow harness state."""
        self._atomic.save(self.checkpoint_path, {
            'query_count': np.array([self.query_count]),
            'baseline': np.array([self.router.baseline]),
        }, meta={'version': '2.0', 'module': 'sphere_shadow'})

    def _log(self, reward: float, rotor_idx: int, tier_name: str):
        """Append terse CSV-style shadow metrics."""
        mean_1k = sum(self.recent_rewards) / len(self.recent_rewards) if self.recent_rewards else 0.0
        record = {
            'query_count': self.query_count,
            'reward': reward,
            'mean_1k': round(mean_1k, 4),
            'baseline': round(self.router.baseline, 4),
            'rotor_idx': rotor_idx,
            'tier': tier_name,
            'field_curvature': round(getattr(self.router, 'last_curvature', 0.0), 4),
            'timestamp': time.time(),
        }
        with open(self.log_path, 'a') as f:
            f.write(json.dumps(record) + '\n')
            f.flush()
            os.fsync(f.fileno())

    def shadow_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                'query_count': self.query_count,
                'mean_reward_last_1k': (
                    sum(self.recent_rewards) / len(self.recent_rewards)
                    if self.recent_rewards else 0.0
                ),
                'pending_buffer_size': len(self.pending_embeddings),
                'last_train_metrics': self.last_train_metrics,
                'router_step_count': self.router.step_count,
            }
