"""
Feedback loop for adaptive field learning.
Logs query-result pairs and applies lightweight Hebbian updates.
"""

import numpy as np
from collections import defaultdict
from typing import List, Optional


class FeedbackLoop:
    def __init__(self, r2_field):
        self.r2_field = r2_field
        self.dim = r2_field.dim
        self.position_weights = np.ones(self.dim, dtype=np.float32)
        self.query_log = []
        self.choice_log = []

    def log_query(self, query_embedding, chosen_pid: int, top_pids: List[int], source: str = "cosine_rerank"):
        """Log a query and its result set."""
        self.query_log.append({
            "query_embedding": np.asarray(query_embedding, dtype=np.float32).copy(),
            "chosen_pid": chosen_pid,
            "top_pids": list(top_pids),
            "source": source,
        })

    def hebbian_update(self, query_embedding, chosen_pid: int, learning_rate: float = 0.01):
        """Boost field positions active in both query and chosen paper."""
        embedding = np.asarray(query_embedding, dtype=np.float32)
        proj = embedding @ self.r2_field.R
        q_top_k = np.argpartition(proj, -self.r2_field.k)[-self.r2_field.k:]

        try:
            idx = self.r2_field.paper_ids.tolist().index(chosen_pid)
        except (ValueError, AttributeError):
            return

        paper_top_k = np.where(self.r2_field.addresses[idx] == 1)[0]
        shared = np.intersect1d(q_top_k, paper_top_k)

        # Hebbian boost: positions that fire together wire together
        self.position_weights[shared] += learning_rate
        # Slight decay everywhere to prevent unbounded growth
        self.position_weights *= 0.9999
        np.clip(self.position_weights, 0.1, 10.0, out=self.position_weights)
