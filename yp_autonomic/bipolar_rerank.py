"""
Bipolar re-rank: fast dot product on candidate pool.
"""

import numpy as np
from typing import List, Iterable


class BipolarRerank:
    def __init__(self, embeddings, paper_ids):
        embeddings = np.asarray(embeddings, dtype=np.float32)
        self.bipolar = np.where(embeddings >= 0, 1.0, -1.0)
        self.paper_ids = list(paper_ids)
        self.pid_to_idx = {pid: i for i, pid in enumerate(paper_ids)}

    def rerank(self, query_embedding: np.ndarray, candidate_pids: Iterable, top_k: int = 5) -> List:
        """Re-rank candidates by bipolar dot product."""
        query_embedding = np.asarray(query_embedding, dtype=np.float32)
        q_bipolar = np.where(query_embedding >= 0, 1.0, -1.0)

        scores = []
        for pid in candidate_pids:
            idx = self.pid_to_idx.get(pid)
            if idx is not None:
                score = float(np.dot(self.bipolar[idx], q_bipolar))
                scores.append((score, pid))

        scores.sort(reverse=True)
        return [pid for _, pid in scores[:top_k]]
