"""
R2 Candidate Generator
Content-addressable LSH field for fast candidate generation.
Uses an inverted index over top-k activated random-projection dimensions.
Chunked build supports million-paper datasets without huge temporary matrices.
"""

import numpy as np
from typing import List, Iterable


class R2Field:
    def __init__(self, dim=8192, k=160, emb_dim=384, seed=42):
        self.dim = dim
        self.k = k  # top-k activation per paper
        self.emb_dim = emb_dim

        rng = np.random.default_rng(seed)
        self.R = rng.standard_normal((emb_dim, dim), dtype=np.float32)
        self.R = self.R / np.linalg.norm(self.R, axis=0, keepdims=True)

        # Shared field: activation count per position
        self.field = np.zeros(dim, dtype=np.float32)

        # Inverted index: position -> np.array of paper indices
        self.postings = {}
        self.paper_ids = []
        self.n_papers = 0

    def build(self, embeddings, paper_ids, chunk_size=50000):
        """Build field from embeddings (chunked for large datasets)."""
        embeddings = np.asarray(embeddings, dtype=np.float32)
        self.n_papers = len(embeddings)
        self.paper_ids = np.asarray(paper_ids)

        print(f"[R2] Building field for {self.n_papers} papers, dim={self.dim}, k={self.k}")

        # First pass: collect top-k indices for all papers in chunks
        all_top_k = np.empty((self.n_papers, self.k), dtype=np.int32)
        for start in range(0, self.n_papers, chunk_size):
            end = min(start + chunk_size, self.n_papers)
            chunk = embeddings[start:end]
            print(f"[R2] Processing chunk {start}:{end}...")
            projected = chunk @ self.R
            all_top_k[start:end] = np.argpartition(projected, -self.k, axis=1)[:, -self.k:]
            del projected

        # Accumulate field counts
        np.add.at(self.field, all_top_k.ravel(), 1.0)

        # Store per-paper addresses (top-k indices) for feedback/adaptation
        self.addresses = [all_top_k[i].copy() for i in range(self.n_papers)]

        # Build inverted index
        print("[R2] Building inverted index...")
        rows = np.repeat(np.arange(self.n_papers, dtype=np.int32), self.k)
        cols = all_top_k.ravel()
        order = np.argsort(cols, kind='mergesort')
        sorted_cols = cols[order]
        sorted_rows = rows[order]
        unique, starts, counts = np.unique(sorted_cols, return_index=True, return_counts=True)
        for pos, start, count in zip(unique, starts, counts):
            self.postings[int(pos)] = sorted_rows[start:start + count]

        # === FIX: Store binary address matrix for Hebbian feedback ===
        self.addresses = np.zeros((self.n_papers, self.dim), dtype=np.int8)
        self.addresses[rows, cols] = 1
        # =============================================================


        density = (self.field > 0).sum() / self.dim
        print(f"[R2] Field built: {self.n_papers} papers, {self.dim} dims, top-{self.k} activation")
        print(f"[R2] Field density: {density*100:.1f}%")

    def query(self, embedding, n_candidates=200):
        """Query field, return candidate paper ids."""
        embedding = np.asarray(embedding, dtype=np.float32)
        proj = embedding @ self.R
        q_top_k = np.argpartition(proj, -self.k)[-self.k:]

        score_arr = np.zeros(self.n_papers, dtype=np.float32)
        for pos in q_top_k:
            posting = self.postings.get(int(pos))
            if posting is not None:
                # === PATCH 1: Apply learned position weights from feedback loop ===
                base_score = 1.0 + 0.05 * self.field[pos]
                weight = 1.0
                if hasattr(self, '_feedback') and self._feedback is not None:
                    weight = float(self._feedback.position_weights[int(pos)])
                score_arr[posting] += base_score * weight
                # =================================================================

        if score_arr.max() <= 0:
            return []

        n_candidates = min(n_candidates, self.n_papers)
        top_idx = np.argpartition(score_arr, -n_candidates)[-n_candidates:]
        top_idx = top_idx[np.argsort(-score_arr[top_idx])]
        return self.paper_ids[top_idx].tolist()
