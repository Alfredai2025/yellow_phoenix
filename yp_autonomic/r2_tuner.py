"""
Auto-equilibrium tuner for R2Field.
Monitors field density and adjusts k to maintain target sparsity.
"""

import numpy as np


class R2Tuner:
    def __init__(self, target_density=0.01, dim=8192, min_k=40, max_k=320):
        self.target_density = target_density
        self.dim = dim
        self.min_k = min_k
        self.max_k = max_k

    def compute_k(self, n_papers):
        """Compute activation count k for given paper count."""
        # For N*k/dim << 1: density ≈ N*k/dim
        # Solve for target density: k ≈ target_density * dim / N
        if n_papers == 0:
            return self.min_k
        k = int(self.target_density * self.dim)
        k = max(self.min_k, min(self.max_k, k))
        return k

    def monitor(self, field):
        """Monitor actual field density."""
        density = (field > 0).sum() / self.dim
        return float(density)

    def suggest_adjustment(self, field, n_papers):
        """Suggest k adjustment if density is off-target."""
        actual_density = self.monitor(field)
        target = self.target_density

        if actual_density > target * 2:
            new_k = int(self.compute_k(n_papers) * 0.8)
            return max(self.min_k, new_k), "decrease"
        elif actual_density < target * 0.5:
            new_k = int(self.compute_k(n_papers) * 1.2)
            return min(self.max_k, new_k), "increase"
        else:
            return None, "stable"
