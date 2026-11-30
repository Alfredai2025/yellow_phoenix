"""prism_expand.py — learned 384 -> 512 expansion (Prism Step 1).

Math spec: E = qr(randn(512,384))[0] (semi-orthogonal, E^T E = I_384); v = E @ x'.
Row-vector convention used here: transform(X) = (X - mu) @ E_.T  ->  (n, 512).

TRAINING QUARANTINE (hard rule, GATE RULING Step 3):
  fit() may ONLY be called on production embeddings or synthetic data — NEVER
  on droplet exam rows. The exam stays out-of-distribution for every learned
  component.
"""
import numpy as np


class PrismExpansion:
    """Center + semi-orthogonal 384->512 expansion.

    init: 'random-orthogonal' (QR of gaussian) or 'pca-informed'
          (base QR frame rotated by the training data's principal-component
          frame: E = Q_rand @ Vt_train, still E^T E = I_384).
    """

    def __init__(self, n_out=512, n_in=384, init="random-orthogonal", seed=20260926):
        self.n_out = n_out
        self.n_in = n_in
        if init not in ("random-orthogonal", "pca-informed"):
            raise ValueError(f"unknown init {init!r}")
        self.init = init
        self.seed = seed
        self.mu_ = None          # (n_in,) per-dim mean over training corpus
        self.E_ = None           # (n_out, n_in), E_.T @ E_ == I_{n_in}

    def _qr_frame(self, rng):
        A = rng.standard_normal((self.n_out, self.n_in))
        Q, _ = np.linalg.qr(A)               # Q (n_out, n_in), Q^T Q = I_{n_in}
        return Q

    def fit(self, train_embeddings):
        """Fit mu and E on training embeddings (n, 384). Quarantined: never droplet rows."""
        X = np.asarray(train_embeddings, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.n_in:
            raise ValueError(f"expected (n, {self.n_in}), got {X.shape}")
        rng = np.random.default_rng(self.seed)
        self.mu_ = X.mean(axis=0)
        Xc = X - self.mu_
        E = self._qr_frame(rng)
        if self.init == "pca-informed":
            # Rotate the base frame by the training data's principal axes so the
            # input is expressed in PC coordinates before expansion. Vt is
            # orthogonal (384,384); E @ Vt keeps E^T E = I.
            _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
            E = E @ Vt.T                      # (512,384) @ (384,384)
        self.E_ = E.astype(np.float32)
        return self

    def transform(self, emb):
        """(n, 384) -> (n, 512). Centers by mu_ then expands by E_.T."""
        if self.E_ is None or self.mu_ is None:
            raise RuntimeError("PrismExpansion not fit")
        X = np.asarray(emb, dtype=np.float32)
        Xc = X - self.mu_
        return (Xc @ self.E_.T).astype(np.float32)

    def is_orthogonal(self, atol=1e-4):
        """E_.T @ E_ == I_{n_in} (test helper)."""
        G = self.E_.T @ self.E_
        I = np.eye(self.n_in, dtype=np.float32)
        return bool(np.allclose(G, I, atol=atol))
