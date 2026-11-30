"""prism_rotate.py — per-block ITQ rotation on eight 64-dim blocks (Prism Step 3).

Math spec, per block j (v_j is (n, 64)):
  init R_j:
    (a) fixed 45-degree Givens: for each pair (2k, 2k+1):
        a' = c(a+b), b' = c(a-b)  with c = 0.70710678   -> orthogonal 2x2 [[c,c],[c,-c]]
    (b) random orthogonal (QR)
  Procrustes alternation (iters configurable):
    B   = sign(v_j @ R_j)            in {-1, +1}
    U,S,Wt = svd(v_j.T @ B)
    R_j = U @ Wt
  invariant: R_j @ R_j.T == I_64  (test asserts)

BAND ASSIGNMENT (calibration knob): how the 512 expanded dims are grouped into
8 blocks. Diversity across bands is the fusion mechanism (synthetic evidence),
so assignment matters:
  contiguous     : block j = dims [64j : 64j+64]               (default)
  interleaved    : block j = dims [j, j+8, j+16, ...]
  variance-sorted: dims sorted by training variance desc, dealt round-robin to
                   blocks (each block gets a high/low variance mix)

The permutation perm_ is computed at fit and applied identically in transform;
the 512 output bits are opaque so a consistent column permutation is sufficient.

TRAINING QUARANTINE: fit() only on production/synthetic embeddings, never droplet rows.
"""
import numpy as np

_C = 0.7071067811865476


class PrismBlockRotations:
    """Learn one 64x64 rotation per band, ITQ Procrustes."""

    def __init__(self, n_blocks=8, block_dim=64, iters=10, init="givens45",
                 assignment="contiguous", seed=20260926):
        self.n_blocks = n_blocks
        self.block_dim = block_dim
        self.iters = iters
        if init not in ("givens45", "random"):
            raise ValueError(f"unknown init {init!r}")
        self.init = init
        if assignment not in ("contiguous", "variance-sorted", "interleaved"):
            raise ValueError(f"unknown assignment {assignment!r}")
        self.assignment = assignment
        self.seed = seed
        self.rotations_ = None    # list of (block_dim, block_dim) float32
        self.perm_ = None         # (n_blocks*block_dim,) column permutation

    def _init_rotation(self, rng):
        d = self.block_dim
        if self.init == "givens45":
            M = np.zeros((d, d), dtype=np.float32)
            for k in range(d // 2):
                i, j = 2 * k, 2 * k + 1
                M[i, i] = _C;  M[i, j] = _C
                M[j, i] = _C;  M[j, j] = -_C
            return M
        A = rng.standard_normal((d, d))
        Q, _ = np.linalg.qr(A)
        return Q.astype(np.float32)

    def _compute_perm(self, V):
        nb, d = self.n_blocks, self.n_blocks * self.block_dim
        if self.assignment == "contiguous":
            return np.arange(d)
        if self.assignment == "interleaved":
            blocks = [list(range(j, d, nb)) for j in range(nb)]
        else:  # variance-sorted: round-robin over variance-descending dims
            var = V.var(axis=0)
            S = np.argsort(-var)
            blocks = [list(S[j::nb]) for j in range(nb)]
        return np.array([i for b in blocks for i in b], dtype=np.int64)

    def fit(self, V):
        """Fit band permutation + per-block rotations on expanded V (n, 512)."""
        V = np.asarray(V, dtype=np.float32)
        n, dim = V.shape
        if dim != self.n_blocks * self.block_dim:
            raise ValueError(f"expected (n, {self.n_blocks*self.block_dim}), got {V.shape}")
        rng = np.random.default_rng(self.seed)
        self.perm_ = self._compute_perm(V)
        Vp = V[:, self.perm_]
        self.rotations_ = []
        for j in range(self.n_blocks):
            Vj = Vp[:, j * self.block_dim:(j + 1) * self.block_dim]
            R = self._init_rotation(rng)
            for _ in range(self.iters):
                Z = Vj @ R
                B = np.where(Z >= 0, 1.0, -1.0)          # (n, 64) in {-1,+1}
                U, _, Wt = np.linalg.svd(Vj.T @ B)         # (64,64)
                R = (U @ Wt).astype(np.float32)
            self.rotations_.append(R)
        return self

    def transform(self, V):
        """Permute blocks then rotate each: (n, 512) -> (n, 512)."""
        if self.rotations_ is None or self.perm_ is None:
            raise RuntimeError("PrismBlockRotations not fit")
        V = np.asarray(V, dtype=np.float32)
        Vp = V[:, self.perm_]
        out = np.empty_like(Vp)
        for j, R in enumerate(self.rotations_):
            sl = slice(j * self.block_dim, (j + 1) * self.block_dim)
            out[:, sl] = Vp[:, sl] @ R
        return out

    def is_orthogonal(self, atol=1e-4):
        """Every R_j @ R_j.T == I (test helper)."""
        if self.rotations_ is None:
            return False
        I = np.eye(self.block_dim, dtype=np.float32)
        return all(bool(np.allclose(R @ R.T, I, atol=atol)) for R in self.rotations_)
