"""prism_encode.py — Prism encoder: expand -> rotate -> binarize -> pack (Prism Step 4).

Pipeline from raw MiniLM embeddings (n, 384):
    v  = expansion.transform(emb)      # center + 384->512
    vr = rotations.transform(v)        # per-block 64-d rotation
    bit = 1 if vr > 0 else 0           # equal-weight across all 8 bands
    packed = np.packbits(bits, axis=1) # (n, 64) uint8, MSB-first (matches exam qhash format)

Deterministic: all randomness lives in fit() (seeded); encode is a pure function.
Bit balance asserted in [0.48, 0.52] per band when n is large enough to be meaningful.
"""
import numpy as np

from .prism_expand import PrismExpansion
from .prism_rotate import PrismBlockRotations

BALANCE_LO, BALANCE_HI = 0.48, 0.52
BALANCE_MIN_N = 256


class PrismEncoder:
    """Compose expansion + rotations into a 512-bit hasher."""

    def __init__(self, expansion: PrismExpansion, rotations: PrismBlockRotations,
                 check_balance=True):
        self.expansion = expansion
        self.rotations = rotations
        self.check_balance = check_balance

    @property
    def n_bits(self):
        return self.rotations.n_blocks * self.rotations.block_dim

    def rotated_values(self, emb):
        """Continuous rotated values before binarization: (n, 512)."""
        v = self.expansion.transform(emb)
        return self.rotations.transform(v)

    def encode_from_emb(self, emb, assert_balance=None):
        """(n, 384) MiniLM embeddings -> (n, 64) uint8 packed hashes."""
        vr = self.rotated_values(emb)
        # Binarize with strict >0 (production ITQ uses >=0). An exact-zero rotated
        # value is measure-zero and immaterial; noted only to prevent confusion.
        bits = (vr > 0)
        n = bits.shape[0]
        do_check = self.check_balance if assert_balance is None else assert_balance
        if do_check and n >= BALANCE_MIN_N:
            blocks = self.rotations.n_blocks
            bd = self.rotations.block_dim
            bal = bits.reshape(n, blocks, bd).mean(axis=(0, 2))
            if not np.all((bal >= BALANCE_LO) & (bal <= BALANCE_HI)):
                raise AssertionError(
                    f"bit balance out of [{BALANCE_LO},{BALANCE_HI}]: {np.round(bal,3)}")
        return np.packbits(bits, axis=1)

    def encode_queries_from_emb(self, emb):
        """Queries use the same deterministic encode; balance assert skipped for small n."""
        return self.encode_from_emb(emb, assert_balance=False)
