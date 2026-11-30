"""prism_probe.py — query-time multi-probe candidate generation (Prism Step 6).

Role: candidate VOLUME for the downstream re-rank seam (yp_bridge top-K -> re-rank).
It does NOT change the verdict metric (pure Hamming R@1); it improves candidate
recall / latency only.

Mechanism:
  - borderline bits: rank the query's 512 rotated continuous values by |value|
    ascending; the smallest are the most uncertain bits.
  - candidate sphere: docs whose Hamming distance to a probe is <= mean_dist + radius.
  - multi-probe: flip each of the top-n_probe_bits borderline bits (plus the base
    query) and union the candidate spheres.
"""
import numpy as np


def _hamming(doc_u64, probe_u64):
    """(n, 8) uint64 docs vs (8,) uint64 probe -> (n,) Hamming distance."""
    return np.bitwise_count(doc_u64 ^ probe_u64).sum(axis=1)


class PrismProbe:
    def __init__(self, base_radius=0, n_probe_bits=8):
        self.base_radius = base_radius
        self.n_probe_bits = n_probe_bits

    @staticmethod
    def borderline_bit_order(query_rot_values):
        """Indices of the 512 rotated values, most uncertain (smallest |value|) first."""
        qrv = np.asarray(query_rot_values).reshape(-1)
        return np.argsort(np.abs(qrv), kind="stable")

    def _sphere(self, probe_code_u8, doc_u64):
        ham = _hamming(doc_u64, probe_code_u8.view(np.uint64))
        thr = ham.mean() + self.base_radius
        return np.where(ham <= thr)[0]

    def candidate_ids(self, query_code_u8, query_rot_values, doc_hashes_u8):
        """Return candidate doc ids for one query.

        query_code_u8: (64,) uint8 packed query code.
        query_rot_values: (512,) rotated continuous query values (for borderline ranking).
        doc_hashes_u8: (n, 64) uint8 packed doc hashes.
        """
        doc_u64 = np.ascontiguousarray(doc_hashes_u8).view(np.uint64)
        cands = set(self._sphere(query_code_u8, doc_u64).tolist())
        borderline = self.borderline_bit_order(query_rot_values)[: self.n_probe_bits]
        qbits = np.unpackbits(query_code_u8).copy()      # (512,) 0/1
        for b in borderline:
            probe = qbits.copy()
            probe[b] ^= 1
            probe_code = np.packbits(probe)
            cands |= set(self._sphere(probe_code, doc_u64).tolist())
        return np.fromiter(sorted(cands), dtype=np.int64)
