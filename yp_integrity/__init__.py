"""yp_integrity — index integrity layer for Yellow Phoenix.

seal/verify : Merkle root over the hash index (tamper-evident, audit-sealed).
guard       : per-record CRC-32 + recompute-from-embedding repair (live index).
rs_codec    : RS(255,223) real error-correction (source-less: iPhone/archive).
gf256       : shared GF(256) arithmetic (rs_codec + shamir).

Design law (do not re-litigate): hashes are RECOMPUTABLE from the embedding
store, so the live index needs DETECTION (CRC) + REPAIR (recompute), sealed by
a Merkle root in the constitution — not heavy ECC. ECC is only for indexes
where the source embeddings don't ship.
"""
from . import gf256, seal, verify, guard, rs_codec

__all__ = ["gf256", "seal", "verify", "guard", "rs_codec"]
__version__ = "0.1.0"
