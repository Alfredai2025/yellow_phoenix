"""verify.py — recompute a Merkle root and locate the first mismatch.

Design: the seal stores the leaf level (one 32-byte hash per record-chunk) next
to the root. verify() recomputes leaves from the live index, walks the stored
tree up comparing levels, and on mismatch descends to the first bad chunk —
so repair targets one chunk, not the whole index.

    root, leaves = seal.build_tree(seal.chunk_records(records, record_size))
    ok, bad = verify.verify(records, record_size, root, leaves)
"""
from .seal import build_tree, chunk_records, _leaf, _node


def verify(records, record_size, sealed_root, sealed_leaves):
    """Returns (ok, first_bad_chunk_index or None).

    sealed_leaves: the leaf level captured at seal time (list of 32-byte digests).
    """
    chunks = chunk_records(records, record_size)
    if len(chunks) != len(sealed_leaves):
        return False, min(len(chunks), len(sealed_leaves))
    # leaf-level check
    for i, c in enumerate(chunks):
        if _leaf(c) != sealed_leaves[i]:
            return False, i
    # leaves match -> rebuild and confirm root
    root, _ = build_tree(chunks)
    return (root == sealed_root), (None if root == sealed_root else 0)
