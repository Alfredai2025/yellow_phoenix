"""seal.py — Merkle seal over a hash index. Root = 32-byte sha256 digest.

Deterministic given the index: same bytes -> same tree -> same root.
Chunking is fixed-record so a record swap/change localizes to one leaf.

Audit-chain philosophy applied to the index: the sealed root goes into the
constitution's sealed state; any tamper anywhere changes the root.
"""
import hashlib


def _leaf(data):
    return hashlib.sha256(b"YP-LEAF\x00" + data).digest()


def _node(left, right):
    return hashlib.sha256(b"YP-NODE\x00" + left + right).digest()


def build_tree(chunks):
    """Build a Merkle tree over a list of byte chunks. Returns (root, tree).

    tree is a list of levels, bottom-up: tree[0] = leaf hashes, tree[-1] = [root].
    Empty chunk list -> sha256 of empty domain (well-defined).
    """
    if not chunks:
        root = hashlib.sha256(b"YP-EMPTY").digest()
        return root, [[root]]
    level = [_leaf(c) for c in chunks]
    tree = [level]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else level[i]  # odd: duplicate
            nxt.append(_node(left, right))
        tree.append(nxt)
        level = nxt
    return tree[-1][0], tree


def chunk_records(records, record_size):
    """Split an index into fixed-size record chunks (already-packed hashes)."""
    view = memoryview(records)
    return [bytes(view[i:i + record_size]) for i in range(0, len(view), record_size)]


def seal(records, record_size):
    """One-call: seal packed hash records -> 32-byte root."""
    root, _ = build_tree(chunk_records(records, record_size))
    return root
