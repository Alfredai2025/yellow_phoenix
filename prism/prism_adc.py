"""prism_adc.py — query-adaptive weighted-Hamming (ADC) shortlist scorer.

Asymmetric idea (Prism v0.1 was symmetric and museum'd; this is the one asymmetric
variant with evidence behind it): keep the query's rotated values CONTINUOUS and
score a candidate by how much it disagrees on the query's CONFIDENT dims.

  score(doc) = sum_j |v_query[j]| * [doc_bit_j != query_bit_j]

Dims where the query's rotated value is large (confident) dominate the penalty;
dims near the decision boundary (small |value|) barely matter. This re-weights the
flat XOR count by per-query confidence. It changes ranking, not the index or storage.

NO LEARNED PARAMETERS: it only loads an existing fitted ITQ model (mean, W, R) and
uses the query's own continuous rotated values. TRAINING QUARANTINE: never fits on
droplet rows; the model must have been trained on production embeddings.

Pipeline seam (yp_bridge hash -> top-K -> re-rank): ADC re-scores a shortlist that
the plain-Hamming pre-filter already produced. It never scans the full index.
"""
import numpy as np


def encode_query_continuous(model_path, emb):
    """Return (abs_values (D,), bits (D,) 0/1) for a query embedding via an ITQ model.

    Loads mean, W, R; V = (emb - mean) @ (W @ R); bits = (V >= 0). Matches the
    56.3% baseline / bench_itq_exam convention.
    """
    m = np.load(model_path)
    mean = m["mean"].astype(np.float32)
    W = m["W"].astype(np.float32)
    R = m["R"].astype(np.float32)
    proj = (W @ R).astype(np.float32)
    V = (np.asarray(emb, dtype=np.float32) - mean) @ proj      # (n, D) continuous
    bits = (V >= 0).astype(np.uint8)                            # (n, D) 0/1
    return np.abs(V).astype(np.float32), bits


def adc_score(query_abs_values, query_bits, cand_bits):
    """Score candidates by query-adaptive weighted disagreement.

    query_abs_values: (D,)  |continuous rotated query values|
    query_bits:       (D,)  0/1
    cand_bits:        (M, D) 0/1 unpacked candidate bits (shortlist only)
    returns (M,) float32 score; LOWER is better (fewer disagreements on confident dims).
    """
    qav = np.asarray(query_abs_values, dtype=np.float32)
    qb = np.asarray(query_bits)
    cb = np.asarray(cand_bits)
    disagree = cb != qb                       # (M, D) bool
    return (disagree * qav).sum(axis=1)       # (M,)


def hamming_prefilter(doc_hashes_u64, query_hash_u64, shortlist_size):
    """Plain-Hamming pre-filter over the full index. Returns shortlist doc ids (asc Hamming)."""
    ham = np.bitwise_count(doc_hashes_u64 ^ query_hash_u64).sum(axis=1)
    m = min(shortlist_size, len(ham))
    ids = np.argpartition(ham, m)[:m]
    return ids[np.argsort(ham[ids], kind="stable")], ham
