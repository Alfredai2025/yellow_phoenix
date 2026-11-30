# Prism v0.1

8x64-band, 512-bit candidate replacement for the ITQ hash stage. Built per the
GATE RULING of 2026-09-26 against `data/frozen_exam_droplet_20260926/`.

## Baseline of record
`itq_model_1m_512.npz` on the frozen droplet exam: **R@1 = 56.3%, R@10 = 93.2%**
(command: `.venv/bin/python /tmp/prism_baseline_exam.py`, formalized below).
Verdict gates: >=60.0% wire-in path / 57.0-60.0% exactly one more round /
<57.0% museum. Gate metric is pure hash-space Hamming R@1.

## TRAINING QUARANTINE (hard rule — never violate)
- `PrismExpansion.fit()` and `PrismBlockRotations.fit()` may ONLY be called on
  **production embeddings** (the 1M-arxiv corpus that `itq_model_1m_512.npz` was
  fit on) or **synthetic data**.
- NEVER fit on any droplet row. The droplet exam stays out-of-distribution for
  every learned component. Inference/encoding on droplets is fine; learning is not.
- The Part-4 calibration validation slice also comes from non-droplet data.

## Pipeline (math spec)
0. center: x' = x - mu            (mu = per-dim training mean, owned by expansion)
1. expand: v = E x', E in R^{512x384}, E^T E = I  (QR init; PCA-informed option)
2. band split: 8 contiguous blocks of 64
3. per-block rotation R_j: 45-deg Givens init or random; ITQ Procrustes
   (B = sign(v_j R_j); svd(v_j^T B) = U S W^T; R_j <- U W^T), R_j R_j^T = I
4. binarize: bit = 1 if (v_j R_j) > 0; pack MSB-first -> (n, 64) uint8
5. distance: plain Hamming over all 8 bands at EQUAL weight (weighting is
   prohibited — evidence: it collapsed fusion 0.756 -> 0.588)
6. query-time multi-probe (wobble): rank query bits by |value|, flip the
   borderline bits, candidate sphere within radius r; feeds the re-rank seam.
   Does NOT move the R@1 gate metric.

## Tests
`.venv/bin/python -m pytest tests/test_prism.py -q`
covers: shapes (8x64=512), orthogonality (E and every R_j), determinism,
per-band bit balance in [0.48, 0.52], 1K-vector roundtrip.
