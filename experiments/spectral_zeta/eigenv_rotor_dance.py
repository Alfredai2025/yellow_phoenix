#!/usr/bin/env python3
"""
Eigenvector-Rotor Dance: What moves, what stays.
Rotates data in planes spanned by eigenvector pairs.
"""
import numpy as np
import os
from cl5 import vector_to_mv, geometric_product, mv_norm, mv_to_string


def load_pca_projection():
    """Load 5-D PCA projection of embeddings."""
    emb = np.load(os.path.expanduser('~/yellow_phoenix/data/paper_embeddings_100k.npy')).astype(np.float32)
    emb_c = emb - emb.mean(axis=0)
    cov = (emb_c.T @ emb_c) / len(emb_c)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.flip(eigvals)
    eigvecs = np.flip(eigvecs, axis=1)
    W = eigvecs[:, :5].T
    proj = emb_c @ W.T
    norms = np.linalg.norm(proj, axis=1, keepdims=True)
    norms[norms == 0] = 1
    proj = proj / norms
    return proj, eigvals[:5], W


def rotor_in_plane(i, j, theta):
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    bivector_map = {
        (0, 1): 6, (0, 2): 7, (0, 3): 8, (0, 4): 9,
        (1, 2): 10, (1, 3): 11, (1, 4): 12,
        (2, 3): 13, (2, 4): 14,
        (3, 4): 15,
    }
    b_idx = bivector_map.get((min(i, j), max(i, j)), 6)
    rotor = np.zeros(16)
    rotor[0] = c
    rotor[b_idx] = -s if i < j else s
    rotor_tilde = rotor.copy()
    rotor_tilde[b_idx] *= -1
    return rotor, rotor_tilde


def apply_rotor(v, rotor, rotor_tilde):
    v_mv = vector_to_mv(v)
    temp = geometric_product(rotor, v_mv)
    result = geometric_product(temp, rotor_tilde)
    return result[1:6]


def rotate_vector(v, i, j, theta):
    v_rot = v.copy()
    c, s = np.cos(theta), np.sin(theta)
    vi, vj = v[i], v[j]
    v_rot[i] = c * vi - s * vj
    v_rot[j] = s * vi + c * vj
    return v_rot


def main():
    print("=" * 60)
    print("EIGENVECTOR-ROTOR DANCE")
    print("=" * 60)

    proj, eigvals, W = load_pca_projection()
    n = len(proj)
    print(f"Loaded {n} papers in 5-D PCA space")
    print(f"Eigenvalues (top 5): {eigvals}")

    np.random.seed(42)
    sample = proj[np.random.choice(n, min(1000, n), replace=False)]

    print("\n" + "=" * 60)
    print("ROTATION TESTS: 45 in each eigenvector-pair plane")
    print("=" * 60)
    print("Pair        | Moves (i,j) | Stays (others) | Energy Shift")
    print("-" * 60)

    results = []

    for i in range(5):
        for j in range(i + 1, 5):
            theta = np.pi / 4
            rotated = np.array([rotate_vector(v, i, j, theta) for v in sample])

            original_i = sample[:, i]
            original_j = sample[:, j]
            rotated_i = rotated[:, i]
            rotated_j = rotated[:, j]

            corr_i = np.corrcoef(original_i, rotated_i)[0, 1] if np.std(original_i) > 0 and np.std(rotated_i) > 0 else 0
            corr_j = np.corrcoef(original_j, rotated_j)[0, 1] if np.std(original_j) > 0 and np.std(rotated_j) > 0 else 0

            stays = []
            for k in range(5):
                if k != i and k != j:
                    corr_k = np.corrcoef(sample[:, k], rotated[:, k])[0, 1]
                    stays.append(corr_k)

            avg_stay = np.mean(stays) if stays else 0

            norms_before = np.linalg.norm(sample, axis=1)
            norms_after = np.linalg.norm(rotated, axis=1)
            norm_drift = np.mean(np.abs(norms_after - norms_before))

            print(f"e{i+1} ^ e{j+1}  |  i:{corr_i:+.3f} j:{corr_j:+.3f} |  others: {avg_stay:+.3f}  |  drift: {norm_drift:.6f}")

            results.append({
                'pair': f"e{i+1}^e{j+1}",
                'i': i, 'j': j,
                'corr_i': float(corr_i),
                'corr_j': float(corr_j),
                'avg_stay': float(avg_stay),
                'norm_drift': float(norm_drift),
                'moved': abs(corr_i) < 0.8 and abs(corr_j) < 0.8,
            })

    print("\n" + "=" * 60)
    print("SUMMARY: What Moves vs What Stays")
    print("=" * 60)

    moved = [r for r in results if r['moved']]
    stayed = [r for r in results if not r['moved']]

    print(f"\nPlanes that MOVE (i,j mix strongly, correlation drops):")
    for r in moved:
        print(f"  {r['pair']}: corr_i={r['corr_i']:+.3f}, corr_j={r['corr_j']:+.3f}")

    print(f"\nPlanes that STAY RIGID (orthogonal directions untouched):")
    for r in stayed:
        print(f"  {r['pair']}: others stay at {r['avg_stay']:+.3f}")

    print("\n" + "=" * 60)
    print("DEEP STRUCTURE: Eigenvalue vs Mobility")
    print("=" * 60)
    print("Eigenvalue | Direction | Role")
    print("-" * 40)

    for idx in range(5):
        mobility = sum(1 for r in results if r['moved'] and (r['i'] == idx or r['j'] == idx))
        rigidity = sum(1 for r in results if not r['moved'] and (r['i'] == idx or r['j'] == idx))
        print(f"  λ{idx+1}={eigvals[idx]:10.2f} | e{idx+1}      | moves in {mobility} planes, rigid in {rigidity} planes")

    print("\nInterpretation:")
    print("  'Moves' = rotating in this plane mixes the eigenvectors.")
    print("  'Stays' = orthogonal directions are invariant under the rotation.")
    print("  High eigenvalue directions are the 'bones' — they carry the most variance.")
    print("  The planes between them are the 'joints' — where the data can flex.")


if __name__ == '__main__':
    main()
