#!/usr/bin/env python3
"""
YP Windowed Spectral Zeta — Renormalized for your "area of use"
"""
import numpy as np
import json
import sys
import os
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# CONFIG: Your "area of use" window
# ------------------------------------------------------------
ZERO_THRESH = 1e-8      # What counts as "zero" (disconnected)
WIDTH_FACTOR = 20       # Bulk band = [lambda_2, lambda_2 * 20]
GRID_POINTS = 150       # Resolution for zeta plot
K_EIGS = 500            # How many eigenvalues to compute

def load_mesh(path):
    with open(path, 'r') as f:
        mesh = json.load(f)
    edges = mesh.get('edges', [])
    nodes = sorted(set(str(e[0]) for e in edges) | set(str(e[1]) for e in edges))
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    
    row, col, data = [], [], []
    for e in edges:
        src, dst = str(e[0]), str(e[1])
        w = float(e[2]) if len(e) > 2 else 1.0
        i, j = node_to_idx[src], node_to_idx[dst]
        row.extend([i, j]); col.extend([j, i]); data.extend([w, w])
    
    A = csr_matrix((data, (row, col)), shape=(n, n))
    deg = np.array(A.sum(axis=1)).flatten()
    D = csr_matrix((deg, (np.arange(n), np.arange(n))), shape=(n, n))
    L = D - A
    return L, nodes, deg

def analyze_components(L):
    n_comp, labels = connected_components(L, directed=False)
    from collections import Counter
    sizes = Counter(labels)
    print(f"Connected components: {n_comp}")
    print(f"Largest component: {sizes.most_common(1)[0][1]} nodes")
    return n_comp, labels, sizes

def get_lcc(L, labels, largest_label):
    idx = np.where(labels == largest_label)[0]
    return L[idx][:, idx], idx

def compute_spectrum(L_lcc, k=500):
    k = min(k, L_lcc.shape[0] - 2)
    print(f"Computing {k} eigenvalues of {L_lcc.shape[0]}-node LCC...")
    vals, vecs = eigsh(L_lcc, k=k, which='SM', return_eigenvectors=True, tol=1e-8)
    idx = np.argsort(vals)
    return vals[idx], vecs[:, idx]

def windowed_zeta(s, eigenvalues, fiedler, width_factor=20):
    lam_min = fiedler
    lam_max = fiedler * width_factor
    W = eigenvalues[(eigenvalues >= lam_min) & (eigenvalues <= lam_max)]
    if len(W) == 0:
        return np.nan
    W = W[W > 1e-12]
    return np.sum(np.exp(-s * np.log(W)))

def zeta_grid(eigenvalues, fiedler, sigma_range, t_range, n_points=150, width_factor=20):
    sigmas = np.linspace(sigma_range[0], sigma_range[1], n_points)
    ts = np.linspace(t_range[0], t_range[1], n_points)
    Z = np.zeros((n_points, n_points), dtype=complex)
    for i, sig in enumerate(sigmas):
        for j, t in enumerate(ts):
            Z[j, i] = windowed_zeta(sig + 1j*t, eigenvalues, fiedler, width_factor)
        if i % 30 == 0:
            print(f"  Grid: {i}/{n_points}")
    return sigmas, ts, Z

def plot_spacing(eigenvalues, outfile='spacing.png'):
    # Skip the zero eigenvalue
    nz = eigenvalues[eigenvalues > ZERO_THRESH]
    if len(nz) < 10:
        print("Not enough eigenvalues for spacing plot")
        return
    spacings = np.diff(nz)
    mean_s = np.mean(spacings)
    normalized = spacings / mean_s
    
    plt.figure(figsize=(10, 5))
    plt.hist(normalized, bins=50, density=True, alpha=0.7, label='YP Mesh Spacing')
    
    # Wigner-Dyson (GOE)
    x = np.linspace(0, 4, 200)
    wigner = (np.pi * x / 2) * np.exp(-np.pi * x**2 / 4)
    plt.plot(x, wigner, 'r-', linewidth=2, label='Wigner-Dyson (GOE)')
    
    # Poisson (random)
    poisson = np.exp(-x)
    plt.plot(x, poisson, 'g--', linewidth=2, label='Poisson (random)')
    
    plt.xlabel('Normalized Level Spacing s')
    plt.ylabel('P(s)')
    plt.title('Eigenvalue Spacing: Your Mesh vs Theory')
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile, dpi=150)
    print(f"Saved: {outfile}")

def plot_zeta(sigmas, ts, Z, zeros, outfile='zeta.png'):
    plt.figure(figsize=(14, 7))
    plt.imshow(np.log(np.abs(Z) + 1e-10),
               extent=[sigmas[0], sigmas[-1], ts[0], ts[-1]],
               aspect='auto', origin='lower', cmap='hot')
    if zeros:
        zs = np.array(zeros)
        plt.scatter(zs[:,0], zs[:,1], c='lime', s=30, marker='x', linewidths=2)
    plt.axvline(x=0.5, color='cyan', linestyle='--', linewidth=2, label='σ=1/2')
    plt.colorbar(label='log|ζ_W(s)|')
    plt.xlabel('σ (real)'); plt.ylabel('t (imag)')
    plt.title('Windowed Spectral Zeta (Renormalized)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile, dpi=150)
    print(f"Saved: {outfile}")

def find_zeros(sigmas, ts, Z, top_n=50):
    M = np.abs(Z)
    zeros = []
    for i in range(1, M.shape[0]-1):
        for j in range(1, M.shape[1]-1):
            val = M[i,j]
            if (val < M[i-1,j] and val < M[i+1,j] and
                val < M[i,j-1] and val < M[i,j+1]):
                zeros.append((sigmas[j], ts[i], val))
    zeros.sort(key=lambda x: x[2])
    return zeros[:top_n]

# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--mesh', default='mesh_snapshot.json')
    parser.add_argument('--k', type=int, default=500)
    parser.add_argument('--sigma', default='0.1,2.0')
    parser.add_argument('--t', default='0,50')
    parser.add_argument('--n', type=int, default=150)
    args = parser.parse_args()
    
    sigma_range = tuple(map(float, args.sigma.split(',')))
    t_range = tuple(map(float, args.t.split(',')))
    
    print("=" * 60)
    print("PHASE 1: Load mesh, build Laplacian")
    print("=" * 60)
    L, nodes, deg = load_mesh(args.mesh)
    
    print("\n" + "=" * 60)
    print("PHASE 2: Component analysis")
    print("=" * 60)
    n_comp, labels, sizes = analyze_components(L)
    
    if n_comp > 100:
        print(f"\n⚠️  WARNING: {n_comp} components detected!")
        print("    Your graph is shattered. Spectral zeta needs a connected bulk.")
        print("    Largest component:", sizes.most_common(1)[0][1], "nodes")
        if sizes.most_common(1)[0][1] < 100:
            print("    ❌ Largest component too small for meaningful statistics.")
            print("    Build semantic k-NN edges first, then retry.")
            sys.exit(1)
    
    largest_label = sizes.most_common(1)[0][0]
    L_lcc, lcc_idx = get_lcc(L, labels, largest_label)
    
    print("\n" + "=" * 60)
    print("PHASE 3: Compute spectrum on LCC")
    print("=" * 60)
    eigvals, eigvecs = compute_spectrum(L_lcc, k=args.k)
    
    n_zero = np.sum(eigvals < ZERO_THRESH)
    fiedler = eigvals[n_zero] if n_zero < len(eigvals) else eigvals[0]
    print(f"Zero eigenvalues: {n_zero}")
    print(f"Fiedler (spectral gap): {fiedler:.8f}")
    print(f"Eigenvalue range: {eigvals[n_zero]:.6f} to {eigvals[-1]:.6f}")
    
    # Save spectrum
    np.savez('spectrum.npz', eigenvalues=eigvals, fiedler=fiedler)
    
    print("\n" + "=" * 60)
    print("PHASE 4: Spacing analysis")
    print("=" * 60)
    plot_spacing(eigvals)
    
    print("\n" + "=" * 60)
    print("PHASE 5: Windowed zeta grid")
    print("=" * 60)
    print(f"Window: [{fiedler:.4f}, {fiedler*WIDTH_FACTOR:.4f}]")
    sigmas, ts, Z = zeta_grid(eigvals, fiedler, sigma_range, t_range, args.n, WIDTH_FACTOR)
    np.savez('zeta_grid.npz', sigma=sigmas, t=ts, Z_real=Z.real, Z_imag=Z.imag)
    
    print("\n" + "=" * 60)
    print("PHASE 6: Zero hunt")
    print("=" * 60)
    zeros = find_zeros(sigmas, ts, Z)
    print(f"Found {len(zeros)} candidate zeros")
    print(f"{'σ':>10} {'t':>10} {'|ζ|':>12}")
    print("-" * 35)
    for s, t, mag in zeros[:20]:
        print(f"{s:10.4f} {t:10.4f} {mag:12.6f}")
    
    plot_zeta(sigmas, ts, Z, zeros)
    
    print("\n" + "=" * 60)
    print("VERDICT")
    print("=" * 60)
    nz = eigvals[eigvals > ZERO_THRESH]
    if len(nz) < 50:
        print("❌ Too few eigenvalues for reliable statistics.")
    else:
        spacings = np.diff(nz)
        mean_s = np.mean(spacings)
        cv = np.std(spacings) / mean_s  # Coefficient of variation
        print(f"Spacing CV: {cv:.3f}")
        print(f"  Wigner-Dyson ≈ 0.52")
        print(f"  Poisson (random) ≈ 1.00")
        if cv < 0.7:
            print("  → Wigner-Dyson-like (structured music)")
        else:
            print("  → Poisson-like (random noise)")
