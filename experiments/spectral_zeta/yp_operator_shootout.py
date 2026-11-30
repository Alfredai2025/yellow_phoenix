#!/usr/bin/env python3
"""
YP Spectral Operator Shootout
Tests 6 operators on the same data. Finds which one has Wigner-Dyson spacing.
"""
import numpy as np
import json
import os
import sys
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh, eigs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ZERO_THRESH = 1e-8
K_EIGS = 500

def load_data():
    """Find and load whatever YP data is available."""
    results = {}
    
    # Try 512-bit ITQ hashes
    hash_paths = [
        os.path.expanduser('~/yellow_phoenix/data/itq_hashes.npy'),
        os.path.expanduser('~/yellow_phoenix/data/hashes_512.npy'),
        os.path.expanduser('~/yellow_phoenix/data/paper_hashes.npy'),
    ]
    for p in hash_paths:
        if os.path.exists(p):
            h = np.load(p)
            print(f"Loaded hashes: {p} → {h.shape}")
            results['hashes'] = h
            break
    
    # Try MiniLM embeddings
    emb_paths = [
        os.path.expanduser('~/yellow_phoenix/data/paper_embeddings.npy'),
        os.path.expanduser('~/yellow_phoenix/data/embeddings.npy'),
    ]
    for p in emb_paths:
        if os.path.exists(p):
            e = np.load(p)
            print(f"Loaded embeddings: {p} → {e.shape}")
            results['embeddings'] = e
            break
    
    # Try mesh edges
    mesh_paths = [
        os.path.expanduser('~/yellow_phoenix/experiments/spectral_zeta/mesh_snapshot.json'),
        os.path.expanduser('~/yellow_phoenix/experiments/spectral_zeta/semantic_mesh.json'),
    ]
    for p in mesh_paths:
        if os.path.exists(p):
            with open(p) as f:
                m = json.load(f)
            edges = m.get('edges', [])
            print(f"Loaded mesh: {p} → {len(edges)} edges")
            results['mesh_edges'] = edges
            break
    
    return results

def build_laplacian(edges, n_nodes=None):
    if n_nodes is None:
        nodes = set()
        for e in edges:
            nodes.add(str(e[0])); nodes.add(str(e[1]))
        n_nodes = len(nodes)
    
    node_to_idx = {str(i): i for i in range(n_nodes)}
    row, col, data = [], [], []
    for e in edges:
        src, dst = str(e[0]), str(e[1])
        w = float(e[2]) if len(e) > 2 else 1.0
        i, j = node_to_idx.get(src, -1), node_to_idx.get(dst, -1)
        if i >= 0 and j >= 0:
            row.extend([i, j]); col.extend([j, i]); data.extend([w, w])
    
    A = csr_matrix((data, (row, col)), shape=(n_nodes, n_nodes))
    deg = np.array(A.sum(axis=1)).flatten()
    D = csr_matrix((deg, (np.arange(n_nodes), np.arange(n_nodes))), shape=(n_nodes, n_nodes))
    L = D - A
    return L, A, deg, D

def compute_spectrum(M, k=500, which='SM', symmetric=True):
    """Compute k eigenvalues. Handle sparse/dense, symmetric/general."""
    n = M.shape[0]
    k = min(k, n - 2)
    if k < 5:
        return np.array([]), "too_small"
    
    try:
        if symmetric:
            vals, _ = eigsh(M, k=k, which=which, return_eigenvectors=False, tol=1e-8)
        else:
            vals, _ = eigs(M, k=k, which=which, return_eigenvectors=False, tol=1e-8)
            vals = np.real(vals)
        return np.sort(vals), "ok"
    except Exception as e:
        return np.array([]), str(e)

def spacing_stats(eigenvalues):
    """Compute spacing statistics. Returns CV and classification."""
    nz = eigenvalues[eigenvalues > ZERO_THRESH]
    if len(nz) < 10:
        return None, None, "too_few"
    
    spacings = np.diff(nz)
    mean_s = np.mean(spacings)
    if mean_s == 0:
        return None, None, "degenerate"
    
    normalized = spacings / mean_s
    cv = np.std(spacings) / mean_s
    
    # Classification
    if cv < 0.65:
        cls = "Wigner-Dyson"
    elif cv < 0.85:
        cls = "intermediate"
    elif cv < 1.3:
        cls = "Poisson"
    else:
        cls = "clustering"
    
    return cv, normalized, cls

def plot_all_spacings(all_results, outfile='shootout_spacing.png'):
    n = len(all_results)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, (name, cv, norm_spacings, cls) in enumerate(all_results):
        ax = axes[idx]
        if norm_spacings is None:
            ax.text(0.5, 0.5, "No data", ha='center', va='center')
            ax.set_title(f"{name}\n({cls})")
            continue
        
        ax.hist(norm_spacings, bins=40, density=True, alpha=0.6, color='steelblue')
        
        # Wigner-Dyson overlay
        x = np.linspace(0, 4, 200)
        wigner = (np.pi * x / 2) * np.exp(-np.pi * x**2 / 4)
        ax.plot(x, wigner, 'r-', linewidth=2, label='Wigner-Dyson')
        
        # Poisson overlay
        poisson = np.exp(-x)
        ax.plot(x, poisson, 'g--', linewidth=2, label='Poisson')
        
        ax.set_title(f"{name}\nCV={cv:.3f} → {cls}")
        ax.set_xlabel('Normalized spacing s')
        ax.set_ylabel('P(s)')
        if idx == 0:
            ax.legend(fontsize=8)
    
    plt.suptitle('YP Spectral Operator Shootout', fontsize=14)
    plt.tight_layout()
    plt.savefig(outfile, dpi=150)
    print(f"Saved: {outfile}")

def main():
    data = load_data()
    if not data:
        print("No YP data found. Exiting.")
        sys.exit(1)
    
    results = []
    
    # ============================================================
    # OPERATOR 1: Graph Laplacian (from mesh edges)
    # ============================================================
    if 'mesh_edges' in data:
        print("\n" + "="*60)
        print("OPERATOR 1: Graph Laplacian L = D - A")
        print("="*60)
        edges = data['mesh_edges']
        n = max(max(int(e[0]), int(e[1])) for e in edges) + 1
        L, A, deg, D = build_laplacian(edges, n_nodes=n)
        vals, status = compute_spectrum(L, k=K_EIGS)
        print(f"Status: {status}, eigenvalues: {len(vals)}")
        cv, norm, cls = spacing_stats(vals)
        print(f"CV: {cv:.3f} → {cls}")
        results.append(("Graph Laplacian", cv, norm, cls))
        
        # ============================================================
        # OPERATOR 2: Normalized Laplacian
        # ============================================================
        print("\n" + "="*60)
        print("OPERATOR 2: Normalized Laplacian L_sym = I - D^{-1/2} A D^{-1/2}")
        print("="*60)
        deg_inv_sqrt = np.power(deg, -0.5)
        deg_inv_sqrt[np.isinf(deg_inv_sqrt)] = 0
        D_inv_sqrt = diags(deg_inv_sqrt)
        L_sym = diags(np.ones(n)) - D_inv_sqrt @ A @ D_inv_sqrt
        vals2, status2 = compute_spectrum(L_sym, k=K_EIGS)
        print(f"Status: {status2}, eigenvalues: {len(vals2)}")
        cv2, norm2, cls2 = spacing_stats(vals2)
        print(f"CV: {cv2:.3f} → {cls2}")
        results.append(("Normalized Laplacian", cv2, norm2, cls2))
        
        # ============================================================
        # OPERATOR 5: Adjacency matrix (direct)
        # ============================================================
        print("\n" + "="*60)
        print("OPERATOR 5: Adjacency Matrix A")
        print("="*60)
        vals5, status5 = compute_spectrum(A, k=K_EIGS, which='LM')
        print(f"Status: {status5}, eigenvalues: {len(vals5)}")
        cv5, norm5, cls5 = spacing_stats(vals5)
        print(f"CV: {cv5:.3f} → {cls5}")
        results.append(("Adjacency", cv5, norm5, cls5))
        
        # ============================================================
        # OPERATOR 6: Random Walk Laplacian
        # ============================================================
        print("\n" + "="*60)
        print("OPERATOR 6: Random Walk L_rw = I - D^{-1} A")
        print("="*60)
        deg_inv = np.power(deg, -1.0)
        deg_inv[np.isinf(deg_inv)] = 0
        D_inv = diags(deg_inv)
        L_rw = diags(np.ones(n)) - D_inv @ A
        vals6, status6 = compute_spectrum(L_rw, k=K_EIGS, symmetric=False)
        print(f"Status: {status6}, eigenvalues: {len(vals6)}")
        cv6, norm6, cls6 = spacing_stats(vals6)
        print(f"CV: {cv6:.3f} → {cls6}")
        results.append(("Random Walk", cv6, norm6, cls6))
    else:
        results.extend([
            ("Graph Laplacian", None, None, "no_edges"),
            ("Normalized Laplacian", None, None, "no_edges"),
            ("Adjacency", None, None, "no_edges"),
            ("Random Walk", None, None, "no_edges"),
        ])
    
    # ============================================================
    # OPERATOR 3: Covariance
    # ============================================================
    feature_matrix = data.get('hashes') or data.get('embeddings')
    feature_name = 'hashes' if 'hashes' in data else 'embeddings'
    if feature_matrix is not None:
        print("\n" + "="*60)
        print(f"OPERATOR 3: Covariance of {feature_name}")
        print("="*60)
        h = feature_matrix
        if h.dtype == np.bool_ or h.dtype == np.uint8:
            h = h.astype(np.float32)
        n_feat = min(h.shape[0], 10000)
        h_sub = h[:n_feat]
        h_centered = h_sub - h_sub.mean(axis=0)
        cov = h_centered.T @ h_centered / n_feat
        print(f"Covariance shape: {cov.shape}")
        vals3 = np.linalg.eigvalsh(cov)
        vals3 = np.sort(vals3)
        vals3 = vals3[-500:] if len(vals3) > 500 else vals3
        cv3, norm3, cls3 = spacing_stats(vals3)
        print(f"CV: {cv3:.3f} → {cls3}")
        results.append(("Covariance", cv3, norm3, cls3))
    else:
        results.append(("Covariance", None, None, "no_features"))
    
    # ============================================================
    # OPERATOR 4: Correlation
    # ============================================================
    if feature_matrix is not None:
        print("\n" + "="*60)
        print(f"OPERATOR 4: Correlation of {feature_name}")
        print("="*60)
        h = feature_matrix.astype(np.float32)
        n_feat = min(h.shape[0], 10000)
        h_sub = h[:n_feat]
        stds = h_sub.std(axis=0)
        stds[stds == 0] = 1
        h_norm = (h_sub - h_sub.mean(axis=0)) / stds
        corr = h_norm.T @ h_norm / n_feat
        vals4 = np.linalg.eigvalsh(corr)
        vals4 = np.sort(vals4)
        vals4 = vals4[-500:] if len(vals4) > 500 else vals4
        cv4, norm4, cls4 = spacing_stats(vals4)
        print(f"CV: {cv4:.3f} → {cls4}")
        results.append(("Correlation", cv4, norm4, cls4))
    else:
        results.append(("Correlation", None, None, "no_features"))
    
    # ============================================================
    # LEADERBOARD
    # ============================================================
    print("\n" + "="*60)
    print("LEADERBOARD")
    print("="*60)
    print(f"{'Operator':<25} {'CV':>8} {'Verdict':>15}")
    print("-" * 60)
    for name, cv, _, cls in results:
        cv_str = f"{cv:.3f}" if cv is not None else "N/A"
        print(f"{name:<25} {cv_str:>8} {cls:>15}")
    
    # Plot
    plot_all_spacings(results)
    
    # Best candidate
    valid = [(name, cv, cls) for name, cv, _, cls in results if cv is not None]
    if valid:
        best = min(valid, key=lambda x: abs(x[1] - 0.52))  # closest to Wigner-Dyson
        print(f"\nBest candidate: {best[0]} (CV={best[1]:.3f}, {best[2]})")
        if best[2] == "Wigner-Dyson":
            print("→ This operator shows the same spectral fingerprint as Riemann zeros!")
        elif best[2] == "intermediate":
            print("→ Between random and structured. Tweak parameters?")
        else:
            print("→ No operator found Wigner-Dyson spacing on this data.")

if __name__ == '__main__':
    main()
