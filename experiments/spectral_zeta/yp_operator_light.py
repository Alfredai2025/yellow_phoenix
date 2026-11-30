#!/usr/bin/env python3
"""
Lightweight operator shootout — one at a time, incremental output.
"""
import numpy as np, json, os, sys, time
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ZERO_THRESH = 1e-8
K = 300  # reduced from 500

def load_data():
    out = {}
    for p in ['~/yellow_phoenix/data/paper_embeddings.npy', '~/yellow_phoenix/data/embeddings.npy']:
        p = os.path.expanduser(p)
        if os.path.exists(p):
            out['emb'] = np.load(p)
            print(f"[DATA] Embeddings: {out['emb'].shape}")
            break
    for p in ['~/yellow_phoenix/data/itq_hashes.npy', '~/yellow_phoenix/data/hashes_512.npy']:
        p = os.path.expanduser(p)
        if os.path.exists(p):
            out['hash'] = np.load(p)
            print(f"[DATA] Hashes: {out['hash'].shape}")
            break
    for p in ['semantic_mesh.json', 'mesh_snapshot.json']:
        if os.path.exists(p):
            with open(p) as f:
                m = json.load(f)
            out['edges'] = m.get('edges', [])
            out['n_nodes'] = m.get('node_count', 0)
            print(f"[DATA] Mesh: {len(out['edges'])} edges, {out['n_nodes']} nodes")
            break
    return out

def build_lap(edges, n):
    row, col, data = [], [], []
    for e in edges:
        i, j = int(e[0]), int(e[1])
        w = float(e[2]) if len(e) > 2 else 1.0
        row.extend([i,j]); col.extend([j,i]); data.extend([w,w])
    A = csr_matrix((data, (row, col)), shape=(n, n))
    deg = np.array(A.sum(axis=1)).flatten()
    D = csr_matrix((deg, (np.arange(n), np.arange(n))), shape=(n, n))
    return D - A, A, deg

def spectrum(M, k=K):
    n = M.shape[0]
    k = min(k, n-2)
    if k < 5: return np.array([]), "too_small"
    t0 = time.time()
    try:
        v = eigsh(M, k=k, which='SM', return_eigenvectors=False, tol=1e-7, maxiter=300)
        print(f"  eigsh done in {time.time()-t0:.1f}s, {len(v)} eigenvalues")
        return np.sort(v), "ok"
    except Exception as e:
        print(f"  eigsh FAILED: {e}")
        return np.array([]), str(e)

def stats(vals):
    nz = vals[vals > ZERO_THRESH]
    if len(nz) < 10: return None, "too_few"
    sp = np.diff(nz)
    ms = np.mean(sp)
    if ms == 0: return None, "degenerate"
    cv = np.std(sp) / ms
    if cv < 0.65: cls = "Wigner-Dyson"
    elif cv < 0.85: cls = "intermediate"
    elif cv < 1.3: cls = "Poisson"
    else: cls = "clustering"
    return cv, cls

def run_operator(name, M, sym=True):
    print(f"\n{'='*50}")
    print(f"OPERATOR: {name}")
    print(f"Matrix: {M.shape}, nnz: {getattr(M, 'nnz', 'dense')}")
    t0 = time.time()
    v, st = spectrum(M, k=K)
    if len(v) == 0:
        print(f"RESULT: {name} | FAILED | {st}")
        return name, None, st
    cv, cls = stats(v)
    cv_str = f"{cv:.3f}" if cv is not None else "N/A"
    print(f"RESULT: {name} | CV={cv_str} | {cls} | {time.time()-t0:.1f}s")
    return name, cv, cls

def run_dense_cov(name, X, cap_n=3000):
    print(f"\n{'='*50}")
    print(f"OPERATOR: {name}")
    n = min(X.shape[0], cap_n)
    d = X.shape[1]
    print(f"Data: {n} samples x {d} dims")
    t0 = time.time()
    h = X[:n].astype(np.float32)
    h = h - h.mean(axis=0)
    cov = (h.T @ h) / n
    print(f"  Covariance computed, shape {cov.shape}")
    v = np.sort(np.linalg.eigvalsh(cov))
    print(f"  Eigenvalues computed, {len(v)} total")
    # Take middle 500 (not just top — the bulk matters)
    mid = v[len(v)//4 : 3*len(v)//4]
    if len(mid) > 500: mid = mid[-500:]
    cv, cls = stats(mid)
    cv_str = f"{cv:.3f}" if cv is not None else "N/A"
    print(f"RESULT: {name} | CV={cv_str} | {cls} | {time.time()-t0:.1f}s")
    return name, cv, cls

def main():
    d = load_data()
    results = []
    
    # 1. Graph Laplacian (semantic mesh)
    if 'edges' in d and d['n_nodes'] > 0:
        L, A, deg = build_lap(d['edges'], d['n_nodes'])
        results.append(run_operator("Graph Laplacian", L))
        
        # 2. Normalized Laplacian
        dis = np.power(deg, -0.5)
        dis[np.isinf(dis)] = 0
        Lsym = diags(np.ones(d['n_nodes'])) - diags(dis) @ A @ diags(dis)
        results.append(run_operator("Normalized Laplacian", Lsym))
    else:
        results.append(("Graph Laplacian", None, "no_edges"))
        results.append(("Normalized Laplacian", None, "no_edges"))
    
    # 3. Covariance of 512-bit hashes
    if 'hash' in d:
        results.append(run_dense_cov("Covariance (512-bit hashes)", d['hash']))
    else:
        results.append(("Covariance (512-bit hashes)", None, "no_hashes"))
    
    # 4. Covariance of MiniLM embeddings
    if 'emb' in d:
        results.append(run_dense_cov("Covariance (MiniLM)", d['emb']))
    else:
        results.append(("Covariance (MiniLM)", None, "no_emb"))
    
    # Leaderboard
    print("\n" + "="*60)
    print("LEADERBOARD")
    print("="*60)
    print(f"{'Operator':<35} {'CV':>8} {'Verdict':>15}")
    print("-"*60)
    for name, cv, cls in results:
        cv_s = f"{cv:.3f}" if cv is not None else "N/A"
        print(f"{name:<35} {cv_s:>8} {cls:>15}")
    
    valid = [(n,c,cls) for n,c,cls in results if c is not None]
    if valid:
        best = min(valid, key=lambda x: abs(x[1]-0.52))
        print(f"\nBest: {best[0]} (CV={best[1]:.3f}, {best[2]})")
    else:
        print("\nNo valid results.")
    
    # Save to file
    with open('shootout_results.txt', 'w') as f:
        f.write("YP Operator Shootout Results\n")
        f.write("="*60 + "\n")
        for name, cv, cls in results:
            f.write(f"{name}: CV={cv if cv else 'N/A'}, {cls}\n")
    print("\nSaved: shootout_results.txt")

if __name__ == '__main__':
    main()
