#!/usr/bin/env python3
"""
YP Collaborative Math Search
Auto-tuner for spectral operators. Hunts for Wigner-Dyson (CV ≈ 0.52).
"""
import numpy as np, json, os, sys, time, traceback
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh
from itertools import product

TARGET_CV = 0.52
ZERO_THRESH = 1e-8
K_EIGS = 300
RESULTS_FILE = 'math_search_results.jsonl'

def log_result(config, cv, cls, status, elapsed):
    entry = {
        'time': time.strftime('%H:%M:%S'),
        'config': config,
        'cv': float(cv) if cv is not None else None,
        'class': cls,
        'status': status,
        'elapsed_sec': round(elapsed, 2),
        'distance_to_target': round(abs(float(cv) - TARGET_CV), 4) if cv is not None else None
    }
    with open(RESULTS_FILE, 'a') as f:
        f.write(json.dumps(entry) + '\n')
    return entry

def load_data():
    out = {}
    for p in ['~/yellow_phoenix/data/paper_embeddings.npy', '~/yellow_phoenix/data/embeddings.npy']:
        p = os.path.expanduser(p)
        if os.path.exists(p):
            out['emb'] = np.load(p).astype(np.float32)
            break
    for p in ['~/yellow_phoenix/data/itq_hashes.npy', '~/yellow_phoenix/data/hashes_512.npy']:
        p = os.path.expanduser(p)
        if os.path.exists(p):
            out['hash'] = np.load(p)
            break
    for p in ['semantic_mesh.json', 'mesh_snapshot.json']:
        if os.path.exists(p):
            with open(p) as f:
                m = json.load(f)
            out['edges'] = m.get('edges', [])
            out['n_nodes'] = m.get('node_count', 0)
            break
    return out

def build_lap(edges, n, threshold=0.0):
    row, col, data = [], [], []
    for e in edges:
        i, j = int(e[0]), int(e[1])
        w = float(e[2]) if len(e) > 2 else 1.0
        if w >= threshold:
            row.extend([i,j]); col.extend([j,i]); data.extend([w,w])
    A = csr_matrix((data, (row, col)), shape=(n, n))
    deg = np.array(A.sum(axis=1)).flatten()
    D = csr_matrix((deg, (np.arange(n), np.arange(n))), shape=(n, n))
    return D - A, A, deg

def spectrum(M, k=K_EIGS, which='SM'):
    n = M.shape[0]
    k = min(k, n-2)
    if k < 5: return np.array([]), "too_small"
    try:
        v = eigsh(M, k=k, which=which, return_eigenvectors=False, tol=1e-7, maxiter=300)
        return np.sort(v), "ok"
    except Exception as e:
        return np.array([]), str(e)[:60]

def stats(vals):
    nz = vals[vals > ZERO_THRESH]
    if len(nz) < 10: return None, "too_few"
    sp = np.diff(nz)
    ms = np.mean(sp)
    if ms == 0: return None, "degenerate"
    cv = np.std(sp) / ms
    if cv < 0.60: cls = "Wigner-Dyson"
    elif cv < 0.70: cls = "near-Wigner"
    elif cv < 0.85: cls = "intermediate"
    elif cv < 1.3: cls = "Poisson"
    else: cls = "clustering"
    return cv, cls

def run_graph_operator(data, op_name, k_nn, sim_threshold):
    if 'edges' not in data or data['n_nodes'] == 0:
        return None, "no_edges"
    
    # Filter edges by threshold
    filtered = [e for e in data['edges'] if (len(e) <= 2 or float(e[2]) >= sim_threshold)]
    if len(filtered) < 100:
        return None, "too_few_edges"
    
    L, A, deg = build_lap(filtered, data['n_nodes'], threshold=0.0)
    
    if op_name == 'Graph Laplacian':
        M = L
    elif op_name == 'Normalized Laplacian':
        dis = np.power(deg, -0.5)
        dis[np.isinf(dis)] = 0
        M = diags(np.ones(data['n_nodes'])) - diags(dis) @ A @ diags(dis)
    elif op_name == 'Adjacency':
        M = A
        v, st = spectrum(M, k=K_EIGS, which='LM')
        if len(v) == 0:
            return None, st
        cv, cls = stats(v)
        return cv, cls
    elif op_name == 'Random Walk':
        di = np.power(deg, -1.0)
        di[np.isinf(di)] = 0
        M = diags(np.ones(data['n_nodes'])) - diags(di) @ A
    else:
        return None, "unknown_op"
    
    v, st = spectrum(M, k=K_EIGS)
    if len(v) == 0:
        return None, st
    cv, cls = stats(v)
    return cv, cls

def run_dense_operator(data, op_name, source, n_samples, whiten, pca_dim):
    if source == 'MiniLM' and 'emb' not in data:
        return None, "no_emb"
    if source == 'ITQ' and 'hash' not in data:
        return None, "no_hash"
    
    X = data['emb'] if source == 'MiniLM' else data['hash'].astype(np.float32)
    n = min(X.shape[0], n_samples)
    X = X[:n]
    
    # Preprocessing
    X = X - X.mean(axis=0)
    if whiten:
        stds = X.std(axis=0)
        stds[stds == 0] = 1
        X = X / stds
    
    if pca_dim and pca_dim < X.shape[1]:
        # Randomized PCA for speed
        from sklearn.decomposition import PCA
        pca = PCA(n_components=pca_dim, svd_solver='randomized')
        X = pca.fit_transform(X)
        X = X - X.mean(axis=0)
    
    if op_name == 'Covariance':
        M = (X.T @ X) / n
    elif op_name == 'Correlation':
        stds = X.std(axis=0)
        stds[stds == 0] = 1
        Xn = X / stds
        M = (Xn.T @ Xn) / n
    elif op_name == 'Gram':
        # Cap Gram size to keep eigvalsh fast
        if X.shape[0] > 5000:
            return None, "gram_too_large"
        M = X @ X.T  # n x n Gram matrix
    else:
        return None, "unknown_op"
    
    v = np.sort(np.linalg.eigvalsh(M))
    
    # Take middle bulk
    mid = v[len(v)//4 : 3*len(v)//4]
    if len(mid) > 500: mid = mid[-500:]
    cv, cls = stats(mid)
    return cv, cls

def main():
    data = load_data()
    print(f"[SEARCH] Loaded: emb={data.get('emb') is not None}, hash={data.get('hash') is not None}, edges={len(data.get('edges', []))}")
    
    # Clear old results
    if os.path.exists(RESULTS_FILE):
        os.rename(RESULTS_FILE, RESULTS_FILE + '.bak')
    
    experiments = []
    attempt = 0
    
    # ============================================================
    # SEARCH SPACE 1: Graph operators on semantic mesh
    # ============================================================
    graph_ops = ['Graph Laplacian', 'Normalized Laplacian', 'Adjacency', 'Random Walk']
    sim_thresholds = [0.0, 0.2, 0.3, 0.5, 0.7]
    
    for op, thresh in product(graph_ops, sim_thresholds):
        attempt += 1
        config = {'attempt': attempt, 'family': 'graph', 'operator': op, 'sim_threshold': thresh}
        print(f"\n[{attempt}] {op} | threshold={thresh}")
        t0 = time.time()
        cv, cls = run_graph_operator(data, op, 10, thresh)
        elapsed = time.time() - t0
        status = cls if cv else "fail"
        log_result(config, cv, cls, status, elapsed)
        cv_disp = f"{cv:.3f}" if cv is not None else "N/A"
        print(f"    → CV={cv_disp} | {cls} | {elapsed:.1f}s")
    
    # ============================================================
    # SEARCH SPACE 2: Dense operators on MiniLM embeddings
    # ============================================================
    dense_ops = ['Covariance', 'Correlation', 'Gram']
    sample_sizes = [1000, 3000, 5000, 12702]
    whiten_opts = [False, True]
    pca_opts = [None, 64, 128, 256]
    
    for op, n_samp, w, pca in product(dense_ops, sample_sizes, whiten_opts, pca_opts):
        if n_samp > (data.get('emb', np.array([])).shape[0] or 0):
            continue
        attempt += 1
        config = {
            'attempt': attempt,
            'family': 'dense',
            'operator': op,
            'source': 'MiniLM',
            'n_samples': n_samp,
            'whiten': w,
            'pca_dim': pca
        }
        print(f"\n[{attempt}] {op} | MiniLM | n={n_samp} | whiten={w} | pca={pca}")
        t0 = time.time()
        try:
            cv, cls = run_dense_operator(data, op, 'MiniLM', n_samp, w, pca)
        except Exception as e:
            cv, cls = None, f"crash: {str(e)[:40]}"
        elapsed = time.time() - t0
        status = cls if cv else "fail"
        log_result(config, cv, cls, status, elapsed)
        cv_disp = f"{cv:.3f}" if cv is not None else "N/A"
        print(f"    → CV={cv_disp} | {cls} | {elapsed:.1f}s")
    
    # ============================================================
    # SEARCH SPACE 3: Dense operators on ITQ hashes (if available)
    # ============================================================
    if 'hash' in data:
        for op, n_samp in product(['Covariance', 'Correlation'], [1000, 3000, 5000]):
            attempt += 1
            config = {'attempt': attempt, 'family': 'dense', 'operator': op, 'source': 'ITQ', 'n_samples': n_samp, 'whiten': False, 'pca_dim': None}
            print(f"\n[{attempt}] {op} | ITQ | n={n_samp}")
            t0 = time.time()
            try:
                cv, cls = run_dense_operator(data, op, 'ITQ', n_samp, False, None)
            except Exception as e:
                cv, cls = None, f"crash: {str(e)[:40]}"
            elapsed = time.time() - t0
            status = cls if cv else "fail"
            log_result(config, cv, cls, status, elapsed)
            cv_disp = f"{cv:.3f}" if cv is not None else "N/A"
            print(f"    → CV={cv_disp} | {cls} | {elapsed:.1f}s")
    
    # ============================================================
    # LEADERBOARD
    # ============================================================
    print("\n" + "="*70)
    print("COLLABORATIVE MATH SEARCH — FINAL LEADERBOARD")
    print("="*70)
    
    results = []
    with open(RESULTS_FILE) as f:
        for line in f:
            results.append(json.loads(line))
    
    # Sort by distance to Wigner-Dyson
    valid = [r for r in results if r['cv'] is not None]
    valid.sort(key=lambda x: x['distance_to_target'])
    
    print(f"{'Rank':<5} {'Operator':<25} {'CV':>8} {'Dist→0.52':>10} {'Params':<30}")
    print("-"*70)
    for i, r in enumerate(valid[:15]):
        cfg = r['config']
        op = cfg.get('operator', '?')
        params = f"{cfg.get('source','')} n={cfg.get('n_samples','')} t={cfg.get('sim_threshold','')} w={cfg.get('whiten','')} pca={cfg.get('pca_dim','')}"
        print(f"{i+1:<5} {op:<25} {r['cv']:>8.3f} {r['distance_to_target']:>10.4f} {params:<30}")
    
    best = valid[0] if valid else None
    if best:
        print(f"\n🏆 BEST: Attempt #{best['config']['attempt']}")
        print(f"    CV = {best['cv']:.4f} (distance to Wigner-Dyson: {best['distance_to_target']:.4f})")
        print(f"    Config: {json.dumps(best['config'], indent=2)}")
        if best['distance_to_target'] < 0.1:
            print("    → CLOSE to Wigner-Dyson! Further tuning recommended.")
        else:
            print("    → Still not Wigner-Dyson. The signature may not exist in this data.")
    
    print(f"\nTotal experiments: {len(results)}")
    print(f"Valid results: {len(valid)}")
    print(f"Results saved: {RESULTS_FILE}")

if __name__ == '__main__':
    main()
