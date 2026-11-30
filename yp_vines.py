"""Vine re-ranker for yp_bridge — profile-aware, flag-guarded alternative to float re-rank.

Profiles (data/vines{,_edge,_max}/, built by scripts/vines_profiles.py):
  edge     128 B/doc — phone-class RAM
  standard 320 B/doc — laptop (default)
  max      448 B/doc — Mac with headroom spent
Gate scores HNSW shortlist candidates through each profile's linear snake.
"""
import os, json
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
K = 200
_PROFILE_DIRS = {
    "standard": os.path.join(ROOT, "data", "vines"),
    "edge": os.path.join(ROOT, "data", "vines_edge"),
    "max": os.path.join(ROOT, "data", "vines_max"),
}


class VineReranker:
    """Linear-gate re-ranker driven by the profile's config.json feature spec."""

    def __init__(self, profile="standard", mode="ram", curves=None, density=None,
                 cluster_sidecar=None):
        """curves/density: None = read from config; True/False = explicit override
        (rung scripts must NOT mutate config mid-run — see vines_curve_rung).
        cluster_sidecar: optional path to a uint32-per-doc independent
        duplicate-cluster sidecar (docs/tie_aware_scoring.md). Absent or
        wrong-length = feature silently disabled (accept() = strict)."""
        self.profile = profile if profile in _PROFILE_DIRS else "standard"
        d = _PROFILE_DIRS[self.profile]
        if not os.path.exists(os.path.join(d, "gate.npz")):
            raise FileNotFoundError(f"vines '{self.profile}' not built: run scripts/vines_profiles.py ({d})")
        cfg = json.load(open(os.path.join(d, "config.json")))
        self.cfg = cfg
        N = cfg["n_docs"]
        self.N = N
        v = cfg["vines"]
        self.spec = cfg["features"]
        self.curves = cfg.get("curves", False) if curves is None else bool(curves)
        self.density = cfg.get("density", False) if density is None else bool(density)
        mm = dict(mode="r") if mode == "mmap" else {}
        def load(name, dt, width):
            return np.memmap(os.path.join(d, name), dtype=dt, mode="r", shape=(N, width))
        self.oc = load("prod_opq.bin", np.uint8, v["opq"]) if v["opq"] else None
        self.pc = load("prod_pq.bin", np.uint8, v["pq"]) if v["pq"] else None
        self.lz = load("prod_lad.bin", np.int8, v["lad"]) if v["lad"] else None
        self.f16 = load("prod_f16.bin", np.float16, v["f16"]) if v["f16"] else None
        if cfg["hash1024"]:
            H = np.memmap(os.path.join(d, "prod_hash1024.bin"), dtype=np.uint8, mode="r", shape=(N, 128))
            self.H1024u = np.ascontiguousarray(H).view(np.uint64)
        else:
            self.H1024u = None
        if mode == "ram":
            for a in ("oc", "pc", "lz", "f16", "H1024u"):
                if getattr(self, a) is not None:
                    setattr(self, a, np.array(getattr(self, a)))
        z = np.load(os.path.join(d, "vines_fit.npz"))
        self.P96 = z["P96"]; self.lscale = z["lscale"]; self.P16 = z["P16"]; self.mean = z["mean"]
        self.rotA = z["rotA"]; self.rotb = z["rotb"]
        if v["opq"]:
            self.oC = z["opq_centroids"].reshape(v["opq"], 256, 384 // v["opq"])
        if v["pq"]:
            self.pC = z["pq_centroids"].reshape(v["pq"], 256, 384 // v["pq"])
        m1k = np.load(os.path.join(ROOT, "data/itq_model_1m_1024.npz"))
        self._proj1024 = (m1k["W"].astype(np.float32) @ m1k["R"].astype(np.float32))
        self._mean1024 = m1k["mean"].astype(np.float32)
        g = np.load(os.path.join(d, "gate.npz"))
        self.w = g["w"].astype(np.float64); self.b = float(g["b"])
        # ---- duplicate-cluster sidecar (tie-aware scoring; additive, optional) ----
        # Independent BDC partition (base arXiv ID + identical normalized text) —
        # sources the hash never sees. Never derives from the hash (circular).
        sc = cluster_sidecar if cluster_sidecar is not None else cfg.get("cluster_sidecar")
        self.clusters = None
        self.cluster_src = None
        if sc:
            p = sc if os.path.isabs(sc) else os.path.join(d, sc)
            if os.path.exists(p):
                c = np.memmap(p, dtype=np.uint32, mode="r")
                if len(c) == N:
                    self.clusters = c
                    self.cluster_src = os.path.basename(p)
                else:
                    print(f"[yp_vines] cluster sidecar {p}: {len(c):,} != N={N:,} — disabled")
            else:
                print(f"[yp_vines] cluster sidecar not found: {p} — disabled")
        # canonical representative sidecar (display policy): same dir, fixed name
        self.canonical = None
        if self.clusters is not None:
            cp = os.path.join(os.path.dirname(p), "canonical_ids.u32")
            if os.path.exists(cp):
                cc = np.memmap(cp, dtype=np.uint32, mode="r")
                if len(cc) == N:
                    self.canonical = cc
                else:
                    print(f"[yp_vines] canonical sidecar {cp}: {len(cc):,} != N={N:,} — disabled")

    def _d(self, name, qi, sl):
        if name == "opq":
            q_rot = (self._q @ self.rotA.T + self.rotb).astype(np.float32).reshape(self.cfg["vines"]["opq"], -1)
            lut = ((q_rot[:, None, :] - self.oC) ** 2).sum(-1)
            return lut[np.arange(self.cfg["vines"]["opq"])[:, None], self.oc[sl].T].sum(0)
        if name == "pq":
            qv = self._q.reshape(self.cfg["vines"]["pq"], -1)
            lut = ((qv[:, None, :] - self.pC) ** 2).sum(-1)
            return lut[np.arange(self.cfg["vines"]["pq"])[:, None], self.pc[sl].T].sum(0)
        if name == "lad":
            return ((self.lz[sl].astype(np.float32) - self._lz_q()) ** 2).sum(1)
        if name == "f16":
            return ((self.f16[sl].astype(np.float32) - self._f16_q()) ** 2).sum(1)

    def _lz_q(self):
        qz = ((self._q - self.mean) @ self.P96) / self.lscale
        return np.clip(np.round(qz), -3, 3).astype(np.float32)

    def _f16_q(self):
        return ((self._q - self.mean) @ self.P16).astype(np.float32)

    def _features(self, q_emb, cand_idx, ham):
        """The 13 (or per-profile N) feature columns — SINGLE source of truth
        for training and production. Do not duplicate this logic elsewhere."""
        self._q = np.asarray(q_emb, dtype=np.float32)
        L = len(cand_idx)
        h = np.asarray(ham, dtype=np.float64)
        d = {}
        if self.oc is not None: d["opq"] = self._d("opq", None, cand_idx)
        if self.pc is not None: d["pq"] = self._d("pq", None, cand_idx)
        if self.lz is not None: d["lad"] = self._d("lad", None, cand_idx)
        if self.f16 is not None: d["f16"] = self._d("f16", None, cand_idx)
        if self.H1024u is not None:
            qb = ((self._q - self._mean1024) @ self._proj1024 >= 0)
            h1k = np.bitwise_count(self.H1024u[cand_idx] ^ np.packbits(qb).view(np.uint64)).sum(axis=1)
        dense = (h <= h.min() + 8).astype(np.float64).mean() if L else 0.0
        vals = {"ham": h / 512.0, "ham_r": np.argsort(np.argsort(h)) / K,
                "ham1k": (h1k / 1024.0) if self.H1024u is not None else None,
                "ham1k_r": (np.argsort(np.argsort(h1k)) / K) if self.H1024u is not None else None,
                "dense": np.full(L, dense)}
        for fam in ("opq", "pq", "lad", "f16"):
            if fam in d:
                dd = d[fam]
                vals[fam + "_z"] = (dd - dd.mean()) / (dd.std() + 1e-9)
                vals[fam + "_r"] = np.argsort(np.argsort(dd)) / K
        F = np.stack([vals[n] for n in self.spec], axis=1)
        if self.curves:
            F = np.concatenate([F, self._curves(h, h1k if self.H1024u is not None else None, vals)], axis=1)
        if self.density:
            F = np.concatenate([F, self._density(h, h1k if self.H1024u is not None else None)], axis=1)
        return F

    _CURVE_NAMES = ["rho_ham", "rho_1k", "logit_ham_r", "logit_opq_r", "weave_opq_rho"]

    def _curves(self, h, h1k, vals):
        """Theory-guided curved transforms (opt-in via config['curves']):
        rho        = 1 - 2h/B   (ITQ's own cosine-calibration of hamming)
        logit-rank = log((K-r+.5)/(r+.5))  (spreads the decisive top ranks)
        weave      = opq_z * rho_ham        (where vines disagree strongly)"""
        rho_ham = 1.0 - 2.0 * h / 512.0
        cols = [rho_ham]
        if h1k is not None:
            cols.append(1.0 - 2.0 * h1k / 1024.0)
        else:
            cols.append(np.zeros(len(h)))
        r_h = np.clip(vals["ham_r"] * K + 0.5, 0.5, K - 0.5)
        cols.append(np.log((K - r_h + 0.5) / r_h))
        if "opq_r" in vals:
            r_o = np.clip(vals["opq_r"] * K + 0.5, 0.5, K - 0.5)
            cols.append(np.log((K - r_o + 0.5) / r_o))
        else:
            cols.append(np.zeros(len(h)))
        cols.append(vals.get("opq_z", np.zeros(len(h))) * rho_ham)
        return np.stack(cols, axis=1)

    _DENS_NAMES = ["gap_ham", "dense16", "dense32", "rho_lonely", "rho1k_lonely"]

    def _density(self, h, h1k):
        """Local-density features (opt-in via cfg['density']) — the gate's
        sense of WHERE the query lives: crowded vs lonely hash-space region.
        Lessons the empty-region study earned: don't train on gaps, but DO
        measure them — calibration error is density-shaped.
        gap       = (ham_K - ham_1)/512     shortlist spread (loneliness)
        dense{r}  = fraction within min+r   crowding at several radii
        *_lonely  = rho * (1 - dense8)      calibration scaled by loneliness"""
        h = np.asarray(h, dtype=np.float64)
        L = len(h)
        d8 = (h <= h.min() + 8).astype(np.float64).mean()
        lonely = 1.0 - d8
        # h arrives UNSORTED (argpartition order) — max-min, not h[-1]-h[0]
        cols = [np.full(L, (h.max() - h.min()) / 512.0) if L > 1 else np.zeros(L),
                np.full(L, (h <= h.min() + 16).astype(np.float64).mean()),
                np.full(L, (h <= h.min() + 32).astype(np.float64).mean()),
                (1.0 - 2.0 * h / 512.0) * lonely]
        cols.append((1.0 - 2.0 * np.asarray(h1k, dtype=np.float64) / 1024.0) * lonely
                    if h1k is not None else np.zeros(len(h)))
        return np.stack(cols, axis=1)

    def gate_scores_with(self, q_emb, cand_idx, ham, w, b):
        return self._features(q_emb, cand_idx, ham) @ np.asarray(w, dtype=np.float64) + float(b)

    def gate_scores(self, q_emb, cand_idx, ham):
        return self.gate_scores_with(q_emb, cand_idx, ham, self.w, self.b)

    # ---- tie-aware accept (spec: docs/tie_aware_scoring.md) ----
    def cluster_of(self, idx):
        """Independent duplicate-cluster id (uint32) for doc idx, or None."""
        return None if self.clusters is None else int(self.clusters[int(idx)])

    def same_cluster(self, a, b):
        """True if docs a and b share an independent duplicate cluster."""
        return (self.clusters is not None
                and int(self.clusters[int(a)]) == int(self.clusters[int(b)]))

    def accept(self, top_idx, true_idx):
        """Tie-aware accept: strict top-1 hit, OR top-1 is any member of the
        true doc's independent duplicate cluster (identical-code tie resolved
        by cluster, zero information loss). No sidecar => strict only."""
        if int(top_idx) == int(true_idx):
            return True
        return self.same_cluster(top_idx, true_idx)

    def canonical_of(self, idx):
        """Canonical (display) representative for doc idx's cluster — the
        record the engine should show when any member is retrieved
        (most complete text, tie -> lowest index). None if no sidecar."""
        if self.canonical is None:
            return int(idx)
        return int(self.canonical[int(idx)])
