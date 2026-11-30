#!/usr/bin/env python3
"""GF_FP STEP 3 — exploratory analysis of frontier trajectories.
Prints the walk phase structure and drift/diffusion statistics; saves plots.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/Users/mac/yp_ann/gf_fp"
cells = {}
for name in ("o", "m", "a"):
    z = np.load(f"{OUT}/traj_{name}.npz")
    cells[name] = z

# ---- 1. mean/median descent curves --------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, name in zip(axes, ("o", "m", "a")):
    z = cells[name]
    K, T = z["K"], z["T"]
    QN, Tq = K.shape
    tmax = 220
    mean_c, med_c, cnt = np.full(tmax, np.nan), np.full(tmax, np.nan), np.zeros(tmax)
    for t in range(tmax):
        vals = K[:, t][T > t]
        if len(vals) > 5:
            mean_c[t], med_c[t], cnt[t] = vals.mean(), np.median(vals), len(vals)
    ax.plot(mean_c, label="mean key(t)")
    ax.plot(med_c, label="median key(t)", ls="--")
    ax.set_title(f"deg {z['deg']}  pops_mean {z['pops_mean']:.1f}")
    ax.set_xlabel("pop t"); ax.set_ylabel("est key (lower=better)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.suptitle("frontier descent curves, yahoo ef2048 (3 density cells)")
fig.tight_layout(); fig.savefig(f"{OUT}/descent_curves.png", dpi=140)

# ---- 2. phase decomposition: settle time vs tail --------------------------
print("=== settle-time decomposition (eps = 0.02 above terminal) ===")
phase = {}
for name in ("o", "m", "a"):
    z = cells[name]
    K, T = z["K"].astype(np.float64), z["T"]
    QN = len(T)
    t_set = np.full(QN, np.nan)
    for qi in range(QN):
        kt = K[qi, :T[qi]]
        thr = kt[-1] + 0.02
        below = np.nonzero(kt <= thr)[0]
        t_set[qi] = below[0] if len(below) else T[qi]
    tail = T - t_set
    phase[name] = dict(deg=float(z["deg"]), pops=float(T.mean()),
                       settle=float(np.nanmean(t_set)), tail=float(np.nanmean(tail)))
    print(f"{name}: pops={T.mean():7.1f}  settle={np.nanmean(t_set):7.1f}  "
          f"tail={np.nanmean(tail):7.1f}  (settle frac {np.nanmean(t_set)/T.mean():.2f})")
json.dump(phase, open(f"{OUT}/phase.json", "w"), indent=1)

# ---- 3. increments: drift & diffusion vs gap ------------------------------
print("\n=== increments binned by gap x = k - k_term ===")
incr = {}
fig, ax = plt.subplots(figsize=(8, 5.5))
for name, col in (("o", "#b8860b"), ("m", "#336699"), ("a", "#8b0000")):
    z = cells[name]
    K, T = z["K"].astype(np.float64), z["T"]
    QN = len(T)
    xs, ds = [], []
    for qi in range(QN):
        kt = K[qi, :T[qi]]
        x = kt - kt[-1]
        d = np.diff(kt)          # <= 0
        xs.append(x[:-1]); ds.append(d)
    x = np.concatenate(xs); d = np.concatenate(ds)
    bins = np.quantile(x, np.linspace(0, 1, 21))
    bins = np.unique(bins)
    bins[0], bins[-1] = -0.01, bins[-1] + 1e-6
    ib = np.clip(np.digitize(x, bins) - 1, 0, len(bins) - 2)
    cx = 0.5 * (bins[:-1] + bins[1:])
    mu = np.array([d[ib == i].mean() if (ib == i).any() else np.nan for i in range(len(cx))])
    va = np.array([d[ib == i].var() if (ib == i).any() else np.nan for i in range(len(cx))])
    n_in = np.array([(ib == i).sum() for i in range(len(cx))])
    incr[name] = dict(deg=float(z["deg"]), bins=cx.tolist(), mu=mu.tolist(),
                      var=va.tolist(), n=n_in.tolist())
    ax.plot(cx, mu, "o-", color=col, ms=4, label=f"deg {z['deg']} drift E[Δk|x]")
    ax.plot(cx, va, "s--", color=col, ms=3, alpha=0.5, label=f"deg {z['deg']} Var[Δk|x]")
    print(f"{name} (deg {z['deg']}): overall mean Δ = {d.mean():.5f}  "
          f"median Δ = {np.median(d):.5f}  frac Δ=0: {(d == 0).mean():.3f}")
ax.set_xlabel("gap x = k_t - k_term (key units)"); ax.set_ylabel("per-pop increment")
ax.set_title("frontier increments: drift & diffusion vs gap")
ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/increments.png", dpi=140)
json.dump(incr, open(f"{OUT}/increments.json", "w"), indent=1)
print("\nsaved descent_curves.png increments.png phase.json increments.json")
