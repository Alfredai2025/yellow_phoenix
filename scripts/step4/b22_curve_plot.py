#!/usr/bin/env python3
# B22 TASK 3 — THE GOLD CURVE (paper artifact): dense-vs-pops vamana tradeoff.
# Four measured walk points (speed vs original, original deg 15.78 = 1.0) +
# fitted stops law stops = 43 + 2107/deg + implied U-curve (stops x per-stop
# fatness) with the minimum marked. Plain-words axis labels.
# Provenance (all yahoo-minilm n=1,398,832, R64/L200, ef2048 cand500 band tcoloc):
#  7.92  = pq96 a12 graph (b12 era; walk ~1.5x original, SCOUT)
#  15.78 = original f32build a1.10 = 1.0 baseline (quiet-banked 604us)
#  22.61 = DENSE-M a1.05; paired-median ratio across 5 same-session pairs
#          (b21 x2 + b22 x3): {0.67,0.90,0.93,0.98,1.00} -> 0.93 (all SCOUT,
#          fileproviderd-noisy windows; quiet rep owed). Pre-registered ~0.85
#          sits inside the spread.
#  33.34 = DENSE-A a1.00 (core avg_deg at build pass0; final attach deg 31.15),
#          walk 1959/2142us vs same-session ORIG noisy band -> ~1.10 (SCOUT).
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = np.array([7.92, 15.78, 22.61, 33.34])
W = np.array([1.50, 1.00, 0.93, 1.10])
# spread per point (pair/min-max class, scouts)
W_LO = np.array([1.4, 1.0, 0.67, 1.0])
W_HI = np.array([1.6, 1.0, 1.00, 1.15])

# stops law (fitted on measured pops: 177@15.78, 133@22.61, 102@31.15)
def stops(d):
    return 43.0 + 2107.0 / d

# implied U-curve: walk = E + P * stops(d) * d**c — per-stop cost grows with
# degree**c (neighbor scan + 32-lane block straddle + admissions per pop).
def fit_ucurve():
    best = None
    for c in np.linspace(0.0, 1.5, 601):
        S = stops(D)
        A = np.column_stack([np.ones_like(S), S * D**c])
        (E, P), *_ = np.linalg.lstsq(A, W, rcond=None)
        pred = E + P * S * D**c
        sse = float(np.sum((pred - W) ** 2))
        if best is None or sse < best[0]:
            best = (sse, E, P, c)
    return best

SSE, E, P, K = fit_ucurve()

def walk_model(d):
    d = np.asarray(d, dtype=float)
    return E + P * stops(d) * d**K

xx = np.linspace(6.5, 36.0, 600)
yy = walk_model(xx)
imin = int(np.argmin(yy))
d_min, w_min = float(xx[imin]), float(yy[imin])

fig, ax = plt.subplots(figsize=(8.5, 5.5))
ax.errorbar(D, W, yerr=[W - W_LO, W_HI - W], fmt="o", color="#b8860b",
            ecolor="#d8b96a", elinewidth=2, capsize=5, markersize=9, zorder=3,
            label="measured (paired same-session, scout grade)")
ax.plot(xx, yy, color="#8b0000", lw=2, zorder=2,
        label=f"fitted U-curve (walk = E + P x stops x degree^{K:.2f})")
ax.plot(d_min, w_min, "v", color="#8b0000", markersize=12, zorder=4)
ax.annotate(f"minimum: degree {d_min:.1f}\nspeed {w_min:.2f}x original",
            xy=(d_min, w_min), xytext=(d_min + 2.5, w_min - 0.13),
            arrowprops=dict(arrowstyle="->", color="#8b0000"), fontsize=10)
for d, w, name in [(D[0], W[0], "sparse pq96\n(a1.2 build)"),
                   (D[1], W[1], "original\n(a1.10)"),
                   (D[2], W[2], "DENSE-M\n(a1.05)"),
                   (D[3], W[3], "DENSE-A\n(a1.00)")]:
    ax.annotate(name, xy=(d, w), xytext=(d, w + 0.075), ha="center", fontsize=8.5)
ax.set_xlabel("average roads per town (graph degree)", fontsize=12)
ax.set_ylabel("walk speed vs original (original = 1.0; higher = slower)", fontsize=12)
ax.set_title("Yellow Phoenix D1: the dense-graph tradeoff is a U-curve\n"
             "yahoo-minilm vamana R64/L200, ef2048, tcoloc+band (M3 scouts, Xeon = M3/2.4)",
             fontsize=11)
ax.grid(alpha=0.3)
ax.legend(loc="upper right", fontsize=9)

ax2 = ax.twinx()
ax2.plot(xx, stops(xx), color="#336699", lw=1.5, ls="--", zorder=1,
         label="stops law: stops = 43 + 2107/degree")
ax2.set_ylabel("stops per trip (pops per query, fitted law)", color="#336699", fontsize=12)
ax2.tick_params(axis="y", labelcolor="#336699")
ax2.legend(loc="lower left", fontsize=9)

fig.tight_layout()
fig.savefig("/Users/mac/yp_ann/dense_curve_20261018.png", dpi=160)
print(f"fit: SSE={SSE:.5f} E={E:.5f} P={P:.6f} K={K:.4f} min@deg={d_min:.2f} speed={w_min:.3f}")
print("stops check:", [f"{d}: {stops(d):.0f}" for d in D])
