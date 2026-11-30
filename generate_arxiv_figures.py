#!/usr/bin/env python3
"""Regenerate arXiv figures with verified FAISS Flat mmap numbers."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUT_DIR = Path("/Users/mac/Desktop/Arxiv Arxiv Arxiv")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Data (verified receipts) ----------
scales = ["100K", "1M", "10M", "40M", "200M"]
x = np.arange(len(scales))
width = 0.25

yp_latency = [1.16, 1.10, 1.13, 1.16, 1.58]
faiss_flat = [103.277, 1071.38, np.nan, np.nan, np.nan]
faiss_hnsw = [1346.45, np.nan, np.nan, np.nan, np.nan]

# ---------- Figure 1: scaling ----------
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

# Plot bars; np.nan naturally creates no bar
ax.bar(x - width, yp_latency, width, label="Yellow Phoenix", color="#FF6B35", edgecolor="black", linewidth=1.2)
ax.bar(x, faiss_flat, width, label="FAISS Flat", color="#00D9FF", edgecolor="black", linewidth=1.2)
ax.bar(x + width, faiss_hnsw, width, label="FAISS HNSW", color="#666666", edgecolor="black", linewidth=1.2)

ax.set_yscale("log")
ax.set_ylabel("Query Latency (µs)", fontsize=13, weight="bold")
ax.set_xlabel("Scale (vectors)", fontsize=13, weight="bold")
ax.set_title("Yellow Phoenix vs FAISS: Query Latency Scaling", fontsize=15, weight="bold")
ax.set_xticks(x)
ax.set_xticklabels(scales, fontsize=12)
ax.tick_params(axis="y", labelsize=11)
ax.legend(fontsize=11, loc="upper left")
ax.grid(axis="y", which="major", ls="--", alpha=0.4)

# O(1) annotation
ax.annotate(
    "O(1) — latency flat\nfrom 1M to 200M",
    xy=(4, 1.58),
    xytext=(3.0, 30),
    fontsize=12,
    color="green",
    weight="bold",
    arrowprops=dict(arrowstyle="->", color="green", lw=2),
    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.3),
)

plt.tight_layout()
fig.savefig(OUT_DIR / "figure1_scaling.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved figure1_scaling.png")

# ---------- Figure 2: speedup ----------
labels = ["13K Real\nvs HNSW", "13K Real\nvs Flat", "100K Syn\nvs HNSW", "100K Syn\nvs Flat", "1M Syn\nvs Flat"]
speedups = [16.9, 9.2, 1160.7, 89.0, 974.0]
colors = ["#FF6B35", "#FF8C5A", "#FFAA75", "#FFC090", "#CC4A1A"]

fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
bars = ax.bar(labels, speedups, color=colors, edgecolor="black", linewidth=1.5)

ax.set_yscale("log")
ax.set_ylabel("Speedup vs FAISS (×)", fontsize=13, weight="bold")
ax.set_title("Yellow Phoenix Speedup Over FAISS", fontsize=15, weight="bold")
ax.tick_params(axis="x", labelsize=11)
ax.tick_params(axis="y", labelsize=11)
ax.axhline(100, color="green", linestyle="--", linewidth=2, alpha=0.5)
ax.text(4.6, 110, "100×", color="green", fontsize=12, weight="bold", va="center")
ax.grid(axis="y", which="major", ls="--", alpha=0.4)

for bar, speedup in zip(bars, speedups):
    height = bar.get_height()
    label = f"{speedup:,.0f}×" if speedup >= 10 else f"{speedup:.1f}×"
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height * 1.15,
        label,
        ha="center",
        va="bottom",
        fontsize=12,
        weight="bold",
    )

plt.tight_layout()
fig.savefig(OUT_DIR / "figure2_speedup.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved figure2_speedup.png")
