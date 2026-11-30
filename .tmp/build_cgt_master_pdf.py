#!/usr/bin/env python3
"""Build the Yellow Phoenix CGT Master Plan PDF with charts and visuals."""

import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
OUT_DESKTOP = Path("/Users/mac/Desktop/yellow_phoenix_cgt_master_plan.pdf")
OUT_PROJECT = Path("/Users/mac/yellow_phoenix/docs/cgt_master_plan.pdf")
DATE_STR = datetime.now().strftime("%Y-%m-%d")

COLORS = {
    "blue": "#1f77b4",
    "orange": "#ff7f0e",
    "green": "#2ca02c",
    "red": "#d62728",
    "purple": "#9467bd",
    "brown": "#8c564b",
    "pink": "#e377c2",
    "gray": "#7f7f7f",
    "yellow": "#bcbd22",
    "cyan": "#17becf",
    "dark": "#333333",
    "light": "#f0f0f0",
}

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 10

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def add_title_footer(fig, title):
    fig.suptitle(title, fontsize=18, fontweight="bold", color=COLORS["dark"], y=0.97)
    fig.text(
        0.5,
        0.015,
        f"Yellow Phoenix — CGT Master Build Plan — {DATE_STR}",
        ha="center",
        fontsize=8,
        color="gray",
    )


def draw_box(ax, x, y, w, h, text, color, text_color="white", fontsize=9, alpha=0.95):
    box = mpatches.FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.03,rounding_size=0.15",
        facecolor=color,
        edgecolor="black",
        linewidth=1.2,
        alpha=alpha,
    )
    ax.add_patch(box)
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=text_color,
        fontweight="bold",
        wrap=True,
    )
    return box


def draw_arrow(ax, x1, y1, x2, y2, color="black", lw=1.5):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", color=color, lw=lw),
    )


def blank_axis(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


# -----------------------------------------------------------------------------
# Pages
# -----------------------------------------------------------------------------
def page_title(pdf):
    fig = plt.figure(figsize=(8.5, 11))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.5,
        0.70,
        "YELLOW PHOENIX",
        ha="center",
        va="center",
        fontsize=36,
        fontweight="bold",
        color=COLORS["dark"],
    )
    ax.text(
        0.5,
        0.62,
        "CGT Master Build Plan",
        ha="center",
        va="center",
        fontsize=24,
        color=COLORS["blue"],
    )
    ax.text(
        0.5,
        0.55,
        "Autonomous Theorem → Operator Translation Engine",
        ha="center",
        va="center",
        fontsize=14,
        color=COLORS["gray"],
    )
    # Decorative line
    ax.plot([0.2, 0.8], [0.48, 0.48], color=COLORS["orange"], lw=3)
    ax.text(
        0.5,
        0.40,
        "Accuracy Over Speed  ·  Metric Embedding Rigor  ·  Safe Autonomous Research",
        ha="center",
        va="center",
        fontsize=11,
        color=COLORS["dark"],
    )
    ax.text(
        0.5,
        0.12,
        f"Generated: {DATE_STR}",
        ha="center",
        va="center",
        fontsize=10,
        color="gray",
    )
    add_title_footer(fig, "")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def page_executive_summary(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1], hspace=0.35, wspace=0.35)

    # Top-left: bullets
    ax1 = fig.add_subplot(gs[0, 0])
    blank_axis(ax1)
    ax1.text(
        0.05,
        0.95,
        "Executive Summary",
        fontsize=16,
        fontweight="bold",
        va="top",
        color=COLORS["dark"],
    )
    bullets = [
        "CGT turns mathematics into candidate retrieval operators.",
        "Current live path: 94% R@1, ~1.1 µs hash lookup, 6.8–8.9 ms cold query.",
        "Biggest bottleneck: ONNX MiniLM encoding (~3.5 ms).",
        "CGT goal: raise hash-path confidence so MiniLM rerank is skipped more often.",
        "Core rule: accuracy > speed; no operator ships without human approval.",
        "Validation uses embedding oracle + FAISS + adversarial tests.",
    ]
    y = 0.78
    for b in bullets:
        ax1.text(0.05, y, f"• {b}", fontsize=11, va="top", wrap=True)
        y -= 0.13

    # Top-right: priority weights
    ax2 = fig.add_subplot(gs[0, 1])
    categories = ["Accuracy / R@1", "Latency", "Robustness", "Memory", "Build Time"]
    weights = [50, 25, 15, 7, 3]
    bars = ax2.barh(categories, weights, color=[COLORS["green"], COLORS["blue"], COLORS["purple"], COLORS["orange"], COLORS["gray"]])
    ax2.set_xlim(0, 60)
    ax2.set_xlabel("Priority Weight (%)")
    ax2.set_title("Design Priority Weighting")
    for bar, w in zip(bars, weights):
        ax2.text(w + 1, bar.get_y() + bar.get_height() / 2, f"{w}%", va="center", fontweight="bold")
    ax2.invert_yaxis()

    # Bottom: key stats as big numbers
    ax3 = fig.add_subplot(gs[1, :])
    blank_axis(ax3)
    stats = [
        ("Current R@1", "94%", COLORS["green"]),
        ("Cold Query", "6.8–8.9 ms", COLORS["blue"]),
        ("Hash Lookup", "~1.1 µs", COLORS["orange"]),
        ("ONNX Encode", "~3.5 ms", COLORS["red"]),
        ("Target R@1", "≥96%", COLORS["purple"]),
        ("Activation Threshold", "5 wins", COLORS["brown"]),
    ]
    n = len(stats)
    x_positions = np.linspace(0.1, 0.9, n)
    for x, (label, value, color) in zip(x_positions, stats):
        # Circle
        circle = plt.Circle((x, 0.55), 0.08, color=color, alpha=0.15, transform=ax3.transData)
        ax3.add_patch(circle)
        ax3.text(x, 0.55, value, ha="center", va="center", fontsize=16, fontweight="bold", color=color)
        ax3.text(x, 0.32, label, ha="center", va="top", fontsize=10, color=COLORS["dark"])

    add_title_footer(fig, "Executive Summary")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def page_pipeline(pdf):
    fig = plt.figure(figsize=(11, 6))
    ax = fig.add_axes([0.02, 0.12, 0.96, 0.78])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")

    steps = [
        ("1. Decompose", "Objects, operators,\ninvariants, identities", COLORS["blue"]),
        ("2. Map Space", "ℝⁿ → {0,1}⁵¹²\nmanifold → mesh", COLORS["orange"]),
        ("3. Replace Operators", "dot → popcount(AND)\ngradient → Hamming diff", COLORS["green"]),
        ("4. Discretize Invariants", "orthogonality → no shared bits\nsymmetry → low bit variance", COLORS["purple"]),
        ("5. Validate", "embedding oracle\nFAISS + adversarial", COLORS["red"]),
    ]
    x_positions = np.linspace(1, 9, len(steps))
    for i, (title, body, color) in enumerate(steps):
        x = x_positions[i]
        draw_box(ax, x, 1.8, 1.4, 1.0, title, color, fontsize=10)
        ax.text(x, 0.9, body, ha="center", va="top", fontsize=8, color=COLORS["dark"])
        if i < len(steps) - 1:
            draw_arrow(ax, x + 0.7, 1.8, x_positions[i + 1] - 0.7, 1.8)
    # Feedback loop
    ax.annotate(
        "",
        xy=(1, 1.25),
        xytext=(9, 1.25),
        arrowprops=dict(arrowstyle="->", color=COLORS["gray"], lw=1.5, connectionstyle="arc3,rad=-0.2"),
    )
    ax.text(5, 0.45, "Failed operators feed back into decomposition", ha="center", fontsize=9, color=COLORS["gray"])

    add_title_footer(fig, "CGT 5-Step Translation Pipeline")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def page_daemon(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes([0.03, 0.08, 0.94, 0.85])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Components
    layout = {
        "Theorem Corpus": (1.5, 8.5, COLORS["blue"]),
        "Generator\n(event-driven)": (3.5, 8.5, COLORS["orange"]),
        "Decomposer": (5.5, 8.5, COLORS["blue"]),
        "Primitive Library": (7.8, 8.5, COLORS["purple"]),
        "Operator\nGenerator": (3.5, 6.5, COLORS["green"]),
        "Rust Compiler\n(dormant feature)": (6.2, 6.5, COLORS["brown"]),
        "Validator": (1.8, 4.5, COLORS["red"]),
        "FAISS Oracle": (4.5, 4.5, COLORS["red"]),
        "Adversarial\nTester": (7.2, 4.5, COLORS["red"]),
        "Leaderboard": (2.5, 2.5, COLORS["purple"]),
        "Ensemble\nVoter": (5.2, 2.5, COLORS["green"]),
        "Autopoiesis\nMonitor": (8.0, 2.5, COLORS["orange"]),
        "Live Cascade": (5.2, 0.7, COLORS["blue"]),
    }
    for name, (x, y, color) in layout.items():
        draw_box(ax, x, y, 1.6, 0.8, name, color, fontsize=8)

    # Arrows
    arrows = [
        ((1.5, 8.1), (2.7, 8.5)),
        ((3.5, 8.1), (3.5, 6.9)),
        ((4.3, 8.5), (4.7, 8.5)),
        ((6.3, 8.5), (7.0, 8.5)),
        ((4.3, 6.5), (5.4, 6.5)),
        ((5.5, 6.1), (2.5, 4.9)),
        ((6.2, 6.1), (4.5, 4.9)),
        ((7.0, 6.5), (7.2, 4.9)),
        ((1.8, 4.1), (2.5, 2.9)),
        ((4.5, 4.1), (5.2, 2.9)),
        ((7.2, 4.1), (7.3, 2.9)),
        ((3.3, 2.5), (4.4, 2.5)),
        ((6.0, 2.5), (7.2, 2.5)),
        ((5.2, 2.1), (5.2, 1.1)),
    ]
    for (x1, y1), (x2, y2) in arrows:
        draw_arrow(ax, x1, y1, x2, y2, color=COLORS["gray"])

    # Timing labels
    ax.text(3.5, 7.65, "every 5 min or event", ha="center", fontsize=7, color=COLORS["gray"])
    ax.text(2.5, 3.45, "ranked by field", ha="center", fontsize=7, color=COLORS["gray"])
    ax.text(5.2, 1.45, "human-gated activation", ha="center", fontsize=7, color=COLORS["gray"])

    add_title_footer(fig, "Autonomous CGT Daemon Architecture")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def page_problems_fixes(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.2, 1], hspace=0.3)

    ax1 = fig.add_subplot(gs[0])
    problems = [
        "Analogies treated as implementations",
        "No safety isolation",
        "Weak / hand-wavy validation",
        "False 'isomorphism' claims",
        "No feedback loop or ranking",
    ]
    fixes = [
        "Validated primitive library",
        "Dormant feature flags + canary",
        "Distortion bounds + FAISS oracle",
        "Metric embedding / bi-Lipschitz framing",
        "Leaderboard + auto-rank + wins",
    ]
    reduction = [90, 85, 80, 95, 75]  # illustrative risk reduction %
    y_pos = np.arange(len(problems))
    bars = ax1.barh(y_pos, reduction, color=[COLORS["red"], COLORS["orange"], COLORS["purple"], COLORS["brown"], COLORS["gray"]])
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"{p}\n→ {f}" for p, f in zip(problems, fixes)], fontsize=9)
    ax1.set_xlabel("Estimated Risk Reduction (%)")
    ax1.set_title("Earlier CGT Problems → Proposed Fixes")
    ax1.set_xlim(0, 100)
    for bar, r in zip(bars, reduction):
        ax1.text(r + 1, bar.get_y() + bar.get_height() / 2, f"{r}%", va="center", fontweight="bold")
    ax1.invert_yaxis()

    ax2 = fig.add_subplot(gs[1])
    blank_axis(ax2)
    ax2.text(0.05, 0.95, "Key Correction: From 'Isomorphism' to 'Approximate Metric Embedding'", fontsize=13, fontweight="bold", va="top")
    explanation = (
        "ITQ is not a true isomorphism because it is lossy. The honest claim is that the Hamming space "
        "approximates the cosine space with bounded distortion. CGT must measure and report that distortion "
        "for every operator. This protects the accuracy-first priority and makes the work publishable."
    )
    ax2.text(0.05, 0.78, explanation, fontsize=10, va="top", wrap=True)
    ax2.text(
        0.05,
        0.45,
        "Required validation metrics per operator:\n"
        "  • R@1 vs current cascade\n"
        "  • Pearson / Spearman correlation with embedding oracle\n"
        "  • Lipschitz-style distortion bound\n"
        "  • Latency and memory cost\n"
        "  • Adversarial robustness (paraphrase, bit-flip, typo)",
        fontsize=10,
        va="top",
        family="monospace",
    )

    add_title_footer(fig, "Diagnosis of Earlier CGT")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def page_geometric_parts(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes([0.03, 0.08, 0.94, 0.85])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Central engine
    draw_box(ax, 5, 5, 2.0, 1.0, "CGT Engine", COLORS["dark"], fontsize=12)

    # Surrounding components
    parts = [
        ("hybrid_mesh.rs\nDiscrete manifold", 1.5, 8.0, COLORS["blue"]),
        ("hologram.rs\nWave propagation", 5.0, 8.5, COLORS["green"]),
        ("flow_simd.rs\nSandbox", 8.5, 8.0, COLORS["orange"]),
        ("tensor_spectral.rs\nSpectral / RG", 1.5, 5.0, COLORS["purple"]),
        ("geometric_autopoiesis.rs\nSafety monitor", 8.5, 5.0, COLORS["red"]),
        ("cheat_sheet_cascade.rs\nRule template", 1.5, 2.0, COLORS["brown"]),
        ("unified_all.rs\nValidation oracle", 5.0, 1.5, COLORS["cyan"]),
        ("yp_engine.py\nLive cascade", 8.5, 2.0, COLORS["pink"]),
    ]
    for name, x, y, color in parts:
        draw_box(ax, x, y, 1.7, 0.8, name, color, fontsize=8)
        draw_arrow(ax, x, y + 0.4, 5 - 0.3 * (x - 5) / 3.5, 5 + 0.5, color=COLORS["gray"])

    # Labels
    ax.text(5, 9.7, "Yellow's geometric parts become CGT's arena", ha="center", fontsize=12, fontweight="bold", color=COLORS["dark"])
    ax.text(5, 0.25, "Each component provides a concrete instantiation of a translated theorem.\n"
                     "CGT proposes operators; Yellow validates and deploys them.",
            ha="center", fontsize=9, color=COLORS["gray"])

    add_title_footer(fig, "How CGT Uses Yellow's Geometric Parts")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def page_taxonomy(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.3])

    # Pie chart
    ax1 = fig.add_subplot(gs[0])
    labels = ["Filter", "Reranker", "Expander", "Encoder", "Monitor"]
    sizes = [35, 30, 15, 10, 10]
    colors = [COLORS["blue"], COLORS["green"], COLORS["orange"], COLORS["purple"], COLORS["red"]]
    wedges, texts, autotexts = ax1.pie(sizes, labels=labels, autopct="%1.0f%%", colors=colors, startangle=90)
    for t in texts:
        t.set_fontsize(10)
    for a in autotexts:
        a.set_color("white")
        a.set_fontweight("bold")
    ax1.set_title("Proposed Operator Taxonomy")

    # Composition rules
    ax2 = fig.add_subplot(gs[1])
    blank_axis(ax2)
    ax2.text(0.05, 0.95, "Composition Grammar", fontsize=14, fontweight="bold", va="top")
    rules = [
        ("Valid chains", "Filter → Reranker\nEncoder → Filter\nExpander → Filter → Reranker"),
        ("Invalid chains", "Reranker → Filter\nTwo Expanders back-to-back\nMonitor as final stage"),
        ("Goal", "Every generated cascade must parse through the grammar before compilation."),
    ]
    y = 0.78
    for title, body in rules:
        ax2.text(0.05, y, f"• {title}:", fontsize=11, fontweight="bold", va="top")
        y -= 0.06
        ax2.text(0.08, y, body, fontsize=10, va="top", family="monospace")
        y -= 0.20

    # Example valid pipeline
    ax2.text(0.05, 0.30, "Example valid CGT pipeline:", fontsize=11, fontweight="bold", va="top")
    ax2.text(
        0.08,
        0.18,
        "Encoder → Fisher-weighted Filter → Hopfield Expander\n"
        "→ Holographic Reranker → MiniLM Monitor",
        fontsize=10,
        va="top",
        family="monospace",
        color=COLORS["dark"],
    )

    add_title_footer(fig, "Operator Taxonomy & Composition Rules")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def page_validation_funnel(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes([0.08, 0.12, 0.88, 0.80])

    stages = [
        "Theorem Proposals",
        "Compile (dormant)",
        "Unit Tests Pass",
        "Improve Baseline",
        "Adversarial Robust",
        "Human Approved",
        "Auto-Activated",
    ]
    counts = [100, 70, 45, 20, 8, 3, 1]
    percentages = [100, 70, 45, 20, 8, 3, 1]
    colors = plt.cm.RdYlGn_r(np.linspace(0.15, 0.85, len(stages)))

    y_pos = np.arange(len(stages))
    bars = ax.barh(y_pos, counts, color=colors, edgecolor="black")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(stages)
    ax.invert_yaxis()
    ax.set_xlabel("Proposals Remaining (%)")
    ax.set_title("CGT Validation Funnel")
    ax.set_xlim(0, 110)

    for bar, c, p in zip(bars, counts, percentages):
        ax.text(c + 1, bar.get_y() + bar.get_height() / 2, f"{p}%", va="center", fontweight="bold")

    # Annotation
    ax.text(
        55,
        len(stages) - 0.5,
        "Only ~1% of proposals should reach live cascade.\nStrong filtering protects accuracy.",
        fontsize=10,
        ha="center",
        bbox=dict(boxstyle="round", facecolor=COLORS["light"], edgecolor=COLORS["gray"]),
    )

    add_title_footer(fig, "Validation Protocol")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def page_pairing_ensemble(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    gs = fig.add_gridspec(1, 2)

    # Pie chart
    ax1 = fig.add_subplot(gs[0])
    labels = ["Same-domain pairs", "Cross-domain pairs"]
    sizes = [60, 40]
    colors = [COLORS["blue"], COLORS["orange"]]
    wedges, texts, autotexts = ax1.pie(sizes, labels=labels, autopct="%1.0f%%", colors=colors, startangle=90)
    for a in autotexts:
        a.set_color("white")
        a.set_fontweight("bold")
    ax1.set_title("Theorem Pairing Strategy")

    # Ensemble voting
    ax2 = fig.add_subplot(gs[1])
    blank_axis(ax2)
    ax2.text(0.05, 0.95, "Per-Query Ensemble Voting", fontsize=14, fontweight="bold", va="top")
    ax2.text(
        0.05,
        0.80,
        "Instead of one global operator, the top-3 operators vote per query:\n\n"
        "  1. Dispatcher picks candidate operators by query type.\n"
        "  2. Each operator scores the candidate set.\n"
        "  3. Weighted vote produces final ranking.\n"
        "  4. If operators disagree sharply, fall back to MiniLM rerank.",
        fontsize=10,
        va="top",
    )
    ax2.text(
        0.05,
        0.40,
        "Weight sources:\n"
        "  • Historical win rate on similar queries\n"
        "  • Confidence score from the operator\n"
        "  • Latency budget remaining",
        fontsize=10,
        va="top",
        family="monospace",
    )

    add_title_footer(fig, "Pairing & Ensemble Strategy")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def page_safety_gating(pdf):
    fig = plt.figure(figsize=(11, 6))
    ax = fig.add_axes([0.03, 0.12, 0.94, 0.80])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.axis("off")

    stages = [
        ("Auto-Rank", "Add to leaderboard", COLORS["blue"]),
        ("Shadow Mode", "1% traffic, no user impact", COLORS["green"]),
        ("Human Approve", "Required for live path", COLORS["orange"]),
        ("Canary", "10% traffic, watch R@1", COLORS["purple"]),
        ("Full Activation", "100% traffic", COLORS["red"]),
    ]
    x_positions = np.linspace(1, 11, len(stages))
    for i, (title, body, color) in enumerate(stages):
        x = x_positions[i]
        draw_box(ax, x, 2.5, 1.6, 0.8, title, color, fontsize=10)
        ax.text(x, 1.6, body, ha="center", va="top", fontsize=8, color=COLORS["dark"])
        if i < len(stages) - 1:
            draw_arrow(ax, x + 0.8, 2.5, x_positions[i + 1] - 0.8, 2.5)

    # Rollback arrow
    ax.annotate(
        "",
        xy=(1, 1.0),
        xytext=(11, 1.0),
        arrowprops=dict(arrowstyle="->", color=COLORS["red"], lw=2, connectionstyle="arc3,rad=-0.25"),
    )
    ax.text(6, 0.35, "Auto-rollback if violation rate > 0.5% or R@1 drops", ha="center", fontsize=9, color=COLORS["red"], fontweight="bold")

    add_title_footer(fig, "Safety Gating & Activation")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def page_improvements_matrix(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes([0.08, 0.12, 0.88, 0.78])

    improvements = [
        ("Query-Type Router", 2.5, 9.0, COLORS["blue"]),
        ("FAISS Differential Oracle", 3.0, 8.5, COLORS["green"]),
        ("Adversarial Validation", 4.0, 8.0, COLORS["red"]),
        ("Human-Gated Activation", 2.0, 7.5, COLORS["orange"]),
        ("Contextual Bandit", 6.0, 7.0, COLORS["purple"]),
        ("Failure Memory", 3.5, 6.0, COLORS["brown"]),
        ("Hardware Cost Model", 5.0, 6.5, COLORS["pink"]),
        ("Cross-Corpus Validation", 4.5, 5.5, COLORS["cyan"]),
        ("Operator Distillation", 5.5, 5.0, COLORS["gray"]),
        ("Causal Canary A/B", 6.5, 4.5, COLORS["yellow"]),
    ]
    names, xs, ys, colors = zip(*improvements)
    scatter = ax.scatter(xs, ys, s=300, c=colors, edgecolors="black", zorder=3)
    for name, x, y in zip(names, xs, ys):
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(8, 5), fontsize=8, ha="left")

    ax.set_xlabel("Implementation Difficulty →")
    ax.set_ylabel("Expected Impact →")
    ax.set_title("Improvement Priority Matrix")
    ax.set_xlim(1, 8)
    ax.set_ylim(3.5, 9.8)
    ax.grid(True, linestyle="--", alpha=0.5)

    # Quadrant labels
    ax.text(2.0, 9.3, "Quick Wins", fontsize=10, color=COLORS["green"], fontweight="bold")
    ax.text(6.5, 9.3, "Strategic", fontsize=10, color=COLORS["purple"], fontweight="bold")
    ax.text(2.0, 4.0, "Low Priority", fontsize=10, color=COLORS["gray"], fontweight="bold")
    ax.text(6.5, 4.0, "Hard but High Value", fontsize=10, color=COLORS["red"], fontweight="bold")

    add_title_footer(fig, "Top Improvements")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def page_pilot(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes([0.03, 0.08, 0.94, 0.86])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")

    pilots = [
        (
            "Fisher Information Geometry",
            "Weighted Hamming Metric",
            "Filter / Reranker",
            "tensor_spectral.rs",
            "R@1 gain on technical queries",
            COLORS["blue"],
        ),
        (
            "Hopfield Network",
            "Associative Hash Memory",
            "Expander / Denoiser",
            "hybrid_mesh.rs",
            "Robustness to noisy/short queries",
            COLORS["green"],
        ),
        (
            "Lyapunov Exponent",
            "Encoder Stability Monitor",
            "Monitor",
            "geometric_autopoiesis.rs",
            "Violation rate < 0.5%",
            COLORS["red"],
        ),
    ]
    y_positions = [6.5, 4.0, 1.5]
    for i, (theorem, operator, op_type, component, metric, color) in enumerate(pilots):
        y = y_positions[i]
        draw_box(ax, 2.2, y, 3.0, 1.2, theorem, color, fontsize=10)
        draw_arrow(ax, 3.7, y, 5.5, y)
        draw_box(ax, 7.0, y, 3.6, 1.2, f"{operator}\n({op_type})", COLORS["dark"], fontsize=9)
        ax.text(1.2, y + 0.7, f"Pilot {i+1}", fontsize=12, fontweight="bold", color=color, ha="center")
        ax.text(7.0, y - 0.85, f"Target: {metric}", ha="center", fontsize=9, color=COLORS["dark"], fontweight="bold")
        ax.text(7.0, y - 1.15, f"Home: {component}", ha="center", fontsize=8, color=COLORS["gray"])

    ax.text(6, 7.6, "Phase 1: Three-Theorem Manual Pilot", ha="center", fontsize=14, fontweight="bold", color=COLORS["dark"])
    ax.text(6, 0.3, "Purpose: define the operator interface, validation protocol, and distortion metrics before automation.",
            ha="center", fontsize=9, color=COLORS["gray"])

    add_title_footer(fig, "Recommended 3-Theorem Pilot")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def page_roadmap(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes([0.08, 0.12, 0.88, 0.80])

    phases = [
        ("Phase 0: Safety Harness", "Weeks 1–2", 0, 2, COLORS["red"]),
        ("Phase 1: 3-Theorem Pilot", "Weeks 3–5", 2, 3, COLORS["blue"]),
        ("Phase 2: Automated Generator", "Weeks 6–10", 5, 5, COLORS["green"]),
        ("Phase 3: Autonomous Loop", "Weeks 11–16", 10, 6, COLORS["purple"]),
    ]
    y_pos = np.arange(len(phases))
    for i, (name, label, start, duration, color) in enumerate(phases):
        ax.barh(i, duration, left=start, color=color, edgecolor="black", height=0.5)
        ax.text(start + duration / 2, i, label, ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        ax.text(start - 0.2, i, name, ha="right", va="center", fontsize=10, color=COLORS["dark"])

    ax.set_yticks([])
    ax.set_xlabel("Week")
    ax.set_title("Implementation Roadmap")
    ax.set_xlim(-4, 18)
    ax.set_ylim(-0.8, len(phases) - 0.2)
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    milestones = [
        (2, "Cross-verification alarm live"),
        (5, "Fisher/Hopfield/Lyapunov validated"),
        (8, "First auto-generated operator"),
        (12, "Ensemble voter active"),
        (16, "Full autonomous loop"),
    ]
    for x, text in milestones:
        ax.axvline(x, color=COLORS["gray"], linestyle=":", alpha=0.7)
        ax.text(x, -0.6, text, rotation=45, ha="left", va="top", fontsize=8, color=COLORS["dark"])

    add_title_footer(fig, "Roadmap")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def page_risks(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.3, 1], hspace=0.3)

    ax1 = fig.add_subplot(gs[0])
    risks = [
        "Auto-shipping harms R@1",
        "Validation overfits to corpus",
        "Bad operators waste compute",
        "Theorem→operator translation wrong",
        "CoreML/encoder bottleneck persists",
    ]
    probabilities = [25, 40, 60, 50, 70]
    impacts = [9, 7, 4, 6, 8]
    risk_scores = [p * i / 100 for p, i in zip(probabilities, impacts)]
    colors = [COLORS["red"] if r > 4 else COLORS["orange"] if r > 2.5 else COLORS["green"] for r in risk_scores]
    bars = ax1.barh(risks, risk_scores, color=colors, edgecolor="black")
    ax1.set_xlabel("Risk Score = Probability(%) × Impact / 100")
    ax1.set_title("Top Risks & Mitigation Priority")
    ax1.set_xlim(0, 7)
    for bar, score in zip(bars, risk_scores):
        ax1.text(score + 0.1, bar.get_y() + bar.get_height() / 2, f"{score:.1f}", va="center", fontweight="bold")
    ax1.invert_yaxis()

    ax2 = fig.add_subplot(gs[1])
    blank_axis(ax2)
    ax2.text(0.05, 0.95, "Mitigations", fontsize=13, fontweight="bold", va="top")
    mitigations = [
        "Human approval gate before any live activation",
        "Cross-corpus + FAISS differential validation",
        "Failure memory to avoid repeated bad proposals",
        "Primitive library with validated, typed operators",
        "Keep encoder/CoreML work separate; CGT does not replace it",
    ]
    y = 0.78
    for m in mitigations:
        ax2.text(0.05, y, f"• {m}", fontsize=10, va="top")
        y -= 0.16

    add_title_footer(fig, "Risks & Mitigations")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def page_kpis(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes([0.10, 0.15, 0.85, 0.75])

    metrics = [
        "R@1",
        "Hash Skip Rate",
        "Cold Query Latency",
        "Operator Violation Rate",
        "Proposals / Week",
    ]
    current = [94, 70, 8.0, 0.0, 0]
    target = [96, 85, 5.0, 0.5, 50]
    # Normalize for display: invert latency so bigger is better for bar chart
    display_current = [94, 70, 100 / 8.0, 0.0, 0]
    display_target = [96, 85, 100 / 5.0, 0.5, 50]

    x = np.arange(len(metrics))
    width = 0.35
    bars1 = ax.bar(x - width / 2, display_current, width, label="Current / Baseline", color=COLORS["blue"])
    bars2 = ax.bar(x + width / 2, display_target, width, label="CGT Target", color=COLORS["green"])

    ax.set_ylabel("Normalized Value")
    ax.set_title("Success Metrics & KPIs")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    # Annotate actual values
    annotations = [
        ("94%", "96%"),
        ("70%", "85%"),
        ("8 ms", "5 ms"),
        ("0%", "<0.5%"),
        ("0", "50"),
    ]
    for i, (c, t) in enumerate(annotations):
        ax.text(i - width / 2, display_current[i] + 1, c, ha="center", fontsize=8, color=COLORS["blue"])
        ax.text(i + width / 2, display_target[i] + 1, t, ha="center", fontsize=8, color=COLORS["green"])

    add_title_footer(fig, "Success Metrics")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    OUT_DESKTOP.parent.mkdir(parents=True, exist_ok=True)
    OUT_PROJECT.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(str(OUT_DESKTOP)) as pdf:
        page_title(pdf)
        page_executive_summary(pdf)
        page_pipeline(pdf)
        page_daemon(pdf)
        page_problems_fixes(pdf)
        page_geometric_parts(pdf)
        page_taxonomy(pdf)
        page_validation_funnel(pdf)
        page_pairing_ensemble(pdf)
        page_safety_gating(pdf)
        page_improvements_matrix(pdf)
        page_pilot(pdf)
        page_roadmap(pdf)
        page_risks(pdf)
        page_kpis(pdf)

    # Copy to project docs
    import shutil
    shutil.copy(str(OUT_DESKTOP), str(OUT_PROJECT))

    size_kb = OUT_DESKTOP.stat().st_size / 1024
    print(f"PDF saved to: {OUT_DESKTOP} ({size_kb:.1f} KB)")
    print(f"Also copied to: {OUT_PROJECT}")


if __name__ == "__main__":
    main()
