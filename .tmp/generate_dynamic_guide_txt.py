# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

#!/usr/bin/env python3
"""Generate a plain-text version of the dynamic architecture guide."""
import sys, html
from pathlib import Path
from collections import defaultdict
from datetime import datetime

YP_ROOT = Path.home() / "yellow_phoenix"
OUTPUT = Path.home() / "Desktop" / "Yellow_Phoenix_Dynamic_Architecture_Guide.txt"

sys.path.insert(0, str(YP_ROOT))
import generate_dynamic_guide as gdg


def main():
    print("Scanning codebase for text guide...")
    all_files = gdg.scan(YP_ROOT)

    file_infos = []
    for p in all_files:
        info = {"path": p, "doc": None, "classes": [], "funcs": [], "structs": []}
        if p.suffix == ".py":
            info["doc"], info["classes"], info["funcs"] = gdg.extract_python(p)
        elif p.suffix == ".rs":
            info["doc"], info["structs"], info["funcs"] = gdg.extract_rust(p)
        elif p.suffix == ".sh":
            info["doc"] = gdg.extract_shell(p)
        elif p.suffix == ".md":
            info["doc"] = gdg.extract_md(p)
        file_infos.append(info)

    clusters = defaultdict(list)
    for info in file_infos:
        clusters[gdg.cluster_key(info["path"])].append(info)

    stats = {
        "total": len(all_files),
        "py": sum(1 for i in file_infos if i["path"].suffix == ".py"),
        "rs": sum(1 for i in file_infos if i["path"].suffix == ".rs"),
        "sh": sum(1 for i in file_infos if i["path"].suffix == ".sh"),
        "md": sum(1 for i in file_infos if i["path"].suffix == ".md"),
        "clusters": len(clusters),
    }

    lines = []
    lines.append("=" * 70)
    lines.append("YELLOW PHOENIX — DYNAMIC ARCHITECTURE GUIDE")
    lines.append("=" * 70)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append(
        "This guide was generated dynamically by scanning the live codebase, clustering files "
        "by directory, and synthesizing descriptions from their actual docstrings, comments, "
        "and declared symbols. Any new module added to the project will appear here automatically."
    )
    lines.append("")
    lines.append(
        f"Scanned {stats['total']} files — {stats['py']} Python, {stats['rs']} Rust, "
        f"{stats['sh']} Shell, {stats['md']} Markdown — across {stats['clusters']} auto-discovered subsystems."
    )
    lines.append("")

    order = [
        "Core Python Engine", "Autonomic Core", "Autonomic Sensors", "Autonomic Actuators",
        "Cortex & Decision", "Immune System", "Replication & Evolution", "Geometric Algebra",
        "Geometric Core", "Index Structures", "FFI Boundary", "Math & Spectral", "Trinity",
        "Type System", "Rust Benchmarks", "Rust Tests", "Auto-Sharding", "SAH (Strip AI Harvest)",
        "Benchmark & Validation Scripts", "Utility Scripts", "Shell Scripts", "Design Documents",
        "Documentation", "Configuration"
    ]

    def sort_key(c):
        return order.index(c) if c in order else 1000

    lines.append("=" * 70)
    lines.append("PART I — AUTO-DISCOVERED SUBSYSTEMS")
    lines.append("=" * 70)
    lines.append("")

    for cluster in sorted(clusters.keys(), key=sort_key):
        infos = clusters[cluster]
        lines.append(cluster.upper())
        lines.append("-" * len(cluster))
        lines.append(gdg.synthesize(cluster, infos))
        lines.append("")
        lines.append("Files in this subsystem:")
        for info in sorted(infos, key=lambda x: str(x["path"])):
            p = info["path"]
            rel = str(p.relative_to(YP_ROOT))
            doc = (info.get("doc") or "").replace("\n", " ")[:90]
            syms = []
            if info.get("structs"):
                syms.append(f"structs: {', '.join(info['structs'][:3])}")
            if info.get("classes"):
                syms.append(f"classes: {', '.join(info['classes'][:3])}")
            if info.get("funcs"):
                syms.append(f"funcs: {', '.join(info['funcs'][:3])}")
            sym_str = " | ".join(syms) if syms else "—"
            lines.append(f"  • {rel}")
            if doc:
                lines.append(f"    Description: {doc}")
            lines.append(f"    Key symbols: {sym_str}")
        lines.append("")

    lines.append("=" * 70)
    lines.append("PART II — CROSS-CUTTING DATA FLOWS")
    lines.append("=" * 70)
    lines.append("")

    flows = [
        ("The Query Path",
         "When a user sends a POST request to /search on port 5001, flask_api.py receives it and calls yp_engine.py. "
         "The engine checks its result cache. On a miss, it tokenizes the query and routes it: short keyword queries go to the keyword index; exact titles hit the direct hash index via yp_bridge.py and the Rust FFI; semantic queries are encoded to 384-d embeddings via ONNX MiniLM, projected through ITQ to 512-bit hashes, and searched in BinaryHNSW. Candidates are re-ranked by exact cosine similarity. Results are returned as JSON in under ten milliseconds."),
        ("The Healing Path",
         "The autonomic agent wakes every few seconds and polls sensors. A finding (e.g., wal_bloat from DatabaseHealthSensor) is passed to the CrossCorrelationEngine, which checks for corroborating signals. The RuleBasedCortex decides on remediation. The Court validates the decision against policy and history. The SafetyGovernor approves or vetoes. The actuator executes (e.g., VACUUM). MetaReview grades the outcome, and the circuit breaker updates its failure counter."),
        ("The Memory Path",
         "Every incident is recorded in AutonomicMemory. HolographicMemory encodes the sensor state into a 64-byte SHA-512 hash and injects it into the Rust holographic cascade. Future similar states retrieve past incidents. The DynamicCausalEngine learns directed links between events (e.g., wal_bloat causes latency_spike within five minutes) and preemptively throttles before predicted failures."),
        ("The Evolution Path",
         "The Mutator generates proposals from fitness history. FrankenClaw AST-reviews for banned patterns. The Guardian escalates or approves. The Nursery copies the project, applies the patch, and runs smoke tests. The Promoter atomically swaps the tested copy into production with rollback capability. The Predictor anticipates needs from trend lines. Every mutation is hashed into the audit chain."),
        ("The Safety Path",
         "A kill switch file pauses all autonomic activity instantly. Circuit breakers disable failing sensors. Checksums protect soak state from disk corruption. The audit chain records every decision with a cryptographic hash. Thermal monitoring slows the soak when the Mac overheats. These hard limits allow autonomous action without loss of control."),
        ("The Geometric Brain",
         "The core innovation is geometric hashing. Paper semantics are compressed into 512-bit ITQ binary hashes. These live in a BinaryHNSW graph for logarithmic-time nearest-neighbor search. Exact lookups use the beacon index. A holographic cascade captures deeper resonances. Implemented in Rust, this serves millions of papers with sub-millisecond latency and modest memory."),
    ]

    for title, para in flows:
        lines.append(title.upper())
        lines.append("-" * len(title))
        lines.append(para)
        lines.append("")

    lines.append("=" * 70)
    lines.append("APPENDIX — EXCLUDED FILES")
    lines.append("=" * 70)
    lines.append("")
    lines.append(
        "The scan intentionally excluded binaries, caches, logs, virtual environments, and build artifacts. "
        "Skipped directories include target/, __pycache__/, .git/, .venv/, venv/, data/, arxiv-public-datasets/, "
        "archive/, node_modules/, target_no_std/, and target_std/. Skipped file types include model weights, "
        "ONNX exports, .npy embeddings, .safetensors shards, logs, databases, lock files, and image assets. "
        "These contain no source logic; they are outputs, parameters, or runtime data."
    )
    lines.append("")

    OUTPUT.write_text(html.unescape("\n".join(lines)), encoding="utf-8")
    print(f"Text guide saved: {OUTPUT}")
    print(f"Size: {OUTPUT.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
