#!/usr/bin/env python3
"""
CGT Flat Array Analyzer
Reads Rust source, extracts invariants, feeds to conjecture engine.
Run: python cgt_analyze.py
"""

import json
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent


def extract_invariants(src_path: Path) -> dict:
    """Parse flat_array.rs for structural invariants."""
    text = src_path.read_text()

    invariants = {
        "sequential_ids": "cell_id as usize" in text and "idx < self.data.len()" in text,
        "fixed_hash_len": "FLAT_HASH_LEN: usize = 32" in text,
        "checksum_verified": "verify_checksum" in text,
        "atomic_persist": "sync_all" in text and "rename" in text,
        "memory_quota": "can_fit" in text,
        "no_hashmap": "HashMap" not in text,
    }
    return invariants


def extract_metrics(baseline_path: Path) -> dict:
    """Read latest benchmark baseline."""
    if not baseline_path.exists():
        return {"error": "no baseline found"}
    return json.loads(baseline_path.read_text())


def generate_conjectures(invariants: dict, metrics: dict) -> list:
    """Generate candidate conjectures based on invariants and metrics."""
    conjectures = []

    if invariants.get("fixed_hash_len") and invariants.get("sequential_ids"):
        conjectures.append({
            "id": "cgt-flat-001",
            "title": "ID field elimination",
            "description": "Sequential IDs make the 8-byte ID field redundant. Store only hashes, infer ID from offset.",
            "expected_gain": "20% file size reduction, faster build",
            "risk": "Breaks non-sequential input compatibility",
            "validation": "from_hash_only_file() vs from_file() benchmark",
            "operator": "033",
            "status": "pending_approval"
        })

    if metrics.get("p50_us", 999) > 1.0:
        conjectures.append({
            "id": "cgt-flat-002",
            "title": "SIMD batch prefetch",
            "description": "Use _mm_prefetch on hash[i+4] while processing hash[i] in query_batch.",
            "expected_gain": "10-30% P99 improvement",
            "risk": "Platform-specific (x86 only), unsafe code",
            "validation": "perf stat -e cache-misses before/after",
            "operator": "033",
            "status": "pending_approval"
        })

    if metrics.get("memory_gb", 999) > 5.0:
        conjectures.append({
            "id": "cgt-flat-003",
            "title": "Zero-copy mmap query",
            "description": "Query directly from mmap without copying to Vec. Eliminates 6.4GB RAM.",
            "expected_gain": "100% memory reduction for read-only workloads",
            "risk": "Page fault latency, write incompatibility",
            "validation": "P50 < 2µs with mmap-only mode",
            "operator": "033",
            "status": "pending_approval"
        })

    return conjectures


def main():
    src = ROOT / "src" / "flat_array.rs"
    baseline = ROOT / "logs" / "cgt" / "flat_array_baseline.json"

    invariants = extract_invariants(src)
    metrics = extract_metrics(baseline)
    conjectures = generate_conjectures(invariants, metrics)

    output = {
        "timestamp": datetime.now().isoformat(),
        "component": "flat_array_v04",
        "invariants": invariants,
        "baseline": metrics,
        "conjectures": conjectures,
    }

    out_path = ROOT / "logs" / "cgt" / "flat_array_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2))

    print(f"CGT analysis written to {out_path}")
    print(f"  Invariants: {sum(invariants.values())}/{len(invariants)} verified")
    print(f"  Conjectures: {len(conjectures)} generated")
    for c in conjectures:
        print(f"    {c['id']}: {c['title']} [{c['status']}]")


if __name__ == "__main__":
    main()
