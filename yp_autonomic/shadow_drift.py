#!/usr/bin/env python3
"""
shadow_drift.py — Shadow Query Drift Detection

Uses droplet titles/abstracts as 'shadow queries' against the live index.
Since droplets are NOT in the index, any high R@1 means the index genuinely
understands the concept. If drift drops over time, the index is degrading.

Run every 1000 ticks in the soak loop.
"""

import json
import random
import statistics
from pathlib import Path
from typing import List, Dict, Any

# Path to droplet metadata (titles + abstracts, NOT embeddings)
DROPLET_META = Path("/Users/mac/yellow_phoenix/data/droplets_metadata.jsonl")


def _search_bridge(bridge, query: str, top_k: int = 5) -> List[Dict]:
    """
    Normalize across search APIs:
      • YPEngine/UnisonEngine: bridge.search(query, top_k=5)
      • RustBridge: bridge.encode_text(query) + bridge.find(hash, top_k, query)
    Returns a list of {"score": float, ...} dicts.
    """
    # 1. Object-style search (returns (score, payload) tuples or a (list, state) pair)
    if hasattr(bridge, "search"):
        try:
            raw = bridge.search(query, top_k=top_k)
        except Exception:
            raw = None
        if raw is not None:
            # UnisonEngine returns (results, state_label); keep the results list
            if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], list):
                raw = raw[0]
            results: List[Dict] = []
            for r in raw or []:
                if isinstance(r, dict):
                    results.append(r)
                elif isinstance(r, (list, tuple)) and len(r) >= 2:
                    if isinstance(r[0], float):
                        results.append({"score": float(r[0]), "payload": r[1]})
                    else:
                        results.append({"score": float(r[1]), "payload": r[0]})
            return results

    # 2. RustBridge raw-FFI path
    if hasattr(bridge, "encode_text") and hasattr(bridge, "find"):
        try:
            qhash = bridge.encode_text(query)
            if not qhash or len(qhash) != 64:
                return []
            found = bridge.find(qhash, top_k, query)
            raw_results = found.get("results", []) if isinstance(found, dict) else (found or [])
            results: List[Dict] = []
            for r in raw_results:
                if isinstance(r, dict):
                    results.append(r)
                elif isinstance(r, (list, tuple)) and len(r) >= 2:
                    if isinstance(r[0], float):
                        results.append({"score": float(r[0]), "payload": r[1]})
                    else:
                        results.append({"score": float(r[1]), "payload": r[0]})
            return results
        except Exception:
            pass

    return []


def _result_score(result: Dict) -> float:
    """Extract score from a normalized result dict."""
    return float(result.get("score", 0.0))


class ShadowDriftDetector:
    """
    Queries the live index with droplet text. Tracks score distribution.
    A drop in mean top-1 score indicates index degradation.
    """

    def __init__(self, bridge, sample_size: int = 100):
        self.bridge = bridge
        self.sample_size = sample_size
        self.droplet_queries = self._load_droplet_queries()
        self.history: List[Dict] = []

    def _load_droplet_queries(self) -> List[str]:
        """Load droplet titles/abstracts as query strings."""
        queries = []
        if not DROPLET_META.exists():
            print(f"[WARN] Droplet metadata not found: {DROPLET_META}")
            return queries

        with open(DROPLET_META) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if not isinstance(data, dict):
                    continue

                query = data.get("title", "")
                abstract = data.get("abstract", "")[:200]
                if abstract:
                    query += " " + abstract
                if query.strip():
                    queries.append(query.strip())

        print(f"[ShadowDrift] Loaded {len(queries)} droplet queries")
        return queries

    def check(self, tick: int) -> Dict:
        """Run shadow queries against live index. Returns drift metrics."""
        if not self.droplet_queries:
            return {"status": "no_droplets"}

        sample = random.sample(
            self.droplet_queries,
            min(self.sample_size, len(self.droplet_queries)),
        )

        top1_scores = []
        top5_scores = []

        for query in sample:
            results = _search_bridge(self.bridge, query, top_k=5)

            if results:
                top1_scores.append(_result_score(results[0]))
                top5_scores.append(
                    statistics.mean(_result_score(r) for r in results[:5])
                )
            else:
                top1_scores.append(0.0)
                top5_scores.append(0.0)

        metrics = {
            "tick": tick,
            "sample_size": len(sample),
            "top1_mean": round(statistics.mean(top1_scores), 4),
            "top1_median": round(statistics.median(top1_scores), 4),
            "top1_p10": round(
                sorted(top1_scores)[int(len(top1_scores) * 0.1)] if top1_scores else 0.0,
                4,
            ),
            "top5_mean": round(statistics.mean(top5_scores), 4),
            "top1_std": round(
                statistics.stdev(top1_scores) if len(top1_scores) > 1 else 0, 4
            ),
        }

        self.history.append(metrics)

        if len(self.history) >= 2:
            prev = self.history[-2]
            drift = {
                "top1_delta": round(metrics["top1_mean"] - prev["top1_mean"], 4),
                "degraded": metrics["top1_mean"] < prev["top1_mean"] * 0.95,
            }
            metrics["drift"] = drift

            if drift["degraded"]:
                print(
                    f"[ShadowDrift] 🚨 DEGRADATION at tick {tick}: "
                    f"top1_mean dropped {drift['top1_delta']:.4f}"
                )

        if len(self.history) > 100:
            self.history.pop(0)

        return metrics

    def get_trend(self, window: int = 10) -> Dict:
        """Get trend over last N checks."""
        if len(self.history) < window:
            return {"status": "insufficient_history"}

        recent = self.history[-window:]
        top1_means = [h["top1_mean"] for h in recent]

        n = len(top1_means)
        x = list(range(n))
        mean_x = sum(x) / n
        mean_y = sum(top1_means) / n

        numerator = sum((x[i] - mean_x) * (top1_means[i] - mean_y) for i in range(n))
        denominator = sum((x[i] - mean_x) ** 2 for i in range(n))
        slope = numerator / denominator if denominator != 0 else 0

        return {
            "window": window,
            "slope": round(slope, 6),
            "latest_mean": round(top1_means[-1], 4),
            "trend": (
                "degrading"
                if slope < -0.001
                else "stable"
                if abs(slope) < 0.001
                else "improving"
            ),
        }


# =============================================================================
# WIRING: Add to soak loop or constitutional tick
# =============================================================================


def wire_shadow_drift(bridge, sample_size: int = 100):
    """Call this once at YP startup."""
    return ShadowDriftDetector(bridge, sample_size=sample_size)


def run_shadow_check(detector: ShadowDriftDetector, tick: int) -> Dict:
    """Call this every 1000 ticks."""
    if tick % 1000 == 0:
        return detector.check(tick)
    return {"status": "skipped"}
