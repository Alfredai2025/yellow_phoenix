#!/usr/bin/env python3
"""
query_patterns.py — Analyze droplet text to tune cascade router

Discovers which query types are common and important, then tells the
cascade router to use higher-accuracy tiers for those patterns.
"""

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict

DROPLET_META = Path("/Users/mac/yellow_phoenix/data/droplets_metadata.jsonl")


class QueryPatternAnalyzer:
    """Analyzes droplet titles/abstracts to learn query type distribution."""

    DOMAINS = {
        "medical": ["patient", "clinical", "disease", "treatment", "drug", "hospital", "diagnosis"],
        "neural": ["neural", "deep learning", "network", "backpropagation", "gradient"],
        "nlp": ["language", "text", "sentence", "token", "bert", "transformer", "embedding"],
        "cv": ["image", "vision", "pixel", "cnn", "resnet", "object detection"],
        "math": ["theorem", "proof", "lemma", "convergence", "optimization", "matrix"],
        "systems": ["distributed", "parallel", "gpu", "latency", "throughput", "cache"],
    }

    def __init__(self):
        self.domain_counts = Counter()
        self.total = 0

    def classify_domain(self, text: str) -> str:
        """Classify text into domain."""
        text_lower = text.lower()
        scores = {}

        for domain, keywords in self.DOMAINS.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            scores[domain] = score

        if not scores or max(scores.values()) == 0:
            return "general"

        return max(scores, key=scores.get)

    def analyze(self, max_papers: int = 50000):
        """Analyze droplet distribution."""
        print("[QueryPatterns] Analyzing droplet query patterns...")

        if not DROPLET_META.exists():
            print(f"[QueryPatterns] Droplet metadata not found: {DROPLET_META}")
            return self._compute_priorities()

        with open(DROPLET_META) as f:
            for i, line in enumerate(f):
                if i >= max_papers:
                    break

                try:
                    data = json.loads(line.strip())
                    text = data.get("title", "") + " " + data.get("abstract", "")[:300]
                except Exception:
                    continue

                domain = self.classify_domain(text)
                self.domain_counts[domain] += 1
                self.total += 1

        print(f"[QueryPatterns] Analyzed {self.total} droplets")
        return self._compute_priorities()

    def _compute_priorities(self) -> Dict:
        """Compute cascade routing priorities from distribution."""
        priorities = {}

        if self.total == 0:
            return priorities

        for domain, count in self.domain_counts.most_common():
            freq = count / self.total

            if freq > 0.20:
                priority = "high"
                min_tier = 2
            elif freq > 0.10:
                priority = "medium"
                min_tier = 1
            else:
                priority = "low"
                min_tier = 1

            priorities[domain] = {
                "frequency": round(freq, 4),
                "priority": priority,
                "min_tier": min_tier,
            }

        return priorities

    def export_for_cascade(self, output_path: Path):
        """Export priorities for cascade router."""
        priorities = self.analyze()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(
                {
                    "source": "droplet_analysis",
                    "total_analyzed": self.total,
                    "domain_priorities": priorities,
                },
                f,
                indent=2,
            )

        print(f"[QueryPatterns] Exported cascade config to {output_path}")
        return priorities


# =============================================================================
# WIRING: Run once, then cascade router reads the output
# =============================================================================


def tune_cascade_router():
    """Call this once after droplets are loaded."""
    analyzer = QueryPatternAnalyzer()
    output = Path("/Users/mac/yellow_phoenix/data/cascade_priorities.json")
    return analyzer.export_for_cascade(output)


if __name__ == "__main__":
    tune_cascade_router()
