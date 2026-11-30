#!/usr/bin/env python3
"""
adversarial_stress.py — Constitutional hardening via droplet perturbation

Takes droplet text, perturbs it (typos, synonyms, omissions), and queries
the live index. If the index breaks, a scar is encoded into QRY.

Run every 5000 ticks during soak.
"""

import json
import random
import string
from pathlib import Path
from typing import List, Dict, Any

DROPLET_META = Path("/Users/mac/yellow_phoenix/data/droplets_metadata.jsonl")


def _search_bridge(bridge, query: str, top_k: int = 1) -> List[Dict]:
    """
    Normalize across search APIs:
      • YPEngine/UnisonEngine: bridge.search(query, top_k=k)
      • RustBridge: bridge.encode_text(query) + bridge.find(hash, top_k, query)
    Returns a list of {"score": float, ...} dicts.
    """
    if hasattr(bridge, "search"):
        try:
            raw = bridge.search(query, top_k=top_k)
        except Exception:
            raw = None
        if raw is not None:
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


class AdversarialStressTest:
    """Perturbs droplet queries to test index robustness."""

    PERTURBATIONS = [
        "typo",
        "omit",
        "case",
        "space",
    ]

    def __init__(self, bridge, sample_size: int = 20):
        self.bridge = bridge
        self.sample_size = sample_size
        self.droplets = self._load_droplets()

    def _load_droplets(self) -> List[str]:
        """Load droplet titles as query strings."""
        queries = []
        if not DROPLET_META.exists():
            return queries

        with open(DROPLET_META) as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    title = data.get("title", "")
                    if title:
                        queries.append(title)
                except Exception:
                    continue

        return queries

    def _perturb(self, text: str, method: str) -> str:
        """Apply one perturbation."""
        words = text.split()
        if not words:
            return text

        if method == "typo" and len(text) > 5:
            idx = random.randint(0, len(text) - 2)
            chars = list(text)
            chars[idx] = random.choice(string.ascii_lowercase)
            return "".join(chars)

        elif method == "omit" and len(words) > 3:
            omit_idx = random.randint(0, len(words) - 1)
            return " ".join(words[:omit_idx] + words[omit_idx + 1 :])

        elif method == "case":
            return "".join(
                c.upper() if random.random() > 0.5 else c.lower() for c in text
            )

        elif method == "space":
            space_count = text.count(" ")
            if space_count > 0:
                return text.replace(" ", "", random.randint(1, min(3, space_count)))

        return text

    def run(self, tick: int) -> Dict:
        """Run adversarial stress test. Call every 5000 ticks."""
        if not self.droplets:
            return {"status": "no_droplets"}

        sample = random.sample(
            self.droplets,
            min(self.sample_size, len(self.droplets)),
        )

        clean_scores = []
        perturbed_scores = []
        failures = 0

        for query in sample:
            clean_results = _search_bridge(self.bridge, query, top_k=1)

            clean_score = _result_score(clean_results[0]) if clean_results else 0.0
            clean_scores.append(clean_score)

            method = random.choice(self.PERTURBATIONS)
            perturbed = self._perturb(query, method)

            pert_results = _search_bridge(self.bridge, perturbed, top_k=1)

            pert_score = _result_score(pert_results[0]) if pert_results else 0.0
            perturbed_scores.append(pert_score)

            if clean_score > 0.1 and pert_score < clean_score * 0.5:
                failures += 1

        avg_clean = sum(clean_scores) / len(clean_scores) if clean_scores else 0
        avg_pert = sum(perturbed_scores) / len(perturbed_scores) if perturbed_scores else 0
        robustness = avg_pert / avg_clean if avg_clean > 0 else 0

        result = {
            "tick": tick,
            "sample_size": len(sample),
            "avg_clean_score": round(avg_clean, 4),
            "avg_perturbed_score": round(avg_pert, 4),
            "robustness_ratio": round(robustness, 4),
            "failures": failures,
            "failure_rate": round(failures / len(sample), 4) if sample else 0,
            "scar_triggered": failures > len(sample) * 0.3,
        }

        if result["scar_triggered"]:
            print(
                f"[AdversarialStress] 🚨 Robustness scar triggered at tick {tick}: "
                f"{failures}/{len(sample)} failures"
            )

        return result


# =============================================================================
# WIRING: Call every 5000 ticks in soak loop
# =============================================================================


def wire_adversarial_stress(bridge, sample_size: int = 20):
    """Call once at startup."""
    return AdversarialStressTest(bridge, sample_size=sample_size)


def run_adversarial_check(stress_test, tick: int) -> Dict:
    """Call every 5000 ticks."""
    if tick % 5000 == 0:
        return stress_test.run(tick)
    return {"status": "skipped"}
