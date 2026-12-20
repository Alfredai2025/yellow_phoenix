"""
🔭 Encoder Drift Sensor
Monitors ITQ hash quality and embedding drift via benchmark results.
"""
import os
import json
import time
import logging
import random
import math
from pathlib import Path
from typing import Dict, List, Any

from yp_autonomic.sensors import Sensor

logger = logging.getLogger("yp.autonomic.sensors.encoder_drift")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))


class EncoderDriftSensor(Sensor):
    name = "encoder_drift"
    interval_seconds = 600

    def __init__(self):
        self._bench_path = BASE_DIR / "logs" / "benchmark_latest.json"
        self._history_path = BASE_DIR / "logs" / "benchmark_history.jsonl"
        self._r1_threshold = 0.85
        self._latency_threshold_ms = 15.0
        self._null_score_emitted = False

    def _log_null_score_once(self, reason: str) -> None:
        """Log a null-score reason once per sense() run."""
        if not self._null_score_emitted:
            logger.warning("encoder_drift null score: %s", reason)
            self._null_score_emitted = True

    def _heldout_gap(self, vectors: List[Any], k: int = 5, n: int = 20) -> float:
        """Sample every Nth indexed vector, compute recall@k against the corpus excluding the held-out set."""
        if n < 2:
            return 0.0
        sample_size = min(n, len(vectors))
        if sample_size < 2:
            return 0.0
        # Select every Nth indexed to form the held-out set
        heldout_indices = list(range(0, len(vectors), n))[:sample_size]
        heldout_set = {i: vectors[i] for i in heldout_indices if isinstance(vectors[i], (list, tuple)) and len(vectors[i]) > 0}
        # Remaining indices form the reference corpus
        reference_indices = [i for i, _ in enumerate(vectors) if i not in heldout_indices]
        reference_vectors = [vectors[i] for i in reference_indices if isinstance(vectors[i], (list, tuple)) and len(vectors[i]) > 0]
        if not reference_vectors or not heldout_set:
            return 0.0
        # Compute recall@k: for each held-out vector, check if its nearest neighbor in reference is within threshold
        # Using cosine similarity threshold 0.5 as proxy for recall
        hits = 0
        total = len(heldout_set)
        for idx, vec in heldout_set.items():
            best_sim = -1.0
            for ref_vec in reference_vectors:
                if len(vec) != len(ref_vec):
                    continue
                dot = sum(x * y for x, y in zip(vec, ref_vec))
                norm_a = math.sqrt(sum(x * x for x in vec))
                norm_b = math.sqrt(sum(x * x for x in ref_vec))
                if norm_a == 0 or norm_b == 0:
                    continue
                sim = dot / (norm_a * norm_b)
                if sim > best_sim:
                    best_sim = sim
            if best_sim >= 0.5:
                hits += 1
        recall = hits / total if total > 0 else 0.0
        return recall

    def sense(self) -> List[Dict[str, Any]]:
        self._null_score_emitted = False
        findings = []
        findings.extend(self._check_latest_benchmark())
        findings.extend(self._check_drift_trend())
        findings.extend(self._check_encoder_drift_heldout_soft_unknown())
        return findings

    def _check_latest_benchmark(self) -> List[Dict]:
        findings = []
        if not self._bench_path.exists():
            return findings
        try:
            data = json.loads(self._bench_path.read_text())
            r1 = data.get("r1")
            if r1 is None:
                findings.extend(self._drift_verdict())
                return findings

            latency_p50 = data.get("latency_p50_ms", 0.0)
            latency_p95 = data.get("latency_p95_ms", 0.0)

            if r1 < 0.50:
                findings.append({
                    "severity": "CRITICAL",
                    "category": "encoder",
                    "type": "hash_quality_drop",
                    "message": f"R@1 critically low: {r1:.1%} (threshold: {self._r1_threshold:.0%})",
                    "target": "itq_encoder",
                    "auto_fixable": False,
                    "r1": round(r1, 4),
                    "threshold": self._r1_threshold,
                })
            elif r1 < self._r1_threshold:
                findings.append({
                    "severity": "HIGH",
                    "category": "encoder",
                    "type": "hash_quality_drop",
                    "message": f"R@1 below threshold: {r1:.1%} (threshold: {self._r1_threshold:.0%})",
                    "target": "itq_encoder",
                    "auto_fixable": False,
                    "r1": round(r1, 4),
                    "threshold": self._r1_threshold,
                })

            if latency_p50 > self._latency_threshold_ms:
                findings.append({
                    "severity": "MEDIUM",
                    "category": "encoder",
                    "type": "latency_regression",
                    "message": f"P50 latency regressed: {latency_p50:.2f}ms (threshold: {self._latency_threshold_ms}ms)",
                    "target": "search_pipeline",
                    "auto_fixable": False,
                    "latency_p50_ms": round(latency_p50, 2),
                    "latency_p95_ms": round(latency_p95, 2),
                })
        except Exception as e:
            logger.debug(f"Benchmark read failed: {e}")
        return findings

    def _drift_verdict(self) -> List[Dict]:
        """Compute drift verdict from indexed vectors when R@1 is unavailable."""
        findings = []
        try:
            if not self._bench_path.exists():
                return findings
            data = json.loads(self._bench_path.read_text())
            vectors = data.get("indexed_vectors", [])
            if not isinstance(vectors, list):
                vectors = []
            n = len(vectors)
            min_samples = 10
            sample_size = 50
            k = 5
            drift_threshold = 0.2

            if n < min_samples:
                drift = 0.0
                verdict = f"soft-unknown (n<{min_samples})"
                self._log_null_score_once(f"insufficient samples (n={n} < {min_samples})")
            else:
                if n > sample_size:
                    indices = random.sample(range(n), sample_size)
                else:
                    indices = list(range(n))
                all_sims = []
                for i in indices:
                    vec = vectors[i]
                    if not isinstance(vec, (list, tuple)) or len(vec) == 0:
                        continue
                    sims = []
                    for j, other in enumerate(vectors):
                        if j == i:
                            continue
                        if not isinstance(other, (list, tuple)) or len(other) != len(vec):
                            continue
                        sim = self._cosine_similarity(vec, other)
                        if sim is not None:
                            sims.append(sim)
                    if sims:
                        sims.sort(reverse=True)
                        top_k = sims[:k]
                        if top_k:
                            all_sims.extend(top_k)
                if all_sims:
                    mean_cosine = sum(all_sims) / len(all_sims)
                    drift = 1.0 - mean_cosine
                    verdict = "drifting" if drift > drift_threshold else "stable"
                else:
                    drift = 0.0
                    verdict = "unknown"
                    self._log_null_score_once("no valid similarity scores computed")

            message = f"encoder_drift: drift={drift:.4f} (n={n}, verdict={verdict})"
            findings.append({
                "severity": "INFO",
                "category": "encoder",
                "type": "drift_verdict",
                "message": message,
                "target": "itq_encoder",
                "auto_fixable": False,
                "drift": round(drift, 4),
                "n": n,
                "verdict": verdict,
            })
        except Exception as e:
            logger.debug(f"Drift verdict failed: {e}")
        return findings

    @staticmethod
    def _cosine_similarity(a, b):
        if len(a) != len(b):
            return None
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return None
        return dot / (norm_a * norm_b)

    def _check_drift_trend(self) -> List[Dict]:
        findings = []
        if not self._history_path.exists():
            return findings
        try:
            scores = []
            with open(self._history_path, "r") as f:
                for line in f:
                    entry = json.loads(line.strip())
                    scores.append(entry.get("r1", 0.0))
            if len(scores) >= 5:
                recent = scores[-5:]
                if all(recent[i] > recent[i+1] for i in range(len(recent)-1)):
                    findings.append({
                        "severity": "HIGH",
                        "category": "encoder",
                        "type": "embedding_shift",
                        "message": f"R@1 declining for 5 consecutive benchmarks: {recent[0]:.1%} → {recent[-1]:.1%}",
                        "target": "itq_encoder",
                        "auto_fixable": False,
                        "trend": "declining",
                        "scores": [round(s, 4) for s in recent],
                    })
        except Exception as e:
            logger.debug(f"Drift trend check failed: {e}")
        return findings

    def _check_encoder_drift_heldout_soft_unknown(self) -> List[Dict]:
        """When drift probe has no scored baseline (null score), emit soft-unknown and return 'unknown' status; exit 0."""
        findings = []
        try:
            if not self._bench_path.exists():
                return findings
            data = json.loads(self._bench_path.read_text())
            vectors = data.get("indexed_vectors", [])
            if not isinstance(vectors, list):
                vectors = []
            n = len(vectors)
            # NEW: emit soft-unknown when scored baseline is null (no indexed vectors or empty)
            if n == 0:
                findings.append({
                    "severity": "INFO",
                    "category": "encoder",
                    "type": "encoder_drift",
                    "message": f"encoder_drift: soft-unknown (no baseline, {n} vectors)",
                    "target": "itq_encoder",
                    "auto_fixable": False,
                    "status": "unknown",
                })
                return findings
            min_sample = 10
            if n < min_sample:
                findings.append({
                    "severity": "INFO",
                    "category": "encoder",
                    "type": "encoder_drift",
                    "message": f"encoder_drift: soft-unknown (no baseline, {n} vectors)",
                    "target": "itq_encoder",
                    "auto_fixable": False,
                    "status": "unknown",
                })
                return findings
            # Sample every Nth indexed vector (N=min_sample)
            gap = self._heldout_gap(vectors, k=5, n=min_sample)
            findings.append({
                "severity": "INFO",
                "category": "encoder",
                "type": "encoder_drift",
                "message": f"encoder_drift: gap={gap:.4f} (n={min_sample})",
                "target": "itq_encoder",
                "auto_fixable": False,
                "status": "known",
            })
        except Exception as e:
            logger.debug(f"Heldout gap check failed: {e}")
        return findings

    def _check_encoder_drift_heldout_soft_unknown(self) -> List[Dict]:
        """When drift probe has no scored baseline (null score), emit soft-unknown and return 'unknown' status; exit 0."""
        findings = []
        try:
            if not self._bench_path.exists():
                return findings
            data = json.loads(self._bench_path.read_text())
            vectors = data.get("indexed_vectors", [])
            if not isinstance(vectors, list):
                vectors = []
            n = len(vectors)
            # NEW: emit soft-unknown when scored baseline is null (no indexed vectors or empty)
            if n == 0:
                findings.append({
                    "severity": "INFO",
                    "category": "encoder",
                    "type": "encoder_drift",
                    "message": f"encoder_drift: soft-unknown (no baseline, {n} vectors)",
                    "target": "itq_encoder",
                    "auto_fixable": False,
                    "status": "unknown",
                })
                return findings
            min_sample = 10
            if n < min_sample:
                findings.append({
                    "severity": "INFO",
                    "category": "encoder",
                    "type": "encoder_drift",
                    "message": f"encoder_drift: soft-unknown (no baseline, {n} vectors)",
                    "target": "itq_encoder",
                    "auto_fixable": False,
                    "status": "unknown",
                })
                return findings
            # Sample every Nth indexed vector (N=min_sample)
            gap = self._heldout_gap(vectors, k=5, n=min_sample)
            findings.append({
                "severity": "INFO",
                "category": "encoder",
                "type": "encoder_drift",
                "message": f"encoder_drift: gap={gap:.4f} (n={min_sample})",
                "target": "itq_encoder",
                "auto_fixable": False,
                "status": "known",
            })
        except Exception as e:
            logger.debug(f"Heldout gap check failed: {e}")
        return findings


def _check_encoder_drift_heldout_soft_unknown(self) -> List[Dict]:
    """When drift probe has no scored baseline (null score), emit soft-unknown and return 'unknown' status; exit 0."""
    findings = []
    try:
        if not self._bench_path.exists():
            return findings
        data = json.loads(self._bench_path.read_text())
        vectors = data.get("indexed_vectors", [])
        if not isinstance(vectors, list):
            vectors = []
        n = len(vectors)
        # NEW: emit soft-unknown when scored baseline is null (no indexed vectors or empty)
        if n == 0:
            findings.append({
                "severity": "INFO",
                "category": "encoder",
                "type": "encoder_drift",
                "message": f"encoder_drift: soft-unknown (no baseline, {n} vectors)",
                "target": "itq_encoder",
                "auto_fixable": False,
                "status": "unknown",
            })
            return findings
        min_sample = 10
        if n < min_sample:
            findings.append({
                "severity": "INFO",
                "category": "encoder",
                "type": "encoder_drift",
                "message": f"encoder_drift: soft-unknown (no baseline, {n} vectors)",
                "target": "itq_encoder",
                "auto_fixable": False,
                "status": "unknown",
            })
            return findings
        # Sample every Nth indexed vector (N=min_sample)
        gap = self._heldout_gap(vectors, k=5, n=min_sample)
        findings.append({
            "severity": "INFO",
            "category": "encoder",
            "type": "encoder_drift",
            "message": f"encoder_drift: gap={gap:.4f} (n={min_sample})",
            "target": "itq_encoder",
            "auto_fixable": False,
            "status": "known",
        })
    except Exception as e:
        logger.debug(f"Heldout gap check failed: {e}")
    return findings
