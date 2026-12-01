"""
🔭 Encoder Drift Sensor
Monitors ITQ hash quality and embedding drift via benchmark results.
"""
import os
import json
import time
import logging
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

    def sense(self) -> List[Dict[str, Any]]:
        self._null_score_emitted = False
        findings = []
        findings.extend(self._check_latest_benchmark())
        findings.extend(self._check_drift_trend())
        return findings

    def _check_latest_benchmark(self) -> List[Dict]:
        findings = []
        if not self._bench_path.exists():
            return findings
        try:
            data = json.loads(self._bench_path.read_text())
            r1 = data.get("r1")
            if r1 is None:
                if not self._null_score_emitted:
                    logger.warning("Benchmark score uncomputable: r1 is null in %s", self._bench_path)
                    self._null_score_emitted = True
                    findings.append({
                        "severity": "INFO",
                        "category": "encoder",
                        "type": "unknown",
                        "message": "Encoder drift score uncomputable (null r1 in benchmark)",
                        "target": "itq_encoder",
                        "auto_fixable": False,
                    })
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
