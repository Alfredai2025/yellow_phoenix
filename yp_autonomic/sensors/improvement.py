"""
🔭 Improvement Sensor
Detects patterns worth experimenting on: cascade misses, threshold drift.
"""
import os
import re
import time
import sys
import logging
from pathlib import Path
from typing import Dict, List, Any

from yp_autonomic.sensors import Sensor

logger = logging.getLogger("yp.autonomic.sensors.improvement")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))


class ImprovementSensor(Sensor):
    name = "improvement"
    interval_seconds = 600

    def __init__(self):
        self._cascade_log = BASE_DIR / "logs" / "cascade_router.log"
        self._bench_log = BASE_DIR / "logs" / "benchmark_history.jsonl"
        self._miss_threshold = 200
        self._fallback_threshold = 100

    def sense(self) -> List[Dict[str, Any]]:
        findings = []
        findings.extend(self._check_cascade_misses())
        findings.extend(self._check_threshold_drift())
        findings.extend(self._check_benchmark_regression())
        findings.extend(self._cross_method_hint())
        findings.extend(self._frontier_mismatch())
        return findings

    def _check_cascade_misses(self) -> List[Dict]:
        findings = []
        if not self._cascade_log.exists():
            return findings
        try:
            lines = self._cascade_log.read_text().splitlines()[-1000:]
            beacon_misses = sum(1 for l in lines if "beacon miss" in l.lower())
            hash_fallbacks = sum(1 for l in lines if "hash fallback" in l.lower())

            if beacon_misses > self._miss_threshold:
                findings.append({
                    "severity": "MEDIUM",
                    "category": "improvement",
                    "type": "cascade_miss_pattern",
                    "message": f"Beacon misses: {beacon_misses} in last 1000 log lines",
                    "target": "cascade_router",
                    "auto_fixable": False,
                    "beacon_misses": beacon_misses,
                    "threshold": self._miss_threshold,
                })
            if hash_fallbacks > self._fallback_threshold:
                findings.append({
                    "severity": "MEDIUM",
                    "category": "improvement",
                    "type": "threshold_drift",
                    "message": f"Hash fallbacks: {hash_fallbacks} in last 1000 log lines",
                    "target": "cascade_router",
                    "auto_fixable": False,
                    "hash_fallbacks": hash_fallbacks,
                    "threshold": self._fallback_threshold,
                })
        except Exception as e:
            logger.debug(f"Cascade check failed: {e}")
        return findings

    def _check_threshold_drift(self) -> List[Dict]:
        findings = []
        threshold_file = BASE_DIR / "data" / "itq_threshold_override.txt"
        if threshold_file.exists():
            age_hours = (time.time() - threshold_file.stat().st_mtime) / 3600
            if age_hours > 48:
                findings.append({
                    "severity": "LOW",
                    "category": "improvement",
                    "type": "threshold_drift",
                    "message": f"ITQ threshold override active for {age_hours:.1f} hours",
                    "target": "itq_threshold",
                    "auto_fixable": False,
                    "override_age_hours": round(age_hours, 1),
                })
        return findings

    def _check_benchmark_regression(self) -> List[Dict]:
        findings = []
        if not self._bench_log.exists():
            return findings
        try:
            import json
            entries = []
            with open(self._bench_log, "r") as f:
                for line in f:
                    entries.append(json.loads(line.strip()))
            if len(entries) >= 3:
                recent = entries[-3:]
                latencies = [e.get("latency_p50_ms", 0) for e in recent]
                if all(latencies[i] < latencies[i+1] for i in range(len(latencies)-1)):
                    findings.append({
                        "severity": "MEDIUM",
                        "category": "improvement",
                        "type": "latency_regression",
                        "message": f"Latency increasing: {latencies[0]:.2f}ms → {latencies[-1]:.2f}ms",
                        "target": "search_pipeline",
                        "auto_fixable": False,
                        "latencies": [round(l, 2) for l in latencies],
                    })
        except Exception as e:
            logger.debug(f"Benchmark regression check failed: {e}")
        return findings

    def _cross_method_hint(self) -> List[Dict]:
        findings = []
        topic_file = BASE_DIR / "data" / "topic_tallies.json"
        method_file = BASE_DIR / "data" / "reading_room_methods.json"
        hints_file = BASE_DIR / "data" / "improvement_hints.txt"
        if not topic_file.exists() or not method_file.exists():
            return findings
        try:
            import json
            topic_data = json.loads(topic_file.read_text())
            method_data = json.loads(method_file.read_text())

            # Extract topics with confidence
            topics = {}
            if isinstance(topic_data, dict):
                raw_topics = topic_data.get("topics", topic_data)
                if isinstance(raw_topics, dict):
                    for name, info in raw_topics.items():
                        if isinstance(info, dict) and "confidence" in info:
                            topics[name] = float(info["confidence"])
                elif isinstance(raw_topics, list):
                    for item in raw_topics:
                        if isinstance(item, dict) and "name" in item and "confidence" in item:
                            topics[item["name"]] = float(item["confidence"])
            if not topics:
                return findings

            # Extract method shares
            methods = {}
            if isinstance(method_data, dict):
                raw_methods = method_data.get("methods", method_data)
                if isinstance(raw_methods, dict):
                    for name, share in raw_methods.items():
                        try:
                            methods[name] = float(share)
                        except (TypeError, ValueError):
                            continue
                elif isinstance(raw_methods, list):
                    for item in raw_methods:
                        if isinstance(item, dict) and "name" in item and "share" in item:
                            try:
                                methods[item["name"]] = float(item["share"])
                            except (TypeError, ValueError):
                                continue
            if not methods:
                return findings

            # Top gap = lowest confidence topic; method = highest share
            top_gap = min(topics, key=topics.get)
            method = max(methods, key=methods.get)
            hint = f"apply {method} to {top_gap}"

            # Dedupe against existing hints
            existing = set()
            if hints_file.exists():
                existing = set(hints_file.read_text().splitlines())
            if hint in existing:
                return findings

            # Atomic append
            hints_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_file = hints_file.with_suffix(".tmp")
            with open(tmp_file, "w") as f:
                if hints_file.exists():
                    content = hints_file.read_text()
                    f.write(content)
                    if content and not content.endswith("\n"):
                        f.write("\n")
                f.write(hint + "\n")
            os.replace(tmp_file, hints_file)

            logger.info(f"improvement: cross_method={method}->{top_gap}")
            findings.append({
                "severity": "LOW",
                "category": "improvement",
                "type": "cross_method_hint",
                "message": hint,
                "target": "improvement_hints",
                "auto_fixable": False,
                "method": method,
                "topic": top_gap,
            })
        except Exception as e:
            logger.debug(f"Cross-method hint failed: {e}")
        return findings

    def _frontier_mismatch(self) -> List[Dict]:
        findings = []
        topic_file = BASE_DIR / "data" / "topic_tallies.json"
        method_file = BASE_DIR / "data" / "reading_room_methods.json"
        if not topic_file.exists() or not method_file.exists():
            return findings
        try:
            import json
            topic_data = json.loads(topic_file.read_text())
            method_data = json.loads(method_file.read_text())

            # Extract topics with confidence
            topics = {}
            if isinstance(topic_data, dict):
                raw_topics = topic_data.get("topics", topic_data)
                if isinstance(raw_topics, dict):
                    for name, info in raw_topics.items():
                        if isinstance(info, dict) and "confidence" in info:
                            try:
                                topics[name] = float(info["confidence"])
                            except (TypeError, ValueError):
                                continue
                elif isinstance(raw_topics, list):
                    for item in raw_topics:
                        if isinstance(item, dict) and "name" in item and "confidence" in item:
                            try:
                                topics[item["name"]] = float(item["confidence"])
                            except (TypeError, ValueError):
                                continue
            if not topics:
                return findings

            # Extract method shares
            methods = {}
            if isinstance(method_data, dict):
                raw_methods = method_data.get("methods", method_data)
                if isinstance(raw_methods, dict):
                    for name, share in raw_methods.items():
                        try:
                            methods[name] = float(share)
                        except (TypeError, ValueError):
                            continue
                elif isinstance(raw_methods, list):
                    for item in raw_methods:
                        if isinstance(item, dict) and "name" in item and "share" in item:
                            try:
                                methods[item["name"]] = float(item["share"])
                            except (TypeError, ValueError):
                                continue
            if not methods:
                return findings

            top_gap = min(topics, key=topics.get)
            method = max(methods, key=methods.get)
            confidence = topics[top_gap]
            share = methods[method]
            if confidence <= 0:
                ratio = float("inf")
            else:
                ratio = share / confidence

            logger.info(f"improvement: frontier_mismatch={ratio:.4f} top_gap={top_gap}")
            findings.append({
                "severity": "LOW",
                "category": "improvement",
                "type": "frontier_mismatch",
                "message": f"frontier mismatch ratio {ratio:.4f} for {top_gap}",
                "target": "reading_room",
                "auto_fixable": False,
                "ratio": round(ratio, 4) if ratio != float("inf") else None,
                "top_gap": top_gap,
            })
        except Exception as e:
            logger.debug(f"Frontier mismatch check failed: {e}")
        return findings


if __name__ == "__main__":
    sensor = ImprovementSensor()
    findings = sensor.sense()
    if not findings:
        logger.info("improvement: soft-unknown (no candidates)")
        print("status: unknown")
        sys.exit(0)
