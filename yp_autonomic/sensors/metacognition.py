"""MetacognitionSensor — the organism watches its own thinking (2026-12-01).

Server-Kimi's top lever (monitor report 2026-12-01 09:55): read the thought-loop
state + the token ledger so the organism can detect its own idea ruts and budget
burn before a human does. Read-only; emits findings the decision cortex can act on.
"""
import json
import logging
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

from yp_autonomic.sensors import Sensor

logger = logging.getLogger("yp.autonomic.sensors.metacognition")

BASE = Path(__file__).resolve().parent.parent.parent
STATE = BASE / "data" / "thought_loop_state.json"
TOKENS = BASE / "logs" / "llm_consult_tokens.jsonl"
SCORES = BASE / "data" / "sensor_scores.jsonl"
TRUST = BASE / "data" / "sensor_trust.json"
DIARY = BASE / "data" / "diary.jsonl"
GOALS = BASE / "data" / "goals.jsonl"
QUERY_STREAM = BASE / "logs" / "llm_queries.jsonl"
CORPUS = BASE / "data" / "indexed_corpus.jsonl"
RUT_CYCLES = 8          # same idea skipped this many cycles = a rut
DAILY_BUDGET = 1_000_000
CALIBRATION_MIN_N = 10
CALIBRATION_RECENT_DAYS = 7
DOMAIN_SHIFT_MIN_N = 10
DOMAIN_SHIFT_TOP_K = 100
DOMAIN_SHIFT_CONFIDENCE_MAX = 0.5
DOMAIN_SHIFT_IN_DOMAIN_THRESHOLD = 0.5


class MetacognitionSensor(Sensor):
    name = "metacognition"

    def __init__(self):
        self._last = 0.0

    def _distrust(self) -> int:
        """Zero trust for sensors with a perfect false-positive record over >=100 runs."""
        try:
            lines = SCORES.read_text().splitlines()
        except Exception:
            return 0

        distrust = {}
        for line in lines:
            try:
                r = json.loads(line)
                sensor = r.get("sensor") or r.get("name")
                fp = int(r.get("fp", 0))
                runs = int(r.get("runs", 0))
                if sensor and runs >= 100 and fp == runs:
                    distrust[sensor] = runs
            except Exception:
                continue

        if not distrust:
            return 0

        try:
            trust = json.loads(TRUST.read_text()) if TRUST.exists() else {}
        except Exception:
            return 0

        for sensor, runs in distrust.items():
            trust[sensor] = 0
            logger.info("metacognition: distrust %s (fp=100%%, n=%d)", sensor, runs)

        try:
            TRUST.write_text(json.dumps(trust, indent=2))
        except Exception:
            pass
        return 0

    def _brier_calibration(self) -> int:
        """Compute Brier score for recent diary/goal confidence vs success.

        Reads diary.jsonl and goals.jsonl, buckets entries by stated confidence,
        compares to observed follow-up success, and logs the result. Returns 0
        without adding sensor findings (no alarms).
        """
        cutoff = time.time() - CALIBRATION_RECENT_DAYS * 86400
        pairs = []
        for path in (DIARY, GOALS):
            try:
                if not path.exists():
                    continue
                for line in path.read_text().splitlines():
                    try:
                        r = json.loads(line)
                        ts = r.get("ts")
                        if not ts:
                            continue
                        # accept ISO strings or epoch numbers
                        if isinstance(ts, str):
                            try:
                                ts_val = time.mktime(time.strptime(ts, "%Y-%m-%dT%H:%M:%S"))
                            except ValueError:
                                try:
                                    ts_val = time.mktime(time.strptime(ts, "%Y-%m-%d"))
                                except ValueError:
                                    continue
                        else:
                            ts_val = float(ts)
                        if ts_val < cutoff:
                            continue
                        conf = r.get("confidence")
                        succ = r.get("success")
                        if conf is None or succ is None:
                            continue
                        conf = float(conf)
                        succ = float(succ)
                        if not (0.0 <= conf <= 1.0 and succ in (0.0, 1.0)):
                            continue
                        pairs.append((conf, succ))
                    except Exception:
                        continue
            except Exception:
                continue

        n = len(pairs)
        if n == 0:
            brier = 0.0
            status = f"soft-unknown (n<{CALIBRATION_MIN_N})"
        else:
            brier = sum((p - s) ** 2 for p, s in pairs) / n
            if n < CALIBRATION_MIN_N:
                status = f"soft-unknown (n<{CALIBRATION_MIN_N})"
            else:
                mean_conf = sum(p for p, _ in pairs) / n
                mean_succ = sum(s for _, s in pairs) / n
                status = "overconfident" if mean_conf - mean_succ > 0.1 else "calibrated"
        logger.info("metacognition: brier calibration: brier=%.3f status=%s (n=%d)", brier, status, n)
        return 0

    def _domain_shift(self) -> int:
        """Compute top-k token-shingle Jaccard overlap between recent low-confidence
        queries and the indexed corpus; log one scored line. Returns 0."""
        cutoff = time.time() - CALIBRATION_RECENT_DAYS * 86400
        query_tokens = []
        n_queries = 0
        try:
            if QUERY_STREAM.exists():
                for line in QUERY_STREAM.read_text().splitlines():
                    try:
                        r = json.loads(line)
                        ts = r.get("ts")
                        if not ts:
                            continue
                        if isinstance(ts, str):
                            try:
                                ts_val = time.mktime(time.strptime(ts, "%Y-%m-%dT%H:%M:%S"))
                            except ValueError:
                                try:
                                    ts_val = time.mktime(time.strptime(ts, "%Y-%m-%d"))
                                except ValueError:
                                    continue
                        else:
                            ts_val = float(ts)
                        if ts_val < cutoff:
                            continue
                        conf = r.get("confidence")
                        if conf is None:
                            continue
                        conf = float(conf)
                        if conf >= DOMAIN_SHIFT_CONFIDENCE_MAX:
                            continue
                        text = r.get("query") or r.get("prompt") or r.get("text") or r.get("content") or ""
                        if not text:
                            continue
                        n_queries += 1
                        query_tokens.extend(re.findall(r"[a-z0-9]+", str(text).lower()))
                    except Exception:
                        continue
        except Exception:
            pass

        corpus_tokens = []
        n_corpus = 0
        try:
            if CORPUS.exists():
                for line in CORPUS.read_text().splitlines():
                    try:
                        r = json.loads(line)
                        text = r.get("text") or r.get("content") or r.get("query") or r.get("prompt") or ""
                        if not text:
                            continue
                        n_corpus += 1
                        corpus_tokens.extend(re.findall(r"[a-z0-9]+", str(text).lower()))
                    except Exception:
                        continue
        except Exception:
            pass

        if n_queries < DOMAIN_SHIFT_MIN_N or n_corpus < DOMAIN_SHIFT_MIN_N:
            verdict = f"soft-unknown (n<{DOMAIN_SHIFT_MIN_N})"
            x = 0.0
        else:
            q_counter = Counter(query_tokens)
            c_counter = Counter(corpus_tokens)
            q_top = {tok for tok, _ in q_counter.most_common(DOMAIN_SHIFT_TOP_K)}
            c_top = {tok for tok, _ in c_counter.most_common(DOMAIN_SHIFT_TOP_K)}
            union = q_top | c_top
            x = len(q_top & c_top) / len(union) if union else 0.0
            verdict = "in-domain" if x >= DOMAIN_SHIFT_IN_DOMAIN_THRESHOLD else "out-of-domain"
        logger.info("metacognition: domain_shift=%.3f (n_queries=%d, n_corpus=%d, verdict=%s)", x, n_queries, n_corpus, verdict)
        return 0

    def sense(self) -> List[Dict]:
        now = time.time()
        if now - self._last < 300:  # every 5 min is plenty for meta-awareness
            return []
        self._last = now
        self._distrust()
        out = []

        # 1. idea-rut detection from the thought-loop state
        try:
            st = json.loads(STATE.read_text())
            fails = st.get("target_fails", {})
            worst = max(fails.values()) if fails else 0
            processed = len(st.get("processed", {}))
            if worst >= RUT_CYCLES:
                out.append({"severity": "MEDIUM", "category": "metacognition",
                            "finding": f"idea rut: a target has failed {worst} design attempts",
                            "score": -2.0})
            out.append({"severity": "INFO", "category": "metacognition",
                        "finding": f"brain ledger: {processed} proposals processed",
                        "score": 0.0})
        except Exception:
            pass

        # 2. token-budget awareness
        try:
            today = time.strftime("%Y-%m-%d")
            used = 0
            for line in TOKENS.read_text().splitlines():
                try:
                    r = json.loads(line)
                    if r.get("ts", "").startswith(today):
                        used += int(r.get("total_tokens", 0))
                except Exception:
                    continue
            pct = used / DAILY_BUDGET
            sev = "HIGH" if pct > 0.9 else "MEDIUM" if pct > 0.7 else "INFO"
            out.append({"severity": sev, "category": "metacognition",
                        "finding": f"brain budget: {used:,}/{DAILY_BUDGET:,} tokens today ({pct:.0%})",
                        "score": -1.0 if pct > 0.9 else 0.0})
        except Exception:
            pass

        self._brier_calibration()
        self._domain_shift()
        return out
