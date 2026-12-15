"""MetacognitionSensor — the organism watches its own thinking (2026-12-01).

Server-Kimi's top lever (monitor report 2026-12-01 09:55): read the thought-loop
state + the token ledger so the organism can detect its own idea ruts and budget
burn before a human does. Read-only; emits findings the decision cortex can act on.
"""
import json
import logging
import time
from pathlib import Path
from typing import Dict, List

from yp_autonomic.sensors import Sensor

logger = logging.getLogger("yp.autonomic.sensors.metacognition")

BASE = Path(__file__).resolve().parent.parent.parent
STATE = BASE / "data" / "thought_loop_state.json"
TOKENS = BASE / "logs" / "llm_consult_tokens.jsonl"
SCORES = BASE / "data" / "sensor_scores.jsonl"
TRUST = BASE / "data" / "sensor_trust.json"
RUT_CYCLES = 8          # same idea skipped this many cycles = a rut
DAILY_BUDGET = 1_000_000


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
        return out
