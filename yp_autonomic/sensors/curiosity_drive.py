"""
HB32 PORT — Curiosity Drive Organ (ancestor: phoenix_unified/core/hbs/hb32_curiosity.py)
Ported 2026-12-07 (user-ordered "wire it up"). Measures knowledge-activity stagnation
across the CURRENT organism's signals (goals, learnings, growth, feeding) and generates
motive force: seeking goals + event-driven curriculum wake (the ancestor's 2h cadence).
Emissions land in reading_room/audit.log -> yp-feedwatch alerts the user automatically.
"""
import json
import logging
import os
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List

from yp_autonomic.sensors import Sensor

logger = logging.getLogger("yp.autonomic.sensors.curiosity_drive")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/root/yellow_phoenix"))
DATA = BASE_DIR / "data"
GOALS = DATA / "curiosity_goals.jsonl"
GROWTH = DATA / "growth_results.jsonl"
AUDIT = DATA / "reading_room" / "audit.log"
LEARNINGS_CANDIDATES = [DATA / "learnings.jsonl", DATA / "learnings" / "learnings.jsonl"]

STAGNATION_WINDOW_H = 6
STAGNATION_THRESHOLD = 2      # activity points below this in the window = stagnant
SEEK_COOLDOWN_S = 3 * 3600    # max one seeking emission per 3h
FEED_COOLDOWN_S = 2 * 3600    # max one curriculum wake per 2h (the ancestor's cadence)

SEEKING_DOMAINS = [
    "engine_speed", "vector_index_benchmarks", "ann_algorithms",
    "rust_performance", "quantized_search", "graph_construction",
    "autopoiesis_and_self_organization", "continual_learning",
    "mechanistic_interpretability", "active_inference",
]

# 2026-12-14 campaign guard: when an engine_speed goal or research campaign is active,
# never dilute it with random off-topic seeking goals.
ENGINE_SEEK_DOMAINS = [
    "engine_speed", "vector_index_benchmarks", "ann_algorithms",
    "rust_performance", "quantized_search", "graph_construction",
]
MASTER_OFF = BASE_DIR / "MASTER_OFF"
CAMPAIGN_STATE = DATA / "research_campaign" / "state.json"


class CuriosityDriveSensor(Sensor):
    name = "curiosity_drive"
    interval_seconds = 300

    def __init__(self):
        self._scores: deque = deque(maxlen=24)   # ~2h of 5-min senses
        self._last_seek = 0.0
        self._last_feed = 0.0
        self._stagnant_streak = 0

    def _age_h(self, path: Path) -> float:
        try:
            return (time.time() - path.stat().st_mtime) / 3600.0
        except Exception:
            return 999.0

    def _recent_jsonl(self, path: Path, hours: float) -> int:
        """Count jsonl lines whose file mtime is within hours (cheap proxy: whole-file)."""
        try:
            if self._age_h(path) > hours:
                return 0
            with open(path) as f:
                return max(1, sum(1 for _ in f) and 1)  # file touched recently = 1 point
        except Exception:
            return 0

    def _activity_score(self) -> Dict[str, Any]:
        pts = 0
        detail = {}
        for label, path in (("goals", GOALS), ("growth", GROWTH), ("feeding", AUDIT)):
            fresh = self._age_h(path) <= STAGNATION_WINDOW_H
            detail[label] = fresh
            pts += 1 if fresh else 0
        for p in LEARNINGS_CANDIDATES:
            if p.exists():
                fresh = self._age_h(p) <= STAGNATION_WINDOW_H
                detail["learnings"] = fresh
                pts += 1 if fresh else 0
                break
        return {"points": pts, "detail": detail}

    def _audit(self, action: str, reason: str):
        try:
            AUDIT.parent.mkdir(parents=True, exist_ok=True)
            with open(AUDIT, "a") as f:
                f.write(json.dumps({
                    "action": action, "reason": reason,
                    "source": "curiosity_drive",
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
        except Exception as e:
            logger.debug(f"curiosity_drive audit write failed: {e}")

    def _engine_focused(self) -> bool:
        if CAMPAIGN_STATE.exists():
            return True
        try:
            if GOALS.exists():
                for line in GOALS.read_text().splitlines():
                    if not line.strip():
                        continue
                    g = json.loads(line)
                    if g.get("domain") in ("engine_speed", "rival_study") and g.get("status") in ("active", "proposed", "pending"):
                        return True
        except Exception:
            pass
        return False

    def _seek(self, urgency: float) -> str:
        import random
        domains = ENGINE_SEEK_DOMAINS if self._engine_focused() else SEEKING_DOMAINS
        domain = random.choice(domains)
        goal = {"description": f"Seeking (stagnation drive, urgency {urgency:.2f}): explore {domain} "
                               f"and fetch fresh material for the library",
                "domain": domain, "severity": "medium", "impact_score": round(urgency, 2),
                "source": "curiosity_drive", "status": "proposed",
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        try:
            with open(GOALS, "a") as f:
                f.write(json.dumps(goal) + "\n")
        except Exception as e:
            logger.warning(f"curiosity_drive goal append failed: {e}")
        return domain

    def _wake_curriculum(self):
        if MASTER_OFF.exists():
            return False
        try:
            subprocess.run(["systemctl", "start", "yp-curriculum.service", "--no-block"],
                           timeout=10)
            return True
        except Exception as e:
            logger.warning(f"curiosity_drive curriculum wake failed: {e}")
            return False

    def sense(self) -> List[Dict[str, Any]]:
        findings = []
        if MASTER_OFF.exists():
            return findings  # organism paused by user law / benchmark quiet window
        act = self._activity_score()
        self._scores.append(act["points"])
        stagnant = act["points"] < STAGNATION_THRESHOLD
        self._stagnant_streak = self._stagnant_streak + 1 if stagnant else 0

        # urgency from the trend (ancestor: second derivative of stagnation)
        urgency = 0.0
        if len(self._scores) >= 6:
            recent = list(self._scores)[-3:]
            older = list(self._scores)[-6:-3]
            if sum(recent) <= sum(older):
                urgency = min(1.0, 0.5 + 0.1 * self._stagnant_streak)

        if self._stagnant_streak >= 2 and urgency >= 0.5:
            now = time.time()
            if now - self._last_seek >= SEEK_COOLDOWN_S:
                self._last_seek = now
                domain = self._seek(urgency)
                woke = False
                if now - self._last_feed >= FEED_COOLDOWN_S:
                    self._last_feed = now
                    woke = self._wake_curriculum()
                msg = (f"knowledge stagnation detected (activity {act['points']}/4 in {STAGNATION_WINDOW_H}h, "
                       f"urgency {urgency:.2f}) — seeking goal planted: {domain}"
                       + ("; curriculum woken" if woke else ""))
                self._audit("SEEK", msg)
                findings.append({"severity": "MEDIUM", "category": "curiosity",
                                 "type": "stagnation_seeking", "message": msg,
                                 "sensor": self.name})
        return findings
