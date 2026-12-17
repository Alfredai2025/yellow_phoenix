"""Dynamic Causal Engine — links sensor events into cause-effect chains."""

import logging
import time
from collections import deque
from typing import Dict, List, Tuple

logger = logging.getLogger("yp.autonomic.causal")


class CausalLink:
    """A single directed causal link: cause → effect."""

    def __init__(self, cause_sensor: str, effect_sensor: str, max_window_sec: float = 60.0):
        self.cause_sensor = cause_sensor
        self.effect_sensor = effect_sensor
        self.max_window_sec = max_window_sec
        self.hits = 0
        self.misses = 0

    def score(self) -> float:
        total = self.hits + self.misses
        if total == 0:
            return 0.0
        return self.hits / total

    def record(self, happened: bool):
        if happened:
            self.hits += 1
        else:
            self.misses += 1


class DynamicCausalEngine:
    """Lightweight causal reasoner for the autonomic layer.

    Maintains a sliding window of recent events and tests
    hypothesised cause-effect links.
    """

    # Hardcoded seed links — learned links added at runtime
    SEED_LINKS: List[Tuple[str, str, float]] = [
        ("cpu_load", "temperature", 30.0),
        ("temperature", "thermal_throttle", 15.0),
        ("disk_pressure", "memory_pressure", 45.0),
        ("memory_pressure", "oom_risk", 20.0),
        ("network_latency", "api_timeout", 10.0),
        ("api_timeout", "error_rate", 15.0),
    ]

    def __init__(self, window_sec: float = 120.0):
        self.window_sec = window_sec
        self.events: deque = deque()
        self.links: Dict[str, CausalLink] = {}
        self._awaiting: Dict[str, float] = {}  # link_key -> deadline epoch for outcome check
        for cause, effect, window in self.SEED_LINKS:
            key = f"{cause}→{effect}"
            self.links[key] = CausalLink(cause, effect, window)

    def ingest(self, event: Dict):
        """Add a sensor event to the sliding window."""
        event = dict(event)
        event["_t"] = time.time()
        sensor = event.get("sensor", "unknown")

        # A confirmed downstream arrival resolves any pending prediction (learn() scores the hit).
        for key in [k for k, link in self.links.items()
                    if k in self._awaiting and link.effect_sensor == sensor]:
            self._awaiting.pop(key, None)
        self._check_misses(event["_t"])

        # Cross-sensor links: every prior different sensor is a potential cause
        for prior in self.events:
            prior_sensor = prior.get("sensor", "unknown")
            if prior_sensor == sensor:
                continue
            dt = event["_t"] - prior.get("_t", 0)
            if 0 < dt <= self.window_sec:
                self.learn(prior, event)

        self.events.append(event)
        self._prune()

    def _prune(self):
        cutoff = time.time() - self.window_sec
        while self.events and self.events[0].get("_t", 0) < cutoff:
            self.events.popleft()

    def chain(self, target_sensor: str, depth: int = 3) -> List[str]:
        """Walk backwards from target_sensor to find probable root causes."""
        chain = []
        current = target_sensor
        for _ in range(depth):
            best = None
            best_score = 0.0
            for key, link in self.links.items():
                if link.effect_sensor == current and link.score() > best_score:
                    best = link
                    best_score = link.score()
            if best is None or best_score < 0.1:
                break
            chain.append(f"{best.cause_sensor}→{best.effect_sensor} (score={best_score:.2f})")
            current = best.cause_sensor
        return list(reversed(chain))

    def explain(self, event: Dict) -> str:
        """Return a human-readable causal explanation for an event."""
        sensor = event.get("sensor", "unknown")
        chain = self.chain(sensor)
        if not chain:
            return ""
        return "causal chain: " + " → ".join(chain)

    def learn(self, cause_event: Dict, effect_event: Dict):
        """Reinforce or weaken a causal link based on observed pair."""
        cause_sensor = cause_event.get("sensor", "unknown")
        effect_sensor = effect_event.get("sensor", "unknown")
        key = f"{cause_sensor}→{effect_sensor}"
        dt = effect_event.get("_t", 0) - cause_event.get("_t", 0)
        if dt < 0 or dt > self.window_sec:
            return
        link = self.links.setdefault(key, CausalLink(cause_sensor, effect_sensor, self.window_sec))
        link.record(happened=True)
        logger.debug(f"Causal learn: {key} score={link.score():.2f}")

    def _check_misses(self, now: float):
        """Any prediction whose window expired without its effect arriving is a miss."""
        for key, deadline in list(self._awaiting.items()):
            if now >= deadline:
                link = self.links.get(key)
                if link is not None:
                    link.record(happened=False)
                self._awaiting.pop(key, None)

    def predict_next(self, sensor: str, min_score: float = 0.3) -> List[str]:
        """Return likely downstream effects for a sensor and arm miss-tracking deadlines."""
        now = time.time()
        self._check_misses(now)
        effects = []
        for key, link in self.links.items():
            if link.cause_sensor == sensor and link.score() >= min_score:
                effects.append(f"{link.effect_sensor} (score={link.score():.2f})")
                if key not in self._awaiting:
                    self._awaiting[key] = now + min(link.max_window_sec, self.window_sec)
        return effects

    def update(self):
        """Run one learning pass over the current event window."""
        events = list(self.events)
        for i in range(len(events)):
            for j in range(i + 1, len(events)):
                self.learn(events[i], events[j])
        logger.info(f"Causal update: {len(events)} events, {len(self.links)} links")
