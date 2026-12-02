"""TrendMonitor — trend-aware, cross-signal diagnostic for soak testing."""

import time
import json
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

class TrendMonitor:
    """Lightweight trend engine. No heavy inference. Pure signal math."""

    def __init__(self, window_sec: float = 900.0, baseline_path: str = None):
        self.window_sec = window_sec
        self.samples: deque = deque()
        self.baseline = {}
        self.baseline_path = baseline_path or "logs/soak/monitor_baseline.json"
        self._load_baseline()

    def _load_baseline(self):
        p = Path(self.baseline_path)
        if p.exists():
            try:
                self.baseline = json.loads(p.read_text())
            except Exception:
                self.baseline = {}

    def _save_baseline(self):
        try:
            Path(self.baseline_path).write_text(json.dumps(self.baseline, indent=2))
        except Exception:
            pass

    def ingest(self, snapshot: dict):
        """snapshot = {rag_ok, court_blocks, court_passes, causal_chains, errors, stability}"""
        snap = dict(snapshot)
        snap["_t"] = time.time()
        self.samples.append(snap)
        self._prune()

    def _prune(self):
        cutoff = time.time() - self.window_sec
        while self.samples and self.samples[0].get("_t", 0) < cutoff:
            self.samples.popleft()

    def trend(self, key: str, span_sec: float = 300.0) -> Tuple[float, str]:
        """Return (slope_per_min, direction)."""
        now = time.time()
        recent = [s for s in self.samples if now - s.get("_t", 0) <= span_sec]
        if len(recent) < 3:
            return 0.0, "flat"
        half = len(recent) // 2
        early = sum(s.get(key, 0) for s in recent[:half]) / max(half, 1)
        late = sum(s.get(key, 0) for s in recent[half:]) / max(len(recent) - half, 1)
        span_min = span_sec / 60.0
        slope = (late - early) / span_min if span_min else 0.0
        if slope > 0.5:
            return slope, "rising"
        elif slope < -0.5:
            return slope, "falling"
        return slope, "flat"

    def correlate(self, cause_key: str, effect_key: str, lag_sec: float = 60.0) -> float:
        """Return correlation [-1, 1] between cause and effect with lag."""
        pairs = []
        for i, s in enumerate(self.samples):
            for j in range(i + 1, min(i + 10, len(self.samples))):
                dt = self.samples[j].get("_t", 0) - s.get("_t", 0)
                if 0 < dt <= lag_sec:
                    pairs.append((s.get(cause_key, 0), self.samples[j].get(effect_key, 0)))
        if len(pairs) < 3:
            return 0.0
        n = len(pairs)
        mx = sum(p[0] for p in pairs) / n
        my = sum(p[1] for p in pairs) / n
        num = sum((p[0] - mx) * (p[1] - my) for p in pairs)
        den = (sum((p[0] - mx) ** 2 for p in pairs) * sum((p[1] - my) ** 2 for p in pairs)) ** 0.5
        return num / den if den else 0.0

    def diagnose(self) -> List[str]:
        """Return ranked remediation suggestions."""
        recs = []

        _, rag_dir = self.trend("rag_ok", 300)
        if rag_dir == "falling":
            recs.append("RAG degrading → check YPEngine memory pressure or DB lock")

        _, causal_dir = self.trend("causal_chains", 300)
        if causal_dir == "falling":
            recs.append("Causal chains falling → event window may be too short or sensors silent")

        _, err_dir = self.trend("errors", 300)
        if err_dir == "rising":
            recs.append("Errors rising → immediate rollback recommended")

        c = self.correlate("rag_ok", "court_blocks", 120)
        if c < -0.6:
            recs.append(f"RAG↔Court anti-correlation ({c:.2f}) → RAG starvation causing court over-reaction")

        c = self.correlate("causal_chains", "stability", 120)
        if c > 0.7:
            recs.append(f"Causal↔Stability correlation ({c:.2f}) → causal engine is primary stability driver")

        if self.baseline:
            latest = self.samples[-1] if self.samples else {}
            base_stab = self.baseline.get("stability", 100)
            cur_stab = latest.get("stability", 100)
            if cur_stab < base_stab - 15:
                recs.append(f"Stability {cur_stab} vs baseline {base_stab} → regression detected")

        return recs if recs else ["All signals nominal"]

    def score(self) -> Tuple[int, str]:
        """Return (stability_score, verdict)."""
        if not self.samples:
            return 0, "no data"
        latest = self.samples[-1]
        stab = latest.get("stability", 0)
        recs = self.diagnose()
        if stab >= 90 and not any("rollback" in r for r in recs):
            return stab, "STABLE"
        elif stab >= 70 and len([r for r in recs if "→" in r]) <= 2:
            return stab, "MARGINAL"
        return stab, "UNSTABLE"

    def commit_baseline(self):
        """Save current stable state as baseline for future runs."""
        if self.samples:
            self.baseline = dict(self.samples[-1])
            self._save_baseline()
            return True
        return False
