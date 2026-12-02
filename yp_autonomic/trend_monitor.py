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
        self.baseline_path = baseline_path or "data/trend_baseline.json"  # 2026-12-02 upgrade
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

    def backfill_from_history(self, metrics_path: str = "/root/yp_state/metrics.jsonl",
                              db_path: str = None, hours: float = 48.0) -> int:
        """2026-12-02 upgrade: feed the organ from TODAY'S persistent history
        (snapshot timer rows + actions ledger), with real timestamps — so
        diagnose() sees the organism's actual week, not an empty soak window.
        Returns number of samples ingested."""
        import json as _j, os as _os, sqlite3 as _sq
        cutoff = time.time() - hours * 3600
        n = 0
        rows = []
        try:
            for line in open(metrics_path, encoding="utf-8", errors="replace"):
                try:
                    r = _j.loads(line)
                    ts = float(r.get("ts") or r.get("epoch") or 0)
                    if ts >= cutoff:
                        rows.append((ts, r))
                except Exception:
                    continue
        except Exception:
            return 0
        # errors + vetoes per hour from the actions ledger (bucketed)
        err_buckets, veto_buckets = {}, {}
        try:
            con = _sq.connect("file:" + (db_path or str(
                _os.path.join(_os.path.dirname(metrics_path), "..", "..",
                              "yellow_phoenix", "data", "yp_autonomic.db"))) + "?mode=ro", uri=True)
        except Exception:
            try:
                con = _sq.connect("file:/root/yellow_phoenix/data/yp_autonomic.db?mode=ro", uri=True)
            except Exception:
                con = None
        if con:
            try:
                for ts, _r in rows:
                    h = time.strftime("%Y-%m-%d %H", time.gmtime(ts))
                    if h not in err_buckets:
                        since_h = time.strftime("%Y-%m-%d %H:00:00", time.gmtime(ts))
                        until_h = time.strftime("%Y-%m-%d %H:59:59", time.gmtime(ts))
                        err_buckets[h] = con.execute(
                            "SELECT COUNT(*) FROM actions WHERE timestamp BETWEEN ? AND ? AND success=0",
                            (since_h, until_h)).fetchone()[0]
                        veto_buckets[h] = con.execute(
                            "SELECT COUNT(*) FROM actions WHERE timestamp BETWEEN ? AND ? "
                            "AND (error LIKE '%Governor veto%' OR error LIKE '%wolf-suppressed%')",
                            (since_h, until_h)).fetchone()[0]
                con.close()
            except Exception:
                pass
        prev = None
        for ts, r in rows:
            h = time.strftime("%Y-%m-%d %H", time.gmtime(ts))
            # rate keys for cumulative counters (a raw counter always 'rises')
            quiz_rate = drawer_delta = 0.0
            if prev is not None:
                dt_h = max((ts - prev[0]) / 3600.0, 0.01)
                quiz_rate = max(0.0, (float(r.get("quiz_entries") or 0) - prev[1]) / dt_h)
                drawer_delta = float(r.get("drawer") or 0) - prev[2]
            prev = (ts, float(r.get("quiz_entries") or 0), float(r.get("drawer") or 0))
            snap = {
                "_t": ts,
                "quiz_rate": quiz_rate,
                "drawer_delta": drawer_delta,
                "load": float(r.get("load") or 0),
                "mem_pct": float(r.get("mem") or r.get("mem_pct") or 0),
                "quiz_entries": float(r.get("quiz_entries") or 0),
                "drawer": float(r.get("drawer") or 0),
                "causal_chains": float(r.get("causal_links") or 0),
                "errors": float(err_buckets.get(h, 0)),
                "vetoes": float(veto_buckets.get(h, 0)),
            }
            self.samples.append(snap)
            n += 1
        self.window_sec = max(self.window_sec, hours * 3600)
        return n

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

        # 2026-12-02 upgrade: modern checks on today's keys (only fire when
        # the backfilled history carries them)
        if any("quiz_entries" in s for s in self.samples):
            _, quiz_dir = self.trend("quiz_rate", 6 * 3600)
            recent_q = [s.get("quiz_rate", 0) for s in list(self.samples)[-6:]]
            if recent_q and sum(recent_q) / len(recent_q) < 5:
                recs.append("Self-testing stalled (quiz rate near zero over recent rows) -> check selfq chain")
            _, load_dir = self.trend("load", 3 * 3600)
            if load_dir == "rising":
                recs.append("Load climbing over 3h -> identify the builder before it becomes pressure")
            _, err_dir2 = self.trend("errors", 6 * 3600)
            if err_dir2 == "rising":
                recs.append("Failed-action rate rising over 6h -> a sensor or actuator is degrading; see self-diagnosis")
            _, veto_dir = self.trend("vetoes", 6 * 3600)
            if veto_dir == "rising":
                recs.append("Immune refusals rising -> an upstream sensor is drifting toward wolf territory")
            _, drawer_dir = self.trend("drawer_delta", 12 * 3600)
            if drawer_dir == "rising":
                recs.append("Proposal drawer growing again -> dedup gate may have regressed")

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
