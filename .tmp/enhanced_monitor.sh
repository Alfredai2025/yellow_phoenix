#!/bin/bash
# Phase 4 FULL ENHANCED ADAPTIVE MONITOR
# Creates TrendMonitor, restarts soak, runs 15-min intelligence-aware diagnostic

set -o pipefail
cd ~/yellow_phoenix || exit 1

# ── 0. PRE-FLIGHT ──
TAG="pre-restart-enhanced-$(date +%s)"
git tag -a "$TAG" -m "Enhanced adaptive monitor pre-flight" 2>/dev/null || git tag "$TAG"
cp yp_autonomic/agent.py yp_autonomic/agent.py.pre-restart.bak
echo "=== Tag: $TAG | Backup: agent.py.pre-restart.bak ==="

# ── 1. CREATE TrendMonitor ──
cat > yp_autonomic/trend_monitor.py << 'PYEOF'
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
PYEOF

python3 -m py_compile yp_autonomic/trend_monitor.py && echo "TrendMonitor syntax OK" || exit 1

# ── 2. STOP OLD SOAK ──
OLD_PID=$(cat .pid_yp_autonomic 2>/dev/null || pgrep -f "yp_autonomic.orchestrator start" | head -1)
if [ -n "$OLD_PID" ]; then
    echo "Stopping soak PID $OLD_PID..."
    kill "$OLD_PID" 2>/dev/null
    sleep 3
    kill -0 "$OLD_PID" 2>/dev/null && kill -9 "$OLD_PID" 2>/dev/null
    echo "Stopped."
else
    echo "No running soak found."
fi

mkdir -p logs/soak/old
mv logs/soak/autonomic_*.log logs/soak/old/ 2>/dev/null || true

# ── 3. START NEW SOAK ──
echo "Starting soak..."
python3 -m yp_autonomic.orchestrator start > logs/soak/autonomic_$(date +%Y%m%d_%H%M%S).log 2>&1 &
NEW_PID=$!
echo "Soak PID: $NEW_PID"
sleep 2

if ! kill -0 $NEW_PID 2>/dev/null; then
    echo "ERROR: Soak died immediately."
    tail -n 20 "$(ls -t logs/soak/autonomic_*.log | head -1)" 2>/dev/null
    exit 1
fi

# ── 4. ADAPTIVE 15-MIN MONITOR WITH TrendMonitor ──
echo ""
echo "=== ENHANCED 15-MIN INTELLIGENCE-AWARE DIAGNOSTIC ==="
START=$(date +%s)
RAG_FIRST=0
RAG_FAILS=0
COURT_RESTART_LOW=0
COURT_OTHER=0
CAUSAL_CHAINS=0
CAUSAL_UPDATES=0
ERRORS=0
STABILITY=100
LAST_BRAIN=0

mkdir -p logs/soak
BASELINE="logs/soak/monitor_baseline.json"

while true; do
    NOW=$(date +%s)
    ELAPSED=$((NOW - START))
    [ $ELAPSED -ge 900 ] && break

    if ! kill -0 $NEW_PID 2>/dev/null; then
        echo ""
        echo "[$ELAPSED s] FATAL: Soak process died!"
        exit 1
    fi

    LOG=$(ls -t logs/soak/autonomic_*.log 2>/dev/null | head -1)
    if [ -n "$LOG" ] && [ -s "$LOG" ]; then
        RAG_TOTAL=$(grep -c "SemanticMemory" "$LOG" 2>/dev/null || echo 0)
        RAG_COLD=$(grep -c "RAG cold-start complete" "$LOG" 2>/dev/null || echo 0)
        RAG_ERR=$(grep -c "RAG query failed" "$LOG" 2>/dev/null || echo 0)
        COURT_B=$(grep -c "COURT BLOCKED" "$LOG" 2>/dev/null || echo 0)
        COURT_R=$(grep -c "COURT BLOCKED.*restart.*severity" "$LOG" 2>/dev/null || echo 0)
        COURT_P=$(grep -c "Court validation passed" "$LOG" 2>/dev/null || echo 0)
        CAUSAL_C=$(grep -c "causal chain" "$LOG" 2>/dev/null || echo 0)
        CAUSAL_U=$(grep -c "Causal update" "$LOG" 2>/dev/null || echo 0)
        ERR=$(grep -c "ERROR\|Traceback\|Exception" "$LOG" 2>/dev/null || echo 0)

        [ "$RAG_COLD" -gt 0 ] && [ "$RAG_FIRST" -eq 0 ] && RAG_FIRST=$ELAPSED
        [ "$RAG_ERR" -gt "$RAG_FAILS" ] && RAG_FAILS=$RAG_ERR
        COURT_OTHER=$((COURT_B - COURT_R))
        CAUSAL_CHAINS=$CAUSAL_C
        CAUSAL_UPDATES=$CAUSAL_U
        ERRORS=$ERR

        STABILITY=100
        [ "$RAG_FAILS" -gt 0 ] && STABILITY=$((STABILITY - RAG_FAILS * 15))
        [ "$ERRORS" -gt 0 ] && STABILITY=$((STABILITY - ERRORS * 25))
        [ "$COURT_OTHER" -gt 3 ] && STABILITY=$((STABILITY - (COURT_OTHER - 3) * 10))
        [ "$CAUSAL_CHAINS" -eq 0 ] && [ "$ELAPSED" -gt 300 ] && STABILITY=$((STABILITY - 10))
        [ "$STABILITY" -lt 0 ] && STABILITY=0

        [ "$STABILITY" -ge 90 ] && STATUS="✓" || { [ "$STABILITY" -ge 70 ] && STATUS="⚠" || STATUS="✗"; }

        printf "\r[%3ds] RAGcold:%ds|Err:%d|Court:%d/%d|Causal:%d/%d|Score:%d/100 %s" \
            $ELAPSED $RAG_FIRST $ERRORS $COURT_R $COURT_OTHER $CAUSAL_CHAINS $CAUSAL_UPDATES $STABILITY "$STATUS"

        if [ $((ELAPSED % 60)) -eq 0 ] && [ "$ELAPSED" -gt 0 ] && [ "$ELAPSED" -ne "$LAST_BRAIN" ]; then
            LAST_BRAIN=$ELAPSED
            python3 -c "
import sys, json
sys.path.insert(0, '.')
from yp_autonomic.trend_monitor import TrendMonitor

mb = TrendMonitor(baseline_path='logs/soak/monitor_baseline.json')
mb.ingest({
    'rag_ok': $RAG_TOTAL,
    'court_blocks': $COURT_B,
    'court_passes': $COURT_P,
    'causal_chains': $CAUSAL_CHAINS,
    'errors': $ERRORS,
    'stability': $STABILITY
})

score, verdict = mb.score()
recs = mb.diagnose()
print(f'\n[DIAG] Score:{score} Verdict:{verdict}')
for r in recs[:3]:
    print(f'  → {r}')

for key in ['rag_ok', 'causal_chains', 'errors']:
    slope, direction = mb.trend(key, 300)
    if direction != 'flat':
        print(f'  📈 {key}: {direction} ({slope:+.2f}/min)')

c1 = mb.correlate('rag_ok', 'court_blocks', 120)
c2 = mb.correlate('causal_chains', 'stability', 120)
if abs(c1) > 0.3:
    print(f'  🔗 RAG↔Court correlation: {c1:.2f}')
if abs(c2) > 0.3:
    print(f'  🔗 Causal↔Stability correlation: {c2:.2f}')

if mb.baseline:
    base = mb.baseline.get('stability', 100)
    if score < base - 10:
        print(f'  ⚠ Baseline regression: {score} vs {base}')
" 2>/dev/null
        fi
    fi
    sleep 10
done

echo ""
echo ""
echo "=== FINAL 15-MIN INTELLIGENCE REPORT ==="
LOG=$(ls -t logs/soak/autonomic_*.log 2>/dev/null | head -1)

echo "RAG cold-start: ${RAG_FIRST}s (expect <60s)"
echo "RAG failures: $RAG_FAILS (expect 0)"
echo "Court blocks (restart/low-sev): $COURT_R (expect >0)"
echo "Court blocks (other): $COURT_OTHER (expect <3)"
echo "Causal chains: $CAUSAL_CHAINS (expect >0 after 5min)"
echo "Causal updates: $CAUSAL_UPDATES (expect >0)"
echo "Errors: $ERRORS (expect 0)"
echo "STABILITY SCORE: $STABILITY/100"

python3 -c "
import sys
sys.path.insert(0, '.')
from yp_autonomic.trend_monitor import TrendMonitor
mb = TrendMonitor(baseline_path='logs/soak/monitor_baseline.json')
score, verdict = mb.score()
recs = mb.diagnose()
print(f'\nTrendMonitor Verdict: {verdict} (Score {score})')
for r in recs[:5]:
    print(f'  → {r}')
if verdict == 'STABLE':
    print('Committing baseline...')
    if mb.commit_baseline():
        print('Baseline saved for next run.')
" 2>/dev/null

echo ""
if [ "$STABILITY" -ge 85 ] && [ "$ERRORS" -eq 0 ]; then
    echo ">>> VERDICT: STABLE — paste Phase 1 build block"
elif [ "$STABILITY" -ge 70 ] && [ "$ERRORS" -eq 0 ]; then
    echo ">>> VERDICT: MARGINAL — investigate diagnostics above, then decide"
else
    echo ">>> VERDICT: UNSTABLE — rollback recommended"
    echo "Rollback: git checkout yp_autonomic/agent.py && git checkout yp_autonomic/semantic_memory.py && git checkout yp_autonomic/cortex/causal.py && kill $NEW_PID"
fi

echo ""
echo "Last 10 log lines:"
tail -n 10 "$LOG"
