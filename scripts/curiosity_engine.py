#!/usr/bin/env python3
"""Curiosity engine — ported from alfred-v2 (May 2026), modernized.

Source: /Users/mac/alfred-v2/phoenix/enterprise/curiosity_engine.py
(15,364 completed goals prove the design; dormant since June 6, 2026).

Ported: KnowledgeGap, LearningGoal, gap-scoring spirit (severity,
impact), goal generation from gaps.
REPLACED: the failure source. Alfred-v2 consumed alfred-era failure
events; the modern failure source is the inner diary (Box 7) — weak
entries (confidence < 0.5) ARE the failures. analyze_diary() groups
them by domain via the Box 8 taxonomy (harvest_domains.py, reused —
not duplicated).
NOT ported: curiosity_goals.db (15K rows) — alfred-v2 history, not
current state.

PROPOSED-ONLY: output is data/curiosity_goals.jsonl. This engine never
acts on its own — the human gate is unchanged. Stdlib only.
"""
import hashlib
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("YP_BASE_DIR", str(Path(__file__).resolve().parent.parent)))
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "scripts"))
from harvest_domains import DOMAINS  # noqa: E402,F401  (taxonomy, reused)
from harvest_targets import extract_terms, map_to_domain  # noqa: E402

DIARY = ROOT / "data" / "reading_room" / "query_diary.jsonl"
TARGETS = ROOT / "data" / "harvest_targets.jsonl"
OUT = ROOT / "data" / "curiosity_goals.jsonl"

WEAK_CONFIDENCE = 0.5
MIN_WEAK_PER_DOMAIN = 2
MAX_ACTIVE_GOALS = 5
GOAL_TTL_S = 7 * 86400
_SEV_RANK = {"critical": 4, "high": 3, "medium": 2, "low": 1}

def _goal_key(domain: str, target_file: str) -> str:
    return hashlib.sha256(f"{domain}:{target_file}".encode()).hexdigest()[:16]

def _age_s(created_at: str, now: float) -> float:
    try:
        return max(0.0, now - datetime.fromisoformat(str(created_at).replace("Z", "+00:00")).timestamp())
    except Exception:
        return 0.0


@dataclass
class KnowledgeGap:
    """Identified gap in the bird's knowledge (from diary weakness)."""
    domain: str
    description: str
    severity: str  # low, medium, high, critical
    impact_score: float  # 0-1
    discovery_method: str
    related_failures: list = field(default_factory=list)
    evidence_count: int = 0


@dataclass
class LearningGoal:
    """Self-generated learning objective (proposed only)."""
    description: str
    domain: str
    severity: str
    impact_score: float
    source: str
    status: str
    created_at: str
    note: str = ""
    target_file: str = ""
    metric: str = ""
    threshold: float = 0.5
    evidence_count: int = 0
    attempts: int = 0
    goal_id: str = ""


def analyze_diary(diary_path=DIARY):
    """Weak diary entries ARE the failures. Group by domain → gaps."""
    if not diary_path.exists():
        return []
    from collections import deque
    entries = []
    with open(diary_path) as f:
        for line in deque(f, maxlen=2000):  # Wave 3B: recent 2,000-entry window (90k+ full history took >120s)
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    # 2026-12-01 USER RULING: weakness is MEDIAN-RELATIVE (self-calibrating) —
    # the fixed 0.5 floor never triggers on the compressed confidence band.
    confs = sorted(e["confidence"] for e in entries if e.get("confidence") is not None)
    threshold = confs[len(confs) // 2] if confs else WEAK_CONFIDENCE
    weak = [e for e in entries
            if e.get("confidence") is not None and e["confidence"] < threshold]
    if not weak:
        return []

    by_domain = defaultdict(list)
    for e in weak:
        terms = extract_terms(e.get("query", ""))
        if terms:
            by_domain[map_to_domain(terms)].append(e)

    gaps = []
    for dom, eps in by_domain.items():
        if len(eps) < MIN_WEAK_PER_DOMAIN:
            continue
        severity = "critical" if len(eps) > 10 else ("high" if len(eps) > 5 else "medium")
        impact = min(1.0, len(eps) / 10)
        gaps.append(KnowledgeGap(
            domain=dom,
            description=f"Weak answers in {dom} ({len(eps)} low-confidence queries)",
            severity=severity,
            impact_score=impact,
            discovery_method="diary",
            related_failures=[e.get("query", "") for e in eps][:5],
            evidence_count=len(eps),
        ))
    return sorted(gaps, key=lambda g: g.impact_score, reverse=True)


def generate_learning_goals(gaps):
    """Goals from gaps, same spirit as alfred-v2. Cross-references
    Box 8 harvest targets when the domain matches (both proposed-only)."""
    proposed_domains = set()
    domain_targets = {}
    if TARGETS.exists():
        for line in open(TARGETS):
            try:
                t = json.loads(line)
                proposed_domains.add(t["domain"])
                domain_targets[t["domain"]] = str(t.get("target_file") or t.get("file") or t.get("path") or "data/reading_room/query_diary.jsonl")
            except Exception:
                pass
    goals = []
    for gap in gaps:
        note = ""
        if gap.domain in proposed_domains:
            note = "domain also has a proposed harvest target (Box 8 cross-reference)"
        target_file = domain_targets.get(gap.domain, "data/reading_room/query_diary.jsonl")
        goals.append(LearningGoal(
            description=f"Strengthen {gap.domain}: {gap.description}",
            domain=gap.domain,
            severity=gap.severity,
            impact_score=gap.impact_score,
            source="diary",
            status="proposed",
            created_at=datetime.now(timezone.utc).isoformat(),
            note=note,
            target_file=target_file,
            metric="domain_median_confidence",
            threshold=0.5,
            evidence_count=gap.evidence_count,
            goal_id=_goal_key(gap.domain, target_file),
        ))
    return goals


def main():
    gaps = analyze_diary()
    goals = generate_learning_goals(gaps)
    # 2026-12-13 fix (Goal #26 wipe): NEVER overwrite user-pinned / source=user goals
    # (previously open(OUT, "w") erased user orders on every yp-selfq run).
    import time as _t
    now = _t.time()
    pinned, history, seen = [], [], set()
    pinned_domains = set()
    pinned_active = 0
    if OUT.exists():
        try:
            import shutil
            shutil.copy2(OUT, str(OUT) + ".bak")
            for line in OUT.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    g = json.loads(line)
                except Exception:
                    continue
                is_pinned = g.get("source") == "user" or g.get("pinned") is True
                st = g.get("status", "proposed")
                if not is_pinned and st in ("proposed", "active", "pending") and _age_s(g.get("created_at", ""), now) > GOAL_TTL_S:
                    g["status"] = "expired"
                    g["closed_at"] = datetime.now(timezone.utc).isoformat()
                    g["close_reason"] = "7d TTL exceeded"
                    st = "expired"
                tf = g.get("target_file") or "data/reading_room/query_diary.jsonl"
                gid = g.get("goal_id") or _goal_key(g.get("domain", ""), tf)
                g["goal_id"] = gid
                if gid in seen:
                    continue
                if is_pinned or st in ("completed", "rejected", "expired"):
                    seen.add(gid)
                if is_pinned:
                    if g.get("domain") in pinned_domains:
                        continue
                    pinned.append(g)
                    pinned_domains.add(g.get("domain"))
                    if st in ("proposed", "active", "pending"):
                        pinned_active += 1
                elif st in ("completed", "rejected", "expired"):
                    history.append(g)
        except Exception as e:
            print(f"warning: could not read existing goals: {e}")
    kept = [g for g in goals if g.domain not in pinned_domains and g.goal_id not in seen]
    kept.sort(key=lambda g: (_SEV_RANK.get(g.severity, 0), g.impact_score, g.evidence_count), reverse=True)
    slots = max(0, MAX_ACTIVE_GOALS - pinned_active)
    active_new = kept[:slots]
    deferred_new = kept[slots:]
    for g in deferred_new:
        g.status = "deferred"
        g.note = (g.note + " | deferred: 5-active-goal cap").strip(" |")
    history = history[-100:]
    if not active_new and not pinned and not deferred_new and not history:
        print(f"diary analyzed: {len(gaps)} gaps, 0 goals — no goals proposed")
        return
    tmp = OUT.with_suffix(".jsonl.tmp")
    with open(tmp, "w") as f:
        for g in pinned:
            f.write(json.dumps(g) + "\n")
        for g in active_new + deferred_new:
            f.write(json.dumps(g.__dict__) + "\n")
        for g in history:
            f.write(json.dumps(g) + "\n")
    os.replace(tmp, OUT)
    print(f"diary analyzed: {len(gaps)} gaps → {len(pinned)} pinned + {len(active_new)} active (cap {MAX_ACTIVE_GOALS}) + {len(deferred_new)} deferred + {len(history)} closed → {OUT}")


if __name__ == "__main__":
    main()
