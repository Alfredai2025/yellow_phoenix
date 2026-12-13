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
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "scripts"))
from harvest_domains import DOMAINS  # noqa: E402,F401  (taxonomy, reused)
from harvest_targets import extract_terms, map_to_domain  # noqa: E402

DIARY = ROOT / "data" / "reading_room" / "query_diary.jsonl"
TARGETS = ROOT / "data" / "harvest_targets.jsonl"
OUT = ROOT / "data" / "curiosity_goals.jsonl"

WEAK_CONFIDENCE = 0.5
MIN_WEAK_PER_DOMAIN = 2


@dataclass
class KnowledgeGap:
    """Identified gap in the bird's knowledge (from diary weakness)."""
    domain: str
    description: str
    severity: str  # low, medium, high, critical
    impact_score: float  # 0-1
    discovery_method: str
    related_failures: list = field(default_factory=list)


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


def analyze_diary(diary_path=DIARY):
    """Weak diary entries ARE the failures. Group by domain → gaps."""
    if not diary_path.exists():
        return []
    entries = []
    with open(diary_path) as f:
        for line in f:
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
        ))
    return sorted(gaps, key=lambda g: g.impact_score, reverse=True)


def generate_learning_goals(gaps):
    """Goals from gaps, same spirit as alfred-v2. Cross-references
    Box 8 harvest targets when the domain matches (both proposed-only)."""
    proposed_domains = set()
    if TARGETS.exists():
        for line in open(TARGETS):
            try:
                proposed_domains.add(json.loads(line)["domain"])
            except Exception:
                pass
    goals = []
    for gap in gaps:
        note = ""
        if gap.domain in proposed_domains:
            note = "domain also has a proposed harvest target (Box 8 cross-reference)"
        goals.append(LearningGoal(
            description=f"Strengthen {gap.domain}: {gap.description}",
            domain=gap.domain,
            severity=gap.severity,
            impact_score=gap.impact_score,
            source="diary",
            status="proposed",
            created_at=datetime.now(timezone.utc).isoformat(),
            note=note,
        ))
    return goals


def main():
    gaps = analyze_diary()
    goals = generate_learning_goals(gaps)
    # 2026-12-13 fix (Goal #26 wipe): NEVER overwrite user-pinned / source=user goals
    # (previously open(OUT, "w") erased user orders on every yp-selfq run).
    pinned, pinned_domains = [], set()
    if OUT.exists():
        try:
            import shutil, time as _t
            shutil.copy2(OUT, str(OUT) + ".bak")
            for line in OUT.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    g = json.loads(line)
                except Exception:
                    continue
                if (g.get("source") == "user" or g.get("pinned") is True) and g.get("domain") not in pinned_domains:
                    pinned.append(g)
                    pinned_domains.add(g.get("domain"))
        except Exception as e:
            print(f"warning: could not preserve pinned goals: {e}")
    if not goals and not pinned:
        print(f"diary analyzed: {len(gaps)} gaps, 0 goals — no goals proposed")
        return
    kept = [g for g in goals if g.domain not in pinned_domains]
    with open(OUT, "w") as f:
        for g in pinned:
            f.write(json.dumps(g) + "\n")
        for g in kept:
            f.write(json.dumps(g.__dict__) + "\n")
    print(f"diary analyzed: {len(gaps)} gaps → {len(pinned)} pinned kept + {len(kept)} new goals → {OUT}")


if __name__ == "__main__":
    main()
