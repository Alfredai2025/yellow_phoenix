#!/usr/bin/env python3
"""Harvest targets — reads the inner diary (Box 7) and PROPOSES a
shopping list of weak domains.

PROPOSED ONLY. This script never triggers a harvest by itself —
acting on the list happens only in a supervised meal with a human
watching (human gate unchanged).

Reads:  data/reading_room/query_diary.jsonl
        data/harvest_domains.py (taxonomy, ported from
        neuro_mesh_organizer.py BRAIN_REGIONS, red-phoenix May 2026)
Writes: data/harvest_targets.jsonl (domains with weakness >= 2,
        ranked weakest-first) — or NOTHING when there is no real
        signal. It never invents targets.

Stdlib only.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
from harvest_domains import DOMAINS  # noqa: E402

DIARY = ROOT / "data" / "reading_room" / "query_diary.jsonl"
OUT = ROOT / "data" / "harvest_targets.jsonl"

WEAK_CONFIDENCE = 0.5
MIN_WEAK_PER_DOMAIN = 2

STOPWORDS = {"the", "and", "of", "a", "in", "to", "for", "on", "with",
             "is", "are", "how", "what", "why", "can", "does"}


def extract_terms(query: str):
    return [t for t in re.split(r"[^a-z0-9_]+", query.lower())
            if t and t not in STOPWORDS and len(t) > 1]


def map_to_domain(terms):
    """exact keyword > exact keyword-token > word overlap; else 'misc'.
    Token-boundary matching only — raw substring caused morphological
    accidents ("structure" inside "microstructure")."""
    best, best_score = "misc", 0
    for d in DOMAINS:
        kws = d["keywords"]
        tokens = {tok for k in kws for tok in k.split("_")}
        score = 0
        for t in terms:
            if t in kws:
                score += 3                      # exact keyword
            elif t in tokens:
                score += 2                      # exact keyword token
            elif any(set(t.split("_")) & set(k.split("_")) for k in kws):
                score += 1                      # word overlap
        if score > best_score:
            best, best_score = d["id"], score
    return best


def main():
    if not DIARY.exists():
        print(f"diary not found at {DIARY} — no targets proposed")
        return
    entries = []
    with open(DIARY) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    weak = [e for e in entries
            if e.get("confidence") is not None and e["confidence"] < WEAK_CONFIDENCE]
    if not weak:
        print(f"diary has {len(entries)} entries, 0 weak — no targets proposed")
        return

    domains = defaultdict(lambda: {"topic_terms": set(), "weak_queries": 0,
                                   "first_seen": None, "last_seen": None})
    for e in weak:
        terms = extract_terms(e.get("query", ""))
        if not terms:
            continue
        dom = map_to_domain(terms)
        d = domains[dom]
        d["topic_terms"].update(terms)
        d["weak_queries"] += 1
        ts = e.get("ts")
        if ts:
            d["first_seen"] = ts if d["first_seen"] is None or ts < d["first_seen"] else d["first_seen"]
            d["last_seen"] = ts if d["last_seen"] is None or ts > d["last_seen"] else d["last_seen"]

    ranked = sorted(
        ((dom, d) for dom, d in domains.items() if d["weak_queries"] >= MIN_WEAK_PER_DOMAIN),
        key=lambda kv: kv[1]["weak_queries"], reverse=True)

    if not ranked:
        print(f"diary has {len(entries)} entries, {len(weak)} weak, "
              f"but no domain reaches {MIN_WEAK_PER_DOMAIN} — no targets proposed")
        return

    with open(OUT, "w") as f:
        for dom, d in ranked:
            f.write(json.dumps({
                "domain": dom,
                "topic_terms": sorted(d["topic_terms"]),
                "weak_queries": d["weak_queries"],
                "first_seen": d["first_seen"],
                "last_seen": d["last_seen"],
                "status": "proposed",
            }) + "\n")
    print(f"diary has {len(entries)} entries, {len(weak)} weak → "
          f"{len(ranked)} target domains proposed (weakest-first) → {OUT}")


if __name__ == "__main__":
    main()
