#!/usr/bin/env python3
"""
curriculum.py — the last bridge (2026-12-01, user word: "wire the curriculum").
Turns the curiosity engine's learning goals into Reading Room study queries:
top goals -> pick_from_search (the room's own selector, logged for taste learning)
-> fetch_batch (legal-OA only, capped, exam-sealed, bench-excluded by the room's laws)
-> shelved for the next meal. PROPOSE-AND-FETCH within the room's constitution;
never touches index/bench. Loud failures (P27).
"""
import json
import sys
from pathlib import Path

BASE = Path("/root/yellow_phoenix")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "scripts"))
import closed_loop_reading_room as rm

GOALS = BASE / "data" / "curiosity_goals.jsonl"
TOP_N = 4          # goals studied per curriculum run
PICKS_PER_GOAL = 3  # candidate papers per goal


def domain_query(domain: str, description: str) -> str:
    """Translate an internal domain tag into a searchable query."""
    words = domain.replace("_", " ")
    for pre in ("cortex ", "stem "):
        if words.startswith(pre):
            words = words[len(pre):]
    stop = {"strengthen", "answers", "answer", "low-confidence", "confidence", "queries", "weak"}
    extra = " ".join(w for w in description.lower().split()
                     if len(w) > 4 and w not in stop and w not in words)[:40]
    return (words + " " + extra).strip()[:80]


def _coerce_weight(value):
    """Coerce a weight/severity value to float, or return None if impossible."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        mapping = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}
        return float(mapping.get(value.upper(), 0))
    return None


def normalize_goal(entry, index):
    """Normalize one goal entry to {id,text,weight,confidence,query_count,source_count};
    skip malformed entries with one warning per bad key."""
    if not isinstance(entry, dict):
        print(f"  warning: goal {index} is not an object, skipping", file=sys.stderr)
        return None
    status = entry.get("status")
    if status is not None and str(status).lower() not in ("proposed", "active", "pending"):
        return None  # Wave 3B: never re-study completed/expired/rejected/deferred goals
    bad = []
    raw_id = entry.get("id", entry.get("domain"))
    if raw_id is None:
        bad.append("id")
    else:
        id_val = str(raw_id)
    raw_text = entry.get("text", entry.get("description"))
    if raw_text is None:
        bad.append("text")
    else:
        text_val = str(raw_text)
    raw_weight = entry.get("weight", entry.get("severity"))
    weight_val = _coerce_weight(raw_weight)
    if weight_val is None:
        bad.append("weight")
    if bad:
        for key in bad:
            print(f"  warning: goal {index} missing/invalid '{key}', skipping", file=sys.stderr)
        return None
    raw_conf = entry.get("confidence", 1.0)
    try:
        conf_val = float(raw_conf)
    except (TypeError, ValueError):
        conf_val = 1.0
    raw_qc = entry.get("query_count", 0)
    try:
        qc_val = int(raw_qc)
    except (TypeError, ValueError):
        qc_val = 0
    raw_sc = entry.get("source_count", 0)
    try:
        sc_val = int(raw_sc)
    except (TypeError, ValueError):
        sc_val = 0
    return {"id": id_val, "text": text_val, "weight": weight_val,
            "confidence": conf_val, "query_count": qc_val, "source_count": sc_val}


def _leverage(goals):
    """Log the top 3 goals by query_count * (1 - confidence) / (1 + source_count)."""
    scored = []
    for g in goals:
        qc = g.get("query_count", 0)
        conf = g.get("confidence", 1.0)
        sc = max(0, g.get("source_count", 0))
        score = qc * (1.0 - conf) / (1.0 + sc)
        scored.append((score, g))
    scored.sort(key=lambda item: -item[0])
    top = scored[:3]
    if top:
        print("leverage: top goals by query_count*(1-confidence)/(1+source_count)")
        for score, g in top:
            print(f"  {score:.3f}  {g.get('id', '?')}  "
                  f"qc={g.get('query_count', 0)} conf={g.get('confidence', 1.0):.2f} "
                  f"src={g.get('source_count', 0)}")


def _leverage_rank(goals):
    """Score and sort goals by query_count * (1 - confidence) / (1 + source_count).
    Logs the top 3 once and returns the full sorted list of (score, goal) pairs."""
    scored = []
    for g in goals:
        qc = g.get("query_count", 0)
        conf = g.get("confidence", 1.0)
        sc = max(0, g.get("source_count", 0))
        score = qc * (1.0 - conf) / (1.0 + sc)
        scored.append((score, g))
    scored.sort(key=lambda item: -item[0])
    top = scored[:3]
    if top:
        print("leverage: top goals by query_count*(1-confidence)/(1+source_count)")
        for score, g in top:
            print(f"  {score:.3f}  {g.get('id', '?')}  "
                  f"qc={g.get('query_count', 0)} conf={g.get('confidence', 1.0):.2f} "
                  f"src={g.get('source_count', 0)}")
    return scored


def _diversify(goals):
    """Cap per-topic goal counts to prevent one noisy cluster from dominating.
    Buckets by goal id (topic/tag), keeps highest-weight entries up to
    max(1, ceil(n_goals / n_topics)) per bucket, drops the rest.
    Logs one summary line; returns the diversified list."""
    if not goals:
        return []
    topics = {}
    for g in goals:
        topic = g.get("id", "?")
        topics.setdefault(topic, []).append(g)
    n_goals = len(goals)
    n_topics = len(topics)
    if n_topics == 0:
        return []
    cap = max(1, (n_goals + n_topics - 1) // n_topics)  # ceil division
    kept = []
    dropped = 0
    # top_topic: topic with most goals before capping (the dominant one)
    top_topic = max(topics, key=lambda t: (len(topics[t]), sum(g["weight"] for g in topics[t])))
    for topic, bucket in topics.items():
        bucket_sorted = sorted(bucket, key=lambda g: -g["weight"])
        keep = bucket_sorted[:cap]
        kept.extend(keep)
        dropped += len(bucket_sorted) - len(keep)
    print(f"curriculum_diversify: kept={len(kept)} dropped={dropped} top_topic={top_topic}")
    return kept


def load_goals(path):
    """Load goals from a JSONL file, a JSON array, or a dict with a 'goals' key.
    Normalizes entries to {id,text,weight,confidence,query_count,source_count};
    returns [] on total parse failure."""
    try:
        raw = path.read_text()
    except Exception as e:
        print(f"warning: cannot read {path}: {e}", file=sys.stderr)
        return []
    if not raw.strip():
        return []
    entries = None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = None
    if data is not None:
        if isinstance(data, list):
            entries = data
        elif isinstance(data, dict):
            if "goals" in data:
                entries = data["goals"]
            else:
                entries = [data]
        else:
            print("warning: top-level JSON is not list/dict", file=sys.stderr)
            return []
        if not isinstance(entries, list):
            if isinstance(entries, dict):
                entries = [entries]
            else:
                print("warning: 'goals' payload is not a list", file=sys.stderr)
                return []
    else:
        entries = []
        for line_no, line in enumerate(raw.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"warning: line {line_no} invalid JSON: {e}", file=sys.stderr)
    normalized = []
    for i, entry in enumerate(entries):
        norm = normalize_goal(entry, i)
        if norm is not None:
            normalized.append(norm)
    return normalized


def main() -> int:
    ok, reason = rm.gate()
    if not ok:
        print(f"REFUSED: {reason}")
        return 1
    if not GOALS.exists():
        print("no curiosity goals yet — nothing to study")
        return 0
    goals = load_goals(GOALS)
    if not goals:
        print("curriculum: soft-unknown (no goals)")
        return 0
    _leverage_rank(goals)
    goals = _diversify(goals)
    goals = sorted(goals, key=lambda g: -g["weight"])[:TOP_N]
    print(f"curriculum: studying top {len(goals)} goals")

    shelved_total = 0
    for g in goals:
        q = domain_query(g.get("id", ""), g.get("text", ""))
        try:
            picks = rm.pick_from_search(q, k=PICKS_PER_GOAL)
        except Exception as e:
            print(f"  search failed for '{q}': {e}")
            continue
        if not picks:
            print(f"  '{q}': no candidates")
            continue
        items = []
        for p in picks:
            pid = str(p.get("pid") or p.get("id") or "")
            # 2026-12-13 fix: pick_from_search returns {pid, idtype, ...}, NOT oa_url.
            # deep_fetch resolves OA locations itself via resolve_oa_location(pid, idtype).
            if pid and not p.get("already_shelved"):
                items.append({"pid": pid, "idtype": p.get("idtype", "arxiv")})
        if not items:
            print(f"  '{q}': {len(picks)} candidates, all already shelved or empty")
            continue
        try:
            res = rm.fetch_batch(items, limit=PICKS_PER_GOAL)
            got = res.get("shelved", res.get("ok", 0)) if isinstance(res, dict) else 0
            shelved_total += got if isinstance(got, int) else 0
            print(f"  '{q}': shelved {got}")
        except Exception as e:
            print(f"  fetch failed for '{q}': {e}")
    print(f"curriculum complete: {shelved_total} new texts shelved for the next meal")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        import traceback
        tb_lines = traceback.format_exc().strip().splitlines()
        if tb_lines:
            print(tb_lines[-1], file=sys.stderr)
        print(f"curriculum: soft-unknown ({e})", file=sys.stderr)
        sys.exit(0)
