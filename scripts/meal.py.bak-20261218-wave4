#!/usr/bin/env python3
"""meal.py — one-command supervised meal for the Reading Room.
Suggest -> (you pick) -> fetch with --yes -> self-score -> update meals.json.
A meal is CLEAN iff: >=1 successful deep_fetch + breaker CLOSED throughout +
zero new ERROR audit lines + bench checksums unchanged. The daemon stays
unloaded by constitutional law; 3 clean meals + user ruling = the only path
to automation."""
import sys, json, hashlib, subprocess, time
from pathlib import Path

BASE = Path("/Users/mac/yellow_phoenix")
sys.path.insert(0, str(BASE)); sys.path.insert(0, str(BASE / "scripts"))
import closed_loop_reading_room as rm

MEALS = rm.SHELF / "meals.json"
BENCH = ["data/floats_5m.f16", "itq_model_512.npz"]

def _bench():
    out = {}
    for b in BENCH:
        out[b] = hashlib.sha256((BASE / b).read_bytes()).hexdigest()
    return out

def _meals():
    if MEALS.exists():
        return json.loads(MEALS.read_text())
    return {"clean_meals": 0, "history": []}

def _save(m):
    tmp = MEALS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(m, indent=1))
    import os; os.replace(tmp, MEALS)

def main():
    yes = "--yes" in sys.argv
    n = 5
    for a in sys.argv[1:]:
        if a.startswith("--n="):
            n = min(5, int(a.split("=")[1]))
    ok, reason = rm.gate()
    if not ok:
        print(f"REFUSED: {reason}"); return 1
    bench0 = _bench()
    audit0 = len(open(rm.AUDIT_LOG).readlines())
    err0 = sum(1 for l in open(rm.AUDIT_LOG) if '"ERROR"' in l)
    sug = rm.suggest_auto(k=5)
    print("tonight's menu (suggestions only):")
    for i, s in enumerate(sug[:n]):
        print(f"  [{i+1}] {s['pid']:20} hits={s['hits']}")
    if not yes:
        print("\nre-run with --yes to fetch the top N. Nothing fetched automatically.")
        return 0
    items = [{"pid": s["pid"], "idtype": "arxiv"} for s in sug[:n]]
    t0 = time.time()
    try:
        summary = rm.fetch_batch(items, limit=rm.MAX_FETCHES_PER_RUN)
    except Exception as e:
        print(f"fetch_batch error (payload missing): {e}")
        summary = None
    # feed what we shelved
    feed = subprocess.run([sys.executable, str(BASE / "scripts" / "reading_room_feed.py")],
                          capture_output=True, text=True)
    audit1 = len(open(rm.AUDIT_LOG).readlines())
    err1 = sum(1 for l in open(rm.AUDIT_LOG) if '"ERROR"' in l)
    # Score the meal with explicit failure reasons
    missing_payload = summary is None or not isinstance(summary, dict) or not summary
    if missing_payload:
        print("score payload missing or empty, treating as unknown")
        clean = False
        reasons = ["missing payload"]
    else:
        reasons = []
        shelved = summary.get("shelved", 0)
        breaker = summary.get("breaker")
        if shelved < 1:
            reasons.append("shelved < 1")
        if breaker != "CLOSED":
            reasons.append(f"breaker={breaker}")
        if err1 != err0:
            reasons.append(f"audit errors changed: {err0} -> {err1}")
        if _bench() != bench0:
            reasons.append("bench checksums changed")
        clean = len(reasons) == 0
    if not clean:
        print("meal NOT CLEAN, failing checks: " + ", ".join(reasons))
    m = _meals()
    m["history"].append({"ts": rm._now(),
                         "shelved": summary.get("shelved", 0) if isinstance(summary, dict) else 0,
                         "failed": summary.get("failed", 0) if isinstance(summary, dict) else 0,
                         "clean": clean,
                         "seconds": round(time.time() - t0)})
    m["clean_meals"] = sum(1 for h in m["history"] if h["clean"])
    _save(m)
    print(json.dumps(summary) if isinstance(summary, dict) else "{}")
    print(f"meal scored: {'CLEAN' if clean else 'NOT CLEAN'}")
    print(f"clean meals: {m['clean_meals']}/3 toward unattended")
    return 0 if missing_payload else (0 if clean else 1)

if __name__ == "__main__":
    sys.exit(main())
