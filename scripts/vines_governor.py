#!/usr/bin/env python3
"""VINES GOVERNOR — the autonomic feeding loop.

Sense:   self-exam (hash vs vine R@1 vs oracle)
Decide:  below setpoint -> escalate profile (edge->standard->max);
         comfortably above -> de-escalate (hysteresis: 2 consecutive exams);
         candidate recall low -> flag the FINDING layer (hash side), not the vine
Act:     write data/vines/active_profile (bridge picks it up live);
         at max and still hungry -> log the byte-increase recommendation
Re-check: every run re-measures; all decisions land in health.jsonl.

Usage: python scripts/vines_governor.py [--setpoint 75] [--queries 500]
"""
import os, sys, json, argparse, subprocess, time

import os as _os
ROOT = _os.environ.get("YP_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

ORDER = ["edge", "standard", "max"]
AP = "data/vines/active_profile"


def current_profile():
    return open(AP).read().strip() if os.path.exists(AP) else "standard"


def ledger_tail(profile, n=4):
    if not os.path.exists("data/vines/health.jsonl"):
        return []
    rows = [json.loads(l) for l in open("data/vines/health.jsonl") if l.strip()]  # 2026-12-01 fix-all: skip empty/partial lines
    # 2026-12-02 brain_1796353766: guard missing 'profile' key
    filtered = []
    for r in rows:
        p = r.get('profile')
        if p is None:
            print(f"[governor] warning: health.jsonl entry missing 'profile' key, skipping: {json.dumps(r)[:100]}")
            continue
        if p == profile:
            filtered.append(r)
    return filtered[-n:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setpoint", type=float, default=75.0)
    ap.add_argument("--queries", type=int, default=500)
    ap.add_argument("--dry-run", action="store_true", help="notify-only: never write active_profile")
    args = ap.parse_args()
    profile = current_profile()
    print(f"[governor] current profile: {profile}  setpoint: {args.setpoint}")

    _raw = ""
    for attempt in range(2):
        _raw = subprocess.run(
            [sys.executable, "scripts/vines_selfexam.py", "--profile", profile,
             "--queries", str(args.queries)],
            capture_output=True, text=True).stdout
        if _raw.strip():
            break
        if attempt == 0:
            print("[governor] selfexam returned empty output, retrying in 3s...")
            time.sleep(3)
    if not _raw.strip():
        # 2026-12-01 fix-all: empty selfexam output after retry -> soft unknown
        print("[governor] selfexam returned empty output after retry — logging unknown and exiting 0")
        entry = {"ts": time.time(), "governor": True, "profile": profile,
                 "decision": "unknown", "note": "selfexam empty after retry",
                 "vines_r1": None, "setpoint": args.setpoint}
        with open("data/vines/health.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")
        sys.exit(0)
    r = json.loads(_raw)
    print(f"[governor] exam: hash {r['hash_r1']}%  vines {r['vines_r1']}%  cand {r['cand_recall']}%")

    decision = "hold"
    note = ""

    if r["cand_recall"] < 99.0:
        decision = "flag"
        note = ("FINDING-layer loss: candidate recall below 99%. The hash/shortlist "
                "needs attention (more hash bits or larger K), not the vine. "
                "Escalation paused until finding is restored.")
    elif r["vines_r1"] < args.setpoint:
        nxt = ORDER[min(ORDER.index(profile) + 1, 2)] if profile in ORDER else "standard"
        if nxt != profile:
            decision = f"escalate->{nxt}"
            if not args.dry_run:
                open(AP, "w").write(nxt + "\n")
            note = f"vines_r1 {r['vines_r1']} < setpoint {args.setpoint}: escalating to {nxt} (codes prebuilt, switch is live)"
        else:
            decision = "maxed"
            note = (f"already at max and vines_r1 {r['vines_r1']} < setpoint. "
                    f"Foundation equation: widen OPQ beyond 128B (rebuild max with "
                    f"opq=192) or accept the corpus-scale tax.")
    else:
        tail = ledger_tail(profile)
        comfy = [t for t in tail if t["vines_r1"] >= args.setpoint + 3.0]
        if profile != "edge" and len(comfy) >= 2:
            prev = ORDER[ORDER.index(profile) - 1]
            decision = f"deescalate->{prev}"
            if not args.dry_run:
                open(AP, "w").write(prev + "\n")
            note = f"vines_r1 {r['vines_r1']} comfortably above setpoint across exams: de-escalating to {prev} to free RAM"

    entry = {"ts": r["ts"], "governor": True, "profile": profile,
             "decision": decision, "note": note,
             "vines_r1": r["vines_r1"], "setpoint": args.setpoint}
    with open("data/vines/health.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
    if args.dry_run and decision not in ("hold", "unknown"):
        print(f"[governor] DRY-RUN (active_profile unchanged): {decision}")
        subprocess.run(["/root/yp_notify.sh", "YP VINES drift check (dry-run)", f"{profile}: {decision} — {note}"[:300]], capture_output=True, timeout=30)
    print(f"[governor] decision: {decision}")
    if note:
        print(f"[governor] note: {note}")

if __name__ == "__main__":
    main()
