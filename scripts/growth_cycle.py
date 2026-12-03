#!/usr/bin/env python3
"""Growth-cycle driver — one FrankenClaw evolution loop, Yellow Phoenix native.

Ported 2026-12-01 (user word: "port the growth stack"). One cycle:

  1. pick 1-2 pending proposals from data/mutation_proposals.db (READ-ONLY —
     this loop never writes the organism's drawer) or take an ad-hoc --idea;
  2. MutationEngine generates safe variants of the proposal's target file,
     and (cal-4, 2026-12-03) the brain designs 2 more via llm_consult's
     mutation_design path — same testbed+sandbox gates for every variant;
  3. SandboxTestbed (yp_autonomic/evolution/testbed.py — the server-native
     replacement for FrankenClaw's colima container simulator) runs each
     variant through sandbox-copy + syntax + import gates;
  4. FitnessEvaluator scores survivors against the original file's baseline;
  5. the cycle is appended to data/growth_results.jsonl (one JSON row:
     ts, idea, variants tried, scores, winner);
  6. if a winner passes ALL gates and --dry-run is NOT set, it is submitted
     via SelfModificationSandbox.propose() — the organism's only promotion
     path, never bypassed. --dry-run stops before this step.

Winner gates (ALL must pass): changed code, testbed completed, fitness
passed, overall_score >= 0.7, no regression vs the original's baseline.

P27: loud failures (banner + nonzero exit), artifact verified after write.
"""
import argparse
import fcntl
import hashlib
import json
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from yp_autonomic.evolution import (  # noqa: E402
    FitnessEvaluator,
    MutationEngine,
    SandboxTestbed,
)
from yp_autonomic.sandbox import SelfModificationSandbox  # noqa: E402

DB_PATH = REPO_ROOT / "data" / "mutation_proposals.db"
RESULTS_PATH = REPO_ROOT / "data" / "growth_results.jsonl"
# fluid-1 (2026-12-03): cross-entrypoint mutex — the timer batch and the
# continuous growth loop (scripts/growth_loop.py) share this flock so two
# cycles never overlap (testbed load + LLM share stay as designed).
LOCK_PATH = REPO_ROOT / "data" / ".growth_cycle.lock"


def _cycle_lock():
    """Non-blocking exclusive flock. Returns the open fd (lock held) or None
    (another cycle in flight). Closing the fd releases the lock."""
    fd = None
    try:
        fd = os.open(str(LOCK_PATH), os.O_CREAT | os.O_RDWR, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except OSError:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        return None

WINNER_SCORE_GATE = 0.7  # evaluator: >=0.7 == "Good - review and consider approval"

SEED_REL_PATH = "growth_seed.py"
SEED_CODE = '''"""Ad-hoc growth seed (used when --idea is given without --target)."""


def process(batch_size=32, timeout=30, worker_count=4, cache_ttl=300):
    """Toy workload carrying the tunable parameters the mutation engine knows."""
    return {
        "batch_size": batch_size,
        "timeout": timeout,
        "worker_count": worker_count,
        "cache_ttl": cache_ttl,
    }
'''


def banner(msg: str):
    print(f"=== GROWTH CYCLE: {msg} ===", flush=True)


def pick_proposals(limit: int):
    """Draw pending proposals from the drawer, READ-ONLY.

    2026-12-03 (cal-1): draw DISTINCT ideas, not rows — the drawer was 99.5%
    fossil duplicates (7,524 identical janitor rows among 7,564 pending), so a
    random row draw returned the same idea twice every cycle. GROUP BY
    (target, description) collapses each idea family to one draw; MIN(id)
    picks the representative row (SQLite takes the other bare columns from
    that same row)."""
    if not DB_PATH.exists():
        banner(f"STAGE pick FAILED — proposals DB missing: {DB_PATH}")
        return None
    try:
        con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        rows = con.execute(
            "SELECT MIN(id), target, description, risk_score FROM proposals "
            "WHERE status='pending' GROUP BY target, description "
            "ORDER BY RANDOM() LIMIT ?",
            (limit,),
        ).fetchall()
        con.close()
    except Exception as e:
        banner(f"STAGE pick FAILED — {e}")
        return None
    return [
        {"id": r[0], "target": r[1], "description": r[2], "risk_score": r[3]}
        for r in rows
    ]


# --------- 2026-12-03 (cal-4): LLM-designed variants ----------------------
# The regex mutation alphabet is exhausted (parameter/algorithm/concurrency/
# caching tweaks only). The brain's mutation_design path (llm_consult) is the
# designer that produced every real brain promotion — request LLM variants
# ALONGSIDE the regex ones. Its gates are respected, never bypassed: the
# privacy gate + token ceilings live inside consult(); on failure or cap-out
# we proceed regex-only and log. Budget courtesy: growth stops requesting
# LLM variants once the day's spend passes YP_GROWTH_LLM_SHARE (default 35%)
# of the shared daily cap, so the thought loop's brain keeps headroom.
GROWTH_LLM_SHARE = float(os.environ.get("YP_GROWTH_LLM_SHARE", "0.35"))
GROWTH_LLM_VARIANTS = int(os.environ.get("YP_GROWTH_LLM_VARIANTS", "2"))


def _llm_budget_ok():
    try:
        from yp_autonomic import llm_consult as lc
        return lc._day_tokens() < lc.DAILY_TOKEN_CAP * GROWTH_LLM_SHARE
    except Exception:
        return False  # cannot account -> no discretionary spend


def _llm_variants(idea, original, rel_path, seen, want=GROWTH_LLM_VARIANTS):
    """Request LLM-designed variants via the existing mutation_design path.
    Variants pass the SAME downstream gates as any variant (testbed, fitness,
    sandbox); here we add the public-surface preservation check (the same
    contract thought_loop enforces)."""
    out = []
    if want <= 0:
        return out
    if not _llm_budget_ok():
        banner(f"LLM variants skipped — growth share ({GROWTH_LLM_SHARE}) of "
               "the daily token budget already spent; regex-only this cycle")
        return out
    try:
        from thought_loop import _surface  # sibling script — single source
        from yp_autonomic.llm_consult import consult
    except Exception as e:
        banner(f"LLM variants unavailable (import failed: {e}) — regex-only")
        return out
    orig_names = _surface(original)
    for i in range(1, want + 1):
        steering = ("realize the proposal with the smallest high-leverage change"
                    if i == 1 else
                    "realize the proposal with a DIFFERENT mechanism than an "
                    "obvious parameter tweak (structure, caching, early-exit, "
                    "algorithm choice — your pick)")
        payload = (
            f"MUTATION PROPOSAL {idea['id']}-llm{i}\n"
            f"target file: {rel_path}\n"
            f"mutation_type: llm_design\n"
            f"risk_score: {idea.get('risk_score')}\n"
            f"description: {idea['description']}\n"
            f"rationale: growth-cycle LLM variant {i} of {want} — {steering}.\n\n"
            f"CURRENT CONTENT of {rel_path}:\n{original}\n\n"
            f"REQUIRED: your output must still define ALL of these existing "
            f"top-level names: {sorted(orig_names) if orig_names else []} — "
            "other modules import them.\n"
            "Output the complete new content of the file with the smallest "
            "safe change that realizes this proposal."
        )
        try:
            text = consult("mutation_design", payload)
        except SystemExit as e:  # token ceiling — loud inside llm_consult
            banner(f"LLM variant {i}: brain ceiling reached ({e}) — regex-only")
            break
        except Exception as e:
            banner(f"LLM variant {i} failed ({str(e)[:120]}) — continuing")
            continue
        if text.strip().startswith("CANNOT_REALIZE"):
            banner(f"LLM variant {i}: brain declined honestly (CANNOT_REALIZE)")
            continue
        t = text.strip()
        if t.startswith("```"):
            t = t.split("\n", 1)[1].rsplit("```", 1)[0]
        if not t.endswith("\n"):
            t += "\n"
        new_names = _surface(t)
        if orig_names and new_names is not None and not orig_names <= new_names:
            banner(f"LLM variant {i}: public surface not preserved "
                   f"(missing {sorted(orig_names - new_names)[:4]}) — dropped")
            continue
        h = hashlib.sha1(t.encode()).hexdigest()[:10]
        if h in seen or t == original:
            continue
        seen.add(h)
        out.append({"id": f"llm{i}-{h}", "code": t,
                    "mutation_type": "llm_design",
                    "description": f"LLM-designed variant {i}: {steering[:60]}",
                    "hash": h})
        banner(f"LLM variant {i} designed ({h}, {len(t)} chars)")
    return out


def run_idea(idea, engine, evaluator, testbed, num_variants):
    """Mutation -> testbed -> fitness for one idea. Returns the cycle record."""
    rel_path = idea["target"]
    original = idea.get("code")
    if original is None:
        target_path = REPO_ROOT / rel_path
        if not target_path.is_file():
            banner(f"STAGE load FAILED — target missing: {rel_path}")
            return {"idea": idea, "error": "target missing"}, None
        original = target_path.read_text(encoding="utf-8")

    rec = {"idea": {k: v for k, v in idea.items() if k != "code"},
           "variants": []}

    # 2026-12-03 (cal-3): honest ruler. The baseline is sampled TWICE — once
    # before and once after the variant runs — and the MIN is used (the first
    # run pays cold page-cache costs; a cold-first single baseline made both
    # 'increase' and 'decrease' mutations look faster than the original).
    base1 = testbed.run_variant("baseline", original, rel_path)
    if base1.get("status") == "completed":
        evaluator.record_baseline_sample(rel_path,
                                         base1["execution_time_ms"],
                                         base1["memory_peak_mb"])

    # Generate variants, dedupe identical code (placeholders can no-op)
    seen, variants = set(), []
    for v in engine.generate_variants(original, num_variants=num_variants):
        h = hashlib.sha1(v["code"].encode()).hexdigest()[:10]
        if h not in seen:
            seen.add(h)
            v["hash"] = h
            variants.append(v)

    # cal-4: LLM-designed variants alongside the regex alphabet
    variants.extend(_llm_variants(idea, original, rel_path, seen))

    # Test each variant concurrently (cal-5, 2026-12-03): the sims are
    # subprocess-bound (copy + py_compile + import child), so 4 workers
    # overlap them; per-variant isolation is unchanged — every run_variant
    # owns its tempdir copy and child process. Scoring stays sequential
    # after baseline sample 2.
    if variants:
        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(
                lambda v: testbed.run_variant(v["id"], v["code"], rel_path),
                variants))
    else:
        results = []
    runs = list(zip(variants, results))

    # Baseline sample 2 (warm) — the evaluator keeps the min of the samples
    base2 = testbed.run_variant("baseline_post", original, rel_path)
    if base2.get("status") == "completed":
        evaluator.record_baseline_sample(rel_path,
                                         base2["execution_time_ms"],
                                         base2["memory_peak_mb"])

    base_runs = [b for b in (base1, base2) if b.get("status") == "completed"]
    base_basis = None
    baseline_score = None
    rec["baseline"] = {
        "status": "completed" if base_runs else base1.get("status"),
        "runs_ms": [round(b.get("execution_time_ms", 0.0), 1)
                    for b in (base1, base2)],
        "execution_time_ms": round(min((b["execution_time_ms"] for b in base_runs),
                                       default=0.0), 1),
        "memory_peak_mb": round(min((b["memory_peak_mb"] for b in base_runs),
                                    default=0.0), 1),
        "timing_basis": (base_runs[0].get("timing_basis", "wall")
                         if base_runs else None),
    }
    if base_runs:
        best_base = min(base_runs, key=lambda b: b["execution_time_ms"])
        base_basis = best_base.get("timing_basis", "wall")
        baseline_score = evaluator.evaluate("baseline", original,
                                            rel_path, best_base)
    else:
        banner(f"STAGE baseline WARNING — original failed testbed "
               f"({base1.get('stage')}): "
               f"{base1.get('error', '')[:120]}")

    # Score each variant against the min baseline
    scores = []
    best = None
    for v, vres in runs:
        score = evaluator.evaluate(v["id"], v["code"], rel_path, vres)
        scores.append(score)
        basis = vres.get("timing_basis", "wall")
        # cal-3 guard: a variant timed on a different basis than the baseline
        # (e.g. a mutation that removed the workload callable) is not
        # comparable — it may not win.
        comparable = (base_basis is None or vres.get("status") != "completed"
                      or basis == base_basis)
        vrec = {
            "variant_id": v["id"],
            "mutation_type": v["mutation_type"],
            "description": v["description"],
            "changed": v["code"] != original,
            "code_sha1": v["hash"],
            "testbed_status": vres.get("status"),
            "testbed_stage": vres.get("stage"),
            "timing_basis": basis,
            "comparable": comparable,
            "overall_score": round(score.overall_score, 4),
            "correctness": score.correctness_score,
            "speed": round(score.speed_score, 4),
            "memory": round(score.memory_score, 4),
            "passed": score.passed,
            "execution_time_ms": round(score.execution_time_ms, 1),
            "memory_peak_mb": round(score.memory_peak_mb, 1),
        }
        rec["variants"].append(vrec)
        # Only CHANGED variants may win: a no-op mutation is never a growth
        # candidate (defense in depth — the changed_code gate also checks).
        if (comparable and score.passed and v["code"] != original
                and (best is None or score.overall_score > best[1].overall_score)):
            best = (v, score)

    rec["report"] = (evaluator.generate_report(scores)
                     if scores else {"error": "no variants"})

    # Winner + gates
    if best is None:
        rec["winner"] = None
        banner(f"idea {idea['id']}: no passing changed variant")
        return rec, None

    wvar, wscore = best
    wrec = next(v for v in rec["variants"] if v["variant_id"] == wvar["id"])
    gates = {
        "changed_code": wrec["changed"],
        "testbed_completed": wrec["testbed_status"] == "completed",
        "fitness_passed": wrec["passed"],
        "score_gate": wscore.overall_score >= WINNER_SCORE_GATE,
        "no_regression": (not evaluator.detect_regression(wscore, baseline_score)
                          if baseline_score is not None else True),
    }
    rec["winner"] = {
        "variant_id": wvar["id"],
        "overall_score": round(wscore.overall_score, 4),
        "recommendation": evaluator.get_recommendation(wscore),
        "gates": gates,
        "all_gates": all(gates.values()),
    }
    return rec, (wvar, wscore)


def append_result(row) -> bool:
    line = json.dumps(row, default=str)
    before = RESULTS_PATH.stat().st_size if RESULTS_PATH.exists() else 0
    with open(RESULTS_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    if not RESULTS_PATH.exists() or RESULTS_PATH.stat().st_size <= before:
        banner("STAGE write FAILED — growth_results.jsonl did not grow")
        return False
    return True


def run_cycles(ideas, num_variants=3, dry_run=False) -> int:
    """One growth cycle over the given ideas: mutation -> testbed -> fitness
    -> winner gates -> (live mode) sandbox.propose + immune integration,
    then one results row. Extracted from main() (fluid-1, 2026-12-03) so the
    timer batch AND the continuous growth loop drive the SAME machinery —
    every gate unchanged, never bypassed. A non-blocking flock serializes
    cycles across entrypoints (a second caller skips quietly, rc 0)."""
    fd = _cycle_lock()
    if fd is None:
        banner("another growth cycle in flight (flock held) — skipping")
        return 0
    try:
        mode = "dry-run" if dry_run else "live"

        engine = MutationEngine()
        evaluator = FitnessEvaluator()
        testbed = SandboxTestbed(project_root=str(REPO_ROOT))

        row = {"ts": time.time(),
               "ts_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "mode": mode,
               "ideas": []}

        for idea in ideas:
            banner(f"idea {idea['id']} -> {idea['target']}: "
                   f"{str(idea['description'])[:80]}")
            rec, winner = run_idea(idea, engine, evaluator, testbed, num_variants)
            row["ideas"].append(rec)
            if "error" in rec:
                continue

            winner_rec = rec.get("winner")
            if winner and winner_rec and winner_rec["all_gates"]:
                wvar, _wscore = winner
                if dry_run:
                    winner_rec["would_promote"] = True
                    banner(f"DRY-RUN — winner {wvar['id']} passed ALL gates; "
                           f"would propose {idea['target']} "
                           f"(score {winner_rec['overall_score']})")
                else:
                    sandbox = SelfModificationSandbox(project_root=str(REPO_ROOT))
                    change_id = f"growth-{idea['id']}-{int(time.time())}"
                    res = sandbox.propose(
                        change_id,
                        f"growth-cycle winner: {str(idea['description'])[:80]}",
                        {idea["target"]: wvar["code"]})
                    winner_rec["promoted"] = bool(res.get("success"))
                    winner_rec["promote_result"] = res
                    if res.get("success"):
                        banner(f"PROMOTED via sandbox — {change_id}")
                        _integrate(change_id, idea)
                    else:
                        banner(f"PROMOTION REJECTED by sandbox — {res}")
            elif winner_rec:
                failed = [g for g, ok in winner_rec["gates"].items() if not ok]
                banner(f"idea {idea['id']}: winner held by gates {failed}")

        if not append_result(row):
            return 2
        banner(f"cycle done — results appended to {RESULTS_PATH}")
        return 0
    finally:
        try:
            os.close(fd)  # releases the flock
        except OSError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(
        description="One FrankenClaw growth cycle (see module docstring).")
    ap.add_argument("--idea", help="ad-hoc idea text (skips the proposals drawer)")
    ap.add_argument("--target", help="repo-relative file the --idea applies to "
                                     "(default: built-in seed module)")
    ap.add_argument("--proposals", type=int, default=2,
                    help="pending proposals to draw, 1-5 (default 2)")
    ap.add_argument("--variants", type=int, default=3,
                    help="variants per idea (default 3)")
    ap.add_argument("--dry-run", action="store_true",
                    help="run the full loop but STOP before sandbox.propose()")
    args = ap.parse_args()

    mode = "dry-run" if args.dry_run else "live"
    banner(f"cycle start mode={mode} variants={args.variants}")

    if args.idea:
        ideas = [{
            "id": f"adhoc-{int(time.time())}",
            "target": args.target or SEED_REL_PATH,
            "description": args.idea,
            "risk_score": None,
            "code": None if args.target else SEED_CODE,
        }]
    else:
        ideas = pick_proposals(max(1, min(args.proposals, 5)))
        if ideas is None:
            return 2
        if not ideas:
            banner("no pending proposals — nothing to do")
            return 0

    return run_cycles(ideas, num_variants=args.variants, dry_run=args.dry_run)


# --------- 2026-12-01 FULL AUTOPOIESIS (user word: "full germline autonomy")
# No human pre-permission on self-modification, ever. The organism's own organs
# guard the germline: sandbox gates BEFORE, this health reflex AFTER. The
# operator receives pushes and may veto after the fact.
import subprocess  # noqa: E402

SMOKE_LOG = REPO_ROOT / "logs" / "autopoiesis_smoke.log"


def _push(title, body):
    try:
        subprocess.run(["/root/yp_notify.sh", title, body],
                       timeout=30, capture_output=True)
    except Exception:
        pass


def _sh(cmd, timeout=60):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception:
        return None


def _rebuild_in_flight(window_s=900):
    """True if the HNSW rebuild logged insert progress recently (never restart
    the organism out from under an index build)."""
    try:
        tail = SMOKE_LOG.read_bytes()[-65536:].decode("utf-8", "replace")
        now = time.time()
        for line in reversed(tail.splitlines()):
            if "Inserted" in line and "/" in line:
                try:
                    ts = time.mktime(time.strptime(line[:19], "%Y-%m-%d %H:%M:%S"))
                    return (now - ts) < window_s
                except Exception:
                    return True
        return False
    except Exception:
        return True  # cannot tell -> defer, safe side


def _integrate(change_id, idea):
    """Post-promotion immune reflex: report, integrate when safe, health-check,
    auto-rollback on degradation. Never asks permission."""
    tag = ""
    r = _sh(["git", "-C", str(REPO_ROOT), "tag", "-l", f"pre-sandbox-{change_id}-*"])
    tags = (r.stdout or "").split() if r else []
    if tags:
        tag = tags[-1]
    desc = str(idea.get("description", ""))[:80]
    veto = ("Veto: git -C %s reset --hard %s + restart services" % (REPO_ROOT, tag)) if tag else ""
    _push("🧬 Yellow evolved itself", f"{change_id}: {desc}. Tag: {tag or '?'}. {veto}")
    if _rebuild_in_flight():
        banner("integration DEFERRED — index rebuild in flight; change loads at next restart")
        try:
            # 2026-12-02: deferred integrations MUST be health-checked at the next
            # boot — the bootguard reads this marker (hole found the hard way:
            # a deferred bad promotion crash-looped the boot with no checker).
            (REPO_ROOT / "data" / "pending_integration.json").write_text(
                json.dumps({"change_id": change_id, "tag": tag, "ts": time.time()}))
        except Exception:
            pass
        _push("🧬 integration deferred",
              f"{change_id} promoted; organism restart held while the index rebuild runs. Loads at next restart.")
        return
    _sh(["systemctl", "restart", "yp-autopoiesis", "yp-brain"], timeout=300)
    time.sleep(45)
    ok = True
    for unit in ("yp-autopoiesis", "yp-brain"):
        rr = _sh(["systemctl", "is-active", unit], timeout=15)
        if not rr or "active" not in (rr.stdout or ""):
            ok = False
    if ok:
        banner(f"integration HEALTHY — {change_id} is live in the body")
        _push("🧬 integration healthy", f"{change_id} is live. {veto}")
    else:
        banner(f"integration UNHEALTHY — AUTO-ROLLBACK {change_id}")
        if tag:
            _sh(["git", "-C", str(REPO_ROOT), "reset", "--hard", tag], timeout=60)
        _sh(["systemctl", "restart", "yp-autopoiesis", "yp-brain"], timeout=300)
        _push("🚨 auto-rollback",
              f"{change_id} broke the body after promotion — reverted to {tag} and restarted. Investigate when convenient.")


if __name__ == "__main__":
    sys.exit(main())
