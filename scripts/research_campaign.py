#!/usr/bin/env python3
"""research_campaign.py — Multi-day rival-mechanism hunting campaign (2026-12-14).

Wires Goal #26's judged rival cards into a persistent 70% exploit / 30% explore loop
(pattern: cgt_v2 commit 64d0190 bandit_sampler.py) backed by the isolated Rust sandbox:
  draft -> safety + test-integrity screen -> cargo check (up to 3 LLM fixes)
  -> cargo test -> 3-pair alternating A/B median (ef=5120, nq=200) -> WIN / NO-GAIN / FAIL.

HARD GUARDRAILS (user law):
  - NEVER edits /root/yellow_phoenix/src/ or target/release/glove_engine (sandbox tempdir only).
  - NEVER promotes to live, NEVER uploads/pushes, NEVER executes rival code.
  - Benchmarks ONLY inside a verified quiet window (MASTER_OFF + all organism units inactive
    + load1 <= 2.0), batched up to --batch-size candidates per pause; ALWAYS wakes organism after.
  - Hard campaign token cap (default 2.5M), hard estimated-USD cap (default $3.00), and
    respects llm_consult's 1M daily / 10M monthly ceilings.
"""
import argparse
import fcntl
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(os.environ.get("YP_BASE_DIR", "/root/yellow_phoenix"))
sys.path.insert(0, str(ROOT))

from yp_autonomic import llm_consult as lc  # noqa: E402
from yp_autonomic.evolution.rust_testbed import (  # noqa: E402
    QUIET_LOCK_FILE, RustSandboxTestbed, is_allowed_target,
)
from scripts import rust_sandbox as rs  # noqa: E402
from scripts import scientist_loop as sl  # noqa: E402
from scripts import scientist_organs as organs
from scripts import pre_llm_precedent as precedent  # noqa: E402

CAMP_DIR = ROOT / "data" / "research_campaign"
CARDS_DIR = ROOT / "data" / "rival_study" / "cards"
SHORTLIST_MD = ROOT / "data" / "rival_study" / "JUDGED_SHORTLIST.md"
LEDGER = CAMP_DIR / "ledger.jsonl"
STATE_PATH = CAMP_DIR / "state.json"
BANDIT_PATH = CAMP_DIR / "bandit_state.json"
REPORT_MD = CAMP_DIR / "CAMPAIGN_REPORT.md"
CAMP_LOCK = CAMP_DIR / ".campaign.lock"
QUIET_FLOCK = CAMP_DIR / ".quiet_window.lock"

EPSILON = 0.30                 # 30% explore / 70% exploit (cgt_v2 bandit_sampler.py)
MUTATION_RATE = 0.50
CAMPAIGN_TOKEN_CAP = int(os.environ.get("YP_CAMPAIGN_TOKEN_CAP", "2500000"))
CAMPAIGN_MAX_USD = float(os.environ.get("YP_CAMPAIGN_MAX_USD", "3.00"))
CAMP_COOLDOWN_S = int(os.environ.get("YP_CAMP_COOLDOWN_S", "300"))  # organism-awake rest between batches
BREAKER_THRESHOLD = int(os.environ.get("YP_CAMP_BREAKER_THRESHOLD", "3"))
BREAKER_COOLDOWN_S = int(os.environ.get("YP_CAMP_BREAKER_COOLDOWN_S", "3600"))
AUDIT_LOG = ROOT / "data" / "reading_room" / "audit.log"  # tailed by yp-feedwatch -> phone push
STATE_LOCK = threading.Lock()
MAX_FIXES = 3

# Locally banked levers verified in Yellow already (even if extracted as NEW-CANDIDATE from rivals)
LOCALLY_BANKED_NAMES = {
    "auto_tuned_prefetch_distance",  # Marc 2026-12-14: already banked locally
    "prefetch_offset_pipeline",
    "prefetch_offset_pipelining",
}

# Conservative SiliconFlow list-price estimates ($ / 1M tokens) — console bill is ground truth.
PRICE_PER_M = {
    "DeepSeek-V4.1-Flash": (0.15, 0.60),
    "DeepSeek-V4-Pro": (0.80, 2.00),
}
DEFAULT_PRICE = (0.80, 2.00)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def load_ledger() -> list:
    if not LEDGER.exists():
        return []
    out = []
    for line in LEDGER.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def load_state() -> dict:
    st = {}
    if STATE_PATH.exists():
        try:
            st = json.loads(STATE_PATH.read_text()) or {}
        except Exception:
            st = {}
    if "wins" not in st or "fails" not in st:
        # 2026-12-17: recover counters from append-only ledger.jsonl instead of resetting to 0
        # (previously a missing/corrupt state.json caused _wake_organism() to overwrite counts with 0).
        wins = fails = no_gains = 0
        tested = []
        ledger_p = CAMP_DIR / "ledger.jsonl"
        if ledger_p.exists():
            for ln in ledger_p.read_text().splitlines():
                try:
                    r = json.loads(ln)
                except Exception:
                    continue
                v = str(r.get("campaign_verdict", "")).upper()
                if v in ("WIN", "PASS"):
                    wins += 1
                elif v in ("NO-GAIN", "NO_GAIN"):
                    no_gains += 1
                elif v == "FAIL":
                    fails += 1
                cn = r.get("card_name")
                if cn and cn not in tested:
                    tested.append(cn)
        st.update({
            "started_at": st.get("started_at") or _now(),
            "rounds": st.get("rounds", len(tested) // 3),
            "wins": wins, "no_gains": no_gains, "fails": fails,
            "tested_cards": tested,
            "status": st.get("status") or "recovered_from_ledger",
        })
    return st


def save_state(state: dict):
    with STATE_LOCK:
        CAMP_DIR.mkdir(parents=True, exist_ok=True)
        tmp = STATE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(STATE_PATH)


def audit_event(action: str, reason: str, severity: str = "INFO"):
    """Single alert bus: yp-feedwatch tails data/reading_room/audit.log and pushes to phone/email
    within 45s (FAIL/BREAKER/ERROR prioritized). Fallback to yp_notify.sh only if audit write fails."""
    rec = {"action": action, "reason": str(reason)[:600], "source": "research_campaign",
           "severity": severity, "ts": _now()}
    try:
        AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
        with AUDIT_LOG.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        notify(f"Research campaign {action}", str(reason)[:600])


def writeback_card(card: dict, rec: dict):
    """Item 4: persist sandbox verdict + measured numbers onto the rival card so study/Judge
    never re-propose a sandbox-killed lever under a new name."""
    try:
        p = Path(card["_path"]) if card.get("_path") else None
        if p is None or not p.exists():
            hits = list(CARDS_DIR.glob(f"*__{card['name']}.json"))
            p = hits[0] if hits else None
        if p is None or not p.exists():
            return
        data = json.loads(p.read_text())
        cv = rec.get("campaign_verdict")
        sp = float(rec.get("speedup") or 0.0)
        if cv == "WIN":
            new_verdict = "SANDBOX-WIN"
        elif (cv == "FAIL" and rec.get("stage") in ("compile_retries", "cargo_test")) or (cv == "NO-GAIN" and sp < 0.90):
            new_verdict = "SANDBOX-KILLED"
        else:
            new_verdict = "SANDBOX-TESTED"
        data["sandbox_status"] = cv
        data["sandbox_tested_at"] = rec.get("ts")
        data["sandbox_measured"] = {
            "qps_base": rec.get("qps_base"), "qps_new": rec.get("qps_new"), "speedup": rec.get("speedup"),
            "recall_base": rec.get("recall_base"), "recall_new": rec.get("recall_new"),
            "rss_base_mb": rec.get("rss_base_mb"), "rss_new_mb": rec.get("rss_new_mb"),
            "fnv_same": rec.get("fnv_same"), "confirm_speedup": rec.get("confirm_speedup"),
            "basis": rec.get("basis"),
        }
        data["verdict"] = new_verdict
        data["verdict_reason"] = (
            f"Sandbox {cv} ({rec.get('verdict') or rec.get('stage')}): speedup={rec.get('speedup')}x, "
            f"recall {rec.get('recall_base')}->{rec.get('recall_new')}, FNV same={rec.get('fnv_same')}"
        )
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(p)
    except Exception as e:
        print(f"[WRITEBACK-WARN] {card.get('name')}: {e}", flush=True)


def clear_breaker_if_expired(state: dict) -> bool:
    """Self-healing: once the 1h breaker cooldown elapses, reset and resume automatically."""
    if state.get("breaker_tripped") and float(state.get("breaker_until", 0)) <= time.time():
        state["breaker_tripped"] = False
        state["consecutive_infra_errors"] = 0
        audit_event("CAMPAIGN_BREAKER_RESET", "cooldown elapsed — campaign resumed", "INFO")
        return True
    return False


def breaker_cooling(state: dict) -> bool:
    clear_breaker_if_expired(state)
    return bool(state.get("breaker_tripped") and float(state.get("breaker_until", 0)) > time.time())


def note_infra_error(state: dict, err: str) -> bool:
    """Increment infra-error streak; trip circuit breaker at threshold. Returns True if tripped."""
    n = int(state.get("consecutive_infra_errors", 0)) + 1
    state["consecutive_infra_errors"] = n
    audit_event("CAMPAIGN_ERROR", f"infra error {n}/{BREAKER_THRESHOLD}: {err}", "ERROR")
    if n >= BREAKER_THRESHOLD and not state.get("breaker_tripped"):
        state["breaker_tripped"] = True
        state["breaker_until"] = time.time() + BREAKER_COOLDOWN_S
        state["status"] = "breaker_tripped"
        audit_event("CAMPAIGN_BREAKER_TRIP",
                    f"{n} consecutive infra errors — cooling down {BREAKER_COOLDOWN_S}s; last: {err}", "CRITICAL")
        return True
    return False


def campaign_usage(since_ts: str) -> dict:
    """Exact tokens from llm_consult's log since campaign start + conservative USD estimate."""
    tokens = prompt_t = comp_t = local_tokens = 0
    usd = 0.0
    if lc.TOKEN_LOG.exists():
        for line in lc.TOKEN_LOG.read_text().splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("ts", "") < since_ts:
                continue
            _prov = r.get("provider") or "cloud"
            if _prov in ("local", "openrouter_free", "openrouter_paid"):
                local_tokens += int(r.get("total_tokens", 0))
                continue  # local + OpenRouter (uncapped; $0 free / credit-floor-guarded) never consume SiliconFlow campaign caps
            pt, ct = int(r.get("prompt_tokens", 0)), int(r.get("completion_tokens", 0))
            tin, tout = PRICE_PER_M.get(r.get("model", ""), DEFAULT_PRICE)
            tokens += int(r.get("total_tokens", 0))
            prompt_t += pt
            comp_t += ct
            usd += (pt * tin + ct * tout) / 1_000_000.0
    return {"tokens": tokens, "prompt_tokens": prompt_t, "completion_tokens": comp_t,
            "local_tokens": local_tokens, "local_tokens_today": lc._day_local_tokens(),
            "est_usd": round(usd, 4), "token_cap": CAMPAIGN_TOKEN_CAP,
            "usd_cap": CAMPAIGN_MAX_USD, "day_tokens_all_organisms": lc._day_tokens(),
            "daily_cap": lc.DAILY_TOKEN_CAP}


def budget_ok(state: dict) -> tuple:
    u = campaign_usage(state["started_at"])
    if u["tokens"] >= CAMPAIGN_TOKEN_CAP:
        return False, f"campaign token cap reached ({u['tokens']}/{CAMPAIGN_TOKEN_CAP})"
    if u["est_usd"] >= CAMPAIGN_MAX_USD:
        return False, f"campaign est-USD cap reached (${u['est_usd']:.3f}/${CAMPAIGN_MAX_USD:.2f})"
    if u["day_tokens_all_organisms"] >= lc.DAILY_TOKEN_CAP:
        return False, f"organism daily token cap reached ({u['day_tokens_all_organisms']}/{lc.DAILY_TOKEN_CAP})"
    return True, u


def parse_shortlist_priorities() -> dict:
    """Map mechanism name -> (priority, verdict) from JUDGED_SHORTLIST.md."""
    prio = {}
    if not SHORTLIST_MD.exists():
        return prio
    in_all = False
    for line in SHORTLIST_MD.read_text().splitlines():
        if line.startswith("## All Judge verdicts"):
            in_all = True
            continue
        m = re.match(r"\|\s*(\d+)\s*\|\s*\*\*(.+?)\*\*", line)
        if m and not in_all:
            prio[m.group(2)] = (int(m.group(1)), "TOP5")
        m2 = re.match(r"\|\s*([a-z0-9_]+)\s*\|\s*`(WORTH_TESTING|TOP5)`", line)
        if m2 and in_all:
            prio.setdefault(m2.group(1), (50, m2.group(2)))
    return prio


def load_candidates(ledger: list) -> list:
    tested_names = {r.get("card_name") for r in ledger}
    prio = parse_shortlist_priorities()
    cards = []
    for p in sorted(CARDS_DIR.glob("*.json")):
        try:
            c = json.loads(p.read_text())
        except Exception:
            continue
        name = c.get("name", p.stem)
        if c.get("verdict") != "NEW-CANDIDATE":
            continue  # skips all BANKED and KILLED-DO-NOT-RETRY
        if (name in LOCALLY_BANKED_NAMES and not c.get("_operator_retest")) or (name in tested_names and not c.get("_operator_retest")):
            continue  # 2026-12-22: flag-gated operator retest; default ledger rule unchanged
        if not is_allowed_target(str(c.get("target_rust_file") or "")):
            continue  # whole src/**/*.rs now allowed (query + build lanes)
        c["_path"] = str(p)
        c["_priority"] = int(c.get("_priority_override") or prio.get(name, (999, "POOL"))[0])
        cards.append(c)
    cards.sort(key=lambda c: (c["_priority"], c["name"]))
    return cards


def load_bandit() -> dict:
    if BANDIT_PATH.exists():
        try:
            return json.loads(BANDIT_PATH.read_text())
        except Exception:
            pass
    return {"arms": {}}


def save_bandit(bandit: dict):
    CAMP_DIR.mkdir(parents=True, exist_ok=True)
    BANDIT_PATH.write_text(json.dumps(bandit, indent=1))


def reward_of(rec: dict) -> float:
    """Bandit reward: speedup above 1.0 (plus RAM-ratio bonus) on a WIN; small credit for near-ties."""
    sp = float(rec.get("speedup") or 0.0)
    if rec.get("campaign_verdict") == "WIN":
        ram_bonus = max(0.0, 1.0 - float(rec.get("ram_ratio") or 1.0))
        return round(max(0.0, sp - 1.0) + 0.2 * ram_bonus, 5)
    if sp >= 0.98:
        return 0.005  # near-tie keeps arm barely warm, never beats a real win
    return 0.0


def select_batch(candidates: list, ledger: list, bandit: dict, k: int, rng: random.Random) -> list:
    """70% exploit (Judge TOP5 first, then best-reward near-miss mutations) / 30% explore (random pool)."""
    if not candidates:
        return []
    by_name = {c["name"]: c for c in candidates}
    arms = bandit.get("arms", {})
    # Near-miss arms (NO-GAIN with speedup >= 0.98) are mutation candidates
    near_miss = {r["card_name"]: r for r in ledger
                 if r.get("card_name") in by_name and float(r.get("speedup") or 0) >= 0.98
                 and r.get("campaign_verdict") != "WIN"}
    chosen, used = [], set()
    n_slots = min(k, len(candidates))
    # Deterministic per-batch mix (2026-12-14): for k>=2, exactly round(k*EPSILON) explore slots
    # and the rest exploit — prevents a lucky streak of explore rolls starving Judge TOP5 cards.
    if n_slots >= 2:
        n_explore = max(1, round(n_slots * EPSILON))
        slots = [False] * (n_slots - n_explore) + [True] * n_explore  # exploit first, explore last
    else:
        slots = [rng.random() < EPSILON]
    for explore in slots:
        pick = None
        if not explore:
            top_untested = [c for c in candidates if c["name"] not in used and c["_priority"] < 50]
            if top_untested:
                pick = top_untested[0]
            elif near_miss and rng.random() < MUTATION_RATE:
                base = max(near_miss.values(), key=lambda r: float(r.get("speedup") or 0))
                cand = dict(by_name[base["card_name"]])
                cand["_mutation_of"] = base["card_name"]
                cand["_parent_hint"] = (
                    f"Previous attempt got speedup={base.get('speedup')} (QPS {base.get('qps_base')} -> "
                    f"{base.get('qps_new')}, recall {base.get('recall_base')} -> {base.get('recall_new')}). "
                    f"Mutate ONE parameter/structure choice to push past 1.03x while preserving recall."
                )
                pick = cand
            else:
                pulled = [a for a in arms.values() if a.get("pulls", 0) > 0 and a["name"] not in used]
                if pulled:
                    best = max(pulled, key=lambda a: a["reward"] / (a["pulls"] + 1))
                    if best["name"] in by_name:
                        pick = by_name[best["name"]]
        if pick is None:
            pool = [c for c in candidates if c["name"] not in used]
            if not pool:
                break
            pick = rng.choice(pool)
        used.add(pick["name"])
        chosen.append(pick)
    return chosen


def map_verdict(res: dict) -> str:
    if res.get("status") == "completed" and res.get("verdict") == "PASS":
        return "WIN"
    if res.get("verdict") in ("NO-GAIN", "TIMING-VOID"):
        return "NO-GAIN"
    return "FAIL"


def append_ledger(rec: dict):
    CAMP_DIR.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def write_campaign_report(state: dict, usage: dict):
    ledger = load_ledger()
    lines = [
        "# Multi-Day Rust Research Campaign",
        f"- **Status:** `{state.get('status')}` · Started `{state.get('started_at')}` · Updated `{_now()}`",
        f"- **Rounds:** {state.get('rounds', 0)} · **WINS:** {state.get('wins', 0)} · "
        f"**NO-GAIN:** {state.get('no_gains', 0)} · **FAIL:** {state.get('fails', 0)}",
        f"- **Tokens:** {usage['tokens']:,} / {usage['token_cap']:,} · "
        f"**Est. cost:** ${usage['est_usd']:.3f} / ${usage['usd_cap']:.2f} "
        f"(conservative list-price estimate; SiliconFlow console is ground truth)",
        f"- **Organism daily CLOUD usage (all organs):** {usage['day_tokens_all_organisms']:,} / {usage['daily_cap']:,} · "
        f"**Local tokens today ($0, uncapped):** {usage.get('local_tokens_today', 0):,}",
        "",
        "MEASURED basis: Xeon Silver 4216 VM, GloVe-200 calibration (200q, ef=5120, k=100, 1 thread, 3 alternating pairs, median QPS).",
        "PROMOTION: NONE — live `src/` and `target/release/glove_engine` are never modified.",
        "",
        "| Time | Card | Rival | Verdict | QPS base→new | Speedup | Recall base→new | RSS MB | FNV same | Fixes |",
        "|---|---|---|---|---|---|---|---|---:|---:|",
    ]
    for r in ledger[-40:]:
        lines.append(
            f"| {r.get('ts', '')} | `{r.get('card_name')}` | {r.get('rival')} | **{r.get('campaign_verdict')}** "
            f"({r.get('verdict', r.get('stage', ''))}) | {r.get('qps_base', '-')}→{r.get('qps_new', '-')} "
            f"| {r.get('speedup', '-')}× | {r.get('recall_base', '-')}→{r.get('recall_new', '-')} "
            f"| {r.get('rss_base_mb', '-')}→{r.get('rss_new_mb', '-')} | {r.get('fnv_same', '-')} "
            f"| {r.get('compile_attempts', 0)} |"
        )
    REPORT_MD.write_text("\n".join(lines) + "\n")


_PAUSED_BY_US = False


CORE_CONTINUOUS_UNITS = (
    "yp-autopoiesis", "yp-brain", "yp-command", "yp-corpusfp",
    "yp-growth-loop", "yp-diagnosis-loop", "yp-study-loop",
    "yp-feedwatch", "yp-local-llm", "yp-portal",  # ypnotify is a .timer — re-armed by the enabled-timer loop below
)


def _wait_switch_idle(max_wait_s: float = 20.0):
    """Wait for an in-flight master_switch.sh to finish; if a stale `on` loop stays blocked >20s
    behind a slow Type=oneshot (e.g. yp-autofeed's 30-min harvest), terminate ONLY that stale bash
    loop (never services) so it cannot race `off`/`on` (AGENTS.md operator lesson #2)."""
    def _pids():
        r = subprocess.run(["pgrep", "-f", "scripts/master_switch.sh"], capture_output=True, text=True)
        return [int(x) for x in (r.stdout or "").split() if x.strip().isdigit() and int(x) != os.getpid()]
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        if not _pids():
            return
        time.sleep(1.0)
    for pid in _pids():
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\x00", b" ").decode(errors="replace")
            if "master_switch.sh on" in cmd:
                print(f"[SWITCH] Terminating stale blocked master_switch.sh on pid={pid}: {cmd.strip()}", flush=True)
                os.kill(pid, signal.SIGTERM)
        except Exception:
            pass
    time.sleep(1.0)


def _fast_pause_organism(state: dict):
    """Concurrent quiet-window pause (2026-12-14): master_switch.sh off runs 53 SEQUENTIAL blocking
    `systemctl stop` calls, so fluid loops/corpusfp wait >5 min behind yp-autopoiesis (4-min stop)
    and yp-autofeed (30-min oneshot). Touch MASTER_OFF first (mechanical ConditionPathExists lock),
    then issue ONE non-blocking stop transaction so ALL yp-* units stop in PARALLEL."""
    state["quiet_window_owner"] = "camp-worker"
    state["quiet_window_started_at"] = time.time()
    save_state(state)
    (ROOT / "MASTER_OFF").touch()
    units = []
    for pat in ("yp-*.service", "yp-*.timer"):
        r = subprocess.run(["systemctl", "list-unit-files", pat, "--no-legend"],
                           capture_output=True, text=True, timeout=10)
        units.extend(ln.split()[0] for ln in (r.stdout or "").splitlines() if ln.strip())
    if units:
        subprocess.run(["systemctl", "stop", "--no-block", *units], timeout=15)
    for pat in ("corpus_fingerprint", "yp_autonomic.orchestrator", "curiosity_engine"):
        subprocess.run(["pkill", "-STOP", "-f", pat], capture_output=True, timeout=5)


def _wake_organism():
    """Restore organism: clear MASTER_OFF, SIGCONT stragglers, run official master switch, and
    start core services + all enabled timers ONCE no yp-* unit is still 'deactivating' (starting
    a unit mid-deactivation is silently skipped by systemd — 2026-12-14 lesson)."""
    global _PAUSED_BY_US
    _PAUSED_BY_US = False
    _wait_switch_idle()
    marker = ROOT / "MASTER_OFF"
    if marker.exists():
        try:
            marker.unlink()
        except OSError:
            pass
    for pat in ("corpus_fingerprint", "yp_autonomic.orchestrator", "curiosity_engine"):
        subprocess.run(["pkill", "-CONT", "-f", pat], capture_output=True, timeout=5)
    subprocess.Popen(["setsid", "nohup", "bash", str(ROOT / "scripts/master_switch.sh"), "on"],
                     stdout=open("/tmp/camp_ms_on.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(30):
        if not marker.exists():
            break
        time.sleep(0.5)
    # Wait out any in-flight deactivations before starting (max 250s for yp-autopoiesis TimeoutStopSec=4min)
    for _ in range(50):
        d = subprocess.run(["systemctl", "list-units", "yp-*", "--state=deactivating", "--no-legend"],
                           capture_output=True, text=True, timeout=8)
        if not (d.stdout or "").strip():
            break
        time.sleep(5)
    try:
        subprocess.run(["systemctl", "reset-failed", *CORE_CONTINUOUS_UNITS], timeout=10)
        subprocess.run(["systemctl", "start", "--no-block", *CORE_CONTINUOUS_UNITS], timeout=15)
        # 2026-12-14 catch: master_switch.sh off stops yp-*.timer units, but `on` only starts
        # .service units — leaving ALL 20 scheduled backstop timers dead! Re-arm enabled timers.
        lt = subprocess.run(["systemctl", "list-unit-files", "yp-*.timer", "--state=enabled", "--no-legend"],
                            capture_output=True, text=True, timeout=10)
        timers = [ln.split()[0] for ln in (lt.stdout or "").splitlines() if ln.strip()]
        if timers:
            subprocess.run(["systemctl", "start", "--no-block", *timers], timeout=15)
    except Exception as e:
        print("[WAKE-WARN] core --no-block start:", e)
    try:
        st = load_state()
        st["quiet_window_owner"] = None
        st["quiet_window_started_at"] = None
        st["last_wake_at"] = _now()
        save_state(st)
    except Exception:
        pass


def notify(title: str, body: str):
    try:
        subprocess.run(["/root/yp_notify.sh", title, body], capture_output=True, timeout=45)
    except Exception:
        pass



def res_lane_query_kernel(card: dict, files: dict) -> bool:
    return "src/glove2_kernel.rs" in files and "src/bin/pq_vamana.rs" not in files


def run_batch(batch: list, state: dict, bandit: dict, args) -> list:
    """Draft patches (organism awake), then benchmark them together inside ONE quiet window."""
    rag_map = {} if args.dry_run else organs.rag_batch_context(batch)
    if rag_map:
        print(f"[VECTOR-RAG] SemanticMemory recalled library context for {len(rag_map)}/{len(batch)} cards", flush=True)
    drafted = []
    for card in batch:
        ok, why = budget_ok(state)
        if not ok:
            print("BUDGET STOP:", why)
            state["status"] = f"budget_stopped: {why}"
            break
        t0 = lc._day_tokens()
        safe = re.sub(r"[^a-z0-9]+", "_", card["name"].lower())[:50]
        cache_p = CAMP_DIR / "drafts" / f"{safe}.json"
        files, why, plan = None, "", None
        if cache_p.exists() and not card.get("_parent_hint"):
            try:
                cached = json.loads(cache_p.read_text())
                cf = cached.get("files") or {}
                if cf and all(is_allowed_target(k) for k in cf):
                    files, why, plan = cf, "cached", cached.get("plan")
                    print(f"[DRAFT-CACHE-HIT] {card['name']} (0 tokens)", flush=True)
            except Exception:
                pass
        try:
            if files is None:
                if card.get("_parent_hint"):
                    card = dict(card)
                    card["impl_sketch"] = card["_parent_hint"] + " Original sketch: " + str(card.get("impl_sketch", ""))
                plan = sl.design_experiment(card, rag_hint=rag_map.get(card["name"], ""))
                if plan.get("_skip"):
                    files, why = None, f"graveyard_skip: {plan.get('reason', '')}"
                    state["graveyard_skips"] = int(state.get("graveyard_skips", 0)) + 1
                    print(f"[GRAVEYARD-SKIP] {card['name']} (0 draft tokens): {plan.get('reason', '')[:120]}", flush=True)
                else:
                    print(f"[PLAN] {card['name']}: lane={plan['lane']} targets={plan['target_files']} ef={plan['primary_ef']} — {plan['hypothesis'][:110]}", flush=True)
                    try:
                        files, why = rs.draft_patch(card, plan)
                        if files is None and "hard-banned" in str(why):
                            # 2026-12-23 council fix B2: one feedback retry on safety-screen refusal
                            card2 = dict(card)
                            card2["impl_sketch"] = (str(card.get("impl_sketch", "")) +
                                " FEEDBACK: your previous draft was refused by the safety screen (" + str(why)[:120] +
                                "). Rewrite WITHOUT that construct (use the existing in-memory/test helpers; NO file I/O at all).")
                            files, why = rs.draft_patch(card2, plan)
                            if files:
                                print(f"[RETRY-AFTER-REFUSAL] {card['name']} draft accepted on feedback retry", flush=True)
                    except SystemExit:
                        raise
                    except Exception as _de:
                        files, why = None, f"draft_error: {_de}"
                    if files is None and plan.get("lane") == "query" and os.environ.get("YP_STACKED_GEN", "1") == "1":
                        print(f"[STACKED-GEN] {card['name']}: single-shot draft failed ({why[:80]}) -> Build 6 v3 Best-of-4 ...", flush=True)
                        files, why, _st = rs.draft_patch_stacked(card, plan, n=4)
                        if files is not None:
                            card = dict(card)
                            card["_stacked_gen"] = _st
                            print(f"[STACKED-GEN-PASS] {card['name']}: {_st}", flush=True)
                if files is not None:
                    cache_p.parent.mkdir(parents=True, exist_ok=True)
                    cache_p.write_text(json.dumps({"card_name": card["name"], "plan": plan, "files": files, "drafted_at": _now()}))
        except SystemExit as e:
            state["status"] = f"budget_stopped: {e}"
            break
        except Exception as e:
            files, why = None, f"draft error: {e}"
        spent = lc._day_tokens() - t0
        if files is None:
            rec = {"ts": _now(), "card_name": card["name"], "rival": card.get("rival"),
                   "target": card.get("target_rust_file"), "status": "skipped",
                   "stage": ("graveyard_skip" if why.startswith("graveyard_skip:") else "draft"),
                   "campaign_verdict": "FAIL", "error": why[:300], "llm_tokens": spent}
            append_ledger(rec)
            state["fails"] += 1
            state["tested_cards"].append(card["name"])
            if why.startswith("draft error:") and "truncated_or_invalid_json" not in why:
                if note_infra_error(state, f"{card['name']}: {why[:200]}"):
                    save_state(state)
                    return [r for _, _, r in drafted if r]
            else:
                state["consecutive_infra_errors"] = 0
                writeback_card(card, rec)
                sl.append_lab_notebook(card, plan or {"lane": "draft", "target_files": [card.get("target_rust_file")],
                                                      "hypothesis": "", "custom_test": ""},
                                       rec, {"verdict": "N/A", "reason": why[:250], "followup": "fix diff context or pick another lever"})
            save_state(state)
            print(f"[DRAFT-SKIP] {card['name']}: {why[:140]}", flush=True)
        else:
            # 2026-12-16 council-gate: Reviewer #2 audits the exact patch BEFORE spending quiet-window time.
            try:
                import difflib as _dl
                _diff_txt = "\n".join(
                    "\n".join(_dl.unified_diff(
                        (ROOT / _rel).read_text(encoding="utf-8").splitlines(),
                        _new.splitlines(), fromfile=f"a/{_rel}", tofile=f"b/{_rel}", lineterm=""))
                    for _rel, _new in files.items() if (ROOT / _rel).exists()
                )
                _pre = sl.review_experiment(card, plan, _diff_txt[:12000], {"status": "pre_bench_audit", "stage": "pre_bench"})
                if _pre.get("verdict") == "REJECT":
                    files, why = None, f"pre_bench_reviewer_rejected: {_pre.get('reason', '')[:220]}"
                    try:
                        cache_p.unlink(missing_ok=True)
                    except Exception:
                        pass
                    print(f"[PRE-BENCH-REJECT] {card['name']}: {_pre.get('reason', '')[:120]}", flush=True)
                    try:
                        lc.record_response_verdict("rust_patch", _diff_txt, "REJECT",
                                                   reason=_pre.get("reason", ""), error_sig=_pre.get("reason", ""))
                    except Exception:
                        pass
                    continue
                print(f"[PRE-BENCH-ACCEPT] {card['name']}", flush=True)
            except Exception as _pe:
                print(f"[PRE-BENCH-AUDIT-WARN] {card['name']}: {_pe!r} (fail-soft)", flush=True)
            drafted.append((card, files, plan))
            print(f"[DRAFTED] {card['name']} ({spent} tokens)", flush=True)

    to_bench = [(c, f, p) for c, f, p in drafted if f is not None]
    if not to_bench or args.dry_run:
        return [r for _, _, r in drafted if r]

    QUIET_FLOCK.parent.mkdir(parents=True, exist_ok=True)
    qfd = os.open(str(QUIET_FLOCK), os.O_CREAT | os.O_RDWR, 0o644)
    results = []
    global _PAUSED_BY_US
    try:
        fcntl.flock(qfd, fcntl.LOCK_EX)
        if not rs.SANDBOX_TARGET.exists():
            rs.SANDBOX_TARGET.mkdir(parents=True, exist_ok=True)
        if not (ROOT / "MASTER_OFF").exists():
            print("[QUIET] Pausing organism via concurrent _fast_pause_organism() ...", flush=True)
            _wait_switch_idle()
            _PAUSED_BY_US = True
            _fast_pause_organism(state)
        tb = RustSandboxTestbed()
        qw = tb.wait_for_quiet_window(max_wait_s=300)
        if not qw.get("ok"):
            print("[QUIET-REFUSED]", qw.get("error"), flush=True)
            state["status"] = f"quiet_refused: {qw.get('error')}"
            note_infra_error(state, f"quiet_refused: {qw.get('error')}")
            return results
        print(f"[QUIET] Window ready (load1={qw['load1']}) — testing {len(to_bench)} candidate(s)")

        for card, files, plan in to_bench:
          try:
            plan = plan or {"lane": "build" if "src/bin/pq_vamana.rs" in files else "query",
                            "target_files": list(files), "primary_ef": args.ef,
                            "hypothesis": card.get("mechanism", ""), "custom_test": "custom invariant #[test]"}
            vid = f"{re.sub(r'[^a-z0-9]+', '_', card['name'].lower())[:36]}_{int(time.time())}"
            rel = next(iter(files))
            review = {"verdict": "N/A", "reason": "", "followup": ""}
            try:
                try:
                    checked, cwhy, attempts = rs.compile_with_retries(files, card, max_fixes=MAX_FIXES)
                except SystemExit as cap:
                    state["status"] = f"budget_stopped: {cap}"
                    break
                if checked is None and res_lane_query_kernel(card, files) and os.environ.get("YP_STACKED_GEN", "1") == "1":
                    print(f"[STACKED-GEN] {card['name']}: compile_retries failed -> Build 6 v3 Best-of-4 ...", flush=True)
                    s_files, s_why, s_stats = rs.draft_patch_stacked(card, plan, n=4)
                    if s_files is not None:
                        files = s_files
                        checked, cwhy, attempts = rs.compile_with_retries(files, card, max_fixes=1)
                        res_stacked = s_stats
                    else:
                        res_stacked = s_stats
                else:
                    res_stacked = None
                if checked is None:
                    res = {"status": "failed", "stage": "compile_retries", "error": cwhy,
                           "compile_attempts": attempts, "stacked_gen": res_stacked}
                else:
                    const_before = organs.constitutional_snapshot()
                    calib_info = organs.calibrate_and_settle()
                    if plan["lane"] == "build" or "src/bin/pq_vamana.rs" in checked:
                        res = tb.run_build_variant(vid, checked, nq=args.nq, quiet_wait_s=120)
                    else:
                        res = tb.run_variant(vid, checked, ef=int(plan.get("primary_ef") or args.ef),
                                             nq=args.nq, quiet_wait_s=120)
                        if res.get("status") == "completed":
                            res["ruler_health"] = organs.ruler_record_and_assess(
                                int(res.get("win_ef") or res["ef"]), float(res.get("qps_base") or 0),
                                float(res.get("pair_speedup_median") or res.get("speedup") or 0),
                                float(res.get("speedup") or 0))
                    res["compile_attempts"] = attempts
                    res["calibrator"] = calib_info
                    # Full gate chain on PASS: CGT generalization/stress -> Constitutional hash -> Reviewer #2 -> Confirm -> Court
                    if res.get("verdict") == "PASS":
                        gates = {"calibrator": calib_info, "constitutional": organs.constitutional_check(const_before)}
                        orig_for_abi = {rel: (ROOT / rel).read_text(encoding="utf-8")
                                        for rel in checked if (ROOT / rel).exists()}
                        gates["abi"] = organs.crossover_abi_check(orig_for_abi, checked)
                        if not gates["abi"]["abi_compatible"]:
                            res["verdict"] = "NO-GAIN"
                            res["stage"] = "ffi_abi_break"
                            print(f"[ABI-BREAK] {card['name']}: {gates['abi']}", flush=True)
                        elif res.get("lane") != "build":
                            win_ef = int(res.get("win_ef") or res["ef"])
                            print(f"[CGT-GATE] {card['name']}: held-out + noise-shift + 1k stress gate at ef={win_ef} ...", flush=True)
                            gates["generalization"] = organs.run_generalization_and_stress_gate(
                                tb, rs.SANDBOX_TARGET / "release" / "glove_engine", win_ef)
                            if gates["generalization"].get("passed"):
                                print(f"[CROSS-DATASET] {card['name']}: Yahoo-384 + Cohere-768 confirmation ...", flush=True)
                                gates["cross_dataset"] = organs.run_cross_dataset_gate(
                                    tb, rs.SANDBOX_TARGET / "release" / "glove_engine", win_ef)
                                if not gates["cross_dataset"].get("passed"):
                                    res["verdict"] = "NO-GAIN"
                                    res["stage"] = "cross_dataset_gate_failed"
                        else:
                            gates["generalization"] = {"passed": True, "note": "build-lane exact-GT recall already enforced"}
                        res["gates"] = gates
                        if not gates["constitutional"].get("live_tree_unchanged", False):
                            res["verdict"] = "BENCH-FAILED"
                            res["stage"] = "live_tree_tamper_detected"
                            audit_event("CAMPAIGN_ERROR", f"LIVE TREE HASH CHANGED during {card['name']} — aborted", "CRITICAL")
                        elif not gates["generalization"].get("passed", False):
                            res["verdict"] = "NO-GAIN"
                            res["stage"] = "generalization_gate_failed"
                            print(f"[CGT-GATE-FAIL] {card['name']}: failed held-out/shift/stress generalization", flush=True)
                    if res.get("verdict") == "PASS":
                        patch_txt = Path(res["patch_path"]).read_text() if res.get("patch_path") else ""
                        review = sl.review_experiment(card, plan, patch_txt, res)
                        res["review"] = review
                        print(f"[REVIEWER-2] {card['name']}: {review['verdict']} — {review['reason'][:120]}", flush=True)
                        if review["verdict"] != "ACCEPT":
                            res["verdict"] = "NO-GAIN"
                            res["stage"] = "reviewer_rejected"
                        else:
                            print(f"[CONFIRM] {card['name']} accepted by Reviewer #2 — running confirmation A/B ...", flush=True)
                            if res.get("lane") == "build":
                                conf = tb.run_build_variant(vid + "_confirm", checked, nq=args.nq, quiet_wait_s=120)
                            else:
                                conf = tb.run_variant(vid + "_confirm", checked, ef=res.get("win_ef") or res["ef"],
                                                      nq=args.nq, quiet_wait_s=120, run_ladder=False)
                            res["confirm_speedup"] = conf.get("speedup")
                            res["confirm_verdict"] = conf.get("verdict")
                            if conf.get("verdict") != "PASS":
                                res["verdict"] = "NO-GAIN"
                                res["stage"] = "unconfirmed_win"
                            else:
                                res["court"] = organs.court_and_meta_review(card, plan, res, res.get("gates") or {})
                                if not res["court"].get("promotion_eligible_for_human_review"):
                                    res["verdict"] = "NO-GAIN"
                                    res["stage"] = "court_hold"
                    rs.write_report(vid, card, res)
                    # 2026-12-16 council-wire: 3-seat Server-Kimi Winner Council reviews every Court-eligible WIN.
                    if res.get("verdict") == "PASS" and (res.get("court") or {}).get("promotion_eligible_for_human_review"):
                        try:
                            subprocess.Popen(["setsid", "nohup", "/root/yp_kimi/run_winner_council.sh", vid],
                                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                            print(f"[COUNCIL-LAUNCHED] 3-seat Server-Kimi Council reviewing {vid}", flush=True)
                        except Exception as _ce:
                            print(f"[COUNCIL-WARN] {vid}: {_ce!r}", flush=True)
            except Exception as e:
                res = {"status": "failed", "stage": "exception", "error": repr(e)}
            cv = map_verdict(res)
            b_rss, n_rss = res.get("rss_base_mb"), res.get("rss_new_mb")
            rec = {
                "ts": _now(), "variant_id": vid, "card_name": card["name"],
                "rival": card.get("rival"), "source_ref": card.get("source_ref"),
                "target": list(files), "lane": res.get("lane", plan.get("lane", "query")),
                "campaign_verdict": cv, "status": res.get("status"),
                "verdict": res.get("verdict"), "stage": res.get("stage"),
                "win_ef": res.get("win_ef"), "ladder": res.get("ladder"),
                "ladder_recall_drop": res.get("ladder_recall_drop"),
                "build_base_s": res.get("build_base_s"), "build_new_s": res.get("build_new_s"),
                "build_speedup": res.get("build_speedup"),
                "speedup": res.get("speedup"), "qps_base": res.get("qps_base"), "qps_new": res.get("qps_new"),
                "qps_base_runs": res.get("qps_base_runs"), "qps_new_runs": res.get("qps_new_runs"),
                "recall_base": res.get("recall_base"), "recall_new": res.get("recall_new"),
                "rss_base_mb": b_rss, "rss_new_mb": n_rss,
                "ram_ratio": round(n_rss / b_rss, 4) if b_rss and n_rss else None,
                "fnv_base": res.get("fnv_base"), "fnv_new": res.get("fnv_new"),
                "fnv_same": res.get("fnv_same", (res.get("fnv_base") == res.get("fnv_new")) if res.get("fnv_base") else None),
                "compile_attempts": res.get("compile_attempts", 0),
                "confirm_speedup": res.get("confirm_speedup"), "confirm_verdict": res.get("confirm_verdict"),
                "review": review,
                "ruler_health": res.get("ruler_health"),
                "gates": res.get("gates"),
                "court": res.get("court"),
                "patch_path": res.get("patch_path"), "error": res.get("error"),
                "basis": res.get("basis") or f"MEASURED (Xeon Silver 4216 VM / GloVe-200 / 1M graph / ef={res.get('ef', args.ef)} + ladder / k=100 / 3-pair median)",
            }
            append_ledger(rec)
            precedent.mark_validated(card["name"], compiled_ok=(res.get("status") == "completed"),
                                     verdict=str(cv))
            try:
                _ptxt = Path(res["patch_path"]).read_text() if res.get("patch_path") and Path(res["patch_path"]).exists() else ""
                lc.record_response_verdict("rust_patch", _ptxt, cv,
                                           reason=str(res.get("stage") or ""), error_sig=str(res.get("stage") or ""))
                lc.record_response_verdict("scientist_plan", json.dumps(plan, sort_keys=True), cv,
                                           reason=str(res.get("stage") or ""))
            except Exception:
                pass
            sl.append_lab_notebook(card, plan, rec, review)
            rec["sie_persist"] = organs.persist_learning_and_causal(card, plan, rec)
            results.append(rec)
            safe = re.sub(r"[^a-z0-9]+", "_", card["name"].lower())[:50]
            cache_p = CAMP_DIR / "drafts" / f"{safe}.json"
            if cache_p.exists():
                cache_p.unlink()
            arm = bandit.setdefault("arms", {}).setdefault(
                card["name"], {"name": card["name"], "reward": 0.0, "pulls": 0, "status": "active"})
            arm["pulls"] += 1
            arm["reward"] = reward_of(rec)
            arm["last_tested"] = rec["ts"]
            if arm["reward"] == 0.0 and float(rec.get("speedup") or 0.0) < 0.95:
                arm["status"] = "retired"
            save_bandit(bandit)
            state["tested_cards"].append(card["name"])
            writeback_card(card, rec)
            if res.get("stage") == "exception":
                tripped = note_infra_error(state, f"{card['name']}: {rec.get('error')}")
            else:
                state["consecutive_infra_errors"] = 0
                tripped = False
            if cv == "WIN":
                state["wins"] += 1
                rec["reviews_dispatched"] = organs.dispatch_winner_reviews(vid, card, plan, rec)
                audit_event("CAMPAIGN_WIN",
                            f"🏆 {card['name']} ({card.get('rival')}): QPS {rec['qps_base']} → {rec['qps_new']} "
                            f"({rec['speedup']}×, confirm {rec.get('confirm_speedup')}×) · "
                            f"Recall {rec['recall_base']} → {rec['recall_new']} · RSS {b_rss}→{n_rss} MB · "
                            f"Sandbox patch only (NOT promoted): {rec.get('patch_path')}")
            elif cv == "NO-GAIN":
                state["no_gains"] += 1
                audit_event("CAMPAIGN_NO_GAIN",
                            f"{card['name']} ({card.get('rival')}): {rec['speedup']}× "
                            f"(QPS {rec['qps_base']}→{rec['qps_new']}, recall {rec['recall_base']}→{rec['recall_new']}, "
                            f"FNV same={rec['fnv_same']})")
            else:
                state["fails"] += 1
            save_state(state)
            print(f"[{cv}] {card['name']}: {res.get('verdict', res.get('stage'))} "
                  f"speedup={rec['speedup']} recall={rec['recall_base']}→{rec['recall_new']}", flush=True)
            if tripped:
                break
          except Exception as card_err:
            print(f"[CARD-ERROR] {card.get('name')}: {card_err!r} — continuing batch", flush=True)
            state["fails"] += 1
            if note_infra_error(state, f"{card.get('name')}: {card_err!r}"):
                save_state(state)
                break
            save_state(state)
    finally:
        if _PAUSED_BY_US:
            print("[WAKE] Restoring organism via master_switch.sh on + core --no-block ...", flush=True)
            _wake_organism()
        try:
            fcntl.flock(qfd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(qfd)
    return results


def _launch_detached(batch_size: int):
    """Systemd entrypoint: spawn the worker OUTSIDE any yp-*.service cgroup so that when the
    worker calls `master_switch.sh off` (which stops ALL yp-*.service units), it does NOT
    SIGTERM itself (2026-12-14 self-kill lesson)."""
    CAMP_DIR.mkdir(parents=True, exist_ok=True)
    st = load_state()
    if breaker_cooling(st):
        save_state(st)
        print("Campaign circuit breaker is cooling down — organism stays awake.", flush=True)
        return
    wait_s = float(st.get("next_batch_after", 0)) - time.time()
    if wait_s > 0:
        print(f"Campaign cooling down ({wait_s:.0f}s left) — organism stays awake.", flush=True)
        return
    fd = os.open(str(CAMP_LOCK), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Campaign worker already running.")
        os.close(fd)
        return
    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)
    # Transient unit outside /etc/systemd/system/yp-*.service AND outside this oneshot's cgroup:
    # survives both launcher exit and `master_switch.sh off` (2026-12-14 cgroup-kill lesson).
    cmd = [
        # NO --collect: systemd garbage-collects failed transient units under --collect,
        # hiding crashes from FailedUnitsSensor / Gatus / self_diagnosis (2026-12-14 live-fire catch).
        "systemd-run", "--quiet", "--unit", "camp-worker",
        "--property", "MemoryMax=6G", "--property", "CPUQuota=400%", "--property", "Nice=10",
        "--working-directory", str(ROOT),
        sys.executable, "-u", str(ROOT / "scripts" / "research_campaign.py"),
        "--worker", "--once", "--batch-size", str(batch_size),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    if r.returncode != 0:
        print(f"systemd-run refused (already running?): {(r.stderr or '').strip()[:200]}", flush=True)
    else:
        print("Launched transient camp-worker.service (journalctl -u camp-worker)", flush=True)


def _install_signal_wake():
    def _on_term(signum, _frame):
        print(f"[SIGNAL] received {signum} — waking organism before exit", flush=True)
        if _PAUSED_BY_US:
            _wake_organism()
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", action="store_true", help="spawn detached worker and exit (for systemd)")
    ap.add_argument("--worker", action="store_true", help="run as detached worker (holds campaign lock)")
    ap.add_argument("--once", action="store_true", help="run a single batch and exit")
    ap.add_argument("--rounds", type=int, default=0, help="max batches (0 = until pool/cap exhausted)")
    ap.add_argument("--batch-size", type=int, default=3)
    ap.add_argument("--ef", type=int, default=5120)
    ap.add_argument("--nq", type=int, default=200)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--self-test-crash", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.launch:
        _launch_detached(args.batch_size)
        return
    _install_signal_wake()

    CAMP_DIR.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(str(CAMP_LOCK), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Another research_campaign is already running.")
        return

    if args.self_test_crash:
        audit_event("CAMPAIGN_ERROR", "self-test-crash: injected RuntimeError for enterprise alert verification", "ERROR")
        raise RuntimeError("self-test-crash: injected RuntimeError for enterprise alert verification")

    if not args.dry_run:
        rec_rep = organs.startup_reconcile()
        organs.register_dormant_levers()
        print(f"[STARTUP-RECONCILE] {rec_rep}", flush=True)

    rng = random.Random(args.seed)
    state = load_state()
    if breaker_cooling(state):
        save_state(state)
        print("Circuit breaker cooling down — exiting cleanly.", flush=True)
        return
    bandit = load_bandit()
    state["status"] = "dry_run" if args.dry_run else "running"
    state["worker_pid"] = os.getpid()
    state["last_heartbeat"] = time.time()
    stop_hb = threading.Event()

    def _heartbeat():
        while not stop_hb.wait(15.0):
            try:
                state["last_heartbeat"] = time.time()
                save_state(state)
            except Exception:
                pass

    hb = None if args.dry_run else threading.Thread(target=_heartbeat, name="camp-heartbeat", daemon=True)
    if hb:
        hb.start()
    rnd = 0
    try:
        while True:
            if state.get("status") == "breaker_tripped":
                break
            ok, info = budget_ok(state)
            if not ok:
                state["status"] = f"budget_stopped: {info}"
                print("STOP:", info, flush=True)
                if state.get("_last_terminal_audit") != "budget_stopped":
                    audit_event("CAMPAIGN_BUDGET_STOP", f"{info} — auto-resumes when window resets")
                    state["_last_terminal_audit"] = "budget_stopped"
                break
            state.pop("_last_terminal_audit", None)
            if args.rounds and rnd >= args.rounds:
                state["status"] = "rounds_complete"
                break
            ledger = load_ledger()
            candidates = load_candidates(ledger)
            if not candidates:
                state["status"] = "pool_exhausted"
                print("Candidate pool exhausted.", flush=True)
                if state.get("_last_terminal_audit") != "pool_exhausted":
                    audit_event("CAMPAIGN_POOL_EXHAUSTED",
                                f"Wins={state['wins']} NoGain={state['no_gains']} Fail={state['fails']}")
                    state["_last_terminal_audit"] = "pool_exhausted"
                break
            if rnd % 3 == 2 and args.batch_size >= 2:
                pair = organs.compose_pair(candidates, ledger)
                if pair:
                    batch = [pair] + select_batch(candidates, ledger, bandit, args.batch_size - 1, rng)
                    print(f"[CGT-COMPOSER] composed pair: {pair['name']}", flush=True)
                else:
                    batch = select_batch(candidates, ledger, bandit, args.batch_size, rng)
            else:
                batch = select_batch(candidates, ledger, bandit, args.batch_size, rng)
            print(f"=== ROUND {rnd + 1}: {[c['name'] for c in batch]} "
                  f"(pool={len(candidates)}, tokens={info['tokens']}, est=${info['est_usd']:.3f}) ===", flush=True)
            if args.dry_run:
                for c in batch:
                    print(f"  DRY-RUN pick: {c['name']} ({c['rival']}) -> {c['target_rust_file']} prio={c['_priority']}")
                break
            recs = run_batch(batch, state, bandit, args)
            rnd += 1
            state["rounds"] = int(state.get("rounds", 0)) + 1
            save_state(state)
            write_campaign_report(state, campaign_usage(state["started_at"]))
            if state.get("status") == "breaker_tripped" or state.get("status", "").startswith("budget_stopped"):
                break
            if args.once:
                state["status"] = "idle"
                break
            if not recs and state["status"].startswith("quiet_refused"):
                break
            time.sleep(15)
    finally:
        stop_hb.set()
        if hb:
            hb.join(timeout=2)
        state["worker_pid"] = None
        state["last_heartbeat"] = time.time()
        if not (ROOT / "MASTER_OFF").exists():
            state["quiet_window_owner"] = None
            state["quiet_window_started_at"] = None
        if not args.dry_run and state.get("rounds", 0) > 0 and state.get("status") != "breaker_tripped":
            state["next_batch_after"] = time.time() + CAMP_COOLDOWN_S
        if not args.dry_run:
            try:
                jan = organs.janitor_sweep()
                print(f"[JANITOR] {jan}", flush=True)
            except Exception:
                pass
        save_state(state)
        write_campaign_report(state, campaign_usage(state["started_at"]))
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
        print("FINAL STATUS:", state["status"], "| wins:", state["wins"],
              "no_gains:", state["no_gains"], "fails:", state["fails"], flush=True)


if __name__ == "__main__":
    main()
