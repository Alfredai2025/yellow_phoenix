#!/usr/bin/env python3
"""Council-Gated Rival Top-5 Runner (user 2026-12-16: "need to be checked by council until capable doing by self").

Runs 100% on ssnodes (survives Mac lid close).
Phase 1 (--wait-and-launch): waits for #5 (convert_run3c_gguf.py / camp-worker.service) to finish,
  then launches Phase 2 via `systemd-run --unit=camp-worker` (so orphan_hunter recognizes the owner).
Phase 2 (--run): runs the Judge Top-5 rival cards through research_campaign.run_batch, which now has:
  - exact-source REPLACE_FN drafting (0-token brace splice, no line-drift)
  - NEW pre-benchmark Reviewer #2 audit (catches bad/vacuous patches before quiet window)
  - jailed cargo test + custom #[test] + 3-pair ef-ladder A/B (GloVe-200)
  - CGT held-out + noise-shift + 1k stress gate
  - Yahoo-384 + Cohere-768 cross-dataset gate
  - Reviewer #2 post-bench audit -> confirmation A/B -> Court/MetaReview
  - NEW 3-seat Server-Kimi Winner Council (/root/yp_kimi/run_winner_council.sh) on confirmed WINs
  - human_gate_required=True (NEVER auto-promotes to live src/)
Hard cap: YP_CAMPAIGN_TOKEN_CAP=200000 SiliconFlow tokens (¥0 Moonshot).
"""
from __future__ import annotations
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path("/root/yellow_phoenix")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

TOP5 = {
    "batch4-distance-kernel",
    "avx2_horizontal_reduce4x4",
    "auto_tuned_prefetch_distance",
    "adc_lookup_table_inner_product",
    "aligned_lut_allocator",
}
OUT_SUMMARY = ROOT / "data" / "research_campaign" / "COUNCIL_TOP5_SUMMARY.json"


def camp_worker_active() -> bool:
    r = subprocess.run(["systemctl", "is-active", "camp-worker"], capture_output=True, text=True)
    return r.stdout.strip() in ("active", "activating", "deactivating")


def wait_and_launch():
    print("[TOP5-WAIT] Waiting for #5 (convert_run3c_gguf.py / camp-worker) to finish...", flush=True)
    for _ in range(180):  # up to 90 min
        gguf_running = bool(subprocess.run(["pgrep", "-f", "convert_run3c_gguf.py"],
                                           capture_output=True, text=True).stdout.strip())
        if not gguf_running and not camp_worker_active() and not (ROOT / "MASTER_OFF").exists():
            break
        time.sleep(30)
    # Clean up any stale failed camp-worker unit so systemd-run --unit=camp-worker succeeds
    if not camp_worker_active():
        subprocess.run(["systemctl", "reset-failed", "camp-worker"], capture_output=True)
    env = dict(os.environ)
    cmd = [
        "systemd-run", "--unit=camp-worker", "--property=MemoryMax=6G", "--property=TimeoutStopSec=30",
        "--setenv=YP_CAMPAIGN_TOKEN_CAP=200000", "--setenv=YP_CAMPAIGN_MAX_USD=0.50", "--setenv=YP_LOCAL_LLM=0",
        "/root/yellow_phoenix/.venv/bin/python", "/root/yellow_phoenix/scripts/council_top5_runner.py", "--run",
    ]
    print("[TOP5-LAUNCH]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def run():
    from scripts import research_campaign as rc  # noqa: E402

    cards = []
    for p in sorted(glob.glob(str(ROOT / "data" / "rival_study" / "cards" / "*.json"))):
        try:
            c = json.loads(Path(p).read_text())
        except Exception:
            continue
        if c.get("name") in TOP5:
            # Bypass graveyard_prescreen for cards whose Dec-14 failure was patch-format only
            c["_is_pair"] = True
            cards.append(c)
    order = {n: i for i, n in enumerate(["avx2_horizontal_reduce4x4", "batch4-distance-kernel",
                                         "auto_tuned_prefetch_distance", "adc_lookup_table_inner_product",
                                         "aligned_lut_allocator"])}
    cards.sort(key=lambda c: order.get(c["name"], 99))
    print(f"[TOP5-RUN] Loaded {len(cards)} Top-5 cards: {[c['name'] for c in cards]}", flush=True)
    if not cards:
        rc._wake_organism()
        return

    state = rc.load_state()
    state.update({
        "status": "council_top5_running",
        "started_at": rc._now(),
        "tokens": 0,
        "rounds": 0, "wins": 0, "no_gains": 0, "fails": 0,
        "consecutive_infra_errors": 0,
        "breaker_tripped": False, "breaker_until": 0,
        "quiet_window_owner": "camp-worker",
    })
    rc.save_state(state)
    bandit = rc.load_bandit()
    args = SimpleNamespace(dry_run=False, ef=5120, nq=200)
    results = []
    try:
        results = rc.run_batch(cards, state, bandit, args)
    finally:
        state["status"] = "council_top5_completed"
        rc.save_state(state)
        rc._wake_organism()

    summary = {
        "ts": rc._now(),
        "basis": "MEASURED (ssnodes Xeon 4216 VM, GloVe-200 3-pair ef-ladder + CGT + Yahoo-384/Cohere-768; human gate for promotion)",
        "cards": [c["name"] for c in cards],
        "results": [
            {k: r.get(k) for k in ("card_name", "campaign_verdict", "stage", "speedup", "qps_base", "qps_new",
                                   "recall_base", "recall_new", "fnv_same", "error", "variant_id")}
            for r in results
        ],
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))
    lines = [f"{r['card_name']}: {r['campaign_verdict']} ({r.get('stage')}) speedup={r.get('speedup')}" for r in summary["results"]]
    subprocess.run(["/root/yp_notify.sh", "🏛️ Council Top-5 rival run complete",
                    ("\n".join(lines) or "no results")[:900]], capture_output=True, timeout=45)
    print("COUNCIL_TOP5_DONE", json.dumps(summary["results"]), flush=True)


if __name__ == "__main__":
    if "--run" in sys.argv:
        run()
    else:
        wait_and_launch()
