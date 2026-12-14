---
name: rival-study
description: Study public rival ANN/vector-search repos and papers (static read + pair-aware chunking), extract cited Mechanism Cards, judge the Top-5 independently, and compile/benchmark candidate Rust patches in an isolated sandbox (Goal #26).
---

# Rival Study & Sandboxed Engine Upgrades (Goal #26)

Use when asked to study rival engines, extract competitor speed/memory tricks, judge candidates, or benchmark candidate Rust patches safely.

## Organs (all on ssnodes `/root/yellow_phoenix/`)
1. **`scripts/rival_study.py`** (driven by `yp-study-loop.service` → `yp-rival-study.service`):
   - Shallow-clones allowlisted public repos (`data/rival_repos/`) + `pdftotext` on `data/rival_papers/`.
   - **Pair-aware chunking (Upgrade 3):** skips `python/`/`bindings.*`; pairs build-side writers with query-side readers so writer/reader invariants stay together.
   - `llm_consult.consult("mechanism_extract", chunk)` (`DeepSeek-V4.1-Flash`, `enable_thinking=False`) → cited cards in `data/rival_study/cards/`.
   - Local Python banked/killed dedup (`RULES`) — zero ledger text leaves the box.
2. **`scripts/rival_judge.py` — Independent Judge (Upgrade 2):**
   - `llm_consult.consult("mechanism_judge", ...)` (`DeepSeek-V4-Pro`, `enable_thinking=False`) reviews up to 15 diverse `NEW-CANDIDATE` cards against Yellow's public design + graveyard.
   - Writes `data/rival_study/judged_verdicts.json`, `JUDGED_SHORTLIST.md`, and prepends **🏆 Independent Judge Top-5** to `GOAL26_REPORT.md`. Auto-runs on Goal #26 completion (or run manually anytime).
3. **`yp_autonomic/evolution/rust_testbed.py` + `scripts/rust_sandbox.py` — Rust Sandbox Lane (Upgrade 1):**
   - Usage: `python3 scripts/rust_sandbox.py --card data/rival_study/cards/<card>.json` (or `--baseline-check`).
   - Copies `Cargo.toml/lock`, `build.rs`, `src/`, `benches/`, `examples/` into a **fresh tempdir**, drafts a unified diff (`rust_patch`, `DeepSeek-V4-Pro`), applies with `patch -p1 --fuzz=3` (fallback `git apply --recount -C1`), runs `cargo test --release --bin glove_engine` + `cargo build --release`, then 2 alternating baseline/candidate A/B runs (`R@100`, QPS, peak RSS, `answer-fnv`) on `/root/glove_probe/vibe_data`.
   - **Isolated `CARGO_TARGET_DIR=/root/yp_sandbox_cache/target`** + frozen `/root/yp_sandbox_cache/baseline_glove_engine` — live `target/` is NEVER overwritten.
   - Writes `data/rust_sandbox/results/<id>.{json,md,patch}` + phone/email push.

## HARD BOUNDARIES (user law 2026-12-13 — never cross)
1. **NO live engine changes:** never write to `/root/yellow_phoenix/src/` or `/root/yellow_phoenix/target/`, and NEVER call `SelfModificationSandbox.propose` for Rust. Output = `.patch` + measured reports only.
2. **NO uploads:** never `git push`, edit PRs, or upload to GitHub/Zenodo/HF. **The user alone decides promotion/upload.**
3. **NO execution of rival code:** rival repos are read as text only; `cargo` runs ONLY on Yellow's own crate in the tempdir.
4. **Quiet-window law:** Rust sandbox refuses when `yp-autopoiesis` is active (`organism_awake`) or `load1 > 2.0` (`load`), serialized by `data/.rust_sandbox.lock`. Pause the organism (`master_switch.sh off`) before sandbox benchmarks, and wake after (`master_switch.sh on`).
5. **Budget law:** respects 1M/day + 10M/month `llm_consult` caps + `YP_GOAL26_TOKEN_BUDGET` (default 2.5M tokens for Goal #26).
6. **Goal persistence:** `curiosity_engine.py` preserves `"source": "user"` / `"pinned": true` goals across `yp-selfq` runs.
