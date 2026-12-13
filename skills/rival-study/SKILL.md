---
name: rival-study
description: Study public rival ANN/vector-search repos and papers (static read only) to extract cited Mechanism Cards, deduplicate against Yellow's banked/killed levers locally, and rank engine-upgrade proposals (Goal #26).
---

# Rival Study (Goal #26)

Use when asked to study rival engines, extract competitor speed/memory tricks, or propose engine upgrades from external code/papers.

## Organ
- **Script:** `/root/yellow_phoenix/scripts/rival_study.py` (driven by `yp-study-loop.service` → `yp-rival-study.service` whenever an `engine_speed` goal is active and incomplete).
- **LLM class:** `llm_consult.consult("mechanism_extract", chunk)` (`DeepSeek-V4.1-Flash`, privacy-gated, 1M/day + 10M/month caps).
- **State & outputs:** `/root/yellow_phoenix/data/rival_study/` (`cards/*.json|.md`, `state.json`, `GOAL26_REPORT.md`); clones in `data/rival_repos/`; PDFs in `data/rival_papers/`.

## Hard rules
1. **Static read only:** shallow-clone allowlisted public repos (`--depth 1 --filter=blob:none`) and read text. NEVER execute rival build scripts, binaries, or tests on the host.
2. **Privacy:** never read Yellow private files (`crown.rs`, `ypc_*`, `MEASUREMENT_LEDGER.md`, `.alfred_secrets`). Every outbound chunk passes `llm_consult._privacy_gate`.
3. **Local dedup:** banked/killed lever matching runs in pure Python on card fields (`RULES` in `rival_study.py`); ledger text never leaves the box.
4. **Honest gains:** every expected QPS/recall/RAM gain must be prefixed `UNVERIFIED-ESTIMATE:` until tested in the Rust sandbox.
5. **No live engine edits or uploads:** this skill produces cards + ranked proposals only; it never modifies `src/` or pushes anywhere.
6. **Quiet-window law:** obeys `MASTER_OFF` (via `ConditionPathExists`) and `YP_FLUID_LOAD_CAP` (default load1 > 10 → idle).

## Adding a new rival or paper
1. Add the public git URL + SPDX license to `RIVALS` in `scripts/rival_study.py` (verify URL and license first).
2. Drop the OA paper PDF into `data/rival_papers/`.
3. Set the `engine_speed` goal in `data/curiosity_goals.jsonl` back to `"status": "active"` and `data/rival_study/state.json` `"goal26_completed": false`, then `systemctl start yp-rival-study.service`.
