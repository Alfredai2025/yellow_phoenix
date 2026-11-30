---
name: experiment-fire
description: Run engine experiments the Yellow way — ledger grep, pre-registered predictions, probe variants that never touch originals, staged FIRE scripts with gates and phone pushes, honest verdicts + ledger append. Use for any ANN/engine measurement or campaign arm.
---

# Experiment Fire — the measurement discipline

Exemplar: E2 admission-margin campaign (2026-11-30, /root/glove_probe/E2_PLAN.md + E2_FIRE.sh).

## Before anything runs
1. **Grep the ledger** (`~/yp_ann/MEASUREMENT_LEDGER.md`) — has this been measured? Cross-protocol comparisons forbidden; scouts labeled inline, always.
2. **Pre-register** the predicted number + kill criterion in a PLAN doc BEFORE launching (surprise = ledger check first, no new branches).
3. **Never modify originals**: experiments are NEW variant files (e.g. g2_probe_e2.py) with dials at 0 reproducing the baseline path exactly.
4. **Silicon rule**: every QPS number states its silicon basis (M3 ≈ 2.4× VIBE Xeon 6230; ssnodes Xeon 4216 ≈ 2.5× below real 6230). M3 numbers carry the asterisk or the ÷2.4 translation.

## The FIRE script pattern (user's hand only)
- Pre-flight: `ls` the files that ACTUALLY exist (never assume names); no other probe running (beware pgrep self-match ghosts — match `python.*script.py`, not bare strings); disk check.
- Stages: calibrate → scout (small nq, labeled) → GATE (pre-registered threshold) → verdict (full nq) + CONTROL (the trivial alternative — e.g. plain ef-raise; if control matches the mechanism at lower cost, mechanism is FALSIFIED and we bank the control).
- P27 kit: retries ×2 with 120s backoff, loud `=== STAGE X FAILED ===` banners, one log file, phone push at every stage boundary.
- Detached (nohup/systemd), nice 19, never during another probe window.

## After
- Verdict line written to a VERDICT file + pushed + appended to the ledger with: metric/dataset/config/numbers/artifact paths/date.
- Scout vs verdict labels preserved forever; banked numbers need ≥2 stable repetitions or the noisy-machine caveat.
- If it wins: the entry candidate goes through the champion-recipe manifest diff (yp_build.sh) before any official run.

## Campaign context (glove, Nov 2026)
- Baseline champion: 0.9528 @ ef5120 (~222 Xeon-eq, #7 CPU). E1b autopsy: 92.6% of misses admission-blocked → the doorman is the target. Dead lanes (proven): deeper search, graph rebuilds (5/5), bridges (6.3% ceiling).
- Probe instrument: python replica (`g2_probe*.py`); Rust gate for official numbers. Implied-QPS = evals × ns; board = QPS @ ≥0.9 recall.
