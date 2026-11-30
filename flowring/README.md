# Flow Ring

A verified-success learning organ, packaged standalone. **PARKED design** —
council verdicts of 2026-11-12 (RULING Q / R / R-2): the mechanism is
internally validated, the deployment case is unproven (no repeat traffic
exists on any champion evaluation surface), and the engine-scale payoff is
conversion-capped at measured garnish. This crate changes none of that; it
makes the parked design real, tested, and ready.

Zero engine wiring: no imports from the engine, not a workspace member, no
unsafe, no timed-path contact. The ring never touches the walk, the graph,
the codes, any exam set, or the proof-of-life chain.

## The five laws (each measured, not chosen)

1. **Compass, not map** — store where to start, not what the answer is.
   (Sandbox-verified as drift-robustness: gains flat under 10/20/30%
   answer drift on a stale graph. Falsified as a champion one-shot
   conversion promise — Stage 1, 2026-11-12. Both labels are on the record.)
2. **B→A asymmetry** — record success, NEVER punish failure. Failure
   reports are polluted by the walk's stop-rule tax; failure-eviction
   measured −8.7pp under 30% drift. `report_failure` is a literal no-op by
   constitution.
3. **The moat** — recognition similarity is bimodal (measured: 92.2% of
   repeats ≥0.70, 7.1% <0.30, 0.8% in the dial's whole range). θ is fixed at
   0.5 as a const; it is not a config option. The only θ change ever
   measured to matter (0.30) bought +0.1pp at the cost of the first harm
   ever measured (0.50% cold).
4. **The stop-rule tax** — verification is a fixed floor; entry advice can
   only touch the descent. This is why the prize was never QPS.
5. **Zero harm** — silence is a legal answer; per-question harm measured
   0.00% in the sandbox (the p99/pmax per-question delta remains an open
   Skeptic request).

## Revisit triggers (unchanged by this build)

1. Real repeat traffic (ρ ≥ 30%) with a definable verified-success signal.
2. An engine-level conversion test through the Sheriff-signed single-vertex
   entry channel (must beat the static-landmark control, not merely fire).
   — Trigger 3 (oracle-start >25% pops) was repealed 2026-11-12 as
   dead-by-Law-4.

## API

```rust
let mut ring = flowring::Ring::new(128);          // d-dimensional queries
let advice = ring.advise(&query);                  // Option<u32>, one vertex at most
ring.report_success(&query, answer_vertex);        // verified outcomes only
ring.report_failure(&query);                       // Law 2: does nothing, on purpose
ring.save(path)?; let ring = flowring::Ring::load(path)?;  // FLSNAP01 snapshots
```

Invalid input (zero vector, NaN/Inf, wrong dimension) never panics: `advise`
returns None and reports are ignored. Snapshot round-trips are byte-identical.

## Tests

- `cargo test` — law tests (Law 2 byte-identical memory under 500 failure
  reports; LRU cap + FIFO order; invalid inputs; persistence), the in-crate
  moat test at θ ∈ {0.4, 0.5, 0.6, 0.7} on bimodal traffic, adversarial fuzz
  (10k random queries/reports), and the golden fixture harness.
- The golden fixture (`tests/flowring_golden_fixture.json`) binds the
  arithmetic contract event-by-event; the harness skips loudly until the
  architect places it. Schema documented in `tests/golden.rs`.
