// SPDX-License-Identifier: AGPL-3.0-or-later
// crown_bench.rs — P11 validation CLI for the payload-free crown core.
// Usage: crown_bench <pack_dir> [nq] [guard_expect] [m] [w] [comp_expect]
//   guard_expect: flat full-pool codec recall, hard-exits unless +/- 0.001;
//                 0 = report-only (P18 deep packs: flat value from guard.json
//                 is itself a measurement, not a banked number).
//   m, w: route geometry (default 4/30000 = locked rung-4 spec). P17/P18
//                 showed M/W is the free lever; the engine obeys whatever
//                 the planner passes (Entry 60).
//   comp_expect: composition recall guard; 0 = report-only.
// Prints the guard line, then the composition cell and wall time.

use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: crown_bench <pack_dir> [nq] [guard_expect]");
        std::process::exit(2);
    }
    let nq: usize = args.get(2).map(|s| s.parse().unwrap_or(1000)).unwrap_or(1000);
    let guard_expect: f64 = args.get(3).map(|s| s.parse().unwrap_or(0.5750)).unwrap_or(0.5750);
    let m: usize = args.get(4).map(|s| s.parse().unwrap_or(4)).unwrap_or(4);
    let w: usize = args.get(5).map(|s| s.parse().unwrap_or(30000)).unwrap_or(30000);
    let comp_expect: f64 = args.get(6).map(|s| s.parse().unwrap_or(0.0)).unwrap_or(0.0);
    let pack = match pams::crown::CrownPack::load(&args[1]) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("crown pack load failed: {e}");
            std::process::exit(2);
        }
    };
    println!("[CROWN] pack loaded: n={} d={} nq={}", pack.n, pack.d, pack.nq);

    // ---- P11 guard: flat full-pool codec recall must be 0.5750 +/- 0.001 ----
    let t0 = Instant::now();
    let flat = pack.guard_flat(nq);
    println!("[CROWN-GUARD] flat full-pool codec recall = {:.4} (expect {:.4} +/- 0.001) [{:.1}s]",
             flat, guard_expect, t0.elapsed().as_secs_f64());
    if guard_expect > 0.0 && (flat - guard_expect).abs() > 0.001 {
        eprintln!("GUARD FAILED: {flat:.4} outside {guard_expect:.4} +/- 0.001 — halting before composition");
        std::process::exit(1);
    }

    // ---- composition cell at the requested route geometry ------------------
    let (recall, wall) = pack.bench(nq, m, w);
    println!("[CROWN] composition recall@10 = {:.4} (M={} W={}{}) nq={} wall={:.1}s ({:.1} ms/query)",
             recall, m, w,
             if comp_expect > 0.0 { format!(", expect {:.4} +/- 0.0015", comp_expect) } else { String::new() },
             nq, wall, wall / nq as f64 * 1e3);
    if comp_expect > 0.0 && (recall - comp_expect).abs() > 0.0015 {
        eprintln!("COMPOSITION GUARD FAILED: {recall:.4} outside {comp_expect:.4} +/- 0.0015");
        std::process::exit(1);
    }
    println!("[CROWN] DONE");
}
