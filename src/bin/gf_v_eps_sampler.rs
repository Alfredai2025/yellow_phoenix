// GF_V V2 — empirical |est - exact| pair sampler (protocol gf-v1, 2026-10-25).
// Emits (vector id, |est_key - exact_key|) pairs over sampled query pairs for
// gf_v_eps_analyze.py, which turns them into per-vector + per-region
// empirical eps files (the band then uses eps = min(theory, empirical)).
//
// Sampling design (pre-reg ledger ~09:3x "regenerate a sample" arm):
//   * Qs queries (deterministic prefix of the queries file — the SAME file
//     the gate runs against; the empirical eps generalizes to the remaining
//     queries, verified by the paired recall gates),
//   * per query: R uniformly random vectors (SplitMix64, fixed seed logged)
//     PLUS every member of the ef-walk result set (the band-relevant class —
//     the certificate's actual use condition),
//   * est key = engine.key (the SAME estimator the band ranks by), exact key
//     = x2 - 2 x.q on the raw f32 payload (the SAME convention as the gate).
//
// Usage: gf_v_eps_sampler <codes> <sv> <nr> <P> <levels> <rv> <graph.ypfl>
//                        <payload.f32> <queries.f32> <nq_all> <Qs> <R> <out>
//                        [seed] [ef]
#![allow(clippy::all)]

use std::io::Write;

fn read_f32(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).expect(path);
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[allow(dead_code)]
fn half_widen(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    if e == 0 {
        f32::from_bits((s << 31) | (m << 13)) * (1.0 / 16384.0)
    } else if e == 0x1f {
        if m == 0 { f32::from_bits((s << 31) | 0x7f80_0000) } else { f32::NAN }
    } else {
        f32::from_bits((s << 31) | ((e + 112) << 23) | (m << 13))
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 14 {
        eprintln!("usage: {} <codes> <sv> <nr> <P> <levels> <rv> <graph.ypfl> <payload.f32> <queries.f32> <nq_all> <Qs> <R> <out> [seed] [ef]",
            a[0]);
        std::process::exit(2);
    }
    eprintln!("[sampler] PROTOCOL=gf-v1 argv={:?}", a);
    let codes = std::fs::read(&a[1]).expect("codes");
    let sv = read_f32(&a[2]);
    let nr = read_f32(&a[3]);
    let p = read_f32(&a[4]);
    let lv_b = std::fs::read(&a[5]).expect("levels");
    let levels: Vec<f32> = lv_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let rv = read_f32(&a[6]);
    let payload = read_f32(&a[8]);
    let n = nr.len();
    let (_m, d) = pams::rabitq::infer_m_d(p.len());
    assert_eq!(payload.len(), n * d, "payload n*d mismatch");
    assert_eq!(rv.len(), n, "rv must be n-length");
    let nq_all: usize = a[10].parse().unwrap();
    let qs: usize = a[11].parse().unwrap();
    let r_per_q: usize = a[12].parse().unwrap();
    let out = &a[13];
    let seed: u64 = a.get(14).and_then(|s| s.parse().ok()).unwrap_or(0x5EED_5EED_5EED_5EED);
    let ef: usize = a.get(15).and_then(|s| s.parse().ok()).unwrap_or(128);
    let qb = std::fs::read(&a[9]).expect("queries");
    assert!(qb.len() >= nq_all * d * 4, "queries file short");
    eprintln!("[sampler] n={n} d={d} Qs={qs} R={r_per_q} seed={seed:#x} ef={ef} out={out}");

    let mut engine = pams::rabitq::Rabitq::from_files_2bit(&codes, &sv, &nr, &p, levels, &rv);
    engine.load_ypfl(&a[7]).expect("load ypfl");
    assert_eq!(engine.len(), n, "graph n != codes n");
    engine.set_ef_search(ef);

    // exact key in the gate's convention: x2 - 2 x.q
    let x2: Vec<f32> = (0..n).map(|i| {
        let mut s = 0f32;
        for j in 0..d { let v = payload[i * d + j]; s += v * v; }
        s
    }).collect();

    let mut rng = Rng(seed);
    let mut out_f = std::io::BufWriter::new(std::fs::File::create(out).expect("out create"));
    let mut written = 0u64;
    let t0 = std::time::Instant::now();
    for qi in 0..qs.min(nq_all) {
        let q: Vec<f32> = qb[qi * d * 4..(qi + 1) * d * 4]
            .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let qq = engine.prep(&q);
        // band-relevant class: every walk result member
        let res = engine.search(&qq, ef);
        let mut ids: Vec<u32> = res.iter().map(|(id, _)| *id as u32).collect();
        // uniformly random class
        for _ in 0..r_per_q {
            ids.push((rng.next() % n as u64) as u32);
        }
        ids.sort_unstable();
        ids.dedup();
        for id in ids {
            let i = id as usize;
            let est = engine.key(i, &qq);
            let exact = x2[i] - 2.0 * {
                let mut s = 0f32;
                let base = i * d;
                for j in 0..d { s += payload[base + j] * q[j]; }
                s
            };
            let err = (est - exact).abs();
            debug_assert!(err.is_finite());
            out_f.write_all(&id.to_le_bytes()).unwrap();
            out_f.write_all(&err.to_le_bytes()).unwrap();
            written += 1;
        }
        if qi % 100 == 0 {
            eprintln!("[sampler] qi={} pairs={} ({:.0} pairs/s)", qi, written,
                written as f64 / t0.elapsed().as_secs_f64().max(1e-9));
        }
    }
    out_f.flush().unwrap();
    eprintln!("[sampler] DONE pairs={} bytes={} elapsed={:.1}s", written,
        written * 8, t0.elapsed().as_secs_f64());
}
