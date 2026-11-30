// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// gf_a3_build.rs — TRACK A A3 (2026-10-25): offline builder of the LANDMARK
// OVERLAY (pre-reg MEASUREMENT_LEDGER ~03:1x, protocol gf-a3-v1).
//
// Usage: gf_a3_build <payload.f32> <map.u32> <L> <out.a3ov> [seed=20261025]
//
//   1. FARTHEST-POINT SEEDING of L real payload rows (start = nearest to the
//      centroid; each next pick = argmax of the running min-distance²). Full-N
//      candidate scan + full-N min-distance update — no sampling shortcuts.
//   2. Snap payload rows -> graph-local ids via the gorder map (map.u32 =
//      newpos -> original payload id; the INVERSE is built here — the same
//      discipline as gf_landmarks.rs, whose map direction was verified in
//      rq2_gorder.rs). The emitted ids are the walk's index space.
//   3. OWN minimal RobustVamana over the L landmarks (exact f32 payload L2 on
//      the 128-dim rows; R=deg_max=16, L_build=40, alpha=1.2, one pass, the
//      standard insertion loop with reverse-edge pruning). NOT the pq_vamana
//      machinery (a different pipeline over PQ codes) — LABELED in the ledger.
//   4. Start landmark = the medoid (min sum d² to the other landmarks) — the
//      deterministic per-query descent root.
//
// Artifact (little-endian):
//   [0..4)"YPA3" [4]ver=1 [8..12)L u32 [12..16)deg_max u32 [16..24)start u64
//   [24..32)id_region_fnv u64 [32..40)edge_region_fnv u64 [40..48)n u64
//   then L × (u32 graph_local, u32 payload_row)   — the id region (8B each)
//   then L*deg_max × u32 landmark-local edges      — u32::MAX-padded rows
// Sidecar: <out>.done = "gf-a3-v1 <len> <edge_fnv hex>" (the sc2rows class).
// The runtime loader (src/gf_a3.rs) re-runs T1-T4 from disk against this.
//
// Own code, std only, deterministic (fixed seed). Not hot path: once offline.

use std::io::Write;

const DEG_MAX: usize = 16; // the council's deg 12-16 band, padded width
const L_BUILD: usize = 64; // vamana build beam
const ALPHA: f32 = 1.0; // the council deg 12-16 band: alpha=1.0 (RNG-class) densifies
                        // the tiny coarse graph; alpha>1.2 pruned it to mean 7.2

/// f32 wrapper with a total order (beam heap keys; distances are finite).
#[derive(Clone, Copy, PartialEq)]
struct OrdF32(f32);
impl PartialOrd for OrdF32 {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(other)) }
}
impl Eq for OrdF32 {}
impl Ord for OrdF32 {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.partial_cmp(&other.0).unwrap_or(std::cmp::Ordering::Equal)
    }
}

type D2<'a> = dyn Fn(usize, usize) -> f32 + 'a;

fn fnv_bytes(v: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in v {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Beam search over the current out-graph (exact L2 keys), from `s`. Returns
/// the visited landmark set (the RobustPrune candidate pool).
struct BeamSt {
    seen: Vec<u32>,
    stamp: u32,
    visited: Vec<u32>,
    heap: std::collections::BinaryHeap<(std::cmp::Reverse<OrdF32>, u32)>,
}

impl BeamSt {
    fn new(l: usize) -> Self {
        BeamSt { seen: vec![u32::MAX; l], stamp: 0, visited: Vec::with_capacity(l),
                 heap: std::collections::BinaryHeap::new() }
    }
    fn search(&mut self, out: &[Vec<u32>], s: usize, q: usize, ef: usize, d2: &D2) -> Vec<u32> {
        self.visited.clear();
        self.heap.clear();
        self.stamp += 1;
        self.seen[s] = self.stamp;
        self.heap.push((std::cmp::Reverse(OrdF32(d2(s, q))), s as u32));
        while let Some((std::cmp::Reverse(_), c)) = self.heap.pop() {
            if self.visited.len() >= ef { break; }
            self.visited.push(c);
            for &to in &out[c as usize] {
                let t = to as usize;
                if self.seen[t] == self.stamp { continue; }
                self.seen[t] = self.stamp;
                self.heap.push((std::cmp::Reverse(OrdF32(d2(t, q))), to));
            }
        }
        self.visited.clone()
    }
}

/// RobustPrune(v, cand): sort by d(v,·), keep w iff alpha*d(v,w) < d(w, kept)
/// for every already-kept node; cap at DEG_MAX.
fn prune(out_v: &mut Vec<u32>, v: usize, cand: &[u32], d2: &D2) {
    let mut c: Vec<u32> = cand.to_vec();
    c.sort_by(|&x, &y| d2(v, x as usize).partial_cmp(&d2(v, y as usize)).unwrap());
    out_v.clear();
    for &w in &c {
        let w = w as usize;
        if w == v || out_v.contains(&(w as u32)) { continue; }
        let dvw = d2(v, w);
        let mut ok = true;
        for &u in &*out_v {
            if (ALPHA * dvw) >= d2(w, u as usize) { ok = false; break; }
        }
        if ok {
            out_v.push(w as u32);
            if out_v.len() >= DEG_MAX { break; }
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: {} <payload.f32> <map.u32> <L> <out.a3ov> [seed=20261025]", a[0]);
        std::process::exit(2);
    }
    let seed: u64 = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(20261025);
    let payload_raw = std::fs::read(&a[1]).expect("payload read");
    let map_raw = std::fs::read(&a[2]).expect("map read");
    let l_want: usize = a[3].parse().expect("L");
    let out_path = &a[4];

    let dim = 128usize;
    let n = payload_raw.len() / 4 / dim;
    assert_eq!(payload_raw.len(), n * dim * 4, "payload size not a multiple of 128 f32 rows");
    assert_eq!(map_raw.len(), n * 4, "gorder map must be [N] u32");
    assert!(l_want >= 2 && l_want <= n, "L out of range");
    let pay: &[f32] = unsafe {
        std::slice::from_raw_parts(payload_raw.as_ptr() as *const f32, n * dim)
    };
    let row = |i: usize| -> &[f32] { &pay[i * dim..(i + 1) * dim] };
    let sq = |x: &[f32], y: &[f32]| -> f32 {
        x.iter().zip(y.iter()).map(|(a, b)| { let d = a - b; d * d }).sum()
    };

    // inverse map: payload row -> graph-local index (newpos)
    let t_map = std::time::Instant::now();
    let mut pos_of: Vec<u32> = vec![u32::MAX; n];
    for newpos in 0..n {
        let orig = u32::from_le_bytes(map_raw[newpos * 4..newpos * 4 + 4].try_into().unwrap());
        assert!((orig as usize) < n, "map out of range");
        pos_of[orig as usize] = newpos as u32;
    }
    assert!(pos_of.iter().all(|&v| v != u32::MAX), "map not a permutation");

    // ---------- 1. farthest-point seeding ----------
    let t_fps = std::time::Instant::now();
    let mut cent = vec![0f64; dim];
    for i in 0..n {
        for j in 0..dim { cent[j] += row(i)[j] as f64; }
    }
    for j in 0..dim { cent[j] /= n as f64; }
    let cent_f: Vec<f32> = cent.iter().map(|&v| v as f32).collect();
    let mut first = 0usize;
    let mut bd = f32::INFINITY;
    for i in 0..n {
        let d = sq(row(i), &cent_f);
        if d < bd { bd = d; first = i; }
    }
    let mut picks: Vec<u32> = vec![first as u32];
    let mut min_d: Vec<f32> = (0..n).map(|i| sq(row(i), row(first))).collect();
    while picks.len() < l_want {
        let mut next = 0usize;
        let mut md = f32::NEG_INFINITY;
        for (i, &d) in min_d.iter().enumerate() {
            if d > md { md = d; next = i; }
        }
        picks.push(next as u32);
        let nr = row(next);
        for (d, x) in min_d.iter_mut().zip(pay.chunks_exact(dim)) {
            let dd = sq(x, nr);
            if dd < *d { *d = dd; }
        }
        if picks.len() % 200 == 0 {
            eprintln!("[gf_a3_build] FPS {}/{} (last spread {:.1})", picks.len(), l_want, md);
        }
    }
    let l = picks.len();
    let spread_final = min_d.iter().cloned().fold(0f32, f32::max);
    let mean_min_d = min_d.iter().map(|&d| d as f64).sum::<f64>() / n as f64;
    eprintln!("[gf_a3_build] FPS done: L={} in {:.1}s (map inv {:.1}s), max min_d {:.1} mean {:.1}",
        l, t_fps.elapsed().as_secs_f64(), t_map.elapsed().as_secs_f64(), spread_final, mean_min_d);

    let ids: Vec<u32> = picks.iter().map(|&p| pos_of[p as usize]).collect();
    let prows: Vec<u32> = picks.clone();

    // ---------- 3. own minimal RobustVamana over the landmarks ----------
    let t_vam = std::time::Instant::now();
    let d2 = |x: usize, y: usize| -> f32 { sq(row(picks[x] as usize), row(picks[y] as usize)) };
    let mut start = 0usize;
    let mut sd = f64::INFINITY;
    for v in 0..l {
        let s: f64 = (0..l).map(|u| d2(v, u) as f64).sum();
        if s < sd { sd = s; start = v; }
    }
    let mut rng = seed;
    let mut next_rng = move || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng };
    let mut order: Vec<u32> = (0..l as u32).collect();
    for i in (1..l).rev() {
        let j = (next_rng() % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    let mut out: Vec<Vec<u32>> = vec![Vec::with_capacity(DEG_MAX + 1); l];
    let mut st = BeamSt::new(l);

    for step in 0..l {
        let v = order[step] as usize;
        let mut cand = st.search(&out, start, v, L_BUILD, &d2);
        for &u in &out[v] {
            if !cand.contains(&u) { cand.push(u); }
        }
        prune(&mut out[v], v, &cand, &d2);
        for ui in 0..out[v].len() {
            let u = out[v][ui] as usize;
            if !out[u].contains(&(v as u32)) {
                out[u].push(v as u32);
                if out[u].len() > DEG_MAX {
                    let c2 = out[u].clone();
                    prune(&mut out[u], u, &c2, &d2);
                }
            }
        }
        if (step + 1) % 200 == 0 {
            eprintln!("[gf_a3_build] vamana {}/{}", step + 1, l);
        }
    }

    let dmin = out.iter().map(|r| r.len()).min().unwrap();
    let dmax = out.iter().map(|r| r.len()).max().unwrap();
    let dmean = out.iter().map(|r| r.len()).sum::<usize>() as f64 / out.len() as f64;
    eprintln!("[gf_a3_build] vamana done in {:.1}s: deg min={} mean={:.1} max={} start={}",
        t_vam.elapsed().as_secs_f64(), dmin, dmean, dmax, start);

    // ---------- emit ----------
    let id_region: Vec<u8> = {
        let mut v = Vec::with_capacity(l * 8);
        for j in 0..l {
            v.extend_from_slice(&ids[j].to_le_bytes());
            v.extend_from_slice(&prows[j].to_le_bytes());
        }
        v
    };
    let edge_region: Vec<u8> = {
        let mut v = Vec::with_capacity(l * DEG_MAX * 4);
        for j in 0..l {
            for &e in &out[j] { v.extend_from_slice(&e.to_le_bytes()); }
            for _ in out[j].len()..DEG_MAX { v.extend_from_slice(&u32::MAX.to_le_bytes()); }
        }
        v
    };
    let id_fnv = fnv_bytes(&id_region);
    let edge_fnv = fnv_bytes(&edge_region);

    let mut img = Vec::with_capacity(64 + id_region.len() + edge_region.len());
    img.extend_from_slice(b"YPA3");
    img.push(1u8);
    img.extend_from_slice(&[0u8; 3]);
    img.extend_from_slice(&(l as u32).to_le_bytes());
    img.extend_from_slice(&(DEG_MAX as u32).to_le_bytes());
    img.extend_from_slice(&(start as u64).to_le_bytes());
    img.extend_from_slice(&id_fnv.to_le_bytes());
    img.extend_from_slice(&edge_fnv.to_le_bytes());
    img.extend_from_slice(&(n as u64).to_le_bytes());
    img.extend_from_slice(&[0u8; 16]); // reserved
    assert_eq!(img.len(), 64);
    img.extend_from_slice(&id_region);
    img.extend_from_slice(&edge_region);

    let mut f = std::fs::File::create(out_path).expect("create out");
    f.write_all(&img).expect("write out");
    let mut d = std::fs::File::create(format!("{out_path}.done")).expect("create .done");
    write!(d, "gf-a3-v1 {} {:016x}\n", img.len(), edge_fnv).expect("write .done");
    eprintln!("[gf_a3_build] OVERLAY {}: {} bytes (hdr64 + ids {} + edges {}), id_fnv={:016x} edge_fnv={:016x}",
        out_path, img.len(), id_region.len(), edge_region.len(), id_fnv, edge_fnv);

    // self-check: reload + recompute
    let chk = std::fs::read(out_path).expect("reload");
    assert_eq!(chk.len(), img.len(), "reload size");
    assert_eq!(fnv_bytes(&chk[64..64 + l * 8]), id_fnv, "reload id fnv");
    assert_eq!(fnv_bytes(&chk[64 + l * 8..]), edge_fnv, "reload edge fnv");
    eprintln!("[gf_a3_build] SELF-CHECK PASS (reload FNVs byte-identical)");
}
