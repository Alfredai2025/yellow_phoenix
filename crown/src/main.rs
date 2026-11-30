// RULING V — crown phase-1: yahoo-minilm-384 walk engine.
// Semantics: EXACT port of probes/crown_t/t2_ladder.py EST arm with f64
// estimator keys (the V3 oracle-equivalence basis). The Python harness is
// the reference oracle; this engine must reproduce it pop-for-pop.
// Modes (argv[1]): `v3` (equivalence vs data/v3_ref64.json) | `time` (V5).

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs;
use std::time::Instant;

const N: usize = 677305;

// RULING X1: software prefetch (side-effect-free; timing only, never semantics).
#[inline(always)]
#[cfg(target_arch = "aarch64")]
fn prefetch(p: *const u8) {
    unsafe { std::arch::asm!("prfm pldl1keep, [{}]", in(reg) p, options(nostack, preserves_flags)) }
}
#[inline(always)]
#[cfg(target_arch = "x86_64")]
fn prefetch(p: *const u8) {
    unsafe { core::arch::x86_64::_mm_prefetch(p as *const i8, core::arch::x86_64::_MM_HINT_T0) }
}
const D: usize = 384;
const BYTES: usize = D / 4;
fn data_dir() -> &'static str {
    static D: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    D.get_or_init(|| {
        std::env::var("YP_DATA_DIR")
            .unwrap_or_else(|_| "/Users/mac/yellow_phoenix/probes/crown_t/data".into())
    })
}

// ---------- ordered f64 wrapper for heap totality (ties break by node via tuple) ----------
#[derive(PartialEq, Debug)]
struct K(pub f64);
impl Eq for K {}
impl Ord for K {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.partial_cmp(&o.0).unwrap_or(Ordering::Equal)
    }
}
impl PartialOrd for K {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

// RULING W: int-key total-order heaps. est keys are POSITIVE f64; i64::from_bits
// is strictly monotone on positive floats, so ordering by (key_bits, vertex)
// is provably identical to the f64-tuple order -- with integer compares only
// (the champion's packed-total-order discipline; copy-adapted, not imported).
#[inline(always)]
fn kb(k: f64) -> i64 { k.to_bits() as i64 }

// candidates: min-heap on (key_bits, node)
type Cand = std::cmp::Reverse<(i64, u32)>;
// results pool: max-heap on (key_bits, node) -> top = worst kept
type Res = (i64, u32);

struct Graph {
    medoid: u32,
    to: Vec<u32>,
    off: Vec<u32>,
}

fn load_ypfl(path: &str) -> Graph {
    let b = fs::read(path).expect("ypfl read");
    assert_eq!(&b[0..4], b"YPFL");
    assert_eq!(b[4], 3);
    let u64at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) as usize;
    let pd = u64at(5);
    let medoid = u64at(5 + 5 * 8) as u32;
    let n = u64at(5 + 6 * 8);
    assert_eq!(n, N);
    let arena_elems = u64at(5 + 7 * 8);
    assert_eq!(arena_elems, n * pd);
    let mut o = 5 + 8 * 8 + arena_elems * 4 + 16 * n;
    let elen = u64at(o);
    o += 8;
    let mut to = Vec::with_capacity(elen);
    for i in 0..elen {
        to.push(u32::from_le_bytes(b[o + i * 8..o + i * 8 + 4].try_into().unwrap()));
    }
    o += elen * 8;
    let off: Vec<u32> = (0..=n)
        .map(|i| u32::from_le_bytes(b[o + i * 4..o + i * 4 + 4].try_into().unwrap()))
        .collect();
    Graph { medoid, to, off }
}

struct Codes {
    codes: Vec<u8>,     // N x 96 lane-major
    dn2: Vec<f32>,      // N
}
struct QueryPrep {
    lut: Vec<f64>,      // 384*4 = lut[d*4 + k]
    qn2: f64,
}

fn load_codes() -> Codes {
    let DATA: &str = data_dir();
    let raw = fs::read(format!("{DATA}/codes2bit.u8")).expect("codes");
    assert_eq!(raw.len(), N * BYTES);
    let dn2raw = fs::read(format!("{DATA}/dec_norm2.f32")).expect("dn2");
    let dn2: Vec<f32> = dn2raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    Codes { codes: raw, dn2 }
}

fn load_lv() -> Vec<f64> {
    // LV[k][d] as flat [k*384 + d] from est_meta mu/sigma
    let meta: serde_json_stub::Meta = serde_json_stub::load();
    let mut lv = vec![0f64; 4 * D];
    for d in 0..D {
        for (k, off) in [-1.5f64, -0.5, 0.5, 1.5].iter().enumerate() {
            lv[k * D + d] = meta.mu[d] + off * meta.sigma[d];
        }
    }
    lv
}

// minimal JSON read for est_meta (std-only): parse the two float arrays
mod serde_json_stub {
    pub struct Meta {
        pub mu: Vec<f64>,
        pub sigma: Vec<f64>,
    }
    pub fn load() -> Meta {
        let s = std::fs::read_to_string(format!("{}/est_meta.json", super::data_dir())).unwrap();
        let grab = |key: &str| -> Vec<f64> {
            let i = s.find(&format!("\"{key}\":")).unwrap();
            let open = s[i..].find('[').unwrap() + i;
            let close = s[open..].find(']').unwrap() + open;
            s[open + 1..close]
                .split(',')
                .map(|t| t.trim().parse::<f64>().unwrap())
                .collect()
        };
        Meta { mu: grab("mu"), sigma: grab("sigma") }
    }
}

impl Codes {
    #[inline(always)]
    fn row(&self, c: u32) -> &[u8] {
        &self.codes[c as usize * BYTES..c as usize * BYTES + BYTES]
    }
}

fn prep_query(qp: &[f64], qn2: f64, lv: &[f64]) -> QueryPrep {
    // lut[d*4+k] = qp[d] * LV[k][d] — elementwise, matches the oracle exactly
    let mut lut = vec![0f64; D * 4];
    for d in 0..D {
        for k in 0..4 {
            lut[d * 4 + k] = qp[d] * lv[k * D + d];
        }
    }
    QueryPrep { lut, qn2 }
}

#[inline(always)]
fn key_f64(codes: &Codes, p: &QueryPrep, c: u32) -> f64 {
    let row = codes.row(c);
    let mut dot = 0f64;
    // EXACT oracle accumulation order: j outer (0..4), g inner (0..96)
    for j in 0..4 {
        let sh = 6 - 2 * j;
        for g in 0..96 {
            let b = ((row[g] >> sh) & 3) as usize;
            dot += p.lut[(g * 4 + j) * 4 + b]; // wait: lut index = dim*4+k; dim = g*4+j
        }
    }
    p.qn2 + codes.dn2[c as usize] as f64 - 2.0 * dot
}

// kernel96-table mode (V4): i16 tables per query, dot via table gather
struct KernelTables {
    t: Vec<i16>,        // 96*256
    scale: f32,
}
fn build_kernel_tables(p: &QueryPrep) -> KernelTables {
    let scale = 3000.0f32;
    let mut t = vec![0i16; BYTES * 256];
    for g in 0..BYTES {
        for b in 0..256usize {
            let mut s = 0f32;
            for j in 0..4 {
                let k = (b >> (6 - 2 * j)) & 3;
                s += p.lut[(g * 4 + j) * 4 + k as usize] as f32;
            }
            t[g * 256 + b] = (s * scale) as i16;
        }
    }
    KernelTables { t, scale }
}
#[inline(always)]
fn key_kernel(codes: &Codes, kt: &KernelTables, p: &QueryPrep, c: u32) -> f64 {
    let row = codes.row(c);
    let mut acc = 0i32;
    for g in 0..BYTES {
        acc += kt.t[g * 256 + row[g] as usize] as i32;
    }
    p.qn2 + codes.dn2[c as usize] as f64 - 2.0 * (acc as f64 / kt.scale as f64)
}

struct WalkOut {
    pool: Vec<u32>,
    pops: usize,
    evals: usize,
}

// ---------- L2-DUP: per-vertex neighbor-code blob (NGT layout; pre-reg L2-DUP) ----------
// Pad-to-8 zero-sentinel slots (space only, no edges — Sheriff gate 1). The blob stores
// each vertex's NEIGHBOR codes in edge order; ids in a parallel array. Scoring reads the
// slot bytes instead of gathering codes.row(j) — same bytes, sequential source.
struct Blob { codes: Vec<u8>, ids: Vec<u8>, ioff: Vec<u8> }  // ids=u32le array, ioff=i64le array

fn load_blob() -> Blob {
    let DATA: &str = data_dir();
    Blob {
        codes: fs::read(format!("{DATA}/blob_yahoo_codes.bin")).expect("blob codes"),
        ids: fs::read(format!("{DATA}/blob_yahoo_ids.bin")).expect("blob ids"),
        ioff: fs::read(format!("{DATA}/blob_yahoo_ioff.bin")).expect("blob ioff"),
    }
}

// row-keyed scoring (bytes + dn2 explicit so the blob path can pass slot bytes)
fn key_f64_row(row: &[u8], dn2v: f32, p: &QueryPrep) -> f64 {
    let mut dot = 0f64;
    for g in 0..BYTES {
        let b = row[g] as usize;
        for j in 0..4 {
            let k = (b >> (6 - 2 * j)) & 3;
            dot += p.lut[(g * 4 + j) * 4 + k];
        }
    }
    p.qn2 + dn2v as f64 - 2.0 * dot
}

fn key_kernel_row(row: &[u8], dn2v: f32, kt: &KernelTables, p: &QueryPrep) -> f64 {
    let mut acc: i32 = 0;
    for g in 0..BYTES {
        acc += kt.t[g * 256 + row[g] as usize] as i32;
    }
    p.qn2 + dn2v as f64 - 2.0 * (acc as f64 / kt.scale as f64)
}

fn walk(g: &Graph, codes: &Codes, blob: Option<&Blob>, p: &QueryPrep, kt: Option<&KernelTables>, ef: usize, visited: &mut Vec<u32>, gen: u32) -> WalkOut {
    let key = |c: u32| -> f64 {
        match kt {
            Some(k) => key_kernel(codes, k, p, c),
            None => key_f64(codes, p, c),
        }
    };
    let gen = gen;
    let mut cand: BinaryHeap<Cand> = BinaryHeap::new();
    let mut res: BinaryHeap<Res> = BinaryHeap::new();
    let k0 = key(g.medoid);
    cand.push(std::cmp::Reverse((kb(k0), g.medoid)));
    visited[g.medoid as usize] = gen;
    let mut pops = 0usize;
    let mut evals = 0usize;
    while let Some(std::cmp::Reverse((kc, c))) = cand.pop() {
        // X2: speculative prefetch of the likely next pop's edge list. The heap
        // min is the next pop unless this expansion pushes something better;
        // wasted fetches are allowed (bandwidth is free-ish at this working-set
        // size). Prefetch is side-effect-free: no semantics change.
        if let Some(&std::cmp::Reverse((_, nxt))) = cand.peek() {
            let ns = g.off[nxt as usize] as usize;
            let ne = g.off[nxt as usize + 1] as usize;
            if ne > ns {
                let p = unsafe { g.to.as_ptr().add(ns) } as *const u8;
                prefetch(p);
                if (ne - ns) * 8 > 64 {
                    prefetch(unsafe { p.add(64) });
                }
            }
        }
        if res.len() >= ef && kc > res.peek().unwrap().0 {
            break;
        }
        res.push((kc, c));
        if res.len() > ef {
            res.pop();
        }
        let (s, e) = (g.off[c as usize] as usize, g.off[c as usize + 1] as usize);
        pops += 1;
        if e > s {
            let thr = if res.len() >= ef { res.peek().unwrap().0 } else { i64::MAX };
            if let Some(bl) = blob {
                // L2-DUP expansion: sequential slot read (codes + ids from the blob).
                // X1-equivalent: prefetch the blob region (first lines) + ids before scoring;
                // X2-equivalent handled by the shared next-pop block above (edge-list
                // prefetch is gather-arm metadata; the blob arm's metadata IS the blob).
                let bo8 = c as usize * 8;  // ioff raw i64le bytes: element c at byte c*8
                let bo = i64::from_le_bytes(bl.ioff[bo8..bo8 + 8].try_into().unwrap()) as usize;
                let base = bl.codes.as_ptr().wrapping_add(bo * BYTES);
                prefetch(base);
                prefetch(unsafe { base.add(64) });
                prefetch(unsafe { base.add(128) });
                prefetch(unsafe { base.add(192) });
                let ibase = bl.ids.as_ptr().wrapping_add(bo * 4) as *const u8;
                prefetch(ibase);
                prefetch(unsafe { ibase.add(64) });
                for i in s..e {
                    let slot = bo + (i - s);
                    let j = u32::from_le_bytes(bl.ids[slot * 4..slot * 4 + 4].try_into().unwrap());
                    let row = &bl.codes[slot * BYTES..slot * BYTES + BYTES];
                    let dn2v = codes.dn2[j as usize];
                    if visited[j as usize] != gen {
                        visited[j as usize] = gen;
                        evals += 1;
                        let k = match kt {
                            Some(kk) => key_kernel_row(row, dn2v, kk, p),
                            None => key_f64_row(row, dn2v, p),
                        };
                        if res.len() < ef || kb(k) < thr {
                            cand.push(std::cmp::Reverse((kb(k), j)));
                        }
                    }
                }
            } else {
            // X1: intra-expansion prefetch — the ~14 neighbor fetches are mutually
            // independent once the edge list lands; issue code-row (+dn2) prefetches
            // for ALL neighbors first, then evaluate (po/GF_PFPO discipline,
            // copy-adapted). Prefetch is side-effect-free: no semantics change.
            for i in s..e {
                let j = g.to[i] as usize;
                let row = codes.codes.as_ptr().wrapping_add(j * BYTES);
                prefetch(row);
                prefetch(unsafe { row.add(64) });
                prefetch((&codes.dn2[j] as *const f32) as *const u8);
            }
            for i in s..e {
                let j = g.to[i];
                if visited[j as usize] != gen {
                    visited[j as usize] = gen;
                    evals += 1;
                    let k = key(j);
                    if res.len() < ef || kb(k) < thr {
                        cand.push(std::cmp::Reverse((kb(k), j)));
                    }
                }
            }
            }
        }
    }
    let pool: Vec<u32> = res.into_iter().map(|(_, v)| v).collect();
    WalkOut { pool, pops, evals }
}

// M8 CERTIFICATE WALK (PREREG_M8_CERT_20261121): identical pop/push sequence to walk()
// (same keys, same heaps, same tie discipline) + ONE early-break (Law 2: stop earlier
// only). Certificate in estimator-key space: stop when top-10-by-key membership of res
// has been unchanged for CERT_T consecutive pops AND frontier min key > 10th-best key
// + CERT_M margin. Natural termination unchanged; whichever fires first. CERT_ON=0
// disables the break entirely (control arm, Law 4).
fn walk_cert(g: &Graph, codes: &Codes, p: &QueryPrep, kt: Option<&KernelTables>, ef: usize, visited: &mut Vec<u32>, gen: u32, cert_t: usize, cert_m: f64, cert_k: usize, cert_on: bool) -> WalkOut {
    let key = |c: u32| -> f64 {
        match kt {
            Some(k) => key_kernel(codes, k, p, c),
            None => key_f64(codes, p, c),
        }
    };
    let mut cand: BinaryHeap<Cand> = BinaryHeap::new();
    let mut res: BinaryHeap<Res> = BinaryHeap::new();
    let k0 = key(g.medoid);
    cand.push(std::cmp::Reverse((kb(k0), g.medoid)));
    visited[g.medoid as usize] = gen;
    let mut pops = 0usize;
    let mut evals = 0usize;
    let mut stab = 0usize;
    let mut prev10: Vec<u32> = Vec::new();
    while let Some(std::cmp::Reverse((kc, c))) = cand.pop() {
        if let Some(&std::cmp::Reverse((_, nxt))) = cand.peek() {
            let ns = g.off[nxt as usize] as usize;
            let ne = g.off[nxt as usize + 1] as usize;
            if ne > ns {
                let p = unsafe { g.to.as_ptr().add(ns) } as *const u8;
                prefetch(p);
                if (ne - ns) * 8 > 64 {
                    prefetch(unsafe { p.add(64) });
                }
            }
        }
        if res.len() >= ef && kc > res.peek().unwrap().0 {
            break;
        }
        res.push((kc, c));
        if res.len() > ef {
            res.pop();
        }
        let (s, e) = (g.off[c as usize] as usize, g.off[c as usize + 1] as usize);
        pops += 1;
        if e > s {
            let thr = if res.len() >= ef { res.peek().unwrap().0 } else { i64::MAX };
            for i in s..e {
                let j = g.to[i] as usize;
                let row = codes.codes.as_ptr().wrapping_add(j * BYTES);
                prefetch(row);
                prefetch(unsafe { row.add(64) });
                prefetch((&codes.dn2[j] as *const f32) as *const u8);
            }
            for i in s..e {
                let j = g.to[i];
                if visited[j as usize] != gen {
                    visited[j as usize] = gen;
                    evals += 1;
                    let k = key(j);
                    if res.len() < ef || kb(k) < thr {
                        cand.push(std::cmp::Reverse((kb(k), j)));
                    }
                }
            }
        }
        if cert_on && res.len() >= cert_k {   // AMENDMENT A2: anchor at top-K BEST by key (= scored depth via CERT_K)
            let mut top: Vec<(i64, u32)> = res.iter().copied().collect();
            top.select_nth_unstable_by_key(cert_k - 1, |&(k, _)| k);
            top.truncate(cert_k);       // K SMALLEST keys = K best (keys are distances: smaller = better)
            let kth_f = f64::from_bits(top[cert_k - 1].0 as u64);
            let mut tk: Vec<u32> = top.iter().map(|&(_, v)| v).collect();
            tk.sort_unstable();
            if tk == prev10 {
                stab += 1;
            } else {
                stab = 0;
                prev10 = tk;
            }
            let frontier = cand.peek().map(|&std::cmp::Reverse((k, _))| k).unwrap_or(i64::MAX);
            if stab >= cert_t && frontier > kb(kth_f + cert_m) {
                break;
            }
        }
    }
    let pool: Vec<u32> = res.into_iter().map(|(_, v)| v).collect();
    WalkOut { pool, pops, evals }
}

fn load_gt() -> Vec<Vec<u32>> {
    let DATA: &str = data_dir();
    let raw = fs::read(format!("{DATA}/gt100_1k.u32")).unwrap();
    raw.chunks_exact(400)
        .map(|c| c.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect())
        .collect()
}

fn main() {
    let DATA: &str = data_dir();
    let mode = std::env::args().nth(1).unwrap_or_else(|| "v3".into());
    let t0 = Instant::now();
    let graph_path = std::env::args().find(|a| a.ends_with(".ypfl")).unwrap_or_else(|| format!("{DATA}/graph_crown_t.ypfl"));
    eprintln!("crown graph: {}", graph_path);
    let graph = load_ypfl(&graph_path);
    let codes = load_codes();
    let lv = load_lv();
    // S5 fix: campaign query/gt files are OPTIONAL (container fits produce none).
    // Modes that need them still find them in the campaign dir; query/serve with
    // QUERY_IN run fine without.
    let qr = fs::read(format!("{DATA}/rot_queries_f64.bin")).unwrap_or_default();
    let qn2r = fs::read(format!("{DATA}/rot_qn2_f64.bin")).unwrap_or_default();
    let load_s = t0.elapsed().as_secs_f64();
    let rss_mb = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output().map(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<f64>().unwrap_or(0.0) / 1024.0)
        .unwrap_or(0.0);
    eprintln!("crown load: {load_s:.1}s RSS {rss_mb:.0} MB; edges {}", graph.to.len());

    let gt = if std::path::Path::new(&format!("{DATA}/gt100_1k.u32")).exists() { load_gt() } else { Vec::new() };
    // EF dial for the Stage-5 NULL curve (B-2 close-out): env EF, default 256 unchanged.
    let ef: usize = std::env::var("EF").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
    let qp_all: Vec<f64> = qr.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let qn2_all: Vec<f64> = qn2r.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();

    match mode.as_str() {
        "v3" => {
            // equivalence vs the f64 oracle
            let reff = fs::read_to_string(format!("{DATA}/v3_ref64.json")).unwrap();
            let ref_recall: f64 = extract(&reff, "\"recall\": ").parse().unwrap();
            let mut all_match = true;
            let mut rec_sum = 0f64;
            let mut visited = vec![u32::MAX; N];
            let mut gen = 0u32;
            for qi in 0..1000 {
                gen = gen.wrapping_add(1);
                let p = prep_query(&qp_all[qi * D..qi * D + D], qn2_all[qi], &lv);
                let w = walk(&graph, &codes, None, &p, None, ef, &mut visited, gen);
                let hits = w.pool.iter().filter(|x| gt[qi].contains(x)).count();
                rec_sum += hits as f64 / 100.0;
                // pop/evals comparison (extract from the reference JSON inline)
                if !ref_line_match(&reff, qi, w.pops, w.evals) {
                    println!("MISMATCH q{qi}: rust pops={} evals={}", w.pops, w.evals);
                    all_match = false;
                    if qi > 20 { break; }
                }
            }
            println!("V3 equivalence: per-query pops/evals match = {all_match}; rust recall {:.4} (oracle {ref_recall:.4})", rec_sum / 1000.0);
        }
        "serve" => {
            // S4: persistent query server (VIBE prepared-query hooks). Loads the index
            // ONCE, then loops: read exactly D*4 bytes (one raw f32 query) from stdin,
            // write K_OUT u32 LE ranked ids to stdout, flush. stdin EOF = clean exit.
            // Walk identical to `query`; GATE: pipe ids byte-identical to QUERY_IN run.
            use std::io::{Read, Write};
            let k_out: usize = std::env::var("K_OUT").ok().and_then(|v| v.parse().ok()).unwrap_or(100);
            let rerank = std::env::var("RERANK").ok().as_deref() == Some("1");
            let payload: Vec<f32> = if rerank {
                let raw = fs::read(format!("{DATA}/payload_677k.f32")).expect("payload");
                raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
            } else { Vec::new() };
            let praw = fs::read(format!("{DATA}/rot_P.f32")).expect("rot_P");
            let pmat: Vec<f32> = praw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let sin_h = std::io::stdin();
            let mut sin = sin_h.lock();
            let sout_h = std::io::stdout();
            let mut sout = std::io::BufWriter::new(sout_h.lock());
            let mut visited = vec![u32::MAX; N];
            let mut gen = 0u32;
            let mut buf = vec![0u8; D * 4];
            eprintln!("crown serve: ready (ef={}, k={}, rerank={})", ef, k_out, rerank);
            loop {
                if sin.read_exact(&mut buf).is_err() { break; }
                let rq: Vec<f32> = buf.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let mut qrot = vec![0f64; D];
                let mut qn2v = 0f64;
                for i in 0..D {
                    let mut acc = 0f64;
                    for j in 0..D { acc += pmat[i * D + j] as f64 * rq[j] as f64; }
                    qrot[i] = acc;
                    qn2v += acc * acc;
                }
                gen = gen.wrapping_add(1);
                let p = prep_query(&qrot, qn2v, &lv);
                let kt = build_kernel_tables(&p);
                let w = walk(&graph, &codes, None, &p, Some(&kt), ef, &mut visited, gen);
                if rerank {
                    let mut qn2r = 0f64;
                    for d in 0..D { qn2r += (rq[d] as f64) * (rq[d] as f64); }
                    let mut scored: Vec<(K, u32)> = w.pool.iter().map(|&v| {
                        let row = &payload[v as usize * D..v as usize * D + D];
                        let mut dot = 0f64;
                        for d in 0..D { dot += row[d] as f64 * rq[d] as f64; }
                        let mut xn2 = 0f64;
                        for d in 0..D { xn2 += (row[d] as f64) * (row[d] as f64); }
                        (K(qn2r + xn2 - 2.0 * dot), v)
                    }).collect();
                    scored.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
                    for &(_, v) in scored.iter().take(k_out) { sout.write_all(&v.to_le_bytes()).unwrap(); }
                } else {
                    let mut ranked: Vec<(i64, u32)> = w.pool.iter().map(|&v| (kb(key_kernel(&codes, &kt, &p, v)), v)).collect();
                    ranked.sort_unstable();
                    for &(_, v) in ranked.iter().take(k_out) { sout.write_all(&v.to_le_bytes()).unwrap(); }
                }
                sout.flush().unwrap();
            }
        }
        "query" => {
            // S2 (VIBE entry): id-emitting query mode. Walk UNTOUCHED -- identical
            // prep_query/walk calls as the `time` kernel arm. Ranking keys are
            // RE-COMPUTED on the emitted pool (output-side only; walk state never
            // read or written). GATE: the printed RUN columns must equal the bank
            // bit-identically (ef160 0.9160/168.4/2583 ; ef256 0.9689/264.1/3803).
            let k_out: usize = std::env::var("K_OUT").ok().and_then(|v| v.parse().ok()).unwrap_or(100);
            let out_path = std::env::var("QUERY_OUT").unwrap_or_else(|_| format!("{DATA}/query_out.u32"));
            // RERANK=1 (VIBE entry config): exact f32 L2 re-rank of the ef-pool before
            // top-k emission. Output-side only; walk untouched. Prediction (pre-registered
            // 2026-11-27): re-ranked top-100 recall == pool containment (gt = true top-100).
            let rerank = std::env::var("RERANK").ok().as_deref() == Some("1");
            // QUERY_IN (VIBE plumbing): raw f32 queries, any count; engine rotates
            // internally (r = q @ P.T, matching t1_prep). Absent -> campaign files.
            let query_in = std::env::var("QUERY_IN").ok();
            let (qp_use, qn2_use, nq): (Vec<f64>, Vec<f64>, usize) = if let Some(qf) = &query_in {
                let raw = fs::read(qf).expect("QUERY_IN");
                let rq: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let nq = rq.len() / D;
                let praw = fs::read(format!("{DATA}/rot_P.f32")).expect("rot_P");
                let pmat: Vec<f32> = praw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let mut qp = vec![0f64; nq * D];
                let mut qn = vec![0f64; nq];
                for qi in 0..nq {
                    for i in 0..D {
                        let mut acc = 0f64;
                        for j in 0..D { acc += pmat[i * D + j] as f64 * rq[qi * D + j] as f64; }
                        qp[qi * D + i] = acc;
                        qn[qi] += acc * acc;
                    }
                }
                (qp, qn, nq)
            } else {
                (qp_all.clone(), qn2_all.clone(), 1000)
            };
            let payload: Vec<f32> = if rerank {
                let raw = fs::read(format!("{DATA}/payload_677k.f32")).expect("payload");
                raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
            } else { Vec::new() };
            // Re-rank metric lives in RAW space (payload + raw queries): the codes
            // use rotated+standardized space, but payload_677k.f32 is UNROTATED and
            // gt is raw-space exact top-100 (verified 2026-11-27: raw-space re-rank
            // of the ef256 pool = 0.9689 = containment, exactly as pre-registered).
            let raw_q: Vec<f32> = if rerank {
                let src = query_in.clone().unwrap_or_else(|| format!("{DATA}/queries_1k.f32"));
                let raw = fs::read(src).expect("raw queries");
                raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
            } else { Vec::new() };
            let mut rec_rr = 0f64;
            let mut visited = vec![u32::MAX; N];
            let mut gen = 0u32;
            let mut out: Vec<u8> = Vec::with_capacity(1000 * k_out * 4);
            let (mut rec_sum, mut pops_sum, mut evals_sum) = (0f64, 0usize, 0usize);
            let tq = Instant::now();
            let have_gt = gt.len() >= nq && query_in.is_none();
            for qi in 0..nq {
                gen = gen.wrapping_add(1);
                let p = prep_query(&qp_use[qi * D..qi * D + D], qn2_use[qi], &lv);
                let kt = build_kernel_tables(&p);
                let w = walk(&graph, &codes, None, &p, Some(&kt), ef, &mut visited, gen);
                pops_sum += w.pops;
                evals_sum += w.evals;
                if have_gt { rec_sum += w.pool.iter().filter(|x| gt[qi].contains(x)).count() as f64 / 100.0; }
                if rerank {
                    let q = &raw_q[qi * D..qi * D + D];
                    let mut qn2v = 0f64;
                    for d in 0..D { qn2v += (q[d] as f64) * (q[d] as f64); }
                    let mut scored: Vec<(K, u32)> = w.pool.iter().map(|&v| {
                        let row = &payload[v as usize * D..v as usize * D + D];
                        let mut dot = 0f64;
                        for d in 0..D { dot += row[d] as f64 * q[d] as f64; }
                        let mut xn2 = 0f64;
                        for d in 0..D { xn2 += (row[d] as f64) * (row[d] as f64); }
                        (K(qn2v + xn2 - 2.0 * dot), v)
                    }).collect();
                    scored.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
                    if have_gt { rec_rr += scored.iter().take(100).filter(|&&(_, v)| gt[qi].contains(&v)).count() as f64 / 100.0; }
                    for &(_, v) in scored.iter().take(k_out) { out.extend_from_slice(&v.to_le_bytes()); }
                } else {
                    let mut ranked: Vec<(i64, u32)> = w.pool.iter().map(|&v| (kb(key_kernel(&codes, &kt, &p, v)), v)).collect();
                    ranked.sort_unstable();
                    for &(_, v) in ranked.iter().take(k_out) { out.extend_from_slice(&v.to_le_bytes()); }
                }
            }
            let wall = tq.elapsed().as_secs_f64();
            std::fs::write(&out_path, &out).expect("write query_out");
            println!("QUERY: wrote {} ids (k={}, nq={}, ranked) -> {}", out.len() / 4, k_out, nq, out_path);
            if have_gt {
                println!(
                    "RUN (kernel): qps={:.0} recall={:.4} pops/q={:.1} evals/q={} wall={:.2}s",
                    nq as f64 / wall, rec_sum / nq as f64, pops_sum as f64 / nq as f64, evals_sum / nq, wall
                );
                if rerank {
                    println!("RERANK: true-top100 recall={:.4} (pool containment={:.4}) | e2e qps incl rerank={:.0}",
                        rec_rr / nq as f64, rec_sum / nq as f64, nq as f64 / wall);
                }
            } else {
                println!("RUN (kernel): qps={:.0} pops/q={:.1} evals/q={} wall={:.2}s (no gt; recall n/a)",
                    nq as f64 / wall, pops_sum as f64 / nq as f64, evals_sum / nq, wall);
            }
        }
        "time" => {
            let use_kernel = std::env::args().nth(2).as_deref() == Some("kernel");
            // warmup pass (untimed): faults in codes+graph, warms heaps
            {
                let mut visited = vec![u32::MAX; N];
                for qi in 0..1000 {
                    let p = prep_query(&qp_all[qi * D..qi * D + D], qn2_all[qi], &lv);
                    let kt = if use_kernel { Some(build_kernel_tables(&p)) } else { None };
                    let _ = walk(&graph, &codes, None, &p, kt.as_ref(), ef, &mut visited, 1);
                }
            }
            let mut visited = vec![u32::MAX; N];
            let mut gen = 0u32;
            for run in 0..2 {
                let t0 = Instant::now();
                let mut rec_sum = 0f64;
                let mut pops_sum = 0usize;
                let mut evals_sum = 0usize;
                for qi in 0..1000 {
                    gen = gen.wrapping_add(1);
                    let p = prep_query(&qp_all[qi * D..qi * D + D], qn2_all[qi], &lv);
                    let kt = if use_kernel { Some(build_kernel_tables(&p)) } else { None };
                    let w = walk(&graph, &codes, None, &p, kt.as_ref(), ef, &mut visited, gen);
                    pops_sum += w.pops;
                    evals_sum += w.evals;
                    rec_sum += w.pool.iter().filter(|x| gt[qi].contains(x)).count() as f64 / 100.0;
                }
                let wall = t0.elapsed().as_secs_f64();
                println!(
                    "RUN {} ({}): qps={:.0} recall={:.4} pops/q={:.1} evals/q={} wall={:.2}s",
                    run + 1,
                    if use_kernel { "kernel" } else { "f64" },
                    1000.0 / wall,
                    rec_sum / 1000.0,
                    pops_sum as f64 / 1000.0,
                    evals_sum / 1000,
                    wall
                );
            }
        }
        "cert" => {
            // M8 certificate walk (PREREG_M8_CERT_20261121). Env: CERT_T (default 16),
            // CERT_M (default 0.005), CERT_ON (default 1; 0 = control arm, Law 4).
            let cert_t: usize = std::env::var("CERT_T").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
            let cert_m: f64 = std::env::var("CERT_M").ok().and_then(|v| v.parse().ok()).unwrap_or(0.005);
            let cert_k: usize = std::env::var("CERT_K").ok().and_then(|v| v.parse().ok()).unwrap_or(100);
            let cert_on = std::env::var("CERT_ON").map(|v| v != "0").unwrap_or(true);
            eprintln!("cert mode: T={cert_t} m={cert_m} K={cert_k} on={cert_on} ef={ef}");
            {
                let mut visited = vec![u32::MAX; N];
                for qi in 0..1000 {
                    let p = prep_query(&qp_all[qi * D..qi * D + D], qn2_all[qi], &lv);
                    let kt = Some(build_kernel_tables(&p));
                    let _ = walk_cert(&graph, &codes, &p, kt.as_ref(), ef, &mut visited, 1, cert_t, cert_m, cert_k, cert_on);
                }
            }
            for run in 0..2 {
                let t0 = Instant::now();
                let mut rec_sum = 0f64;
                let mut pops_sum = 0usize;
                let mut evals_sum = 0usize;
                let mut recs = Vec::new();
                let mut visited = vec![u32::MAX; N];
                for qi in 0..1000 {
                    let p = prep_query(&qp_all[qi * D..qi * D + D], qn2_all[qi], &lv);
                    let kt = Some(build_kernel_tables(&p));
                    let w = walk_cert(&graph, &codes, &p, kt.as_ref(), ef, &mut visited, qi as u32 + 2, cert_t, cert_m, cert_k, cert_on);
                    pops_sum += w.pops;
                    evals_sum += w.evals;
                    let r = w.pool.iter().filter(|x| gt[qi].contains(x)).count() as f64 / 100.0;
                    rec_sum += r;
                    recs.push(r);
                }
                recs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let wall = t0.elapsed().as_secs_f64();
                println!(
                    "CERT RUN {} (on={}): qps={:.0} recall={:.4} pops/q={:.1} evals/q={} wall={:.2}s | rec p01={:.4} p50={:.4} p99={:.4}",
                    run + 1, cert_on, 1000.0 / wall, rec_sum / 1000.0,
                    pops_sum as f64 / 1000.0, evals_sum / 1000, wall,
                    recs[10], recs[500], recs[989]
                );
            }
        }
        "dup" => {
            // L2-DUP: gate (bit-identity vs v3_ref64) then paired warm timing + cold runs.
            // PREREG: ~/yp_ann/PREREG_L2_DUP_20261115.md. Kernel tables on both arms.
            let blob = load_blob();
            // ---- GATE: blob+kernel vs gather+kernel per-query IDENTITY (same key mode;
            // v3_ref64 is the f64-oracle arm - cross-mode per-query equality does not hold
            // under i16 quantization; 0.9690 is the banked kernel-arm recall anchor).
            let blob = load_blob();
            let mut all_match = true;
            let mut rec_b = 0f64; let mut rec_g = 0f64;
            {
                let mut visited = vec![u32::MAX; N];
                let mut gen = 0u32;
                for qi in 0..1000 {
                    gen = gen.wrapping_add(1);
                    let p = prep_query(&qp_all[qi * D..qi * D + D], qn2_all[qi], &lv);
                    let kt = Some(build_kernel_tables(&p));
                    let wb = walk(&graph, &codes, Some(&blob), &p, kt.as_ref(), ef, &mut visited, gen);
                    gen = gen.wrapping_add(1);
                    let wg = walk(&graph, &codes, None, &p, kt.as_ref(), ef, &mut visited, gen);
                    rec_b += wb.pool.iter().filter(|x| gt[qi].contains(x)).count() as f64 / 100.0;
                    rec_g += wg.pool.iter().filter(|x| gt[qi].contains(x)).count() as f64 / 100.0;
                    if wb.pops != wg.pops || wb.evals != wg.evals {
                        if all_match {
                            println!("DUP GATE first divergence q{qi}: blob pops={} evals={} | gather pops={} evals={}",
                                     wb.pops, wb.evals, wg.pops, wg.evals);
                        }
                        all_match = false;
                    }
                }
            }
            println!("DUP GATE: blob==gather (kernel arm) identity = {all_match}; recall blob {:.5} gather {:.5} (banked kernel class 0.9690)",
                     rec_b / 1000.0, rec_g / 1000.0);
            if !all_match || (rec_b / 1000.0 - 0.9690).abs() > 0.003 {
                println!("DUP GATE FAILED - no timing (divergent regime)");
                return;
            }
            // ---- PAIRED WARM TIMING: pre-fault both arms, interleave 3 pairs ----
            fn timed_pass(graph: &Graph, codes: &Codes, blob: Option<&Blob>, qp_all: &[f64], qn2_all: &[f64], lv: &[f64], gt: &[Vec<u32>], ef: usize) -> (f64, f64, f64, f64) {
                let mut visited = vec![u32::MAX; N];
                let mut gen = 0u32;
                let t0 = Instant::now();
                let mut rec_sum = 0f64; let mut pops_sum = 0usize; let mut evals_sum = 0usize;
                for qi in 0..1000 {
                    gen = gen.wrapping_add(1);
                    let p = prep_query(&qp_all[qi * D..qi * D + D], qn2_all[qi], lv);
                    let kt = Some(build_kernel_tables(&p));
                    let w = walk(graph, codes, blob, &p, kt.as_ref(), ef, &mut visited, gen);
                    pops_sum += w.pops; evals_sum += w.evals;
                    rec_sum += w.pool.iter().filter(|x| gt[qi].contains(x)).count() as f64 / 100.0;
                }
                let wall = t0.elapsed().as_secs_f64();
                (1000.0 / wall, rec_sum / 1000.0, pops_sum as f64 / 1000.0, evals_sum as f64 / 1000.0)
            }
            // warmup (fault-in) both arms
            {
                let (q, _, _, _) = timed_pass(&graph, &codes, None, &qp_all, &qn2_all, &lv, &gt, ef);
                let (q2, _, _, _) = timed_pass(&graph, &codes, Some(&blob), &qp_all, &qn2_all, &lv, &gt, ef);
                eprintln!("dup warmup: gather {q:.0} qps | blob {q2:.0} qps (untimed)");
            }
            let mut g_med = Vec::new(); let mut b_med = Vec::new();
            for pair in 0..3 {
                let (gq, gr, gp, ge) = timed_pass(&graph, &codes, None, &qp_all, &qn2_all, &lv, &gt, ef);
                let (bq, br, bp, be) = timed_pass(&graph, &codes, Some(&blob), &qp_all, &qn2_all, &lv, &gt, ef);
                println!("PAIR {}: gather {:.0} qps (R {:.4} pops {:.1} evals {:.0}) | blob {:.0} qps (R {:.4} pops {:.1} evals {:.0}) | ratio {:.2}x",
                         pair + 1, gq, gr, gp, ge, bq, br, bp, be, bq / gq);
                g_med.push(gq); b_med.push(bq);
            }
            g_med.sort_by(|a, b| a.partial_cmp(b).unwrap());
            b_med.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("WARM PAIRED: gather median {:.0} qps | blob median {:.0} qps | RATIO {:.2}x",
                     g_med[1], b_med[1], b_med[1] / g_med[1]);
            // ---- COLD RUNS: fresh copies, first-touch ----
            for (tag, is_blob) in [("gather", false), ("blob", true)] {
                let src = if is_blob { format!("{DATA}/blob_yahoo_codes.bin") } else { format!("{DATA}/codes2bit.u8") };
                let fresh = format!("/tmp/fresh_{}.bin", if is_blob { "blob" } else { "codes" });
                std::fs::copy(&src, &fresh).unwrap();
                if is_blob {
                    std::fs::copy(format!("{DATA}/blob_yahoo_ids.bin"), format!("{fresh}.ids")).unwrap();
                }
                if is_blob {
                    let fresh_blob = Blob {
                        codes: fs::read(&fresh).unwrap(),
                        ids: fs::read(format!("{fresh}.ids")).unwrap(),
                        ioff: fs::read(format!("{DATA}/blob_yahoo_ioff.bin")).unwrap(),
                    };
                    let (q, r, _, _) = timed_pass(&graph, &codes, Some(&fresh_blob), &qp_all, &qn2_all, &lv, &gt, ef);
                    println!("COLD {}: {:.0} qps (R {:.4}, first-touch fresh copy)", tag, q, r);
                } else {
                    let fresh_codes = Codes { codes: fs::read(&fresh).unwrap(), dn2: fs::read(format!("{DATA}/dec_norm2.f32")).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
                    let (q, r, _, _) = timed_pass(&graph, &fresh_codes, None, &qp_all, &qn2_all, &lv, &gt, ef);
                    println!("COLD {}: {:.0} qps (R {:.4}, first-touch fresh copy)", tag, q, r);
                }
                let _ = std::fs::remove_file(&fresh);
                if is_blob {
                    let _ = std::fs::remove_file(format!("{fresh}.ids"));
                }
            }
        }
        "key" => {
            // debug: crown key <qi> <c> — print the f64 key for one (query, candidate)
            let qi: usize = std::env::args().nth(2).unwrap().parse().unwrap();
            let c: u32 = std::env::args().nth(3).unwrap().parse().unwrap();
            let p = prep_query(&qp_all[qi * D..qi * D + D], qn2_all[qi], &lv);
            println!("key q{qi} c{c} = {:.17}", key_f64(&codes, &p, c));
        }
        "pool" => {
            let qi: usize = std::env::args().nth(2).unwrap().parse().unwrap();
            let p = prep_query(&qp_all[qi * D..qi * D + D], qn2_all[qi], &lv);
            let mut visited = vec![u32::MAX; N];
            let w = walk(&graph, &codes, None, &p, None, ef, &mut visited, 1);
            println!("rust q{qi}: pops={} evals={} pool={:?}", w.pops, w.evals, w.pool);
        }
        _ => eprintln!("usage: crown [v3|time [kernel]|key qi c|pool qi]"),
    }
}

fn extract(s: &str, key: &str) -> String {
    let i = s.find(key).unwrap() + key.len();
    s[i..].split([',', '\n', '}']).next().unwrap().trim().to_string()
}

fn ref_line_match(reff: &str, qi: usize, pops: usize, evals: usize) -> bool {
    // parse the reference JSON queries array inline (std-only, no serde)
    let pat = format!("{{\"q\": {qi}, \"pops\": ");
    let i = match reff.find(&pat) {
        Some(i) => i,
        None => return false,
    };
    let tail = &reff[i + pat.len()..];
    let rp: usize = tail.split(',').next().unwrap().trim().parse().unwrap();
    let epat = "\"evals\": ";
    let j = tail.find(epat).unwrap() + epat.len();
    let re_: usize = tail[j..].split(',').next().unwrap().trim().parse().unwrap();
    rp == pops && re_ == evals
}
