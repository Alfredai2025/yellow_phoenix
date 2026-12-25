// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// step4_canddump.rs — ceiling-probe candidate generator (STEP 4 DAY 1).
// Walks the EXISTING vamana YPFL graph with EXACT f32 cosine on the raw
// payload (code-agnostic topology delivery; the ceiling probe then measures
// how well the RaBitQ estimator ranks what the walk delivers). Dumps, per
// query and per cand tier, the beam-search result set (exactly `cand` ids,
// u32::MAX padded) to a binary file for the numpy probe.
//
// Usage: step4_canddump <graph.ypfl> <payload.f32> <queries.f32> <out.bin> <cand,cand,...>

use std::collections::BinaryHeap;

#[derive(Clone, Copy, PartialEq)]
struct Fk(f32);
impl Eq for Fk {}
impl PartialOrd for Fk {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(o)) }
}
impl Ord for Fk {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        // reverse: BinaryHeap pops the LARGEST; we want smallest distance on top
        o.0.partial_cmp(&self.0).unwrap_or(std::cmp::Ordering::Equal)
    }
}

struct Graph {
    edges: Vec<u32>,
    off: Vec<u32>,
    ep: usize,
}

/// Minimal YPFL v2/v3/v4/v5 topology loader (transcribed from bit_hnsw::load_ypfl,
/// minus the codes-arity check — this tool carries no codes).
fn load_ypfl(path: &str) -> std::io::Result<Graph> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path)?;
    let mut buf8 = [0u8; 8];
    let mut buf4 = [0u8; 4];
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic)?;
    assert_eq!(&magic, b"YPFL", "bad magic");
    let mut version = [0u8; 1];
    file.read_exact(&mut version)?;
    let v = version[0];
    assert!(v == 2 || v == 3 || v == 4 || v == 5, "unsupported version {v}");
    let mut rd8 = |f: &mut std::fs::File, buf: &mut [u8; 8]| -> std::io::Result<usize> {
        f.read_exact(buf).map(|_| u64::from_le_bytes(*buf) as usize)
    };
    let _dim = rd8(&mut file, &mut buf8)?;
    let _m = rd8(&mut file, &mut buf8)?;
    let _efc = rd8(&mut file, &mut buf8)?;
    let _efs = rd8(&mut file, &mut buf8)?;
    let num_layers = rd8(&mut file, &mut buf8)?;
    let ep_raw = rd8(&mut file, &mut buf8)?;
    let node_count = rd8(&mut file, &mut buf8)?;
    if v == 4 {
        let f16_len = rd8(&mut file, &mut buf8)?;
        file.seek(SeekFrom::Current((f16_len * 2) as i64))?;
    } else {
        let arena_len = rd8(&mut file, &mut buf8)?;
        file.seek(SeekFrom::Current((arena_len * 4) as i64))?;
    }
    // v2 interleaved is not expected for vamana; handle v3/4/5 path only
    assert!(v == 3 || v == 4 || v == 5, "v2 interleaved not supported here");
    for _ in 0..node_count {
        file.read_exact(&mut buf8)?; // id
        let _ = rd8(&mut file, &mut buf8)?; // off
    }
    assert_eq!(num_layers, 1, "expected single-layer vamana, got {num_layers}");
    let edges_len = rd8(&mut file, &mut buf8)?;
    let mut edges = Vec::with_capacity(edges_len);
    for _ in 0..edges_len {
        file.read_exact(&mut buf4)?;
        edges.push(u32::from_le_bytes(buf4));
        file.read_exact(&mut buf4)?; // cached f32 dist — skipped
    }
    let mut off = Vec::with_capacity(node_count + 1);
    for _ in 0..=node_count {
        file.read_exact(&mut buf4)?;
        off.push(u32::from_le_bytes(buf4));
    }
    Ok(Graph { edges, off, ep: ep_raw })
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 6 {
        eprintln!("usage: {} <graph.ypfl> <payload.f32> <queries.f32> <out.bin> <cand,cand,...>", a[0]);
        std::process::exit(2);
    }
    let g = load_ypfl(&a[1]).expect("load ypfl");
    let n = g.off.len() - 1;
    let payload = std::fs::read(&a[2]).expect("read payload");
    assert!(payload.len() == n * 384 * 4, "payload size != n*384*4");
    let queries = std::fs::read(&a[3]).expect("read queries");
    let nq = queries.len() / (384 * 4);
    let cands: Vec<usize> = a[5].split(',').map(|s| s.parse().unwrap()).collect();

    // per-row squared norms (raw payload — walk metric = L2, SAME as gt basis:
    // cfg.json normalize:false; L2 ranking key = ||x||^2 - 2x·q, ascending)
    let xb = |i: usize, j: usize| -> f32 {
        f32::from_le_bytes(payload[(i * 384 + j) * 4..(i * 384 + j) * 4 + 4].try_into().unwrap())
    };
    let mut xnorm2 = vec![0f32; n];
    for i in 0..n {
        let mut s = 0f32;
        for j in 0..384 { let v = xb(i, j); s += v * v; }
        xnorm2[i] = s;
    }
    let edges_of = |idx: usize| -> &[u32] {
        &g.edges[g.off[idx] as usize..g.off[idx + 1] as usize]
    };
    let mut visited = vec![0u32; n];
    let mut gen = 0u32;

    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(&(nq as u32).to_le_bytes());
    out.extend_from_slice(&(cands.len() as u32).to_le_bytes());
    for &c in &cands { out.extend_from_slice(&(c as u32).to_le_bytes()); }

    let t0 = std::time::Instant::now();
    for qi in 0..nq {
        let mut q = [0f32; 384];
        for j in 0..384 {
            q[j] = f32::from_le_bytes(queries[(qi * 384 + j) * 4..(qi * 384 + j) * 4 + 4].try_into().unwrap());
        }
        let dot = |i: usize| -> f32 {
            let mut s = 0f32;
            for j in 0..384 { s += xb(i, j) * q[j]; }
            xnorm2[i] - 2.0 * s  // L2^2 ranking key (||q||^2 const dropped), ascending
        };
        for &cand in &cands {
            gen = gen.wrapping_add(1);
            let mut results: BinaryHeap<(Fk, u32)> = BinaryHeap::new();
            let mut cands_heap: BinaryHeap<(Fk, u32)> = BinaryHeap::new(); // smallest-d on top
            let d0 = dot(g.ep);
            results.push((Fk(d0), g.ep as u32));
            cands_heap.push((Fk(d0), g.ep as u32));
            visited[g.ep] = gen;
            while let Some((Fk(cd), ci)) = cands_heap.pop() {
                if results.len() >= cand && cd > results.peek().unwrap().0.0 { break; }
                for &to in edges_of(ci as usize) {
                    let t = to as usize;
                    if visited[t] != gen {
                        visited[t] = gen;
                        let k = dot(t);
                        if results.len() < cand || Fk(k) < results.peek().unwrap().0 {
                            cands_heap.push((Fk(k), to));
                            results.push((Fk(k), to));
                            if results.len() > cand { results.pop(); }
                        }
                    }
                }
            }
            // sort by distance asc, emit exactly `cand` ids (u32::MAX pad)
            let mut v: Vec<(f32, u32)> = results.into_iter().map(|(Fk(d), i)| (d, i)).collect();
            v.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
            for k in 0..cand {
                let id = if k < v.len() { v[k].1 } else { u32::MAX };
                out.extend_from_slice(&id.to_le_bytes());
            }
        }
        if qi % 100 == 0 { eprintln!("[canddump] {qi}/{nq} ({:?})", t0.elapsed()); }
    }
    std::fs::write(&a[4], &out).expect("write out");
    eprintln!("[canddump] DONE nq={nq} tiers={cands:?} -> {} ({} B, {:?})",
              a[4], out.len(), t0.elapsed());
    println!("=== CANDDUMP DONE ===");
}
