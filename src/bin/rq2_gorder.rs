// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// rq2_gorder.rs — STEP 4 LAYER 3: GOrder (graph reordering for cache-efficient
// NNS, NeurIPS'22) relabeling of the f32-built vamana graph + permutation of
// the 2-bit RaBitQ engine arrays. Node.id (payload row index) is UNTOUCHED —
// only node ORDER in the graph/array index space is permuted.
//
// Algorithm: greedy max-labeled-neighbors ordering. cnt[v] = number of
// already-labeled neighbors; repeatedly label the unlabeled node with max
// cnt (tie -> smallest current id). Counts are bounded by max degree (<= 64),
// so buckets[0..=max_deg] of min-heaps give O(1) max (amortized) and
// O(N + E) total. Lazy deletion handles stale heap entries.
//
// Integrity (loud, mandatory):
//   - N and E preserved; permutation is a bijection.
//   - Edge-multiset invariant: the sorted multiset of canonical undirected
//     edges {(min,max)} in ORIGINAL ids must be identical before/after
//     relabeling (new-label edges mapped back through the permutation).
//     FNV-1a over the sorted u64 key arrays, asserted equal.
//
// Usage:
//   rq2_gorder <graph.ypfl> <codes.u8> <sv.f32> <rv.f32> <norm.f32> <out_dir>
// Env: YP_GORDER_MAXDEG (default 256) — bucket array size, must exceed max deg.
//
// Outputs (all NEW files in out_dir, originals never overwritten):
//   rq2_gorder_map.u32                              newpos -> original id
//   rq2_codes_gorder.u8                             96B rows permuted
//   rabitq2_sv_gorder.f32 / rabitq2_rv_gorder.f32   per-node factors permuted
//   rabitq_norm_gorder.f32                          raw norms permuted
//   yahoo_pq96_vamana_r64l200_f32build_gorder.ypfl  YPFL v3, relabeled
//
// YPFL v3 layout written (mirrors pq_vamana.rs exactly):
//   "YPFL" | ver 3 | dim m efc efs num_layers(=1) ep n | arena_len |
//   arena (arena_len f32, copied verbatim from source) |
//   n x (id u64, off u64) | edges_len u64 | edges_len x (to u32, dist f32) |
//   off table (n+1 u32)

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::io::{Read, Seek, SeekFrom, Write};

const UNLABELED: u32 = u32::MAX;

/// YPFL v3 topology: header + node ids + one-layer CSR (edges carry a cached
/// f32 dist we preserve verbatim). The f32 arena is located but not loaded.
struct Ypfl {
    dim: u64,
    m: u64,
    efc: u64,
    efs: u64,
    ep: u64,
    n: u64,
    arena_len: u64,   // f32 words
    arena_off: u64,   // byte offset of arena in the file
    ids: Vec<u64>,
    edges: Vec<u32>,  // E (original index space)
    dists: Vec<f32>,  // E (cached edge dists, preserved)
    off: Vec<u32>,    // n+1
}

fn load_ypfl_v3(path: &str) -> std::io::Result<Ypfl> {
    let mut f = std::fs::File::open(path)?;
    let mut b8 = [0u8; 8];
    let mut b4 = [0u8; 4];
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;
    assert_eq!(&magic, b"YPFL", "bad magic");
    let mut vb = [0u8; 1];
    f.read_exact(&mut vb)?;
    assert_eq!(vb[0], 3, "expected YPFL v3, got {}", vb[0]);
    let mut rd8 = |f: &mut std::fs::File, b: &mut [u8; 8]| -> std::io::Result<u64> {
        f.read_exact(b).map(|_| u64::from_le_bytes(*b))
    };
    let dim = rd8(&mut f, &mut b8)?;
    let m = rd8(&mut f, &mut b8)?;
    let efc = rd8(&mut f, &mut b8)?;
    let efs = rd8(&mut f, &mut b8)?;
    let num_layers = rd8(&mut f, &mut b8)?;
    assert_eq!(num_layers, 1, "expected single-layer vamana");
    let ep = rd8(&mut f, &mut b8)?;
    let n = rd8(&mut f, &mut b8)?;
    let arena_len = rd8(&mut f, &mut b8)?;
    let arena_off = f.stream_position()?;
    f.seek(SeekFrom::Current((arena_len * 4) as i64))?;
    let mut ids = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let id = rd8(&mut f, &mut b8)?;
        let _off = rd8(&mut f, &mut b8)?;
        ids.push(id);
    }
    let edges_len = rd8(&mut f, &mut b8)? as usize;
    let mut edges = Vec::with_capacity(edges_len);
    let mut dists = Vec::with_capacity(edges_len);
    for _ in 0..edges_len {
        f.read_exact(&mut b4)?;
        edges.push(u32::from_le_bytes(b4));
        f.read_exact(&mut b4)?;
        dists.push(f32::from_le_bytes(b4));
    }
    let mut off = Vec::with_capacity(n as usize + 1);
    for _ in 0..=n {
        f.read_exact(&mut b4)?;
        off.push(u32::from_le_bytes(b4));
    }
    Ok(Ypfl { dim, m, efc, efs, ep, n, arena_len, arena_off, ids, edges, dists, off })
}

fn fnv_keys(keys: &[u64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &k in keys {
        for b in k.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Canonical undirected edge key in ORIGINAL id space for the loaded graph.
fn orig_edge_keys(g: &Ypfl) -> Vec<u64> {
    let mut keys = Vec::with_capacity(g.edges.len());
    for u in 0..g.n as usize {
        let uu = u as u64;
        for ei in g.off[u] as usize..g.off[u + 1] as usize {
            let v = g.edges[ei] as u64;
            let (lo, hi) = if uu < v { (uu, v) } else { (v, uu) };
            keys.push((hi << 32) | lo);
        }
    }
    keys
}

/// Edge keys of the RELABELED graph, mapped back through the permutation.
/// label_of = orig -> newpos; order = newpos -> orig. For each original edge
/// (u,v): new-label edge (label_of[u], label_of[v]); mapping the endpoints
/// back via order[] must return {(u,v)} — that is the invariant.
fn relabeled_edge_keys_mapped_back(g: &Ypfl, order: &[u32], label_of: &[u32]) -> Vec<u64> {
    let mut keys = Vec::with_capacity(g.edges.len());
    for u in 0..g.n as usize {
        let un = label_of[u] as u64;
        for ei in g.off[u] as usize..g.off[u + 1] as usize {
            let v = g.edges[ei] as usize;
            let vn = label_of[v] as u64;
            let (lo, hi) = if un < vn { (un, vn) } else { (vn, un) };
            let oa = order[lo as usize] as u64;
            let ob = order[hi as usize] as u64;
            let (rlo, rhi) = if oa < ob { (oa, ob) } else { (ob, oa) };
            keys.push((rhi << 32) | rlo);
        }
    }
    keys
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 7 {
        eprintln!("usage: {} <graph.ypfl> <codes.u8> <sv.f32> <rv.f32> <norm.f32> <out_dir>", a[0]);
        std::process::exit(2);
    }
    let max_deg_bound: usize = std::env::var("YP_GORDER_MAXDEG")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(256);
    let t0 = std::time::Instant::now();

    // ---------- load ----------
    let g = load_ypfl_v3(&a[1]).expect("load ypfl v3");
    let n = g.n as usize;
    let e_total = g.edges.len();
    assert_eq!(g.off.len(), n + 1, "off arity");
    assert_eq!(g.off[n] as usize, e_total, "off[n] != E");
    eprintln!("[gorder] loaded n={} E={} ep={} dim={} m={} efc={} efs={} arena_words={} [{:.1}s]",
        n, e_total, g.ep, g.dim, g.m, g.efc, g.efs, g.arena_len, t0.elapsed().as_secs_f64());

    // ids must be a bijection onto 0..n (vamana built with id = row index);
    // the permutation stays in INDEX space, ids are carried along unchanged.
    {
        let mut seen = vec![false; n];
        for &id in &g.ids {
            let i = id as usize;
            assert!(i < n && !seen[i], "node ids are not a bijection onto 0..n (id={id})");
            seen[i] = true;
        }
    }
    for (i, &to) in g.edges.iter().enumerate() {
        assert!((to as usize) < n, "edge {i} target {to} out of range");
    }

    // degree histogram + max degree
    let mut max_deg = 0usize;
    let mut deg = Vec::with_capacity(n);
    for i in 0..n {
        let d = g.off[i + 1] as usize - g.off[i] as usize;
        deg.push(d);
        if d > max_deg { max_deg = d; }
    }
    assert!(max_deg <= max_deg_bound, "max degree {max_deg} > bucket bound {max_deg_bound}");
    eprintln!("[gorder] max_deg={} deg0_nodes={} avg_deg={:.2} [{:.1}s]",
        max_deg, deg.iter().filter(|&&d| d == 0).count(),
        e_total as f64 / n as f64, t0.elapsed().as_secs_f64());

    // ---------- stage A: edge-multiset hash BEFORE (original id space) ----------
    let mut keys = orig_edge_keys(&g);
    keys.sort_unstable();
    let hash_before = fnv_keys(&keys);
    eprintln!("[gorder] edge multiset hash (orig) = {hash_before:016x} [{:.1}s]",
        t0.elapsed().as_secs_f64());

    // ---------- GOrder labeling ----------
    // buckets[c]: min-heap (by current id) of nodes whose cnt == c. Stale
    // entries (cnt moved on) are skipped at pop time. cur = current max count.
    let mut buckets: Vec<BinaryHeap<Reverse<u32>>> =
        (0..=max_deg).map(|_| BinaryHeap::new()).collect();
    let mut cnt = vec![0u32; n];
    let mut label_of = vec![UNLABELED; n]; // orig -> new label
    for v in 0..n as u32 {
        buckets[0].push(Reverse(v));
    }
    let mut cur = 0usize;
    let mut order: Vec<u32> = Vec::with_capacity(n); // newpos -> orig
    let mut pick_log0 = [0u32; 8];
    for k in 0..n {
        // find the highest nonempty bucket; stale entries are discarded at pop
        loop {
            if buckets[cur].is_empty() {
                assert!(cur > 0, "no live node left at k={k}");
                cur -= 1;
                continue;
            }
            let Reverse(v) = buckets[cur].pop().unwrap();
            if cnt[v as usize] as usize == cur && label_of[v as usize] == UNLABELED {
                if k < pick_log0.len() { pick_log0[k] = v; }
                label_of[v as usize] = k as u32;
                order.push(v);
                for ei in g.off[v as usize] as usize..g.off[v as usize + 1] as usize {
                    let w = g.edges[ei] as usize;
                    if label_of[w] == UNLABELED {
                        cnt[w] += 1;
                        buckets[cnt[w] as usize].push(Reverse(w as u32));
                        if cnt[w] as usize > cur { cur = cnt[w] as usize; }
                    }
                }
                break;
            }
        }
        if (k + 1) % 200_000 == 0 {
            eprintln!("[gorder] labeled {}/{} [{:.1}s]", k + 1, n, t0.elapsed().as_secs_f64());
        }
    }
    assert_eq!(order.len(), n);
    // bijection check (label_of and order must be exact inverses)
    {
        let mut seen = vec![false; n];
        for &o in &order {
            let i = o as usize;
            assert!(i < n && !seen[i], "order is not a bijection");
            seen[i] = true;
        }
        for (i, &l) in label_of.iter().enumerate() {
            assert_ne!(l, UNLABELED, "node {i} unlabeled");
            assert_eq!(order[l as usize] as usize, i, "label/order not inverse");
        }
    }
    eprintln!("[gorder] labeling DONE (first picks orig={:?}) [{:.1}s]",
        pick_log0, t0.elapsed().as_secs_f64());

    // ---------- stage B: edge-multiset hash AFTER (mapped back) ----------
    keys.clear();
    keys.extend(relabeled_edge_keys_mapped_back(&g, &order, &label_of));
    keys.sort_unstable();
    let hash_after = fnv_keys(&keys);
    assert_eq!(e_total, keys.len(), "E changed across relabeling");
    assert_eq!(n, order.len(), "N changed across relabeling");
    assert_eq!(hash_before, hash_after,
        "EDGE MULTISET INVARIANT VIOLATED: before={hash_before:016x} after={hash_after:016x}");
    println!("EDGE MULTISET INVARIANT PASS (N={n} E={e_total} fnv={hash_after:016x}) [{:.1}s]",
        t0.elapsed().as_secs_f64());

    // ---------- outputs ----------
    let out_dir = std::path::Path::new(&a[6]);
    std::fs::create_dir_all(out_dir).expect("create out_dir");
    let p = |name: &str| out_dir.join(name).to_string_lossy().into_owned();

    // map: newpos -> original id
    {
        let mut w = std::io::BufWriter::new(
            std::fs::File::create(p("rq2_gorder_map.u32")).expect("create map"));
        for &o in &order { w.write_all(&o.to_le_bytes()).unwrap(); }
        w.flush().unwrap();
    }
    eprintln!("[gorder] wrote rq2_gorder_map.u32 ({} B)", n * 4);

    // codes: out[newpos] = codes[order[newpos]] — NATIVEd (b27): row width
    // derived from the file (96B for the 384-dim champion, 32B for SIFT
    // native 128), never hardcoded.
    {
        let raw = std::fs::read(&a[2]).expect("codes");
        assert!(raw.len() % n == 0, "codes file {} B not a whole number of n={} rows", raw.len(), n);
        let row_b = raw.len() / n;
        eprintln!("[gorder] NATIVEd: code row_bytes={row_b} (from file)");
        let mut w = std::io::BufWriter::with_capacity(16 << 20,
            std::fs::File::create(p("rq2_codes_gorder.u8")).expect("create codes"));
        for &o in &order {
            w.write_all(&raw[o as usize * row_b..o as usize * row_b + row_b]).unwrap();
        }
        w.flush().unwrap();
    }
    eprintln!("[gorder] wrote rq2_codes_gorder.u8");

    // sv / rv / norm: flat f32 per node, out[newpos] = inp[order[newpos]]
    let read_f32s = |path: &str| -> Vec<f32> {
        let b = std::fs::read(path).expect(path);
        b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    for (arg, name) in [(&a[3], "rabitq2_sv_gorder.f32"), (&a[4], "rabitq2_rv_gorder.f32"),
                        (&a[5], "rabitq_norm_gorder.f32")] {
        let inp = read_f32s(arg);
        assert_eq!(inp.len(), n, "{name}: expect n={n} f32, got {}", inp.len());
        let mut w = std::io::BufWriter::new(
            std::fs::File::create(p(name)).expect("create"));
        for &o in &order {
            w.write_all(&inp[o as usize].to_le_bytes()).unwrap();
        }
        w.flush().unwrap();
        eprintln!("[gorder] wrote {} ({} f32)", name, n);
    }

    // relabeled YPFL v3 graph: same format, node records in new order, edges
    // remapped to new labels, cached dists + arena preserved verbatim.
    {
        let out_path = p("yahoo_pq96_vamana_r64l200_f32build_gorder.ypfl");
        let mut w = std::io::BufWriter::with_capacity(16 << 20,
            std::fs::File::create(&out_path).expect("create graph"));
        w.write_all(b"YPFL").unwrap();
        w.write_all(&[3u8]).unwrap();
        for v in [g.dim, g.m, g.efc, g.efs, 1u64, label_of[g.ep as usize] as u64, g.n] {
            w.write_all(&v.to_le_bytes()).unwrap();
        }
        // arena: verbatim byte copy from the source file
        w.write_all(&g.arena_len.to_le_bytes()).unwrap();
        {
            let mut src = std::fs::File::open(&a[1]).expect("reopen src");
            src.seek(SeekFrom::Start(g.arena_off)).unwrap();
            let mut remaining = g.arena_len * 4;
            let mut buf = vec![0u8; 8 << 20];
            while remaining > 0 {
                let take = remaining.min(buf.len() as u64) as usize;
                src.read_exact(&mut buf[..take]).unwrap();
                w.write_all(&buf[..take]).unwrap();
                remaining -= take as u64;
            }
        }
        // node records in NEW order: id = original payload index (unchanged!),
        // off = id * dim (payload row offset, same convention as the source)
        for k in 0..n {
            let id = order[k] as u64;
            w.write_all(&id.to_le_bytes()).unwrap();
            w.write_all(&(id * g.dim).to_le_bytes()).unwrap();
        }
        // layer: edges_len, then per-new-node (to = new label, dist verbatim),
        // then off table (n+1 u32) — exactly the pq_vamana.rs v3 layout.
        let mut new_off: Vec<u32> = Vec::with_capacity(n + 1);
        new_off.push(0u32);
        {
            // first pass over remapped edges to build off; records buffered
            let mut recs: Vec<(u32, f32)> = Vec::with_capacity(e_total);
            for k in 0..n {
                let u = order[k] as usize;
                for ei in g.off[u] as usize..g.off[u + 1] as usize {
                    recs.push((label_of[g.edges[ei] as usize], g.dists[ei]));
                }
                new_off.push(recs.len() as u32);
            }
            assert_eq!(recs.len(), e_total);
            w.write_all(&(recs.len() as u64).to_le_bytes()).unwrap();
            let mut b8 = [0u8; 8];
            for &(to, d) in &recs {
                w.write_all(&to.to_le_bytes()).unwrap();
                b8[..4].copy_from_slice(&d.to_le_bytes());
                w.write_all(&b8[..4]).unwrap();
            }
        }
        for &o in &new_off {
            w.write_all(&o.to_le_bytes()).unwrap();
        }
        w.flush().unwrap();
        let size = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
        eprintln!("[gorder] wrote {} ({} B)", out_path, size);
    }
    eprintln!("[gorder] total [{:.1}s]", t0.elapsed().as_secs_f64());
    println!("=== STAGE 1 DONE: gorder relabel + arrays (integrity PASS) ===");
}
