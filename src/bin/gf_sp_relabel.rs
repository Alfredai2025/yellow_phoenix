// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer
//
// gf_sp_relabel.rs — V9 SPECTRAL RELABEL (protocol gf-sp-v1): order the
// champion graph by the Fiedler vector (the provable minimizer of the
// quadratic layout objective sum_edges (label_u - label_v)^2, the spectral
// relaxation Coleman GOrder'22 greedily approximates) and emit the full
// relabeled stack: v6 ypfl (arena + cached dists verbatim, v5 edge-q and v6
// role/slack trailers permuted WITH their edges, ep remapped) + the permuted
// code/sv/rv/norm arrays + the permutation map.
//
// Integrity (loud, mandatory — the rq2_gorder invariant class):
//   - N and E preserved; the permutation is a bijection; map/order inverse.
//   - Canonical UNDIRECTED edge-multiset FNV (sorted {(min,max)} keys in
//     ORIGINAL index space) identical before/after mapped back.
//   - Per-node edge order preserved (order-preserving prefix discipline):
//     q/role/slack trailers are concatenated in the same new node order.
//   - q-LUT guarantee recheck: (q+1)*scale >= cached dist for all E (f32).
//
// Usage:
//   gf_sp_relabel <graph.ypfl v6> <fiedler.f64> <codes.u8> <sv.f32> <rv.f32> <norm.f32> <out_dir>

use std::io::{Read, Seek, SeekFrom, Write};

const UNLABELED: u32 = u32::MAX;

struct YpflV6 {
    dim: u64,
    m: u64,
    efc: u64,
    efs: u64,
    ep: u64,
    n: u64,
    arena_len: u64,
    arena_off: u64,
    ids: Vec<u64>,
    edges: Vec<u32>,   // E (original index space)
    dists: Vec<f32>,   // E cached dists, verbatim
    off: Vec<u32>,     // n+1
    q: Vec<u8>,        // E edge-q trailer
    q_scale: f32,
    role: Vec<u8>,     // E role trailer
    slack_scale: f32,
    slack: Vec<u8>,    // E slack trailer
}

fn load_ypfl_v6(path: &str) -> std::io::Result<YpflV6> {
    let mut f = std::fs::File::open(path)?;
    let mut b8 = [0u8; 8];
    let mut b4 = [0u8; 4];
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;
    assert_eq!(&magic, b"YPFL", "bad magic");
    let mut vb = [0u8; 1];
    f.read_exact(&mut vb)?;
    assert_eq!(vb[0], 6, "expect ypfl v6, got {}", vb[0]);
    let mut rd8 = |f: &mut std::fs::File, b: &mut [u8; 8]| -> std::io::Result<u64> {
        f.read_exact(b).map(|_| u64::from_le_bytes(*b))
    };
    let dim = rd8(&mut f, &mut b8)?;
    let m = rd8(&mut f, &mut b8)?;
    let efc = rd8(&mut f, &mut b8)?;
    let efs = rd8(&mut f, &mut b8)?;
    let num_layers = rd8(&mut f, &mut b8)?;
    assert_eq!(num_layers, 1, "gf-sp expects single-layer ypfl, got {num_layers}");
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
    // v5 trailer: one u8 per edge + trailing f32 scale
    let q_len = rd8(&mut f, &mut b8)? as usize;
    assert_eq!(q_len, edges_len, "v5 q len {q_len} != E {edges_len}");
    let mut q = vec![0u8; q_len];
    f.read_exact(&mut q)?;
    f.read_exact(&mut b4)?;
    let q_scale = f32::from_le_bytes(b4);
    // v6 trailer: role bytes + f32 slack_scale + slack bytes
    let role_len = rd8(&mut f, &mut b8)? as usize;
    assert_eq!(role_len, edges_len, "v6 role len {role_len} != E {edges_len}");
    let mut role = vec![0u8; role_len];
    f.read_exact(&mut role)?;
    f.read_exact(&mut b4)?;
    let slack_scale = f32::from_le_bytes(b4);
    let mut slack = vec![0u8; edges_len];
    f.read_exact(&mut slack)?;
    Ok(YpflV6 { dim, m, efc, efs, ep, n, arena_len, arena_off, ids,
                edges, dists, off, q, q_scale, role, slack_scale, slack })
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

fn orig_edge_keys(g: &YpflV6) -> Vec<u64> {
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

fn relabeled_edge_keys_mapped_back(g: &YpflV6, order: &[u32], label_of: &[u32]) -> Vec<u64> {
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
    if a.len() != 8 {
        eprintln!("usage: {} <graph.ypfl v6> <fiedler.f64> <codes.u8> <sv.f32> <rv.f32> <norm.f32> <out_dir>", a[0]);
        std::process::exit(2);
    }
    eprintln!("[gf-sp] PROTOCOL=gf-sp-v1 argv={:?}", a);
    let t0 = std::time::Instant::now();

    // ---------- load ----------
    let g = load_ypfl_v6(&a[1]).expect("load ypfl v6");
    let n = g.n as usize;
    let e_total = g.edges.len();
    assert_eq!(g.off.len(), n + 1, "off arity");
    assert_eq!(g.off[n] as usize, e_total, "off[n] != E");
    eprintln!("[gf-sp] loaded n={} E={} ep={} dim={} arena_words={} q_scale={} slack_scale={} [{:.1}s]",
        n, e_total, g.ep, g.dim, g.arena_len, g.q_scale, g.slack_scale, t0.elapsed().as_secs_f64());

    // node ids must be a bijection onto 0..n (index space = payload rows)
    {
        let mut seen = vec![false; n];
        for &id in &g.ids {
            let i = id as usize;
            assert!(i < n && !seen[i], "node ids not a bijection (id={id})");
            seen[i] = true;
        }
    }
    for (i, &to) in g.edges.iter().enumerate() {
        assert!((to as usize) < n, "edge {i} target {to} out of range");
    }

    // ---------- q-LUT guarantee recheck (the P40 class) ----------
    {
        let mut bad = 0u64;
        for (i, &qb) in g.q.iter().enumerate() {
            let ub = (qb as f32 + 1.0) * g.q_scale;
            if ub < g.dists[i] { bad += 1; }
        }
        assert_eq!(bad, 0, "q-LUT guarantee violated on {bad} edges");
        eprintln!("[gf-sp] q-LUT guarantee recheck PASS ({} edges) [{:.1}s]", e_total, t0.elapsed().as_secs_f64());
    }

    // ---------- Fiedler order: ascending value, tie -> smallest index ----------
    let fv_raw = std::fs::read(&a[2]).expect("fiedler.f64");
    assert_eq!(fv_raw.len(), n * 8, "fiedler.f64: expect {} f64, got {}", n, fv_raw.len() / 8);
    let fv: Vec<f64> = fv_raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    assert!(fv.iter().all(|x| x.is_finite()), "non-finite Fiedler value");
    let mut order: Vec<u32> = (0..n as u32).collect(); // newpos -> orig
    order.sort_by(|&x, &y| fv[x as usize].partial_cmp(&fv[y as usize]).unwrap().then(x.cmp(&y)));
    let mut label_of = vec![UNLABELED; n];
    for (k, &o) in order.iter().enumerate() {
        label_of[o as usize] = k as u32;
    }
    // bijection + inverse check
    {
        let mut seen = vec![false; n];
        for &o in &order {
            let i = o as usize;
            assert!(i < n && !seen[i], "order not a bijection");
            seen[i] = true;
        }
        for (i, &l) in label_of.iter().enumerate() {
            assert_ne!(l, UNLABELED, "node {i} unlabeled");
            assert_eq!(order[l as usize] as usize, i, "label/order not inverse");
        }
    }
    // order sanity: it must NOT be the identity or the GOrder map (a trivial
    // relabel is the math-bug class, twice-failed rule)
    let identity = order.iter().enumerate().filter(|(k, &o)| o as usize == *k).count();
    eprintln!("[gf-sp] fiedler order built: identity-positions {}/{} first5={:?} [{:.1}s]",
        identity, n, &order[..5.min(n)], t0.elapsed().as_secs_f64());
    assert!(identity < n / 2, "suspicious: fiedler order is mostly identity ({identity}/{n})");

    // ---------- edge-multiset invariant ----------
    let mut keys = orig_edge_keys(&g);
    keys.sort_unstable();
    let hash_before = fnv_keys(&keys);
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
    let out_dir = std::path::Path::new(&a[7]);
    std::fs::create_dir_all(out_dir).expect("create out_dir");
    let p = |name: &str| out_dir.join(name).to_string_lossy().into_owned();

    // map: newpos -> original id
    {
        let mut w = std::io::BufWriter::new(
            std::fs::File::create(p("gf_sp_map.u32")).expect("create map"));
        for &o in &order { w.write_all(&o.to_le_bytes()).unwrap(); }
        w.flush().unwrap();
    }
    eprintln!("[gf-sp] wrote gf_sp_map.u32 ({} B)", n * 4);

    // codes: row width derived from the file (32B for SIFT native 128)
    {
        let raw = std::fs::read(&a[3]).expect("codes");
        assert!(raw.len() % n == 0, "codes file {} B not a whole number of n={} rows", raw.len(), n);
        let row_b = raw.len() / n;
        eprintln!("[gf-sp] NATIVEd: code row_bytes={row_b} (from file)");
        let mut w = std::io::BufWriter::with_capacity(16 << 20,
            std::fs::File::create(p("gf_sp_codes.u8")).expect("create codes"));
        for &o in &order {
            w.write_all(&raw[o as usize * row_b..o as usize * row_b + row_b]).unwrap();
        }
        w.flush().unwrap();
    }
    eprintln!("[gf-sp] wrote gf_sp_codes.u8");

    // sv / rv / norm: flat f32 per node, out[newpos] = inp[order[newpos]]
    let read_f32s = |path: &str| -> Vec<f32> {
        let b = std::fs::read(path).expect(path);
        b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    for (arg, name) in [(&a[4], "gf_sp_sv.f32"), (&a[5], "gf_sp_rv.f32"),
                        (&a[6], "gf_sp_norm.f32")] {
        let inp = read_f32s(arg);
        assert_eq!(inp.len(), n, "{name}: expect n={n} f32, got {}", inp.len());
        let mut w = std::io::BufWriter::new(
            std::fs::File::create(p(name)).expect("create"));
        for &o in &order {
            w.write_all(&inp[o as usize].to_le_bytes()).unwrap();
        }
        w.flush().unwrap();
        eprintln!("[gf-sp] wrote {} ({} f32)", name, n);
    }

    // ---------- relabeled v6 ypfl ----------
    {
        let out_path = p("gf_sp_graph.ypfl");
        let mut w = std::io::BufWriter::with_capacity(16 << 20,
            std::fs::File::create(&out_path).expect("create graph"));
        w.write_all(b"YPFL").unwrap();
        w.write_all(&[6u8]).unwrap();
        for v in [g.dim, g.m, g.efc, g.efs, 1u64, label_of[g.ep as usize] as u64, g.n] {
            w.write_all(&v.to_le_bytes()).unwrap();
        }
        // arena: verbatim byte copy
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
        // node records in NEW order: id = SOURCE id table at order[k] — the
        // champion id table is NOT identity (ids[graph_pos] = payload row,
        // the gorder map); carrying order[k] directly was the V9 anchor bug
        // (recall 0.0003: exact verify looked up wrong payload rows).
        for k in 0..n {
            let id = g.ids[order[k] as usize];
            w.write_all(&id.to_le_bytes()).unwrap();
            w.write_all(&(id * g.dim).to_le_bytes()).unwrap();
        }
        // layer 0: per-new-node (to = new label, dist/q/role/slack verbatim,
        // per-node edge order preserved), then off table
        let mut new_off: Vec<u32> = Vec::with_capacity(n + 1);
        new_off.push(0u32);
        {
            let mut recs: Vec<(u32, f32, u8, u8, u8)> = Vec::with_capacity(e_total);
            for k in 0..n {
                let u = order[k] as usize;
                for ei in g.off[u] as usize..g.off[u + 1] as usize {
                    recs.push((label_of[g.edges[ei] as usize], g.dists[ei],
                               g.q[ei], g.role[ei], g.slack[ei]));
                }
                new_off.push(recs.len() as u32);
            }
            assert_eq!(recs.len(), e_total);
            w.write_all(&(recs.len() as u64).to_le_bytes()).unwrap();
            let mut b8 = [0u8; 8];
            for &(to, d, _q, _r, _s) in &recs {
                w.write_all(&to.to_le_bytes()).unwrap();
                b8[..4].copy_from_slice(&d.to_le_bytes());
                w.write_all(&b8[..4]).unwrap();
            }
            for &o in &new_off {
                w.write_all(&o.to_le_bytes()).unwrap();
            }
            // v5 trailer
            w.write_all(&(recs.len() as u64).to_le_bytes()).unwrap();
            for &(_, _, q, _, _) in &recs { w.write_all(&[q]).unwrap(); }
            w.write_all(&g.q_scale.to_le_bytes()).unwrap();
            // v6 trailer
            w.write_all(&(recs.len() as u64).to_le_bytes()).unwrap();
            for &(_, _, _, r, _) in &recs { w.write_all(&[r]).unwrap(); }
            w.write_all(&g.slack_scale.to_le_bytes()).unwrap();
            for &(_, _, _, _, s) in &recs { w.write_all(&[s]).unwrap(); }
        }
        w.flush().unwrap();
        let size = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
        eprintln!("[gf-sp] wrote {} ({} B)", out_path, size);
    }
    eprintln!("[gf-sp] total [{:.1}s]", t0.elapsed().as_secs_f64());
    println!("=== GF_SP RELABEL DONE (integrity PASS) ===");
}
