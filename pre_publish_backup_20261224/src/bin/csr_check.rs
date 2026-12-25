// SPDX-License-Identifier: AGPL-3.0-or-later
// csr_check.rs — P33 equivalence harness + P35 divergence repro.
//
// usage:
//   csr_check build    <f32> <n> <d> <graph_out> <topk_out>
//   csr_check roundtrip <f32> <n> <d> <topk_out>
//   csr_check load     <graph> <f32> <n> <d> <topk_out>
//   csr_check cmp      <f32> <n> <d>     <- P35 repro: build in memory, save
//       v3, load, (1) compare EVERY node's edge list (mutable vs loaded CSR),
//       (2) compare top-10 ids+distances for 20 queries. First divergence
//       printed with node id / layer / edge lists.

use std::io::Write;

fn read_f32s(path: &str) -> Vec<f32> {
    let raw = std::fs::read(path).expect("read vecs");
    raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn search50(g: &pams::float_hnsw::FloatHNSW, x: &[f32], d: usize) -> String {
    let mut out = String::new();
    for qi in 0..50 {
        let q = &x[qi * d..qi * d + d];
        let res = g.search(q, 10);
        for (id, dist) in res {
            out.push_str(&format!("{qi} {id} {:.9}\n", dist));
        }
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "build" => {
            let x = read_f32s(&a[2]);
            let n: usize = a[3].parse().unwrap();
            let d: usize = a[4].parse().unwrap();
            let mut g = pams::float_hnsw::FloatHNSW::new_seeded(16, 200, 64, 42);
            g.insert_batch(&(0..n as u64).collect::<Vec<_>>(), &x[..n * d], d);
            g.save(&a[5]).expect("save");
            std::fs::write(&a[6], search50(&g, &x, d)).expect("topk");
            println!("[csr_check] build: n={} saved -> {} topk -> {}", n, a[5], a[6]);
        }
        "roundtrip" => {
            let x = read_f32s(&a[2]);
            let n: usize = a[3].parse().unwrap();
            let d: usize = a[4].parse().unwrap();
            let mut g = pams::float_hnsw::FloatHNSW::new_seeded(16, 200, 64, 42);
            g.insert_batch(&(0..n as u64).collect::<Vec<_>>(), &x[..n * d], d);
            let ref_out = search50(&g, &x, d);
            // v3 round trip (save() under the NEW code)
            g.save("/tmp/csr_rt_v3.bin").expect("save v3");
            let g3 = pams::float_hnsw::FloatHNSW::load("/tmp/csr_rt_v3.bin").expect("load v3");
            let out3 = search50(&g3, &x, d);
            // v2 round trip (legacy writer)
            g.save_v2("/tmp/csr_rt_v2.bin").expect("save v2");
            let g2 = pams::float_hnsw::FloatHNSW::load("/tmp/csr_rt_v2.bin").expect("load v2");
            let out2 = search50(&g2, &x, d);
            std::fs::write("/tmp/csr_rt_ref.txt", &ref_out).expect("w");
            std::fs::write("/tmp/csr_rt_v3.txt", &out3).expect("w");
            std::fs::write("/tmp/csr_rt_v2.txt", &out2).expect("w");
            std::fs::write(&a[5], ref_out).expect("topk");
            println!("[csr_check] roundtrip: ref/v3/v2 written (compare externally)");
        }
        "load" => {
            let g = pams::float_hnsw::FloatHNSW::load(&a[2]).expect("load");
            let x = read_f32s(&a[3]);
            let d: usize = a[5].parse().unwrap();
            std::fs::write(&a[6], search50(&g, &x, d)).expect("topk");
            println!("[csr_check] load {} -> topk {}", a[2], a[6]);
        }
        "cmp" => {
            let x = read_f32s(&a[2]);
            let n: usize = a[3].parse().unwrap();
            let d: usize = a[4].parse().unwrap();
            let mut g = pams::float_hnsw::FloatHNSW::new_seeded(16, 200, 64, 42);
            g.insert_batch(&(0..n as u64).collect::<Vec<_>>(), &x[..n * d], d);
            // (1) edge-level equality: save v3, load, compare every node's edges
            g.save("/tmp/csr_cmp_v3.bin").expect("save");
            let gl = pams::float_hnsw::FloatHNSW::load("/tmp/csr_cmp_v3.bin").expect("load");
            let diff = pams::float_hnsw::FloatHNSW::edge_diff_summary(&g, &gl);
            println!("[cmp] edge_diff_summary: {}", diff);
            // (2) query-level equality on 20 queries
            let mut ndiff = 0;
            for qi in 0..20 {
                let q = &x[qi * d..qi * d + d];
                let ra = g.search(q, 10);
                let rb = gl.search(q, 10);
                let sa: Vec<String> = ra.iter().map(|(i, dd)| format!("{i}:{dd:.9}")).collect();
                let sb: Vec<String> = rb.iter().map(|(i, dd)| format!("{i}:{dd:.9}")).collect();
                if sa != sb {
                    ndiff += 1;
                    println!("[cmp] query {qi} differs:\n  mem:  {sa:?}\n  load: {sb:?}");
                }
            }
            println!("[cmp] n={} query mismatches: {ndiff}", n);
        }
        "f16convert" => {
            // load a v3 (f32) graph, re-encode arena to fp16, save v4.
            let mut g = pams::float_hnsw::FloatHNSW::load(&a[2]).expect("load");
            g.to_f16();
            g.save(&a[3]).expect("save v4");
            println!("[csr_check] f16convert {} -> {}", a[2], a[3]);
        }
        m => {
            eprintln!("unknown mode {m}");
            std::process::exit(2);
        }
    }
    std::io::stdout().flush().ok();
}
