// Build a prebuilt binary-HNSW graph + YPWatch bench payload from a YISM file.
//
// Usage:
//   build_watch_graph <yism.bin> <n_records> <out_graph.bin> <out_payload.json> [m] [efC] [--v5]
//
// Defaults: m=16, efConstruction=200, v4 (all-RAM). Pass --v5 for the
// mmap-backed format (nodes in RAM ~140B each, edges flash-resident —
// the iPhone 10M paper format). v5 loads on-watch via the same
// yp_binary_hnsw_load (auto-detected by magic version byte).
// Reads the first n_records (id, 512-bit hash) records from the YISM v1 file,
// inserts them into a BinaryHNSW, saves it via BinaryHNSW::save for
// yp_binary_hnsw_load, and writes a watchbench_payload.json (300 evenly-spaced
// queries) in the exact format watch_bench_prep.py produces.
use pams::binary_hnsw::BinaryHNSW;
use pams::direct_hash::DirectIndex;
use std::fs;
use std::io::{Read, Write};
use std::time::Instant;

const HEADER: usize = 14;
const REC: usize = 8 + 64;
const N_QUERIES: usize = 300;

fn b64(data: &[u8]) -> String {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(TBL[(n >> 18) as usize & 63] as char);
        out.push(TBL[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { TBL[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { TBL[n as usize & 63] as char } else { '=' });
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 || args.len() > 8 {
        eprintln!("usage: build_watch_graph <yism.bin> <n_records> <out_graph.bin> <out_payload.json> [m] [efC]");
        std::process::exit(2);
    }
    let (src, n, out_graph, out_payload) = (&args[1], args[2].parse::<usize>().unwrap(), &args[3], &args[4]);
    let m: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(16);
    let efc: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(200);
    let v5 = args.iter().any(|a| a == "--v5");
    let direct_only = args.iter().any(|a| a == "--direct-only");

    let mut f = fs::File::open(src).expect("open yism");
    let mut hdr = [0u8; HEADER];
    f.read_exact(&mut hdr).expect("header");
    assert_eq!(&hdr[..4], b"YISM", "bad magic");
    assert_eq!(hdr[4], 1, "bad version");
    let count = u64::from_le_bytes(hdr[5..13].try_into().unwrap()) as usize;
    assert_eq!(hdr[13], 64, "bad hash width");
    let n = n.min(count);
    println!("source: {count} records, taking first {n}");

    let t0 = Instant::now();
    let mut idx = if direct_only { None } else { Some(BinaryHNSW::with_params(m, efc, 100)) };
    let mut buf = [0u8; REC];
    let mut all: Vec<(u64, [u8; 64])> = Vec::with_capacity(n);
    let picks: std::collections::HashSet<usize> =
        (0..N_QUERIES).map(|i| i * n / N_QUERIES).collect();
    let mut queries: Vec<(u64, [u8; 64])> = Vec::with_capacity(N_QUERIES);
    let mut last_pct = 0usize;
    for i in 0..n {
        f.read_exact(&mut buf).expect("record");
        let id = u64::from_le_bytes(buf[..8].try_into().unwrap());
        let mut h = [0u8; 64];
        h.copy_from_slice(&buf[8..72]);
        if let Some(g) = idx.as_mut() { g.insert(id, h); }
        all.push((id, h));
        if picks.contains(&i) {
            queries.push((id, h));
        }
        let pct = (i + 1) * 100 / n;
        if pct != last_pct {
            last_pct = pct;
            if pct % 10 == 0 {
                println!("insert {pct}% ({:.0}/s)", (i + 1) as f64 / t0.elapsed().as_secs_f64());
            }
        }
    }
    if let Some(g) = idx.as_ref() {
        println!("inserted {n} in {:.1}s; saving (v{})...", t0.elapsed().as_secs_f64(), if v5 { 5 } else { 4 });
        if v5 {
            g.save_v5(out_graph).expect("save v5 graph");
        } else {
            g.save(out_graph).expect("save graph");
        }
        let gsz = fs::metadata(out_graph).unwrap().len();
        println!("graph: {out_graph} ({:.0} MB)", gsz as f64 / 1e6);
    }

    // Tier A (Flat Array / YP Direct): exact-match index over ALL n records.
    let tD = Instant::now();
    let mut direct = DirectIndex::with_config(n * 2 + 1000, None);
    for &(id, h) in &all {
        direct.insert(id, &h);
    }
    let direct_path = format!("{out_graph}.direct");
    direct.save(&direct_path).expect("save direct index");
    println!("direct index: {direct_path} ({:.0} MB, {} entries, {:.1}s)",
             fs::metadata(&direct_path).unwrap().len() as f64 / 1e6,
             direct.len(), tD.elapsed().as_secs_f64());
    let gsz = fs::metadata(out_graph).unwrap().len();
    println!("graph: {out_graph} ({:.0} MB)", gsz as f64 / 1e6);

    let mut payload = String::from(
        "{\"record_count\":RECS,\"n_queries\":NQS,\"ladder\":[25,50,100,200,400],\"perturb_bits\":[0,8,24,48],\"top_k\":10,\"queries\":[",
    );
    payload = payload.replace("RECS", &n.to_string()).replace("NQS", &queries.len().to_string());
    let mut first = true;
    for (id, h) in &queries {
        if !first { payload.push(','); }
        first = false;
        payload.push_str(&format!("{{\"id\":{id},\"hash\":\"{}\"}}", b64(h)));
    }
    payload.push_str("]}");
    fs::File::create(out_payload).expect("payload").write_all(payload.as_bytes()).unwrap();
    println!("payload: {out_payload} ({} queries)", queries.len());
}
