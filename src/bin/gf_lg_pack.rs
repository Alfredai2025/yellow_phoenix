// SPDX-License-Identifier: AGPL-3.0-or-later
// gf_lg_pack.rs — LEECH-GOLAY L1 STAGE: pack the 1M-vector SIFT payload.
//
// INPUT:  sigma-normalized unit-rotated payload o_norm.f32 (n x 128 f32,
//         from gf_lg_prep.py: o = P^T x_hat / sigma_d, P = the banked
//         champion rotation = a GLOBAL constant, zero per-vector bytes).
// OUTPUT: per scale s in SCALES:
//           gf_lg_s{S}_c.u16   n x 6 u16  (5 Golay coset indices + 1 E8)
//           gf_lg_s{S}_z.i8    n x 128 i8 (120 Golay z + 8 E8 z; LOSSLESS
//                              storage width; width clamping happens at
//                              FIDELITY time so one pack serves all widths)
//         + gf_lg_pack_manifest.json (fnv-1a-64, sizes, z-range histograms
//         per width 2/3/4, wall time, argv, protocol version).
//
// usage: gf_lg_pack <o_norm.f32> <out_dir> [n_limit]

#[path = "../gf_lg.rs"]
mod gf_lg;

use gf_lg::*;
use std::io::Write;
use std::time::Instant;

pub const SCALES: [f32; 5] = [0.5, 0.70710678, 1.0, 1.41421356, 2.0];

fn fnv1a64(data: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(args.len() >= 3, "usage: gf_lg_pack <o_norm.f32> <out_dir> [n_limit]");
    let t0 = Instant::now();
    println!("[gf_lg pack] argv={:?} (protocol gf-lg-v1)", args);

    let inp = &args[1];
    let out_dir = &args[2];
    std::fs::create_dir_all(out_dir).unwrap();
    let bytes = std::fs::metadata(inp).unwrap().len();
    assert!(bytes % (128 * 4) == 0, "o_norm size {} not a multiple of 512", bytes);
    let n_total = (bytes / (128 * 4)) as usize;
    let n = if args.len() > 3 {
        args[3].parse::<usize>().unwrap().min(n_total)
    } else {
        n_total
    };
    println!("[gf_lg pack] n={} of {} vectors; scales={:?}", n, n_total, SCALES);

    let g = GolaySet::new();
    let words = g.words;
    let compact = golay_compact(&words);
    let h8 = h8_words();

    // read payload
    let mut o = vec![0f32; n * 128];
    {
        let mut f = std::fs::File::open(inp).unwrap();
        use std::io::Read;
        let want = n * 128 * 4;
        let mut buf = unsafe { std::slice::from_raw_parts_mut(o.as_mut_ptr() as *mut u8, want) };
        f.read_exact(&mut buf).unwrap();
        assert_eq!(buf.len(), want);
    }
    println!("[gf_lg pack] payload read ({:.1}s)", t0.elapsed().as_secs_f64());

    // per-scale outputs
    let mut outs: Vec<(Vec<u16>, Vec<i8>)> = Vec::new();
    for _ in &SCALES {
        outs.push((vec![0u16; n * 6], vec![0i8; n * 128]));
    }
    // z-range histograms per scale (|z| 0..=8) for widths 2,3,4 clamp-rate QA
    let mut zhist = vec![[0u64; 9]; SCALES.len()];

    let chunk = 4096;
    let mut done = 0usize;
    while done < n {
        let hi = (done + chunk).min(n);
        for v in done..hi {
            let row = &o[v * 128..v * 128 + 128];
            for (si, &s) in SCALES.iter().enumerate() {
                let (cref, zref) = &mut outs[si];
                for b in 0..5usize {
                    let mut y = [0f32; 24];
                    y.copy_from_slice(&row[b * 24..b * 24 + 24]);
                    let (ci, z, _e) = encode_golay_block(&y, s, &words, &compact);
                    cref[v * 6 + b] = ci;
                    for i in 0..24 {
                        zref[v * 128 + b * 24 + i] = z[i];
                        zhist[si][z[i].abs().min(8) as usize] += 1;
                    }
                }
                let mut y8 = [0f32; 8];
                y8.copy_from_slice(&row[120..128]);
                let (ci, z, _e) = encode_e8_block(&y8, s, &h8);
                cref[v * 6 + 5] = ci as u16;
                for i in 0..8 {
                    zref[v * 128 + 120 + i] = z[i];
                    zhist[si][z[i].abs().min(8) as usize] += 1;
                }
            }
        }
        done = hi;
        if done % 65536 == 0 || done == n {
            println!(
                "[gf_lg pack] {}/{} ({:.0}s, est total {:.0}s)",
                done,
                n,
                t0.elapsed().as_secs_f64(),
                t0.elapsed().as_secs_f64() * n as f64 / done as f64
            );
        }
    }

    // write outputs + manifest
    let mut manifest = String::new();
    manifest.push_str(&format!(
        "{{\n  \"protocol\": \"gf-lg-v1\",\n  \"stage\": \"L1-pack\",\n  \"argv\": {:?},\n  \"input\": \"{}\",\n  \"n\": {},\n  \"d\": 128,\n  \"blocks\": \"5x Golay[24] (dims 0-119) + 1x E8 (dims 120-127)\",\n  \"lattice_golay\": \"Lambda_A = (Golay[24,12,8] + 2 Z^24)/sqrt(8), exact nearest point\",\n  \"lattice_e8\": \"E8 = (Hamming[8,4,4] + 2 Z^8)/2, exact nearest point\",\n  \"basis\": \"sigma-normalized champion rotation P^T x_hat (P = global constant)\",\n  \"scales\": {:?},\n  \"index_bits_per_vector\": 64,\n  \"z_storage\": \"i8 lossless; width clamping at fidelity time\",\n  \"files\": {{\n",
        args, inp, n, SCALES
    ));
    for (si, &s) in SCALES.iter().enumerate() {
        let (cref, zref) = &outs[si];
        let cpath = format!("{}/gf_lg_s{}_c.u16", out_dir, si);
        let zpath = format!("{}/gf_lg_s{}_z.i8", out_dir, si);
        {
            let mut f = std::fs::File::create(&cpath).unwrap();
            let bytes = unsafe {
                std::slice::from_raw_parts(cref.as_ptr() as *const u8, cref.len() * 2)
            };
            f.write_all(bytes).unwrap();
        }
        {
            let mut f = std::fs::File::create(&zpath).unwrap();
            f.write_all(unsafe {
                std::slice::from_raw_parts(zref.as_ptr() as *const u8, zref.len())
            })
            .unwrap();
        }
        let cb = std::fs::read(&cpath).unwrap();
        let zb = std::fs::read(&zpath).unwrap();
        manifest.push_str(&format!(
            "    \"s{}\": {{\"scale\": {}, \"c_file\": \"{}\", \"c_fnv\": \"{:016x}\", \"z_file\": \"{}\", \"z_fnv\": \"{:016x}\", \"z_abs_hist\": {:?}}},\n",
            si, s, cpath, fnv1a64(&cb), zpath, fnv1a64(&zb), zhist[si]
        ));
        println!(
            "[gf_lg pack] scale {} (s={}): c fnv={:016x} z fnv={:016x} |z| hist {:?}",
            si, s, fnv1a64(&cb), fnv1a64(&zb), zhist[si]
        );
    }
    manifest.push_str(&format!(
        "  }},\n  \"wall_s\": {:.1}\n}}\n",
        t0.elapsed().as_secs_f64()
    ));
    std::fs::write(format!("{}/gf_lg_pack_manifest.json", out_dir), &manifest).unwrap();

    // T3 tripwire: re-read 200 sampled vectors, re-encode, exact match
    let mut seed: u64 = 0xdead_beef_cafe_1234;
    let mut ok = true;
    for _ in 0..200 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = ((seed >> 33) as usize) % n;
        let row = &o[v * 128..v * 128 + 128];
        for (si, &s) in SCALES.iter().enumerate() {
            let (cref, zref) = &outs[si];
            for b in 0..5usize {
                let mut y = [0f32; 24];
                y.copy_from_slice(&row[b * 24..b * 24 + 24]);
                let (ci, z, _e) = encode_golay_block(&y, s, &words, &compact);
                if cref[v * 6 + b] != ci || &zref[v * 128 + b * 24..v * 128 + b * 24 + 24] != &z[..] {
                    ok = false;
                }
            }
            let mut y8 = [0f32; 8];
            y8.copy_from_slice(&row[120..128]);
            let (ci, z, _e) = encode_e8_block(&y8, s, &h8);
            if cref[v * 6 + 5] != ci as u16 || &zref[v * 128 + 120..v * 128 + 128] != &z[..] {
                ok = false;
            }
        }
    }
    println!(
        "=== GF_LG PACK {} (200-vector re-encode tripwire {}) wall {:.0}s ===",
        if ok { "COMPLETE" } else { "TRIPWIRE FAIL" },
        if ok { "PASS" } else { "FAIL" },
        t0.elapsed().as_secs_f64()
    );
    std::process::exit(if ok { 0 } else { 1 });
}
