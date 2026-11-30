//! ffi_flat_pack.rs — P8 on-device parity bench (added 2026-10-10, working-tree only).
//!
//! FLAT-ruler brute-force scan of the glove1183_b1 pack (GloVe full pool
//! 1,183,514 x 100 at 1 bit/dim). Body is line-for-line the Mac reference
//! bench yp_ann/flat_ruler_bench.rs: score = dot(recon,q)/||recon||,
//! recon[d] = mu[d] + books[d][bit_d], plain per-dim f32 loop (no fast-math;
//! IEEE f32 both sides), deterministic first-index tie-break. Recall is
//! hardware-independent by construction; only latency differs.
//!
//! SAFETY: panics are caught and reported as recall == -1.0.

use std::ffi::CStr;
use std::os::raw::c_char;
use std::time::Instant;

const N: usize = 1_183_514;
const D: usize = 100;
const ROW: usize = (D + 7) / 8; // 13 bytes, LSB-first
const TOP: usize = 10;

fn read_f32(path: &str) -> Option<Vec<f32>> {
    let raw = std::fs::read(path).ok()?;
    Some(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

#[no_mangle]
pub extern "C" fn yp_flat_pack_bench(
    pack_dir: *const c_char,
    nq: usize,
    out_wall_us: *mut u64,
) -> f64 {
    let result = std::panic::catch_unwind(|| {
        let dir = unsafe { CStr::from_ptr(pack_dir) }.to_string_lossy().into_owned();
        let nq = nq.min(10_000);
        let codes = std::fs::read(format!("{dir}/codes.bin")).expect("codes.bin");
        assert_eq!(codes.len(), N * ROW, "codes.bin size");
        let queries = read_f32(&format!("{dir}/queries.f32")).expect("queries");
        assert!(queries.len() >= nq * D);
        let gt_raw = std::fs::read(format!("{dir}/gt.i32")).expect("gt.i32");
        let gt: Vec<i32> = gt_raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        assert!(gt.len() >= nq * TOP);
        let books = read_f32(&format!("{dir}/books.f32")).expect("books");
        assert_eq!(books.len(), D * 2);
        let mu = read_f32(&format!("{dir}/mu.f32")).expect("mu");
        assert_eq!(mu.len(), D);

        let mut lvl = [[0f32; 2]; D];
        for d in 0..D {
            lvl[d][0] = mu[d] + books[d * 2];
            lvl[d][1] = mu[d] + books[d * 2 + 1];
        }

        let t_start = Instant::now();
        let mut hits = 0usize;
        for q in 0..nq {
            let qp = &queries[q * D..q * D + D];
            let mut top_s = [f32::NEG_INFINITY; TOP];
            let mut top_i = [u32::MAX; TOP];
            for n in 0..N {
                let row = &codes[n * ROW..n * ROW + ROW];
                let mut dot = 0f32;
                let mut nsq = 0f32;
                for d in 0..D {
                    let b = ((row[d >> 3] >> (d & 7)) & 1) as usize;
                    let r = lvl[d][b];
                    dot += r * qp[d];
                    nsq += r * r;
                }
                let score = dot / nsq.sqrt();
                if score > top_s[TOP - 1] {
                    let mut k = TOP - 1;
                    while k > 0 && score > top_s[k - 1] {
                        top_s[k] = top_s[k - 1];
                        top_i[k] = top_i[k - 1];
                        k -= 1;
                    }
                    top_s[k] = score;
                    top_i[k] = n as u32;
                }
            }
            for t in 0..TOP {
                if gt[q * TOP..q * TOP + TOP].contains(&(top_i[t] as i32)) {
                    hits += 1;
                }
            }
        }
        let wall = t_start.elapsed().as_micros() as u64;
        unsafe { *out_wall_us = wall };
        hits as f64 / (nq * TOP) as f64
    });
    match result {
        Ok(r) => r,
        Err(_) => -1.0,
    }
}
