// SPDX-License-Identifier: AGPL-3.0-or-later
// C FFI for the gold codec (iOS bench path). Thin: Rust owns the hot loop
// (LUT build + gather-sum, multithreaded); Swift supplies queries and reads scores.

use crate::gold_codec::GoldCodec;
use std::ffi::CStr;
use std::os::raw::c_char;

/// Load a .goldbin. Returns opaque handle, null on failure.
#[no_mangle]
pub extern "C" fn yp_gold_load(path: *const c_char) -> *mut GoldCodec {
    if path.is_null() { return std::ptr::null_mut(); }
    let p = match unsafe { CStr::from_ptr(path) }.to_str() { Ok(s) => s, Err(_) => return std::ptr::null_mut() };
    match GoldCodec::load(p) { Ok(c) => Box::into_raw(Box::new(c)), Err(_) => std::ptr::null_mut() }
}

#[no_mangle]
pub extern "C" fn yp_gold_dims(h: *mut GoldCodec, n: *mut u32, d: *mut u32, k: *mut u32) {
    let c = unsafe { &*h };
    unsafe { *n = c.n as u32; *d = c.dim as u32; *k = c.k as u32; }
}

/// Full-pool scan: scores_out[i] = cosine dot (mode 0, divided by recon norm)
/// or negated squared L2 (mode 1). Multithreaded internally.
#[no_mangle]
pub extern "C" fn yp_gold_scan(h: *mut GoldCodec, query: *const f32, mode: u32, scores_out: *mut f32) {
    let c = unsafe { &*h };
    let d = c.dim;
    let q: Vec<f32> = unsafe { std::slice::from_raw_parts(query, d) }.to_vec();
    let n = c.n;
    let lut = if mode == 1 { c.l2_lut(&q) } else { c.dot_lut(&q) };
    let nt = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8);
    let chunk = (n + nt - 1) / nt;
    let lut_ref = &lut;
    let out_addr = scores_out as usize;
    std::thread::scope(|scope| {
        for t in 0..nt {
            let (lo, hi) = (t * chunk, ((t + 1) * chunk).min(n));
            if lo >= hi { continue; }
            scope.spawn(move || {
                let out = out_addr as *mut f32;
                for i in lo..hi {
                    let mut s = c.score_lut(lut_ref, i);
                    if mode == 1 { s = -s; } else { s /= c.norm(i); }
                    unsafe { *out.add(i) = s; }
                }
            });
        }
    });
}


/// Scan + top-k selection entirely in Rust (Swift must not sort 1M floats).
/// Scores computed once (multithreaded), then one indexed sort.
#[no_mangle]
pub extern "C" fn yp_gold_topk(h: *mut GoldCodec, query: *const f32, mode: u32, k: u32, topk_out: *mut u32) -> u32 {
    let c = unsafe { &*h };
    let d = c.dim;
    let q: Vec<f32> = unsafe { std::slice::from_raw_parts(query, d) }.to_vec();
    let n = c.n;
    let lut = if mode == 1 { c.l2_lut(&q) } else { c.dot_lut(&q) };
    let mut scores = vec![0f32; n];
    let nt = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8);
    let chunk = (n + nt - 1) / nt;
    let out_addr = scores.as_mut_ptr() as usize;
    let lut_ref = &lut[..];
    std::thread::scope(|scope| {
        for t in 0..nt {
            let (lo, hi) = (t * chunk, ((t + 1) * chunk).min(n));
            if lo >= hi { continue; }
            scope.spawn(move || {
                let out = out_addr as *mut f32;
                for i in lo..hi {
                    unsafe { *out.add(i) = score1(c, lut_ref, i, mode); }
                }
            });
        }
    });
    let mut idx: Vec<u32> = (0..n as u32).collect();
    idx.sort_unstable_by(|&x, &y| scores[y as usize].partial_cmp(&scores[x as usize]).unwrap_or(std::cmp::Ordering::Equal));
    let kk = (k as usize).min(n);
    for (slot, &id) in idx[..kk].iter().enumerate() {
        unsafe { *topk_out.add(slot) = id; }
    }
    kk as u32
}

#[inline]
fn score1(c: &GoldCodec, lut: &[f32], i: usize, mode: u32) -> f32 {
    let mut s = c.score_lut(lut, i);
    if mode == 1 { -s } else { s / c.norm(i) }
}

#[no_mangle]
pub extern "C" fn yp_gold_free(h: *mut GoldCodec) {
    if !h.is_null() { unsafe { drop(Box::from_raw(h)); } }
}
