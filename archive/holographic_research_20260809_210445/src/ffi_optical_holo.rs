// Copyright (C) 2026 Marc John Sawyer
// SPDX-License-Identifier: AGPL-3.0-or-later

//! FFI bridge for complex optical hologram.
use std::ffi::c_void;
use std::slice;

#[cfg(feature = "holographic-cascade")]
use crate::optical_hologram::OpticalCascade;

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_optical_cascade_new(l1: usize, l2: usize, l3: usize) -> *mut c_void {
    let c = Box::new(OpticalCascade::new(l1 as u8, l2 as u8, l3 as u8));
    Box::into_raw(c) as *mut c_void
}

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_optical_cascade_insert(ptr: *mut c_void, pid: u64, embedding: *const f32, dim: usize) -> i32 {
    if ptr.is_null() || embedding.is_null() || dim == 0 { return -1; }
    let c = unsafe { &mut *(ptr as *mut OpticalCascade) };
    let emb = unsafe { slice::from_raw_parts(embedding, dim) };
    c.insert(pid, emb);
    0
}

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_optical_cascade_query_progressive(
    ptr: *mut c_void, embedding: *const f32, dim: usize,
    top_k: usize, out_ids: *mut u64, out_scores: *mut f32, out_cap: usize,
) -> usize {
    if ptr.is_null() || embedding.is_null() || out_ids.is_null() || out_scores.is_null() { return 0; }
    let c = unsafe { &*(ptr as *mut OpticalCascade) };
    let emb = unsafe { slice::from_raw_parts(embedding, dim) };
    let results = c.query_progressive(emb, top_k.min(out_cap));
    let n = results.len();
    unsafe { for (i, (pid, score)) in results.iter().enumerate() { *out_ids.add(i) = *pid; *out_scores.add(i) = *score; } }
    n
}

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_optical_cascade_query_full(
    ptr: *mut c_void, embedding: *const f32, dim: usize,
    top_k: usize, out_ids: *mut u64, out_scores: *mut f32, out_cap: usize,
) -> usize {
    if ptr.is_null() || embedding.is_null() || out_ids.is_null() || out_scores.is_null() { return 0; }
    let c = unsafe { &*(ptr as *mut OpticalCascade) };
    let emb = unsafe { slice::from_raw_parts(embedding, dim) };
    let results = c.query_full(emb, top_k.min(out_cap));
    let n = results.len();
    unsafe { for (i, (pid, score)) in results.iter().enumerate() { *out_ids.add(i) = *pid; *out_scores.add(i) = *score; } }
    n
}

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_optical_cascade_free(ptr: *mut c_void) {
    if !ptr.is_null() { unsafe { let _ = Box::from_raw(ptr as *mut OpticalCascade); } }
}

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_optical_cascade_len(ptr: *mut c_void) -> usize {
    if ptr.is_null() { return 0; }
    let c = unsafe { &*(ptr as *mut OpticalCascade) };
    c.len()
}

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_optical_cascade_vault_count(ptr: *mut c_void) -> usize {
    if ptr.is_null() { return 0; }
    let c = unsafe { &*(ptr as *mut OpticalCascade) };
    c.vault_count()
}
