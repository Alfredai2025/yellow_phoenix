// Copyright (C) 2026 Marc John Sawyer
// SPDX-License-Identifier: AGPL-3.0-or-later

//! FFI bridge for pattern-based holographic cascade.
use std::ffi::c_void;
use std::slice;

#[cfg(feature = "holographic-cascade")]
use crate::pattern_hologram::PatternCascade;

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_pattern_holo_new(l1: usize, l2: usize, l3: usize, dim: usize) -> *mut c_void {
    let c = Box::new(PatternCascade::new(l1 as u8, l2 as u8, l3 as u8, dim));
    Box::into_raw(c) as *mut c_void
}

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_pattern_holo_insert(
    ptr: *mut c_void, pid: u64, embedding: *const f32, len: usize
) -> i32 {
    if ptr.is_null() || embedding.is_null() || len == 0 { return -1; }
    let c = unsafe { &mut *(ptr as *mut PatternCascade) };
    let emb = unsafe { slice::from_raw_parts(embedding, len) };
    c.insert(pid, emb);
    0
}

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_pattern_holo_query(
    ptr: *mut c_void, embedding: *const f32, len: usize,
    top_k: usize, out_ids: *mut u64, out_scores: *mut f32, out_cap: usize,
) -> usize {
    if ptr.is_null() || embedding.is_null() || out_ids.is_null() || out_scores.is_null() { return 0; }
    if len == 0 { return 0; }
    let c = unsafe { &*(ptr as *mut PatternCascade) };
    let emb = unsafe { slice::from_raw_parts(embedding, len) };
    let results = c.query(emb, top_k.min(out_cap));
    let n = results.len();
    unsafe { for (i, (pid, score)) in results.iter().enumerate() { *out_ids.add(i) = *pid; *out_scores.add(i) = *score; } }
    n
}

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_pattern_holo_free(ptr: *mut c_void) {
    if !ptr.is_null() { unsafe { let _ = Box::from_raw(ptr as *mut PatternCascade); } }
}

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_pattern_holo_len(ptr: *mut c_void) -> usize {
    if ptr.is_null() { return 0; }
    let c = unsafe { &*(ptr as *mut PatternCascade) };
    c.len()
}

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_pattern_holo_vault_count(ptr: *mut c_void) -> usize {
    if ptr.is_null() { return 0; }
    let c = unsafe { &*(ptr as *mut PatternCascade) };
    c.vault_count()
}
