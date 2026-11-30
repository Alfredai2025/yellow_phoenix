// Copyright (C) 2026 Marc John Sawyer
// SPDX-License-Identifier: AGPL-3.0-or-later

//! FFI bridge for metadata-enriched cymatics hologram.
use std::ffi::c_void;
use std::slice;

#[cfg(feature = "holographic-cascade")]
use crate::cymatics_hologram::{CymaticsCascade, PaperMeta};

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_cymatics_new(l1: usize, l2: usize, l3: usize) -> *mut c_void {
    let c = Box::new(CymaticsCascade::new(l1 as u8, l2 as u8, l3 as u8));
    Box::into_raw(c) as *mut c_void
}

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_cymatics_insert_meta(
    ptr: *mut c_void, pid: u64,
    embedding: *const f32, emb_dim: usize,
    first_letter: u8, word_count: u8, char_count: u16, year: u16,
) -> i32 {
    if ptr.is_null() || embedding.is_null() || emb_dim == 0 { return -1; }
    let c = unsafe { &mut *(ptr as *mut CymaticsCascade) };
    let emb = unsafe { slice::from_raw_parts(embedding, emb_dim) };
    let meta = PaperMeta::from_parts(first_letter, word_count, char_count, year);
    c.insert(pid, emb, meta);
    0
}

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_cymatics_query_meta(
    ptr: *mut c_void,
    embedding: *const f32, emb_dim: usize,
    first_letter: u8, word_count: u8, char_count: u16, year: u16,
    top_k: usize, out_ids: *mut u64, out_scores: *mut f32, out_cap: usize,
) -> usize {
    if ptr.is_null() || embedding.is_null() || out_ids.is_null() || out_scores.is_null() { return 0; }
    let c = unsafe { &*(ptr as *mut CymaticsCascade) };
    let emb = unsafe { slice::from_raw_parts(embedding, emb_dim) };
    let meta = PaperMeta::from_parts(first_letter, word_count, char_count, year);
    let results = c.query(emb, meta, top_k.min(out_cap));
    let n = results.len();
    unsafe { for (i, (pid, score)) in results.iter().enumerate() { *out_ids.add(i) = *pid; *out_scores.add(i) = *score; } }
    n
}

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_cymatics_free(ptr: *mut c_void) {
    if !ptr.is_null() { unsafe { let _ = Box::from_raw(ptr as *mut CymaticsCascade); } }
}

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_cymatics_len(ptr: *mut c_void) -> usize {
    if ptr.is_null() { return 0; }
    let c = unsafe { &*(ptr as *mut CymaticsCascade) };
    c.len()
}

#[cfg(feature = "holographic-cascade")]
#[no_mangle]
pub extern "C" fn yp_cymatics_field_count(ptr: *mut c_void) -> usize {
    if ptr.is_null() { return 0; }
    let c = unsafe { &*(ptr as *mut CymaticsCascade) };
    c.field_count()
}
