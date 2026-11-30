//! FFI for DirectIndex — the Flat Array / YP Direct tier (O(1) exact-match
//! lookup, xxh3_128 key + full-hash verification, no false positives).
//! Watch/iPhone apps use this for the cheapest rung of the cascade.
use crate::direct_hash::DirectIndex;
use std::ffi::CStr;
use std::os::raw::c_void;

const DIRECT_MAX: usize = 20_000_000; // load() re-inserts entries; far above any corpus

/// Create an empty direct index sized for large corpora (no eviction, no TTL).
#[no_mangle]
pub extern "C" fn yp_direct_new() -> *mut c_void {
    let idx = DirectIndex::with_config(DIRECT_MAX, None);
    Box::into_raw(Box::new(idx)) as *mut c_void
}

/// Load a direct index from disk (save() format: count, then id+hash records).
/// Returns 0 on success, -1 on null args, -2 on IO error.
#[no_mangle]
pub extern "C" fn yp_direct_load(handle: *mut c_void, path: *const std::ffi::c_char) -> i32 {
    if handle.is_null() || path.is_null() { return -1; }
    let idx = unsafe { &mut *(handle as *mut DirectIndex) };
    let path = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return -1,
    };
    match idx.load(path) {
        Ok(_) => 0,
        Err(_) => -2,
    }
}

/// Lookup-only load: fills just a key→id map (~40 B/entry vs ~168 full).
/// For memory-tight device benches. Returns 0 on success, -1 null, -2 IO.
#[no_mangle]
pub extern "C" fn yp_direct_load_lookup(
    handle: *mut c_void,
    path: *const std::ffi::c_char,
) -> i32 {
    if handle.is_null() || path.is_null() { return -1; }
    let idx = unsafe { &mut *(handle as *mut DirectIndex) };
    let path = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return -1,
    };
    match idx.load_lookup_only(path) {
        Ok(_) => 0,
        Err(_) => -2,
    }
}

/// Exact-match query on a lookup-only index: 64-byte hash in, id out.
/// Returns 0 on hit, -1 on miss or bad args. No pap verification (u128 key).
#[no_mangle]
pub extern "C" fn yp_direct_query_lookup(
    handle: *mut c_void,
    hash: *const u8,
    out_id: *mut u64,
) -> i32 {
    if handle.is_null() || hash.is_null() || out_id.is_null() { return -1; }
    let idx = unsafe { &*(handle as *const DirectIndex) };
    let mut pap = [0u8; 64];
    unsafe { std::ptr::copy_nonoverlapping(hash, pap.as_mut_ptr(), 64) };
    match idx.query_lookup_only(&pap) {
        Some(id) => {
            unsafe { *out_id = id };
            0
        }
        None => -1,
    }
}

/// Exact-match query: 64-byte hash in, id out.
/// Returns 0 on hit, -1 on miss or bad args. O(1); no LRU/TTL side effects.
#[no_mangle]
pub extern "C" fn yp_direct_query(
    handle: *mut c_void,
    hash: *const u8,
    out_id: *mut u64,
) -> i32 {
    if handle.is_null() || hash.is_null() || out_id.is_null() { return -1; }
    let idx = unsafe { &*(handle as *const DirectIndex) };
    let mut pap = [0u8; 64];
    unsafe { std::ptr::copy_nonoverlapping(hash, pap.as_mut_ptr(), 64) };
    match idx.query(&pap) {
        Some(id) => {
            unsafe { *out_id = id };
            0
        }
        None => -1,
    }
}

/// Insert one record (id + 64-byte hash). Returns 0 on success.
#[no_mangle]
pub extern "C" fn yp_direct_insert(handle: *mut c_void, id: u64, hash: *const u8) -> i32 {
    if handle.is_null() || hash.is_null() { return -1; }
    let idx = unsafe { &mut *(handle as *mut DirectIndex) };
    let mut pap = [0u8; 64];
    unsafe { std::ptr::copy_nonoverlapping(hash, pap.as_mut_ptr(), 64) };
    idx.insert(id, &pap);
    0
}

/// Number of entries currently indexed.
#[no_mangle]
pub extern "C" fn yp_direct_count(handle: *mut c_void) -> u64 {
    if handle.is_null() { return 0; }
    let idx = unsafe { &*(handle as *const DirectIndex) };
    idx.entry_count() as u64
}

#[no_mangle]
pub extern "C" fn yp_direct_free(handle: *mut c_void) {
    if !handle.is_null() {
        unsafe { drop(Box::from_raw(handle as *mut DirectIndex)) };
    }
}
