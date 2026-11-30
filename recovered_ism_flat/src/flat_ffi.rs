//! FFI bridge for Flat Array v0.4.

use crate::flat_array::{FlatArray, FlatError};
use crate::flat_query_engine::FlatQueryEngine;
use lazy_static::lazy_static;
use std::ffi::{c_char, c_int, c_uint, CStr, CString};
use std::sync::{Mutex, RwLock};

lazy_static! {
    static ref FLAT: RwLock<Option<FlatQueryEngine>> = RwLock::new(None);
    static ref LAST_ERROR: Mutex<Option<String>> = Mutex::new(None);
}

fn flat_err_to_code(e: &FlatError) -> c_int {
    match e {
        FlatError::FileNotFound => 2,
        FlatError::InvalidSize => 2,
        FlatError::OutOfMemory => 3,
        FlatError::ChecksumMismatch => 4,
        FlatError::InvalidVersion => 4,
        FlatError::Io(_) => 2,
    }
}

fn set_error(msg: String) {
    *LAST_ERROR.lock().unwrap() = Some(msg);
}

fn hash_to_hex(hash: &[u8; 32]) -> String {
    hex::encode(hash)
}

/// Initialise (or reset) the global flat array singleton.
#[no_mangle]
pub extern "C" fn yp_flat_init() -> c_int {
    let mut guard = FLAT.write().unwrap();
    *guard = None;
    0
}

/// Build the flat array from a memory-mapped file of fixed-size records.
/// Each record is 8-byte LE id + 32-byte hash.
#[no_mangle]
pub extern "C" fn yp_flat_build_from_file(path: *const c_char, n: c_uint) -> c_int {
    if path.is_null() || n == 0 {
        set_error("invalid arguments".to_string());
        return 2;
    }
    let path = unsafe {
        match CStr::from_ptr(path).to_str() {
            Ok(s) => s,
            Err(_) => {
                set_error("invalid path encoding".to_string());
                return 2;
            }
        }
    };

    match FlatArray::from_mmap(path, n as usize) {
        Ok(array) => match FlatQueryEngine::new(array) {
            Ok(engine) => {
                let mut guard = FLAT.write().unwrap();
                *guard = Some(engine);
                0
            }
            Err(e) => {
                let msg = format!("failed to create query engine: {}", e);
                set_error(msg.clone());
                flat_err_to_code(&e)
            }
        },
        Err(e) => {
            let msg = format!("build failed: {}", e);
            set_error(msg.clone());
            flat_err_to_code(&e)
        }
    }
}

/// Query a single cell id. Returns a hex-encoded hash or null if not found / not initialized.
#[no_mangle]
pub extern "C" fn yp_flat_query(cell_id: u64) -> *mut c_char {
    let guard = FLAT.read().unwrap();
    let json = match guard.as_ref() {
        Some(engine) => match engine.query(cell_id) {
            Some(hash) => hash_to_hex(&hash),
            None => "null".to_string(),
        },
        None => "null".to_string(),
    };
    CString::new(json).unwrap_or_default().into_raw()
}

/// Query a batch of cell ids. Returns a JSON array of hex strings / nulls.
#[no_mangle]
pub extern "C" fn yp_flat_query_batch(cell_ids: *const u64, count: c_uint) -> *mut c_char {
    let guard = FLAT.read().unwrap();
    let json = match guard.as_ref() {
        Some(engine) => {
            let ids = unsafe { std::slice::from_raw_parts(cell_ids, count as usize) };
            let results = engine.query_batch(ids);
            let arr: Vec<serde_json::Value> = results
                .into_iter()
                .map(|r| match r {
                    Some(hash) => serde_json::Value::String(hash_to_hex(&hash)),
                    None => serde_json::Value::Null,
                })
                .collect();
            serde_json::to_string(&arr).unwrap_or_else(|_| "[]".to_string())
        }
        None => "[]".to_string(),
    };
    CString::new(json).unwrap_or_default().into_raw()
}

/// Return JSON stats: hits, misses, avg_time_ns, batch_count, total_papers.
#[no_mangle]
pub extern "C" fn yp_flat_stats() -> *mut c_char {
    let guard = FLAT.read().unwrap();
    let json = match guard.as_ref() {
        Some(engine) => {
            let s = engine.stats();
            serde_json::json!({
                "hits": s.hits,
                "misses": s.misses,
                "avg_time_ns": s.avg_time_ns(),
                "total_time_ns": s.total_time_ns,
                "batch_count": s.batch_count,
                "total_papers": engine.len(),
                "memory_bytes": engine.memory_bytes(),
            })
            .to_string()
        }
        None => "{\"error\":\"not initialized\"}".to_string(),
    };
    CString::new(json).unwrap_or_default().into_raw()
}

/// Return JSON health report.
#[no_mangle]
pub extern "C" fn yp_flat_health() -> *mut c_char {
    let guard = FLAT.read().unwrap();
    let json = match guard.as_ref() {
        Some(engine) => {
            let h = engine.health();
            serde_json::json!({
                "status": h.status.to_string(),
                "corruption_detected": h.corruption_detected,
                "memory_pressure": h.memory_pressure,
                "circuit_open": h.circuit_open,
                "avg_query_ns": h.avg_query_ns,
            })
            .to_string()
        }
        None => "{\"error\":\"not initialized\"}".to_string(),
    };
    CString::new(json).unwrap_or_default().into_raw()
}

/// Persist the current flat array to disk atomically.
#[no_mangle]
pub extern "C" fn yp_flat_persist(path: *const c_char) -> c_int {
    if path.is_null() {
        return 2;
    }
    let path = unsafe {
        match CStr::from_ptr(path).to_str() {
            Ok(s) => s,
            Err(_) => return 2,
        }
    };
    let guard = FLAT.read().unwrap();
    match guard.as_ref() {
        Some(engine) => match engine.array().persist(path) {
            Ok(()) => 0,
            Err(e) => {
                set_error(format!("persist failed: {}", e));
                flat_err_to_code(&e)
            }
        },
        None => 1,
    }
}

/// Free a string returned by this FFI module.
#[no_mangle]
pub extern "C" fn yp_flat_free_string(s: *mut c_char) {
    if s.is_null() {
        return;
    }
    unsafe {
        let _ = CString::from_raw(s);
    }
}
