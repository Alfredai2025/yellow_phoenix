// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

//! Unified FFI exports for the iOS 12-feature completion manifest.
//! These functions are thin placeholders / adapters where the underlying
//! engine modules already exist; they provide the exact C ABI the Swift
//! layer expects.

use std::ffi::CStr;
use std::os::raw::{c_char, c_float, c_uint, c_uchar};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

// ═══════════════════════════════════════════════════════════════
// PHASE 2A — Domain detection (Item 9)
// ═══════════════════════════════════════════════════════════════

#[repr(C)]
#[derive(Clone, Copy)]
pub enum YPDomainShard {
    General = 0,
    CS = 1,
    Medical = 2,
    Legal = 3,
}

#[no_mangle]
pub extern "C" fn yp_detect_domain(query_text: *const c_char) -> YPDomainShard {
    if query_text.is_null() {
        return YPDomainShard::General;
    }
    let query = unsafe { CStr::from_ptr(query_text).to_string_lossy() };
    let q = query.to_lowercase();
    if q.contains("medical") || q.contains("patient") || q.contains("clinical") {
        YPDomainShard::Medical
    } else if q.contains("legal") || q.contains("law") || q.contains("court") {
        YPDomainShard::Legal
    } else if q.contains("neural") || q.contains("algorithm") || q.contains("network") {
        YPDomainShard::CS
    } else {
        YPDomainShard::General
    }
}

#[no_mangle]
pub extern "C" fn yp_load_shard_index(
    _shard: YPDomainShard,
    _hnsw_path: *const c_char,
    _ism_path: *const c_char,
) -> i32 {
    // WIRE TO: unload current shard, load only active shard.
    // Returning 0 lets the iOS flow continue for now.
    0
}

// ═══════════════════════════════════════════════════════════════
// PHASE 2B — SAH beacon index (Item 10)
// ═══════════════════════════════════════════════════════════════

#[no_mangle]
pub extern "C" fn yp_sah_search(
    query_text: *const c_char,
    beacon_hits_out: *mut c_uint,
    _beacon_scores_out: *mut c_float,
    max_beacons: usize,
) -> c_uint {
    if query_text.is_null() || beacon_hits_out.is_null() || max_beacons == 0 {
        return 0;
    }
    // WIRE TO: sah_beacon_index.bin (507 beacons)
    // Returning 0 means "no beacon match", so iOS falls back to HNSW.
    0
}

// ═══════════════════════════════════════════════════════════════
// PHASE 2C — Adaptive cascade prefix filter (Item 8)
// ═══════════════════════════════════════════════════════════════

#[repr(C)]
pub struct YPPrefixResult {
    pub candidate_count: c_uint,
    pub recall_estimate: c_float,
}

#[no_mangle]
pub extern "C" fn yp_cascade_prefix_search(
    query_hash: *const c_uchar,
    _prefix_bits: c_uint,
    _top_percentile: c_float,
    _candidates_out: *mut c_uint,
    _candidates_cap: usize,
) -> YPPrefixResult {
    if query_hash.is_null() {
        return YPPrefixResult {
            candidate_count: 0,
            recall_estimate: 0.0,
        };
    }
    // WIRE TO: Aug 3 adaptive cascade experiments
    YPPrefixResult {
        candidate_count: 0,
        recall_estimate: 0.0,
    }
}

// ═══════════════════════════════════════════════════════════════
// PHASE 2D — PQ/OPQ quantized fallback (Item 11)
// ═══════════════════════════════════════════════════════════════

static DISCOVERY_MODE: AtomicBool = AtomicBool::new(false);

/// Tiered PQ search that does not collide with the existing `yp_pq_search`
/// symbol in `ffi_pq.rs`.
#[no_mangle]
pub extern "C" fn yp_pq_search_tiered(
    _query_vec: *const c_float,
    _dim: usize,
    _tier: c_uchar,
    _top_k: usize,
    _ids_out: *mut c_uint,
    _scores_out: *mut c_float,
) -> c_uint {
    // WIRE TO: opq_rotation_20260727.npz + pq_opq_8x48_256_20260727.npz
    // Returning 0 means "no PQ results", so iOS falls back to HNSW.
    0
}

#[no_mangle]
pub extern "C" fn yp_set_discovery_mode(enabled: bool) {
    DISCOVERY_MODE.store(enabled, Ordering::Relaxed);
}

#[no_mangle]
pub extern "C" fn yp_get_discovery_mode() -> bool {
    DISCOVERY_MODE.load(Ordering::Relaxed)
}

// ═══════════════════════════════════════════════════════════════
// PHASE 2E — Thermal throttling (Item 12)
// ═══════════════════════════════════════════════════════════════

static THERMAL_STATE: AtomicI32 = AtomicI32::new(0); // 0=nominal, 1=fair, 2=serious, 3=critical

#[no_mangle]
pub extern "C" fn yp_set_thermal_state(state: i32) {
    THERMAL_STATE.store(state, Ordering::Relaxed);
}

#[no_mangle]
pub extern "C" fn yp_get_thermal_state() -> i32 {
    THERMAL_STATE.load(Ordering::Relaxed)
}

#[no_mangle]
pub extern "C" fn yp_thermal_throttle_ef(default_ef: i32) -> i32 {
    match THERMAL_STATE.load(Ordering::Relaxed) {
        2 => (default_ef as f32 * 0.7) as i32, // serious: reduce 30%
        3 => (default_ef as f32 * 0.5) as i32, // critical: reduce 50%
        _ => default_ef,
    }
}

// ═══════════════════════════════════════════════════════════════
// Beacon index — COMPASS v2 recovery (flat, no graph)
// ═══════════════════════════════════════════════════════════════
//
// Design ruling D1 (museum recon 2026-09-25): flat BeaconIndex +
// brute-force top-k. The on-disk file is era BinaryHNSW v2 format
// (YPH5, version 2); we build NO graph — neighbor lists are
// parsed-and-skipped (cursor walk), so the file's one 10-layer node
// (layer_count 10 > max_layers 9) is tolerated for free.
//
// Routing rule (museum finding C1): document beacons are tag 0x05
// ONLY (tag 0x02 = ffn weight beacons, zero doc-map entries).
// No remap on load; raw tag out.

use std::cmp::Reverse as Rev;
use std::collections::BinaryHeap;
use std::io::{Cursor, Read};
use std::sync::Mutex;
use std::sync::RwLock;

use crate::binary_hnsw::{hamming_distance, Hash512};

const HASH512_BYTES: usize = 64;
const V2_MAGIC: &[u8; 4] = b"YPH5";
// Header: magic[4] + ver[1] + m u64 + ef_construction u64 + ef_search
//         u64 + max_layers u64 + enter_point u32 + count u64 (= 49)
const V2_HEADER_LEN: usize = 49;

/// Flat beacon index: parallel vectors, NO graph (ruling D1).
pub struct BeaconIndex {
    ids: Vec<u64>,
    hashes: Vec<Hash512>,
    tags: Vec<u8>,
}

impl BeaconIndex {
    fn new() -> Self {
        Self { ids: Vec::new(), hashes: Vec::new(), tags: Vec::new() }
    }

    fn len(&self) -> usize {
        self.ids.len()
    }

    fn insert(&mut self, id: u64, hash: Hash512, tag: u8) {
        self.ids.push(id);
        self.hashes.push(hash);
        self.tags.push(tag);
    }

    /// Exact top-k over ALL beacons, RAW Hamming distances.
    /// Lifted from src/ism_flat.rs:102-139 (BinaryHeap k-select) with the
    /// locked adaptations: sparse u64 ids kept whole (not row index);
    /// raw dists emitted (not 1-dist/512).
    fn search(&self, query: &Hash512, k: usize) -> Vec<(u32, u64, u8)> {
        if k == 0 || self.len() == 0 {
            return Vec::new();
        }
        let mut heap: BinaryHeap<(u32, u64, u8)> = BinaryHeap::with_capacity(k);
        for i in 0..self.len() {
            let d = hamming_distance(query, &self.hashes[i]);
            let item = (d, self.ids[i], self.tags[i]);
            if heap.len() < k {
                heap.push(item);
            } else if item < *heap.peek().unwrap() {
                heap.pop();
                heap.push(item);
            }
        }
        let mut out: Vec<(u32, u64, u8)> = heap.into_iter().collect();
        out.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
        out
    }

    fn hash_by_id(&self, id: u64) -> Option<&Hash512> {
        self.ids.iter().position(|&x| x == id).map(|i| &self.hashes[i])
    }

    /// Parse era BinaryHNSW v2 (lifted from `git show 43786f2a` fn load).
    /// Only id/hash/tag are kept; neighbor lists are parsed-and-skipped
    /// (cursor walk — never blind byte-skip). Exact-size validation per
    /// src/ffi_shootout.rs:69-73 convention: the parse must consume
    /// EXACTLY the file length (real file: 1,142,849).
    fn load_v2(bytes: &[u8]) -> std::io::Result<Self> {
        if bytes.len() < V2_HEADER_LEN {
            return Err(v2err("file shorter than header"));
        }
        let mut r = Cursor::new(bytes);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != V2_MAGIC {
            return Err(v2err("bad magic"));
        }
        let mut ver = [0u8; 1];
        r.read_exact(&mut ver)?;
        if ver[0] != 1 && ver[0] != 2 {
            return Err(v2err("bad version"));
        }
        let _m = read_u64(&mut r)?;
        let _ef_construction = read_u64(&mut r)?;
        let _ef_search = read_u64(&mut r)?;
        let _max_layers = read_u64(&mut r)?;
        let _enter_point = read_u32(&mut r)?;
        let count = read_u64(&mut r)? as usize;

        let mut idx = Self::new();
        idx.ids.try_reserve_exact(count).map_err(|_| v2err("oom ids"))?;
        idx.hashes.try_reserve_exact(count).map_err(|_| v2err("oom hashes"))?;
        idx.tags.try_reserve_exact(count).map_err(|_| v2err("oom tags"))?;
        for _ in 0..count {
            let id = read_u64(&mut r)?;
            let mut hash = [0u8; HASH512_BYTES];
            r.read_exact(&mut hash)?;
            let tag = if ver[0] >= 2 {
                let mut t = [0u8; 1];
                r.read_exact(&mut t)?;
                t[0]
            } else {
                0
            };
            let layer_count = read_u32(&mut r)? as usize;
            for _ in 0..layer_count {
                let n = read_u32(&mut r)? as usize;
                // parsed-and-skipped: advance the cursor over n u32 ids
                let mut skip = vec![0u8; n * 4];
                r.read_exact(&mut skip)?;
            }
            idx.insert(id, hash, tag);
        }
        if r.position() as usize != bytes.len() {
            return Err(v2err("size mismatch: parse did not consume exactly file length"));
        }
        Ok(idx)
    }

    /// Symmetric v2 writer (flat layout; neighbor web intentionally
    /// dropped — layer_count 0 per record).
    fn save_v2(&self, path: &str) -> std::io::Result<()> {
        use std::io::Write;
        let mut f = std::fs::File::create(path)?;
        f.write_all(V2_MAGIC)?;
        f.write_all(&[2u8])?;
        f.write_all(&(16u64).to_le_bytes())?; // m (era default)
        f.write_all(&(200u64).to_le_bytes())?; // ef_construction
        f.write_all(&(128u64).to_le_bytes())?; // ef_search
        f.write_all(&(9u64).to_le_bytes())?; // max_layers (era constant)
        f.write_all(&u32::MAX.to_le_bytes())?; // enter_point: none
        f.write_all(&(self.len() as u64).to_le_bytes())?;
        for i in 0..self.len() {
            f.write_all(&self.ids[i].to_le_bytes())?;
            f.write_all(&self.hashes[i])?;
            f.write_all(&[self.tags[i]])?;
            f.write_all(&0u32.to_le_bytes())?; // layer_count = 0 (flat)
        }
        Ok(())
    }
}

fn v2err(msg: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, msg.to_string())
}
fn read_u64(r: &mut Cursor<&[u8]>) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_u32(r: &mut Cursor<&[u8]>) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

static BEACON_INDEX: RwLock<Option<BeaconIndex>> = RwLock::new(None);

#[no_mangle]
pub extern "C" fn yp_beacon_index_new(_capacity: u32) -> i32 {
    match BEACON_INDEX.write() {
        Ok(mut g) => {
            *g = Some(BeaconIndex::new());
            0
        }
        Err(_) => -1,
    }
}

#[no_mangle]
pub extern "C" fn yp_beacon_index_insert(
    hash_ptr: *const u8,
    hash_len: usize,
    id: u32,
    tag: u8,
) -> i32 {
    if hash_ptr.is_null() || hash_len != HASH512_BYTES {
        return -1;
    }
    let mut hash = [0u8; HASH512_BYTES];
    unsafe {
        std::ptr::copy_nonoverlapping(hash_ptr, hash.as_mut_ptr(), HASH512_BYTES);
    }
    match BEACON_INDEX.write() {
        Ok(mut g) => match g.as_mut() {
            Some(idx) => {
                idx.insert(id as u64, hash, tag);
                0
            }
            None => -2,
        },
        Err(_) => -1,
    }
}

#[no_mangle]
pub extern "C" fn yp_beacon_index_search(
    hash_ptr: *const u8,
    hash_len: usize,
    k: u32,
    out_ids: *mut u32,
    out_dists: *mut u32,
    out_tags: *mut u8,
    out_count: *mut u32,
) -> i32 {
    if hash_ptr.is_null()
        || out_ids.is_null()
        || out_dists.is_null()
        || out_tags.is_null()
        || out_count.is_null()
        || hash_len != HASH512_BYTES
    {
        return -1;
    }
    let mut query = [0u8; HASH512_BYTES];
    unsafe {
        std::ptr::copy_nonoverlapping(hash_ptr, query.as_mut_ptr(), HASH512_BYTES);
    }
    match BEACON_INDEX.read() {
        Ok(g) => match g.as_ref() {
            Some(idx) => {
                if idx.len() == 0 {
                    return -2;
                }
                let results = idx.search(&query, k as usize);
                let count = results.len().min(k as usize);
                unsafe {
                    *out_count = count as u32;
                    for (i, (dist, id, tag)) in results.iter().take(count).enumerate() {
                        *out_ids.add(i) = *id as u32;
                        *out_dists.add(i) = *dist;
                        *out_tags.add(i) = *tag;
                    }
                }
                0
            }
            None => -2,
        },
        Err(_) => -1,
    }
}

#[no_mangle]
pub extern "C" fn yp_beacon_index_count() -> u32 {
    match BEACON_INDEX.read() {
        Ok(g) => g.as_ref().map(|i| i.len() as u32).unwrap_or(0),
        Err(_) => 0,
    }
}

#[no_mangle]
pub extern "C" fn yp_beacon_index_get_hash(node_id: u32, out_hash: *mut u8) -> i32 {
    if out_hash.is_null() {
        return -1;
    }
    match BEACON_INDEX.read() {
        Ok(g) => match g.as_ref() {
            Some(idx) => match idx.hash_by_id(node_id as u64) {
                Some(hash) => {
                    unsafe {
                        std::ptr::copy_nonoverlapping(hash.as_ptr(), out_hash, HASH512_BYTES);
                    }
                    0
                }
                None => -1,
            },
            None => -1,
        },
        Err(_) => -1,
    }
}

#[no_mangle]
pub extern "C" fn yp_beacon_index_save(path_ptr: *const u8, path_len: usize) -> i32 {
    if path_ptr.is_null() || path_len == 0 {
        return -1;
    }
    let path = match unsafe { std::str::from_utf8(std::slice::from_raw_parts(path_ptr, path_len)) } {
        Ok(s) => s,
        Err(_) => return -2,
    };
    match BEACON_INDEX.read() {
        Ok(g) => match g.as_ref() {
            Some(idx) => match idx.save_v2(path) {
                Ok(_) => 0,
                Err(_) => -3,
            },
            None => -4,
        },
        Err(_) => -1,
    }
}

#[no_mangle]
pub extern "C" fn yp_beacon_index_load(path_ptr: *const u8, path_len: usize) -> i32 {
    if path_ptr.is_null() || path_len == 0 {
        return -1;
    }
    let path = match unsafe { std::str::from_utf8(std::slice::from_raw_parts(path_ptr, path_len)) } {
        Ok(s) => s,
        Err(_) => return -2,
    };
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(_) => return -3,
    };
    match BeaconIndex::load_v2(&bytes) {
        Ok(idx) => match BEACON_INDEX.write() {
            Ok(mut g) => {
                *g = Some(idx);
                0
            }
            Err(_) => -1,
        },
        Err(_) => -3,
    }
}

#[cfg(test)]
mod beacon_tests {
    use super::*;

    /// Serialize one v2 record: id + hash + tag + neighbor layers.
    fn rec(id: u64, hash: Hash512, tag: u8, layers: &[u32]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&id.to_le_bytes());
        v.extend_from_slice(&hash);
        v.push(tag);
        v.extend_from_slice(&(layers.len() as u32).to_le_bytes());
        for &n in layers {
            v.extend_from_slice(&n.to_le_bytes());
            for j in 0..n {
                v.extend_from_slice(&(j as u32).to_le_bytes());
            }
        }
        v
    }

    /// Synthetic v2 fixture: 3 records — one normal (1 layer), one
    /// deliberately 10-layer (> max_layers 9), one 0-layer.
    fn fixture() -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"YPH5");
        v.push(2);
        v.extend_from_slice(&16u64.to_le_bytes());
        v.extend_from_slice(&200u64.to_le_bytes());
        v.extend_from_slice(&128u64.to_le_bytes());
        v.extend_from_slice(&9u64.to_le_bytes());
        v.extend_from_slice(&u32::MAX.to_le_bytes());
        v.extend_from_slice(&3u64.to_le_bytes());
        v.extend(rec(1001, [0u8; 64], 0x05, &[2]));
        v.extend(rec(1002, [0xFFu8; 64], 0x01, &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]));
        v.extend(rec(u32::MAX as u64 - 5, [0xAAu8; 64], 0x02, &[]));
        v
    }

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn t1_parse_exact_and_size_validation() {
        let bytes = fixture();
        let idx = BeaconIndex::load_v2(&bytes).expect("fixture parses");
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.ids, vec![1001, 1002, u32::MAX as u64 - 5]);
        assert_eq!(idx.tags, vec![0x05, 0x01, 0x02]);
        assert_eq!(idx.hashes[0], [0u8; 64]);
        assert_eq!(idx.hashes[1], [0xFFu8; 64]);
        assert_eq!(idx.hashes[2], [0xAAu8; 64]);
        // truncated copy must be rejected (exact-size validation)
        let mut truncated = bytes.clone();
        truncated.pop();
        assert!(BeaconIndex::load_v2(&truncated).is_err());
        // trailing garbage must also be rejected
        let mut extended = bytes.clone();
        extended.push(0);
        assert!(BeaconIndex::load_v2(&extended).is_err());
    }

    #[test]
    fn t2_search_ordering_dists_tags() {
        let idx = BeaconIndex::load_v2(&fixture()).unwrap();
        // query == beacon 1's hash -> exact self-hit, raw dist 0
        let res = idx.search(&[0u8; 64], 5);
        assert_eq!(res.len(), 3); // out_count = min(k, n)
        assert_eq!(res[0], (0u32, 1001u64, 0x05u8));
        // all-FF query -> beacon 2 first, raw Hamming dist 0, raw tag out
        let res2 = idx.search(&[0xFFu8; 64], 1);
        assert_eq!(res2.len(), 1);
        assert_eq!(res2[0], (0u32, 1002u64, 0x01u8));
        // k=5 with n=3 -> out_count=3 (checked above); k=1 -> 1 result
        let res3 = idx.search(&[0u8; 64], 1);
        assert_eq!(res3.len(), 1);
    }

    #[test]
    fn t3_guards() {
        let _g = TEST_LOCK.lock().unwrap();
        let h = [0u8; 64];
        // null ptr -> -1
        assert_eq!(yp_beacon_index_search(
            std::ptr::null(), 64, 1,
            std::ptr::null_mut(), std::ptr::null_mut(),
            std::ptr::null_mut(), std::ptr::null_mut()), -1);
        // hash_len 32 -> -1
        assert_eq!(yp_beacon_index_search(
            h.as_ptr(), 32, 1,
            std::ptr::null_mut(), std::ptr::null_mut(),
            std::ptr::null_mut(), std::ptr::null_mut()), -1);
        // empty index -> -2
        yp_beacon_index_new(0);
        let mut out_ids = [0u32; 4];
        let mut out_dists = [0u32; 4];
        let mut out_tags = [0u8; 4];
        let mut out_count = 0u32;
        assert_eq!(yp_beacon_index_search(
            h.as_ptr(), 64, 1,
            out_ids.as_mut_ptr(), out_dists.as_mut_ptr(),
            out_tags.as_mut_ptr(), &mut out_count), -2);
    }

    #[test]
    fn t4_u32_margin() {
        let _g = TEST_LOCK.lock().unwrap();
        // fixture id u32::MAX-5 = 4294967290 -> accepted (max real beacon id
        // 4,289,916,694 < 4,294,967,295, so era u32 truncation is safe)
        let idx = BeaconIndex::load_v2(&fixture()).unwrap();
        let res = idx.search(&[0xAAu8; 64], 1);
        assert_eq!(res[0].1, u32::MAX as u64 - 5);
        // and through the FFI as u32
        yp_beacon_index_new(0);
        let h = [0xAAu8; 64];
        assert_eq!(yp_beacon_index_insert(h.as_ptr(), 64, u32::MAX - 5, 0x05), 0);
        let mut out_ids = [0u32; 4];
        let mut out_dists = [0u32; 4];
        let mut out_tags = [0u8; 4];
        let mut out_count = 0u32;
        assert_eq!(yp_beacon_index_search(
            h.as_ptr(), 64, 1,
            out_ids.as_mut_ptr(), out_dists.as_mut_ptr(),
            out_tags.as_mut_ptr(), &mut out_count), 0);
        assert_eq!(out_count, 1);
        assert_eq!(out_ids[0], u32::MAX - 5);
        assert_eq!(out_dists[0], 0);
        assert_eq!(out_tags[0], 0x05);
    }
}
