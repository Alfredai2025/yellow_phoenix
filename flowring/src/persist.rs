//! Versioned snapshot persistence: magic FLSNAP01.
//!
//! Layout (all little-endian):
//!   8B  magic b"FLSNAP01"
//!   8B  dim: u64
//!   8B  len: u64 (number of pairs)
//!   then, per pair in LRU order (index 0 first): dim × f32 (key) + u32 (answer)
//!
//! Round-trip is byte-identical: save → load → save produces the same file,
//! because the in-memory LRU order is preserved verbatim and keys are stored
//! exactly as received. Loading validates magic, dim, len, and the exact
//! expected byte count — a malformed or truncated file is an error, never a
//! panic, and len is sanity-capped before allocation.

use crate::memory::CAPACITY;
use crate::Ring;
use std::fs;
use std::io::{self, Read};

const MAGIC: &[u8; 8] = b"FLSNAP01";
/// Hard cap on snapshot-declared pair count (defensive; CAPACITY is 1000).
const MAX_PAIRS_IN_FILE: u64 = 1 << 20;

pub(crate) fn save(ring: &Ring, path: &std::path::Path) -> io::Result<()> {
    let mut buf = Vec::with_capacity(24 + ring.pairs.len() * (ring.dim * 4 + 4));
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&(ring.dim as u64).to_le_bytes());
    buf.extend_from_slice(&(ring.pairs.len() as u64).to_le_bytes());
    for (key, ans) in &ring.pairs {
        for &c in key {
            buf.extend_from_slice(&c.to_le_bytes());
        }
        buf.extend_from_slice(&ans.to_le_bytes());
    }
    fs::write(path, buf)
}

pub(crate) fn load(path: &std::path::Path) -> io::Result<Ring> {
    let mut f = fs::File::open(path)?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).map_err(bad("truncated magic"))?;
    if &magic != MAGIC {
        return Err(bad("bad magic (not a FLSNAP01 snapshot)")(io::Error::new(
            io::ErrorKind::InvalidData,
            "bad magic",
        )));
    }
    let dim = read_u64(&mut f).map_err(bad("truncated dim"))? as usize;
    if dim == 0 || dim > (1 << 24) {
        return Err(bad("implausible dim")(io::Error::new(io::ErrorKind::InvalidData, "bad dim")));
    }
    let len = read_u64(&mut f).map_err(bad("truncated len"))?;
    if len > MAX_PAIRS_IN_FILE {
        return Err(bad("len cap exceeded")(io::Error::new(io::ErrorKind::InvalidData, "bad len")));
    }
    let mut ring = Ring::new(dim);
    for _ in 0..len {
        let mut key = Vec::with_capacity(dim);
        for _ in 0..dim {
            let mut b = [0u8; 4];
            f.read_exact(&mut b).map_err(bad("truncated key"))?;
            key.push(f32::from_le_bytes(b));
        }
        let mut b = [0u8; 4];
        f.read_exact(&mut b).map_err(bad("truncated answer"))?;
        ring.pairs.push((key, u32::from_le_bytes(b)));
    }
    // exact-byte check: anything trailing is corruption
    let mut extra = [0u8; 1];
    if f.read(&mut extra).map_err(bad("read error"))? != 0 {
        return Err(bad("trailing bytes")(io::Error::new(io::ErrorKind::InvalidData, "trailing bytes")));
    }
    if ring.pairs.len() > CAPACITY {
        return Err(bad("more pairs than CAPACITY")(io::Error::new(io::ErrorKind::InvalidData, "over capacity")));
    }
    Ok(ring)
}

fn read_u64(f: &mut fs::File) -> io::Result<u64> {
    let mut b = [0u8; 8];
    f.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn bad(msg: &'static str) -> impl Fn(io::Error) -> io::Error {
    move |_| io::Error::new(io::ErrorKind::InvalidData, msg)
}
