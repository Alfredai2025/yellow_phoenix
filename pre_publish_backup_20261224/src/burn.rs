// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Marc John Sawyer

//! BUILDER BLOCK 26 (CLASS-1, M1 co-walk / "burn", 2026-10-19): decoupled
//! fetch-hiding burner threads — the last live speed lever
//! (LAW N=2: graph side saturated; pre-registration
//! ~/yp_ann/REGISTRY_BURN_20261019.md, council seats 1/2/3).
//!
//! Walker side: exactly ONE `Relaxed` atomic store per pop into a
//! cache-line-padded 1024-slot SPSC ring. The seq counter is a thread-local
//! (single-walker-thread assumption — the gate walks sequentially), so the
//! only atomic op on the publish path is the ring store itself. When the
//! feature is off, `publish` does not exist and the walker is burn-free by
//! construction (OFF runs bit-identical).
//!
//! Burner side: N detached threads (env YP_BURN_THREADS, default 1), spawned
//! by the gate ONLY when the feature is compiled in AND YP_BURN=1. Each
//! burner: catch_unwind root (a burner panic can NEVER touch the walker —
//! sphere_shadow.py production-first pattern), allocation-free steady state
//! (all buffers preallocated before the loop), KillSwitch file check
//! (env YP_BURN_KILL, default /tmp/yp_burn_kill; existence = stop —
//! sphere_enterprise.py semantics: the switch gates the HELPERS only, the
//! walker codepath contains zero burn checks beyond the one armed-load).
//!
//! BURN TARGET (mechanism note, 2026-10-19): the pop event of node u reveals
//! edges(u); the near-future pops live in the frontier those edges reveal
//! (registry D3: "the walker's priority queue publicly shows the near-
//! future"). The tcoloc/ypt3 block of the JUST-POPPED node was already
//! demand-fetched by the walker's own eval microseconds ago — burning it is
//! provably dead demand. So the default mode ("frontier") burns the
//! tcoloc/ypt3 blocks of u's as-yet-unburned neighbors (dedup via a
//! burner-local bitmap), warming them for their future pops. YP_BURN_MODE=self
//! burns the popped node's own block instead (the literal reading; expected
//! coverage ~0 — kept as a cheap falsification arm).
//!
//! DATA LAYOUT: tcoloc blocks/off and ypt3 records are RAM-resident
//! (fs::read, NOT mmap — seat 2's key correction; mmap measured 10x slower
//! 2026-10-17). Warmth = cache hierarchy, page residency not involved. The
//! burner reads the SAME RAM-resident arrays as the walker, read-only, via
//! pointer arithmetic; results accumulate into a black-box sink so the reads
//! are never optimized away.
//!
//! SAFETY CONTRACT: BurnMap hands out raw read-only pointers into engine
//! arrays. The gate MUST join all burners before the engine is dropped.
//! Burners never write through these pointers; the walker never reads
//! anything the burners write (the only writes are the burner's own CSV and
//! its private bitmap/buffers).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

pub const PROTOCOL: &str = "b26-class1-m1-v1";

// ---------------------------------------------------------------------------
// Walker side: publish-on-pop SPSC ring
// ---------------------------------------------------------------------------

const SLOTS: usize = 1024; // power of two; 1024 events of lead is far beyond
                           // any measured queue decay (~12 admits/pop, B13)

/// One cache-line-padded ring slot: packed (node:u32 << 32 | seq_lo32).
/// Packed into ONE AtomicU64 so the walker pays exactly one atomic store;
/// the burner reads it with a single Relaxed load (no tear possible).
#[repr(align(128))]
struct Slot {
    packed: AtomicU64,
    _pad: [u8; 120],
}

const SLOT_ZERO: Slot = Slot { packed: AtomicU64::new(0), _pad: [0; 120] };

static RING: [Slot; SLOTS] = [SLOT_ZERO; SLOTS];

/// Burn armed flag: set ONCE by the gate when burners are spawned, cleared at
/// stop. The walker's entire burn cost when unarmed is one predictable
/// relaxed load + branch per pop (~1ns); with the feature compiled OUT even
/// that vanishes.
static ARMED: AtomicBool = AtomicBool::new(false);
static STOP: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// Per-publisher monotonic pop sequence (thread-local => the publish path
    /// needs NO atomic RMW; the ring store is the only atomic op).
    /// SINGLE-WALKER-THREAD assumption (the gate): two concurrent walker
    /// threads would share a seq space and collide in the ring. Burn is a
    /// measurement instrument, not a shipping path — documented, asserted at
    /// arm time via the gate's sequential query loop.
    static PUB_SEQ: core::cell::Cell<u32> = const { core::cell::Cell::new(0) };
}

/// Publish one pop event (node id) to the ring. Called from
/// search_layer_body immediately after the pop, BEFORE the terminal-pop
/// break, to give burners the maximum lead. Returns the event seq, or
/// u32::MAX when unarmed (compiled-out entirely without the feature).
#[inline(always)]
pub fn publish(node: u32) -> u32 {
    if !ARMED.load(Relaxed) {
        return u32::MAX;
    }
    let w = PUB_SEQ.with(|c| {
        let w = c.get();
        c.set(w.wrapping_add(1));
        w
    });
    let packed = ((node as u64) << 32) | (w as u64);
    RING[(w as usize) & (SLOTS - 1)].packed.store(packed, Relaxed);
    w
}

// ---------------------------------------------------------------------------
// Burner side: read-only map of the engine's RAM-resident arrays
// ---------------------------------------------------------------------------

pub enum BurnKind {
    /// YPT2/tcoloc path (champion manifest): edges from the layer-0 CSR,
    /// code blocks from the transposed-coloc file. blk = block payload bytes
    /// (3072 for 2-bit, 1536 for 1-bit).
    Tcoloc {
        edges: *const u32,
        edges_off: *const u32,
        blocks: *const u8,
        blocks_off: *const u64,
        blk: usize,
    },
    /// YPT3 fused records: one span [off[v], off[v+1]) holds edges+blocks.
    Ypt3 { map: *const u8, off: *const u64 },
}

/// Read-only pointer bundle into the engine's RAM-resident arrays.
/// SAFETY: valid only while the owning engine is alive; burners must be
/// joined before engine drop. Shared read-only across threads.
pub struct BurnMap {
    pub n: usize,
    pub kind: BurnKind,
}

unsafe impl Send for BurnMap {}
unsafe impl Sync for BurnMap {}

impl BurnMap {
    /// Layer-0 edge slice of node i (same source the walker reads).
    #[inline(always)]
    unsafe fn edges(&self, i: usize) -> &[u32] {
        match &self.kind {
            BurnKind::Tcoloc { edges, edges_off, .. } => unsafe {
                let s = *edges_off.add(i) as usize;
                let e = *edges_off.add(i + 1) as usize;
                std::slice::from_raw_parts(edges.add(s), e - s)
            },
            BurnKind::Ypt3 { map, off } => unsafe {
                let base = *off.add(i) as usize;
                let deg = (*(map.add(base) as *const u32)) as usize;
                std::slice::from_raw_parts(map.add(base + 8) as *const u32, deg)
            },
        }
    }

    /// Touch (read every byte of) node v's code block(s), plus its edge slice
    /// (the walker's per-pop preamble fetch), accumulating into `sink` so no
    /// read is optimized away.
    #[inline]
    unsafe fn burn_node(&self, v: usize, sink: &mut u64) {
        // Edge slice first (small, the pop's preamble access).
        let e = unsafe { self.edges(v) };
        let eb = e.as_ptr() as *const u8;
        for k in 0..(e.len() * 4) / 8 {
            *sink = sink.wrapping_add(unsafe {
                (eb as *const u64).add(k).read_unaligned()
            });
        }
        match &self.kind {
            BurnKind::Tcoloc { blocks, blocks_off, blk, .. } => unsafe {
                let s = (*blocks_off.add(v) as usize) * *blk;
                let e = (*blocks_off.add(v + 1) as usize) * *blk;
                let n64 = (e - s) / 8;
                let p = blocks.add(s) as *const u64;
                for k in 0..n64 {
                    *sink = sink.wrapping_add(p.add(k).read_unaligned());
                }
            },
            BurnKind::Ypt3 { map, off } => unsafe {
                // Record body after the edge header: deg*4 bytes, then blocks
                // to the record end. Reading the whole tail covers the blocks.
                let base = *off.add(v) as usize;
                let end = *off.add(v + 1) as usize;
                let deg = (*(map.add(base) as *const u32)) as usize;
                let body = base + 8 + deg * 4;
                let n64 = (end - body) / 8;
                let p = map.add(body) as *const u64;
                for k in 0..n64 {
                    *sink = sink.wrapping_add(p.add(k).read_unaligned());
                }
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Supervisor: spawn / stop (called by the gate main, cfg yp_burn only)
// ---------------------------------------------------------------------------

/// Spawn N burners (detached threads; handles returned so the gate can join
/// before the engine drops). Prints the loud ARMED banner (B14 lesson:
/// armed-ness is verified by the banner, never assumed).
pub fn spawn_burners(map: BurnMap, threads: usize, csv_base: &str, kill_path: &str) -> Vec<std::thread::JoinHandle<()>> {
    // Stale kill switch from a previous run would silently kill the burners
    // at arm time — remove it loudly.
    if std::path::Path::new(kill_path).exists() {
        eprintln!("[class] BURN: removing stale kill switch {kill_path}");
        let _ = std::fs::remove_file(kill_path);
    }
    ARMED.store(true, Relaxed);
    STOP.store(false, Relaxed);
    eprintln!("[class] BURN ARMED threads={threads} csv={csv_base}.<tid>.csv kill={kill_path} protocol={PROTOCOL}");
    let mut hs = Vec::with_capacity(threads);
    for tid in 0..threads {
        let m = BurnMap { n: map.n, kind: match &map.kind {
            BurnKind::Tcoloc { edges, edges_off, blocks, blocks_off, blk } =>
                BurnKind::Tcoloc { edges: *edges, edges_off: *edges_off,
                                   blocks: *blocks, blocks_off: *blocks_off, blk: *blk },
            BurnKind::Ypt3 { map, off } => BurnKind::Ypt3 { map: *map, off: *off },
        } };
        let csv = format!("{csv_base}.{tid}.csv");
        let kill = kill_path.to_string();
        let h = std::thread::Builder::new()
            .name(format!("yp-burn-{tid}"))
            .spawn(move || {
                // sphere_shadow.py production-first ordering: the catch_unwind
                // root guarantees a burner panic can never touch the walker.
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    burner_main(tid, &m, &csv, &kill);
                }));
                if r.is_err() {
                    eprintln!("[class] BURNER {tid} PANICKED — isolated, walker untouched (CircuitBreaker OPEN for this burner)");
                }
            })
            .expect("burner thread spawn");
        hs.push(h);
    }
    hs
}

/// Signal all burners to stop and return (does NOT join — the gate joins).
pub fn stop() {
    STOP.store(true, Relaxed);
    eprintln!("[class] BURN STOP signaled");
}

#[inline]
fn kill_tripped(kill_path: &str) -> bool {
    std::path::Path::new(kill_path).exists()
}

fn burner_main(tid: usize, map: &BurnMap, csv_path: &str, kill_path: &str) {
    use std::io::Write;
    // ---- pre-loop allocation (steady state must be allocation-free) ----
    let mut burned = vec![0u8; map.n]; // burner-private dedup bitmap (~1.4MB)
    let mut file = std::io::BufWriter::new(
        std::fs::File::create(csv_path).expect("burner CSV create"));
    let mut rowbuf = String::with_capacity(1 << 16);
    let t_start = std::time::Instant::now();
    let mut sink: u64 = 0;
    let mut cur: u32 = 0; // next ring seq to consume (slot = cur & (SLOTS-1))
    let mut n_burned: u64 = 0;
    let mode_self = std::env::var("YP_BURN_MODE").map(|v| v == "self").unwrap_or(false);
    let mut last_kill_check = std::time::Instant::now();

    writeln!(file, "event_seq,node,burned_at_ns").expect("burner csv hdr");

    'outer: loop {
        // Drain every slot ahead of the cursor (racy-tolerant: a wrapped or
        // torn view just means a missed speculative warm, never a wrong walk).
        let mut any = false;
        for _ in 0..SLOTS {
            let p = RING[(cur as usize) & (SLOTS - 1)].packed.load(Relaxed);
            if p == 0 {
                break; // empty slot (single producer => nothing newer yet)
            }
            let seq = p as u32;
            let ahead = (seq.wrapping_sub(cur) as i32) > 0;
            if !ahead && seq != cur {
                break; // stale/older view — nothing new
            }
            any = true;
            cur = seq.wrapping_add(1); // consume (jump forward if we fell behind)
            let node = (p >> 32) as u32 as usize;
            let event_seq = seq;
            let burned_at = t_start.elapsed().as_nanos() as u64;
            // Frontier mode (default): burn the tcoloc/ypt3 blocks of u's
            // as-yet-unburned neighbors — the walk's near-future pops.
            // Self mode: falsification control (the popped node's own block
            // was already demand-fetched by the walker; expected coverage ~0).
            let ntargets;
            let tslice: &[u32] = if mode_self {
                ntargets = node as u32;
                std::slice::from_ref(&ntargets)
            } else {
                unsafe { map.edges(node) }
            };
            for &v32 in tslice {
                let v = v32 as usize;
                if v >= map.n || burned[v] != 0 {
                    continue;
                }
                burned[v] = 1;
                unsafe { map.burn_node(v, &mut sink) };
                n_burned += 1;
                rowbuf.push_str(&format!("{event_seq},{v},{burned_at}\n"));
                if rowbuf.len() >= (1 << 16) - 64 {
                    file.write_all(rowbuf.as_bytes()).expect("burner csv write");
                    rowbuf.clear();
                }
            }
            if STOP.load(Relaxed) {
                break 'outer;
            }
        }
        if STOP.load(Relaxed) {
            break;
        }
        if !any {
            std::hint::spin_loop();
        }
        // KillSwitch: checked by the helper only, ~every 100ms (sphere
        // chassis semantics — the walker never sees it).
        if last_kill_check.elapsed().as_millis() >= 100 {
            last_kill_check = std::time::Instant::now();
            if kill_tripped(kill_path) {
                eprintln!("[class] BURNER {tid} KILLSWITCH TRIPPED ({kill_path}) — standing down");
                break;
            }
        }
    }

    if !rowbuf.is_empty() {
        file.write_all(rowbuf.as_bytes()).expect("burner csv write");
    }
    file.flush().expect("burner csv flush");
    // Black-box sink: observable side effect so no burn read is elided.
    eprintln!("[class] BURNER {tid} done: burned={n_burned} sink={sink:#x} rows={csv_path}");
}
