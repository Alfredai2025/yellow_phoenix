// P40 spike: convert an existing v2 or v3 graph to v5 (adds the quantized
// per-edge dist(u,v) byte section + scale trailer). The input original is
// NEVER modified; output is a new file.
//   ypc_v5_convert <in_v2_or_v3> <out_v5>
//
// Streaming byte-level transform — NO deserialize/re-serialize of the arena:
// header + arena + nodes are copied through one large buffer; only the edge
// data is materialized in memory (needed to build the CSR offsets for v2
// input and to compute the quantization scale). Runs in ~1 min.

use std::io::{BufReader, BufWriter, Read, Write};

fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn copy_n(r: &mut impl Read, w: &mut impl Write, mut n: u64, buf: &mut [u8]) -> std::io::Result<()> {
    while n > 0 {
        let chunk = n.min(buf.len() as u64) as usize;
        r.read_exact(&mut buf[..chunk])?;
        w.write_all(&buf[..chunk])?;
        n -= chunk as u64;
    }
    Ok(())
}

fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    assert_eq!(a.len(), 3, "usage: ypc_v5_convert <in_v2_or_v3> <out_v5>");
    let t0 = std::time::Instant::now();
    let mut r = BufReader::with_capacity(8 << 20, std::fs::File::open(&a[1])?);
    let mut w = BufWriter::with_capacity(8 << 20, std::fs::File::create(&a[2])?);
    let mut buf = vec![0u8; 8 << 20];

    // header: magic(4) ver(1) dim m efc efs nlayers ep n  (8 x u64)
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    assert_eq!(&magic, b"YPFL", "bad magic");
    let mut ver = [0u8; 1];
    r.read_exact(&mut ver)?;
    assert!(ver[0] == 2 || ver[0] == 3, "input must be v2 or v3 (got version {})", ver[0]);
    let dim = read_u64(&mut r)?;
    let m = read_u64(&mut r)?;
    let efc = read_u64(&mut r)?;
    let efs = read_u64(&mut r)?;
    let nlayers = read_u64(&mut r)?;
    let ep = read_u64(&mut r)?;
    let n = read_u64(&mut r)?;

    w.write_all(b"YPFL")?;
    w.write_all(&[5u8])?; // v5
    for v in [dim, m, efc, efs, nlayers, ep, n] {
        w.write_all(&v.to_le_bytes())?;
    }

    // arena: len u64 + len*4 bytes — pure stream copy
    let arena_len = read_u64(&mut r)?;
    w.write_all(&arena_len.to_le_bytes())?;
    copy_n(&mut r, &mut w, arena_len * 4, &mut buf)?;
    println!("[V5] arena {arena_len} f32 copied [{:.1}s]", t0.elapsed().as_secs_f64());

    // Per-layer CSR materialized in memory: flat (to u32, dist f32) pairs +
    // (n+1) offsets. For v2 input we build it from the node-major lists; for
    // v3 input it is already the on-disk form.
    let mut layers: Vec<(Vec<u8>, Vec<u32>)> = (0..nlayers)
        .map(|_| (Vec::new(), Vec::with_capacity(n as usize + 1)))
        .collect();
    let mut max_dist = 0.0f32;
    let mut total_edges = 0u64;
    let mut note_dist = |d: f32, max: &mut f32| { if d > *max { *max = d; } };

    if ver[0] == 2 {
        for l in layers.iter_mut() { l.1.push(0); }
        for _ in 0..n {
            // node: id u64 + off u64 — copy straight through
            copy_n(&mut r, &mut w, 16, &mut buf)?;
            for l in layers.iter_mut() {
                let count = read_u32(&mut r)?;
                let mut ebytes = vec![0u8; count as usize * 8];
                r.read_exact(&mut ebytes)?;
                for ch in ebytes.chunks_exact(8) {
                    note_dist(f32::from_le_bytes(ch[4..8].try_into().unwrap()), &mut max_dist);
                }
                total_edges += count as u64;
                l.0.extend_from_slice(&ebytes);
                l.1.push(l.0.len() as u32 / 8);
            }
        }
    } else {
        // v3: nodes first, then per-layer CSR blocks — copy nodes, buffer edges
        copy_n(&mut r, &mut w, n * 16, &mut buf)?;
        for l in layers.iter_mut() {
            let edges_len = read_u64(&mut r)?;
            let mut ebytes = vec![0u8; edges_len as usize * 8];
            r.read_exact(&mut ebytes)?;
            for ch in ebytes.chunks_exact(8) {
                note_dist(f32::from_le_bytes(ch[4..8].try_into().unwrap()), &mut max_dist);
            }
            total_edges += edges_len;
            l.0 = ebytes;
            let mut offs = Vec::with_capacity(n as usize + 1);
            for _ in 0..=n { offs.push(read_u32(&mut r)?); }
            l.1 = offs;
        }
    }
    println!("[V5] edges={total_edges} max_dist={max_dist:.6} [{:.1}s]", t0.elapsed().as_secs_f64());

    let scale = if max_dist > 0.0 { max_dist / 255.0 } else { 1.0 };

    // per layer: edges_len u64 + edge bytes + offsets (all layers first...)
    for (ebytes, offs) in &layers {
        let edges_len = (ebytes.len() / 8) as u64;
        w.write_all(&edges_len.to_le_bytes())?;
        w.write_all(ebytes)?;
        for off in offs { w.write_all(&off.to_le_bytes())?; }
    }
    // (...then all per-layer u8 sections, then the scale — matches the v5
    // loader in float_hnsw.rs, which reads every CSR layer before the trailer)
    for (ebytes, _) in &layers {
        let mut q = Vec::with_capacity(ebytes.len() / 8);
        for ch in ebytes.chunks_exact(8) {
            let d = f32::from_le_bytes(ch[4..8].try_into().unwrap());
            q.push(((d / scale).round()).clamp(0.0, 255.0) as u8);
        }
        w.write_all(&(q.len() as u64).to_le_bytes())?;
        w.write_all(&q)?;
    }
    w.write_all(&scale.to_le_bytes())?;
    w.flush()?;
    println!("[V5] scale={scale:.8}");
    println!("[V5] converted {} -> {} [{:.1}s]", a[1], a[2], t0.elapsed().as_secs_f64());
    Ok(())
}
