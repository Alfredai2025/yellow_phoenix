// SPDX-License-Identifier: AGPL-3.0-or-later
// u2_bench.rs — P24: 2-bit popcount-plane filter on the fusion.
// Route pool -> rank by 2-plane bit-match (approximate; exact verify orders)
// -> counting-sort select top-K -> exact L2 verify.
// Runtime dispatch: NEON (aarch64) / scalar fallback / AVX-512BW popcount
// path written but UNMEASURED until Xeon-class silicon runs it.
// Usage: fused2b_bench <pack> <payload.f32> [nq] [keep]
// Registry: P24_UNIFORM2B_20261012.md (seal 10b11fe1996e798d).

use std::time::Instant;

/// bit-match score over two 16-byte planes: returns MISMATCH count (0..=256).
/// aarch64: NEON CNT. x86_64: AVX-512BW nibble-LUT popcount when detected
/// (written 2026-10-12, UNMEASURED until Xeon-class silicon runs it),
/// else scalar u64 popcount.
#[inline]
fn plane_score(p0: &[u8], p1: &[u8], q0: &[u8; 16], q1: &[u8; 16]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let a0 = veorq_u8(vld1q_u8(p0.as_ptr()), vld1q_u8(q0.as_ptr()));
        let a1 = veorq_u8(vld1q_u8(p1.as_ptr()), vld1q_u8(q1.as_ptr()));
        // add popcount inputs first (cnt <= 8 each, sum <= 16 fits u8):
        // one CNT + one widening pairwise-add + one final horizontal sum.
        let c = vaddq_u8(vcntq_u8(a0), vcntq_u8(a1));
        vaddvq_u16(vpaddlq_u8(c)) as u32
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512bw") {
            unsafe { plane_score_avx512(p0, p1, q0, q1) }
        } else {
            scalar_plane_score(p0, p1, q0, q1)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar_plane_score(p0, p1, q0, q1)
    }
}

#[inline]
fn scalar_plane_score(p0: &[u8], p1: &[u8], q0: &[u8; 16], q1: &[u8; 16]) -> u32 {
    let mut s = 0u32;
    for i in 0..16 {
        s += (p0[i] ^ q0[i]).count_ones() + (p1[i] ^ q1[i]).count_ones();
    }
    s
}

/// AVX-512BW popcount over two 16-byte planes (nibble LUT; VPOPCNTDQ is
/// Ice Lake+ so Cascade Lake needs the vpshufb classic). UNMEASURED.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
unsafe fn plane_score_avx512(p0: &[u8], p1: &[u8], q0: &[u8; 16], q1: &[u8; 16]) -> u32 {
    use std::arch::x86_64::*;
    let lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    ));
    let lo = _mm512_set1_epi8(0x0f);
    let mut sum = _mm512_setzero_si512();
    for (p, q) in [(p0, q0 as &[u8]), (p1, q1 as &[u8])] {
        let vp = _mm512_castsi128_si512(_mm_loadu_si128(p.as_ptr() as *const __m128i));
        let vq = _mm512_castsi128_si512(_mm_loadu_si128(q.as_ptr() as *const __m128i));
        let x = _mm512_castsi512_si128(_mm512_xor_si512(vp, vq));
        let pc = _mm512_add_epi8(
            _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_castsi128_si512(x), lo)),
            _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_castsi128_si512(_mm_srli_epi16(x, 4)), lo)),
        );
        // sum 64 u8 lanes of the 128-bit region via _mm_sad_epu8
        let sad = _mm_sad_epu8(_mm512_castsi512_si128(pc), _mm_setzero_si128());
        let mut t = [0i64; 2];
        _mm_storeu_si128(t.as_mut_ptr() as *mut __m128i, sad);
        sum = _mm512_add_epi64(sum, _mm512_castsi128_si512(_mm_set_epi64x(t[1], t[0])));
    }
    let mut out = [0u64; 8];
    _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, sum);
    out.iter().sum::<u64>() as u32
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: u2_bench <pack> <payload.f32> <u2.bin> <meta.json> [nq] [keep]");
        std::process::exit(2);
    }
    let nq: usize = a.get(5).map(|s| s.parse().unwrap_or(1000)).unwrap_or(1000);
    let keep: usize = a.get(6).map(|s| s.parse().unwrap_or(3000)).unwrap_or(3000);
    let pack = pams::crown::CrownPack::load(&a[1]).expect("pack load");
    let payload: Vec<f32> = std::fs::read(&a[2]).expect("payload").chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let d = pack.d;
    assert_eq!(payload.len(), pack.n * d);
    #[cfg(target_arch = "x86_64")]
    let avx = if std::arch::is_x86_feature_detected!("avx512bw") { "ACTIVE" } else { "not on this silicon" };
    #[cfg(not(target_arch = "x86_64"))]
    let avx = "n/a (non-x86 build)";
    println!("[P24] pack n={} d={} keep={} (avx512 path: {})", pack.n, d, keep, avx);

    // ---- uniform planes from file (32B/doc interleaved: plane0|plane1) ----
    let ub = std::fs::read(&a[3]).expect("u2 planes");
    assert_eq!(ub.len(), pack.n * 32);
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&a[4]).expect("meta")).unwrap();
    let mn: Vec<f32> = meta["min"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
    let st: Vec<f32> = meta["step"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
    println!("[P24] uniform planes {}MB", ub.len() / 1_000_000);

    // guard: unfiltered fusion
    {
        let mut hits = 0u64;
        for j in 0..50 {
            let q = pack.query_vec(j).to_vec();
            let (top, _) = pack.query_top10_verify(&q, 16, 100_000, &payload, 0);
            let g = pack.gt_vec(j);
            hits += top.iter().filter(|&&id| g.contains(&(id as i32))).count() as u64;
        }
        let rec = hits as f64 / 50.0 / 10.0;
        assert!(rec > 0.97, "GUARD: unfiltered fusion drifted ({rec:.4})");
        println!("[P24] guard PASS: unfiltered fusion {:.4} (nq=50)", rec);
    }

    let run = |j: usize, m: usize, w: usize| -> (usize, usize, [u32; 10]) {
        let q = pack.query_vec(j).to_vec();
        // encode query by the uniform rule: code = clamp(round((q-min)/step),0..3)
        let mut q0 = [0u8; 16];
        let mut q1 = [0u8; 16];
        for dim in 0..d {
            let c = (((q[dim] - mn[dim]) / st[dim]) + 0.5).max(0.0).min(3.0) as u8;
            let bit = 1u8 << (7 - (dim % 8));
            if c & 1 != 0 { q0[dim / 8] |= bit; }
            if c & 2 != 0 { q1[dim / 8] |= bit; }
        }
        let pool = pack.route_pool_pub(&q, m, w);
        // counting-sort select: mismatch scores 0..=256, keep fewest.
        let mut bins = [0u32; 257];
        let mut scores = vec![0u16; pool.len()];
        for (s, &id) in scores.iter_mut().zip(pool.iter()) {
            let base = id as usize * 32;
            let sc = plane_score(&ub[base..base + 16], &ub[base + 16..base + 32], &q0, &q1);
            *s = sc as u16;
            bins[sc as usize] += 1;
        }
        let take = keep.min(pool.len());
        // find thresh: smallest score value where cumulative count reaches take
        let mut below_n = 0u32;
        let mut thresh = 0usize;
        {
            let mut cum = 0u32;
            for (v, &c) in bins.iter().enumerate() {
                cum += c;
                thresh = v;
                below_n = cum - c; // docs strictly below thresh
                if cum as usize >= take { break; }
            }
        }
        let need_at = take.saturating_sub(below_n as usize);
        let mut cand: Vec<u32> = Vec::with_capacity(take + 256);
        let mut filled = 0usize;
        for (&s, &id) in scores.iter().zip(pool.iter()) {
            let sv = s as usize;
            if sv < thresh {
                cand.push(id);
            } else if sv == thresh && filled < need_at {
                cand.push(id);
                filled += 1;
            }
        }
        cand.truncate(take);
        // exact verify
        let mut top_s = [f32::MAX; 10];
        let mut top_i = [u32::MAX; 10];
        for &id in &cand {
            let base = id as usize * d;
            let dist = pams::crown::l2_exact_pub(&q, &payload[base..base + d]);
            if dist < top_s[9] {
                let mut k = 9;
                while k > 0 && dist < top_s[k - 1] {
                    top_s[k] = top_s[k - 1];
                    top_i[k] = top_i[k - 1];
                    k -= 1;
                }
                top_s[k] = dist;
                top_i[k] = id;
            }
        }
        (pool.len(), cand.len(), top_i)
    };

    for &(m, w) in &[(16usize, 100_000usize), (8, 30_000)] {
        let t0 = Instant::now();
        let mut hits = 0u64;
        let mut plen = 0usize;
        let mut kept = 0usize;
        for j in 0..nq {
            let (p, k, top) = run(j, m, w);
            plen += p;
            kept += k;
            let g = pack.gt_vec(j);
            hits += top.iter().filter(|&&id| g.contains(&(id as i32))).count() as u64;
        }
        let wall = t0.elapsed().as_secs_f64();
        println!("[P24] M={:>2} W={:>6} keep={:>5}: recall@10={:.4}  pool_avg={} keep_avg={}  {:.2}ms/q  ~{:.0} QPS (1 thread)",
                 m, w, keep, hits as f64 / nq as f64 / 10.0, plen / nq, kept / nq,
                 wall / nq as f64 * 1e3, nq as f64 / wall);
    }
    println!("[P24] DONE");
}
