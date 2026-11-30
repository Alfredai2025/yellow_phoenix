// rq2_fidelity.rs — one-off: kernel-vs-scalar dot fidelity on REAL pack data
// (codes, levels, P, queries) for query 0-3. Root-cause tool for the
// YP_TCOLOC recall gap 2026-10-16. NOT a benchmark.
// SIZE-DIAL (b27, 2026-10-20): parameterized by code row bytes —
//   rq2_fidelity [row_bytes] [codes.u8] [levels.f32]
// default 96B / rabitq2_codes_m1.u8 / rabitq2_levels.f32; row_bytes=64 runs
// the dial width through rq2_batch32_disp (NEON G=64 aarch64 / scalar x86)
// against the same nibble-decode scalar reference, on the real 64B codes.
use pams::rabitq::{build_rq_prep, rq2_batch32, rq2_batch32_disp, RQ_DIM};

fn read_f32(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).expect(path);
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let row_b: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(96);
    assert!(row_b == 96 || row_b == 64, "row_bytes must be 96 or 64");
    let d = "/Users/mac/yp_ann/data/step4";
    let codes_path = a.get(2).cloned()
        .unwrap_or_else(|| format!("{d}/rabitq2_codes_m1.u8"));
    let levels_path = a.get(3).cloned()
        .unwrap_or_else(|| format!("{d}/rabitq2_levels.f32"));
    eprintln!("[rq2_fidelity] row_bytes={row_b} codes={codes_path} levels={levels_path}");
    let levels = read_f32(&levels_path);
    eprintln!("levels = {:?}", levels);
    let p = read_f32(&format!("{d}/rabitq_P_m1.f32"));
    let qbytes = std::fs::read("/Users/mac/yp_ann/data/vibe/yahoo-minilm_gt100.queries.f32").unwrap();
    for qi in 0..3usize {
        let q: Vec<f32> = qbytes[qi * RQ_DIM * 4..(qi + 1) * RQ_DIM * 4]
            .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let nr_q: f32 = q.iter().map(|v| v * v).sum::<f32>().sqrt();
        let inv = 1.0 / nr_q;
        // qp = P @ q_unit
        let mut qp = vec![0f32; RQ_DIM];
        for i in 0..RQ_DIM {
            let mut s = 0f32;
            for t in 0..RQ_DIM { s += p[i * RQ_DIM + t] * q[t]; }
            qp[i] = s * inv;
        }
        let prep = build_rq_prep(&qp, &levels, row_b);
        eprintln!("q{qi}: nr_q={nr_q:.4} sum_mn={:.6} qp_absmax={:.4}",
            prep.sum_mn, qp.iter().map(|v| v.abs()).fold(0f32, f32::max));
        // codes: reuse rows 0..4096 as fake blocks (row-major == block only if
        // transposed; here we build proper blocks from row-major rows)
        let codes = std::fs::read(&codes_path).unwrap();
        let n_rows = 4096;
        let mut max_abs_err = 0f64;
        let (mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for blk in 0..n_rows / 32 {
            let mut block = [0u8; 96 * 32];
            for r in 0..32 {
                for g in 0..row_b {
                    block[g * 32 + r] = codes[(blk * 32 + r) * row_b + g];
                }
            }
            let mut out = [0f32; 32];
            if row_b == 96 {
                let b96: &[u8; 96 * 32] = block[..].try_into().unwrap();
                unsafe { rq2_batch32(&prep.tables, &prep.scales, prep.sum_mn, b96, &mut out) };
            } else {
                unsafe { rq2_batch32_disp(row_b, &prep.tables[..row_b * 64],
                    &prep.scales[..row_b], prep.sum_mn, &block[..row_b * 32], &mut out) };
            }
            for r in 0..32 {
                let i = blk * 32 + r;
                let row = &codes[i * row_b..i * row_b + row_b];
                let mut dot = 0f32;
                for bi in 0..row_b {
                    let b = row[bi];
                    dot += levels[((b >> 6) & 3) as usize] * qp[bi * 4];
                    dot += levels[((b >> 4) & 3) as usize] * qp[bi * 4 + 1];
                    dot += levels[((b >> 2) & 3) as usize] * qp[bi * 4 + 2];
                    dot += levels[(b & 3) as usize] * qp[bi * 4 + 3];
                }
                let k = out[r] as f64;
                let s = dot as f64;
                max_abs_err = max_abs_err.max((s - k).abs());
                sx += s; sy += k; sxx += s * s; syy += k * k; sxy += s * k;
            }
        }
        let nn = n_rows as f64;
        let cov = sxy - sx * sy / nn;
        let r = cov / ((sxx - sx * sx / nn) * (syy - sy * sy / nn)).sqrt();
        eprintln!("q{qi}: fidelity over {n_rows} rows: pearson r = {r:.7}, max_abs_err = {max_abs_err:.6}, dot_std = {:.6}",
            (sxx / nn - (sx / nn).powi(2)).sqrt());
    }
}
