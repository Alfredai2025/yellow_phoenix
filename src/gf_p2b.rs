//! GF_P2B (2026-10-24): P2 PHASE-2 — the 1-bit SCORING path in the walk.
//! Protocol gf-p2b-v1; pre-reg ledger 2026-10-24 ~19:4x. Phase 1 delivered the
//! colocation SUBSTRATE (bit-identical, walk parity, SUBSTRATE-ONLY) and the
//! packed 1-bit kernel (fidelity pearson 0.74354 vs the 2-bit estimator, R^2
//! = 0.553, analytic sign ceiling 0.880). This phase wires that kernel in as
//! the WALK ESTIMATOR (env YP_P2_1BIT=1, DEFAULT OFF = zero new behavior) and
//! gates the RECALL COST — the only remaining bytes lever (footprint/bandwidth
//! class per the P1 fetch-dominated law; latency-hiding and colocation both
//! measured dead in phase 1 / the fetch-lever arms).
//!
//! SEMANTICS: when armed, EVERY estimator dot on the walk path is the 1-bit
//! sign dot (gf_p2::gf_p2_bit1_dot8 batch arm + gf_p2b_key_1bit for the
//! single-node key() sites) — ONE estimator in the walk, the SAME sv/rv/norm
//! machinery and rank formula (rank = nr2 - k_inv*nr_q*dot, k_inv = 2*nr/sv)
//! unchanged; only the dot changes (2-bit dequant levels -> the sign MSB of
//! each 2-bit symbol, in-kernel). NOT bit-identical by design — the gate is
//! the recall cost at matched ef (WIN/PARTIAL/KILL per the pre-reg).
//!
//! GUARDS: 2-bit mode only (m==1, 4 levels); YP_GF_SCREEN + YP_P2_1BIT is a
//! HARD FAIL (the P3 screen bands are 2-bit-calibrated — unsound for 1-bit
//! dots); the gate's YP_BAND=1 certificate stays 2-bit-calibrated too — band
//! mode under 1-bit is reported as UNSOUND-CERT, and the clean estimator cost
//! is measured at YP_BAND=0 (see the pre-reg).

use std::sync::OnceLock;

/// YP_P2_1BIT=1 arms the 1-bit walk estimator. DEFAULT OFF = the walk is
/// bit-identical to the pre-gf_p2b code (the flag reader is the only new
/// static on the OFF path).
pub fn gf_p2_1bit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("YP_P2_1BIT").map(|v| v == "1").unwrap_or(false))
}

/// The single-node 1-bit sign dot for key(): the sign MSB of each 2-bit
/// symbol of the doc's 32B payload row, estimator contract identical to the
/// batch kernel: (2*set_sum - sum_qp)/sqrt(D). `row` is the doc's 32B 2-bit
/// payload (from the packed self.codes — payload bytes are tripwire-identical
/// across packed/flat/coloc layouts, phase-1 verified).
pub fn gf_p2b_key_1bit(row: &[u8], qp: &[f32], sum_qp: f32, d: usize) -> f32 {
    let mut set_sum = 0f32;
    for g in 0..32 {
        let byte = row[g];
        for jj in 0..4usize {
            if (byte >> (7 - 2 * jj)) & 1 == 1 {
                set_sum += qp[g * 4 + jj];
            }
        }
    }
    (2.0 * set_sum - sum_qp) * (d as f32).sqrt().recip()
}
