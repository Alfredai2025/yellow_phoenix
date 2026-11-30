//! A3 ADVERSARIAL FUZZ: 10,000 random queries + random reports through ONE
//! Ring. Deterministic xorshift64 (no external RNG deps). Asserts:
//!   - no panic, ever;
//!   - len() <= CAPACITY always;
//!   - every advised id came from a previously reported answer (the compass
//!     law: the ring only ever repeats what verification gave it).

use flowring::{Ring, CAPACITY};
use std::collections::HashSet;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f32_any(&mut self) -> f32 {
        // random bits -> f32 (may be NaN/Inf/denormal: the ring must cope)
        f32::from_bits((self.next() >> 16) as u32 | 0x1) // odd mantissa bit to avoid all-zero
    }
}

#[test]
fn adversarial_fuzz_10000() {
    let d = 32usize;
    let mut r = Ring::new(d);
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let mut reported_answers: HashSet<u32> = HashSet::new();

    for i in 0..10_000usize {
        // random query: usually right dim, sometimes wrong dim
        let q: Vec<f32> = match rng.next() % 8 {
            0 => (0..d + 1).map(|_| rng.f32_any()).collect(),
            1 => (0..d.saturating_sub(1)).map(|_| rng.f32_any()).collect(),
            _ => (0..d).map(|_| rng.f32_any()).collect(),
        };
        if let Some(id) = r.advise(&q) {
            assert!(
                reported_answers.contains(&id),
                "advised id {} at iter {} was never a reported answer",
                id,
                i
            );
        }
        assert!(r.len() <= CAPACITY, "cap exceeded at iter {}", i);
        // random report: 70% success with a random answer, 30% failure
        if rng.next() % 10 < 7 {
            let ans = (rng.next() & 0xFFFF_FFFF) as u32;
            r.report_success(&q, ans);
            reported_answers.insert(ans);
        } else {
            r.report_failure(&q);
        }
        assert!(r.len() <= CAPACITY, "cap exceeded after report at iter {}", i);
    }
}
