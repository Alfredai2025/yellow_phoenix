//! A1 GOLDEN fixture acceptance — the binding arithmetic contract.
//! RULING S closing step: authoritative schema (adapted to THIS, never
//! reverse). The fixture is truth: on any mismatch this test fails with the
//! event index and expected-vs-got; the ring is never tuned to fit.
//!
//! md5 contract: keys = concatenated little-endian f32 bytes of every
//! component in LRU order (index 0 = oldest); answers = little-endian u32s
//! in the same order.

use flowring::{Ring, CAPACITY, THETA};
use serde::Deserialize;
use serde_json::Value;
use std::path::Path;

struct Fixture {
    d: usize,
    theta: f64,
    cap: usize,
    #[allow(dead_code)]
    md5_contract: String,
    #[allow(dead_code)]
    arithmetic_contract: Value,
    events: Vec<Event>,
    final_: Final,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Event {
    Drive(Drive),
    Check(Check),
}

#[derive(Deserialize)]
struct Drive {
    i: usize,
    q: Vec<f64>, // JSON floats; cast f64 -> f32 with `as f32` per contract
    expect_advice: Option<u32>,
    report: String, // "success" | "failure" | "invalid"
    answer: Option<u32>,
    #[allow(dead_code)]
    note: Option<String>,
}

#[derive(Deserialize)]
struct Check {
    checkpoint_after: usize,
    mem_len: usize,
    md5_keys: String,
    md5_ans: String,
}

#[derive(Deserialize)]
struct Final {
    mem_len: usize,
    md5_keys: String,
    md5_ans: String,
    keys_lru: Vec<Vec<f64>>,
    answers_lru: Vec<u32>,
}

// top-level "final" is a Rust keyword-adjacent field; rename via a manual impl
impl<'de> Deserialize<'de> for Fixture {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Raw {
            d: usize,
            theta: f64,
            cap: usize,
            md5_contract: String,
            arithmetic_contract: Value,
            events: Vec<Event>,
            #[serde(rename = "final")]
            final_: Final,
        }
        Raw::deserialize(d).map(|r| Fixture {
            d: r.d,
            theta: r.theta,
            cap: r.cap,
            md5_contract: r.md5_contract,
            arithmetic_contract: r.arithmetic_contract,
            events: r.events,
            final_: r.final_,
        })
    }
}

fn md5_keys_hex(r: &Ring) -> String {
    let (keys, _) = r.debug_dump_lru();
    let mut buf = Vec::with_capacity(keys.len() * keys.first().map_or(0, |k| k.len()) * 4);
    for k in &keys {
        for &c in k {
            buf.extend_from_slice(&c.to_le_bytes());
        }
    }
    format!("{:x}", md5::compute(&buf))
}

fn md5_ans_hex(r: &Ring) -> String {
    let (_, ans) = r.debug_dump_lru();
    let mut buf = Vec::with_capacity(ans.len() * 4);
    for a in &ans {
        buf.extend_from_slice(&a.to_le_bytes());
    }
    format!("{:x}", md5::compute(&buf))
}

#[test]
fn golden_fixture() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/flowring_golden_fixture.json");
    if !path.exists() {
        eprintln!(
            "=== GOLDEN FIXTURE ABSENT ({}): skipping A1 by design. ===",
            path.display()
        );
        return;
    }
    let raw = std::fs::read_to_string(&path).expect("fixture readable");
    let fx: Fixture = serde_json::from_str(&raw).expect("fixture parses (RULING S closing-step schema)");

    // the fixture is truth, but the constitution is consts: a mismatch here
    // means the wrong fixture or the wrong crate — fail loudly, never adapt.
    assert_eq!(fx.d, 32, "fixture d != 32");
    assert_eq!(fx.theta, THETA, "fixture theta != constitution THETA ({})", THETA);
    assert_eq!(fx.cap, CAPACITY, "fixture cap != constitution CAPACITY ({})", CAPACITY);

    let mut ring = Ring::new(fx.d);
    let mut drive_count = 0usize;

    for (pos, ev) in fx.events.iter().enumerate() {
        match ev {
            Event::Drive(d) => {
                let q: Vec<f32> = d.q.iter().map(|&x| x as f32).collect();
                assert_eq!(q.len(), fx.d, "event {}: query dim", d.i);
                let got = ring.advise(&q);
                assert_eq!(
                    got, d.expect_advice,
                    "ADVICE MISMATCH at event index {} (fixture i={})",
                    pos, d.i
                );
                match d.report.as_str() {
                    "success" => {
                        let ans = d.answer.expect("success event must carry answer");
                        ring.report_success(&q, ans);
                    }
                    "failure" => ring.report_failure(&q),
                    "invalid" => { /* call NOTHING */ }
                    other => panic!("event {}: unknown report kind '{}'", d.i, other),
                }
                drive_count += 1;
            }
            Event::Check(c) => {
                assert_eq!(
                    ring.len(), c.mem_len,
                    "CHECKPOINT mismatch (after {} drives, checkpoint_after={}): mem_len",
                    drive_count, c.checkpoint_after
                );
                if drive_count != c.checkpoint_after {
                    eprintln!(
                        "=== SCHEMA NOTE: checkpoint says after {} but {} drives processed ===",
                        c.checkpoint_after, drive_count
                    );
                }
                let mk = md5_keys_hex(&ring);
                assert_eq!(
                    mk, c.md5_keys,
                    "CHECKPOINT md5_keys mismatch (after {} drives)", drive_count
                );
                let ma = md5_ans_hex(&ring);
                assert_eq!(
                    ma, c.md5_ans,
                    "CHECKPOINT md5_ans mismatch (after {} drives)", drive_count
                );
            }
        }
    }

    let fin = &fx.final_;
    assert_eq!(ring.len(), fin.mem_len, "final mem_len");
    let mk = md5_keys_hex(&ring);
    assert_eq!(mk, fin.md5_keys, "final md5_keys");
    let ma = md5_ans_hex(&ring);
    assert_eq!(ma, fin.md5_ans, "final md5_ans");

    // FULL bit-exact equality of keys_lru / answers_lru
    let (keys, ans) = ring.debug_dump_lru();
    assert_eq!(keys.len(), fin.keys_lru.len(), "final keys_lru length");
    assert_eq!(ans.len(), fin.answers_lru.len(), "final answers_lru length");
    for (p, k) in keys.iter().enumerate() {
        let want: Vec<f32> = fin.keys_lru[p].iter().map(|&x| x as f32).collect();
        assert_eq!(
            k.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            "final keys_lru[{}] bit-exact", p
        );
    }
    for (p, a) in ans.iter().enumerate() {
        assert_eq!(*a, fin.answers_lru[p], "final answers_lru[{}]", p);
    }
    eprintln!(
        "=== GOLDEN FIXTURE PASSED: {} events ({} drives, {} checks), final mem_len={} md5_keys={}... md5_ans={}... ===",
        fx.events.len(),
        drive_count,
        fx.events.len() - drive_count,
        ring.len(),
        &mk[..16],
        &ma[..16]
    );
}
