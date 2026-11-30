//! A2 LAW TESTS — seeded synthetic worlds, d = 32.
//! (The Law 3 moat test lives as a crate-internal unit test in lib.rs because
//! theta must be parameterizable there — the public API has no dial.)

use flowring::{Ring, CAPACITY};

fn pair_bytes_snapshot(r: &Ring) -> Vec<u8> {
    let tmp = std::env::temp_dir().join("flowring_law_tmp.bin");
    r.save(&tmp).expect("law temp save");
    let bytes = std::fs::read(&tmp).expect("law temp read");
    std::fs::remove_file(&tmp).ok();
    bytes
}

fn unit_query(d: usize, i: usize, salt: f32) -> Vec<f32> {
    // deterministic distinct unit-ish vectors: one-hot at (i % d) with a
    // per-index amplitude so distinct queries differ in stored bits
    let mut v = vec![0f32; d];
    v[i % d] = 1.0 + salt;
    v
}

#[test]
fn law2_failure_reports_change_nothing() {
    let d = 32;
    let mut r = Ring::new(d);
    for i in 0..5 {
        r.report_success(&unit_query(d, i, i as f32), 100 + i as u32);
    }
    let before = pair_bytes_snapshot(&r);
    // 500 failure reports: known keys, unknown keys, invalid inputs
    for i in 0..500 {
        r.report_failure(&unit_query(d, i % 5, (i % 5) as f32));
        r.report_failure(&unit_query(d, 7 + (i % 11), i as f32));
        if i % 50 == 0 {
            r.report_failure(&vec![0.0f32; d]); // zero vector
        }
    }
    let after = pair_bytes_snapshot(&r);
    assert_eq!(before, after, "Law 2 violated: failure reports changed memory");
    assert_eq!(r.len(), 5);
}

#[test]
fn cap_1000_lru_fifo_eviction() {
    // INTERPRETATION (disclosed in the RULING S report): the ruling's d=32
    // cap-test construction is geometrically impossible — 2000 vectors with
    // pairwise cosine < 0.5 cannot exist in 32 dims (any shared primary
    // direction gives cos ~ 1 regardless of the tail; pigeonhole forces
    // sharing). The cap test exercises MEMORY MECHANICS (LRU + FIFO
    // eviction), not recognition difficulty, so it uses d = 2048 with
    // mutually-orthogonal one-hot traffic: every report appends by
    // construction, deterministically, with no sampling.
    let d = 2048;
    let onehot = |j: usize| -> Vec<f32> {
        let mut v = vec![0f32; d];
        v[j] = 1.0;
        v
    };
    let mut r = Ring::new(d);
    for j in 0..2000usize {
        let q = onehot(j);
        assert!(r.advise(&q).is_none(), "one-hot collision at j={}", j);
        r.report_success(&q, j as u32);
    }
    assert_eq!(r.len(), CAPACITY, "cap violated");
    // snapshot and check the survivors are exactly queries 1000..1999 in order
    let bytes = pair_bytes_snapshot(&r);
    let dim = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let len = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
    assert_eq!(dim, 2048);
    assert_eq!(len, 1000);
    let pair_bytes = dim * 4 + 4;
    let body = &bytes[24..];
    for k in 0..1000usize {
        let j = 1000 + k; // expected survivor
        let base = k * pair_bytes;
        let key: Vec<f32> = (0..dim)
            .map(|c| f32::from_le_bytes(body[base + c * 4..base + c * 4 + 4].try_into().unwrap()))
            .collect();
        let want = onehot(j);
        assert_eq!(
            key.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            "FIFO eviction order broken at survivor {}",
            k
        );
        let ans = u32::from_le_bytes(body[base + dim * 4..base + dim * 4 + 4].try_into().unwrap());
        assert_eq!(ans, j as u32, "survivor answer mismatch at {}", k);
    }
}

#[test]
fn invalid_inputs_never_panic_and_never_advise() {
    let d = 32;
    let mut r = Ring::new(d);
    r.report_success(&unit_query(d, 0, 0.0), 5);
    // zero vector
    assert_eq!(r.advise(&vec![0.0f32; d]), None);
    r.report_success(&vec![0.0f32; d], 99);
    assert_eq!(r.len(), 1, "zero-vector report must be ignored");
    // NaN / Inf components (unit-level: JSON cannot carry them)
    let mut nan = unit_query(d, 1, 0.0);
    nan[3] = f32::NAN;
    assert_eq!(r.advise(&nan), None);
    r.report_success(&nan, 42);
    assert_eq!(r.len(), 1, "NaN report must be ignored");
    let mut inf = unit_query(d, 2, 0.0);
    inf[5] = f32::INFINITY;
    assert_eq!(r.advise(&inf), None);
    r.report_success(&inf, 43);
    assert_eq!(r.len(), 1, "Inf report must be ignored");
    let neg_inf = {
        let mut v = unit_query(d, 3, 0.0);
        v[1] = f32::NEG_INFINITY;
        v
    };
    assert_eq!(r.advise(&neg_inf), None);
    // wrong dimension
    assert_eq!(r.advise(&vec![1.0f32; d - 1]), None);
    assert_eq!(r.advise(&vec![1.0f32; d + 1]), None);
    r.report_success(&vec![1.0f32; d - 1], 77);
    assert_eq!(r.len(), 1, "wrong-dim report must be ignored");
    // empty memory
    let mut empty = Ring::new(d);
    assert_eq!(empty.advise(&unit_query(d, 0, 0.0)), None);
}

#[test]
fn persistence_round_trip_byte_identical() {
    let d = 32;
    let mut r = Ring::new(d);
    for i in 0..37 {
        r.report_success(&unit_query(d, i, i as f32 * 0.25), (i * 7) as u32);
    }
    // some hits to exercise LRU order in the snapshot
    for i in [36usize, 0, 36] {
        r.advise(&unit_query(d, i, i as f32 * 0.25));
    }
    let p1 = std::env::temp_dir().join("flowring_rt1.bin");
    let p2 = std::env::temp_dir().join("flowring_rt2.bin");
    r.save(&p1).expect("save1");
    let r2 = Ring::load(&p1).expect("load");
    r2.save(&p2).expect("save2");
    let a = std::fs::read(&p1).unwrap();
    let b = std::fs::read(&p2).unwrap();
    assert_eq!(a, b, "save->load->save must be byte-identical");
    // corrupt inputs must error, not panic
    let pbad = std::env::temp_dir().join("flowring_bad.bin");
    std::fs::write(&pbad, b"NOTASNAP").unwrap();
    assert!(Ring::load(&pbad).is_err());
    std::fs::write(&pbad, &a[..a.len() - 3]).unwrap();
    assert!(Ring::load(&pbad).is_err(), "truncated snapshot must error");
    std::fs::remove_file(&p1).ok();
    std::fs::remove_file(&p2).ok();
    std::fs::remove_file(&pbad).ok();
}
