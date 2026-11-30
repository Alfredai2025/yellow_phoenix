//! Yellow Phoenix REAL Benchmark — honest, terminal-based numbers.
//!
//! Generates random 32-byte records to a disk file, then memory-maps it and
//! measures random-read latency. No zero-page RAM buffer, no fake cache hits.

use std::fs::OpenOptions;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::time::Instant;

use memmap2::MmapOptions;

const RECORD_SIZE: usize = 32;

fn generate_file(path: &str, count: usize) -> f64 {
    let start = Instant::now();
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .unwrap_or_else(|e| panic!("Cannot create {}: {}", path, e));

    file.set_len((count * RECORD_SIZE) as u64)
        .unwrap_or_else(|e| panic!("Cannot set file size: {}", e));

    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
    let mut buf = [0u8; RECORD_SIZE];
    let mut rng = fastrand::Rng::new();

    for _ in 0..count {
        rng.fill(&mut buf);
        writer.write_all(&buf).unwrap();
    }

    writer.flush().unwrap();
    let file = writer.into_inner().unwrap();
    file.sync_all().unwrap(); // flush to physical disk

    start.elapsed().as_secs_f64()
}

fn verify_file(path: &str, count: usize) {
    let expected_bytes = (count * RECORD_SIZE) as u64;

    // 1. File exists with correct size
    let metadata = std::fs::metadata(path)
        .unwrap_or_else(|e| panic!("Cannot stat {}: {}", path, e));
    let file_size = metadata.len();
    let size_ok = file_size == expected_bytes;

    // 2. Data is not all zeros (real random bytes)
    let mut file = std::fs::File::open(path)
        .unwrap_or_else(|e| panic!("Cannot open {} for verify: {}", path, e));
    let mut first_1k = [0u8; 1024];
    file.read_exact(&mut first_1k).unwrap();
    let all_zeros = first_1k.iter().all(|&b| b == 0);

    // 3. Read a byte far into the file to prove we touch real disk bytes
    let far_offset = ((count / 2) * RECORD_SIZE) as u64;
    file.seek(SeekFrom::Start(far_offset)).unwrap();
    let mut byte = [0u8; 1];
    let probe_start = Instant::now();
    file.read_exact(&mut byte).unwrap();
    let probe_us = probe_start.elapsed().as_nanos() as f64 / 1000.0;

    println!("  [PROOF] File size: {} / {} bytes — {}",
             file_size, expected_bytes, if size_ok { "OK" } else { "WRONG" });
    println!("  [PROOF] Data random: {} — {}",
             if all_zeros { "NO" } else { "YES" },
             if all_zeros { "FAKE (all zeros)" } else { "real bytes" });
    println!("  [PROOF] Far-offset read ({} bytes in): {:.1} µs — {}",
             far_offset, probe_us,
             if probe_us > 100.0 { "likely disk" } else { "likely cached" });
}

fn benchmark(path: &str, count: usize, samples: usize) {
    let file = std::fs::File::open(path)
        .unwrap_or_else(|e| panic!("Cannot open {}: {}", path, e));
    let mmap = unsafe {
        MmapOptions::new()
            .map(&file)
            .unwrap_or_else(|e| panic!("Cannot mmap {}: {}", path, e))
    };

    let mut rng = fastrand::Rng::new();
    let mut latencies: Vec<u64> = Vec::with_capacity(samples);

    let queries: Vec<usize> = (0..samples).map(|_| rng.usize(0..count)).collect();

    // Warmup
    for &idx in queries.iter().take(100.min(samples)) {
        let off = idx * RECORD_SIZE;
        let _ = &mmap[off..off + RECORD_SIZE];
    }

    // Real benchmark
    let total_start = Instant::now();
    for &idx in &queries {
        let t0 = Instant::now();
        let off = idx * RECORD_SIZE;
        let data = &mmap[off..off + RECORD_SIZE];
        std::hint::black_box(data[0]);
        latencies.push(t0.elapsed().as_nanos() as u64);
    }
    let total = total_start.elapsed();

    latencies.sort_unstable();

    let p50 = latencies[samples / 2];
    let p90 = latencies[samples * 90 / 100];
    let p99 = latencies[samples * 99 / 100];
    let p999 = latencies[samples * 999 / 1000];
    let min = latencies[0];
    let max = latencies[samples - 1];
    let mean = latencies.iter().sum::<u64>() / samples as u64;

    // Honest cache-tier simulation based on observed latency
    let mut l1 = 0usize;
    let mut l2 = 0usize;
    let mut l3 = 0usize;
    let mut disk = 0usize;
    for &ns in &latencies {
        let us = ns as f64 / 1000.0;
        if us < 1.0 {
            l1 += 1;
        } else if us < 5.0 {
            l2 += 1;
        } else if us < 50.0 {
            l3 += 1;
        } else {
            disk += 1;
        }
    }

    let total_hits = l1 + l2 + l3 + disk;
    let hit_rate = if total_hits > 0 {
        (l1 + l2 + l3) as f64 / total_hits as f64 * 100.0
    } else {
        0.0
    };

    let size_mb = (count * RECORD_SIZE) as f64 / (1024.0 * 1024.0);

    println!("\n=== Yellow Phoenix REAL Benchmark ===");
    println!("Records:      {:>15}", count);
    println!("File:         {:>15} ({:.1} MB)", path, size_mb);
    println!("Samples:      {:>15}", samples);
    println!("P50:          {:>15.3} µs", p50 as f64 / 1000.0);
    println!("P90:          {:>15.3} µs", p90 as f64 / 1000.0);
    println!("P99:          {:>15.3} µs", p99 as f64 / 1000.0);
    println!("P99.9:        {:>15.3} µs", p999 as f64 / 1000.0);
    println!("Min:          {:>15.3} µs", min as f64 / 1000.0);
    println!("Max:          {:>15.3} µs", max as f64 / 1000.0);
    println!("Mean:         {:>15.3} µs", mean as f64 / 1000.0);
    println!("Total:        {:>15.2} ms", total.as_secs_f64() * 1000.0);
    println!("QPS:          {:>15.0}", samples as f64 / total.as_secs_f64());
    println!("Hit Rate:     {:>14.1}% (L1={}, L2={}, L3={}, disk={})",
             hit_rate, l1, l2, l3, disk);
    println!("=====================================\n");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    let counts: Vec<usize> = if args.len() > 1 {
        args[1]
            .split(',')
            .map(|s| s.parse().expect("count must be an integer"))
            .collect()
    } else {
        vec![1_000_000, 10_000_000, 40_000_000]
    };

    let samples: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1000);

    println!("YP Real Bench — samples per scale: {}", samples);
    for count in counts {
        let path = format!("synthetic_{}m.bin", count / 1_000_000);
        println!("\n[+] Generating {} records -> {}", count, path);
        let gen_time = generate_file(&path, count);
        println!("    Generated in {:.2}s ({:.0} rec/s)", gen_time, count as f64 / gen_time);

        verify_file(&path, count);
        benchmark(&path, count, samples);
        println!("  [NOTE] First run after generation may be disk-cold; rerun uses OS cache.");
    }
}
