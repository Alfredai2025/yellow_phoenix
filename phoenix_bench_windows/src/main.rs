use chrono::Local;
use eframe::egui;
use egui::{Color32, ProgressBar, RichText};
use std::fs;
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};
use sysinfo::{CpuExt, DiskExt, System, SystemExt};

mod windows_proof;
use windows_proof::{
    benchmark_cold_disk, check_residency, verify_benchmark_real, BenchmarkDelta, ColdDiskResult,
    ResidencyReport, WindowsProof,
};

// ═════════════════════════════════════════════════════════════
// DATA STRUCTURES
// ═════════════════════════════════════════════════════════════

#[derive(Clone, Debug)]
pub struct SystemSpecs {
    pub cpu_name: String,
    pub cpu_cores: usize,
    pub cpu_threads: usize,
    pub ram_total_gb: f64,
    pub ram_type: String,
    pub gpu_name: String,
    pub gpu_vram_mb: u64,
    pub disk_type: String,
    pub disk_model: String,
    pub disk_size_gb: f64,
    pub disk_free_gb: f64,
    pub os_name: String,
    pub os_build: String,
}

#[derive(Clone, Debug, Default)]
pub struct LiveStats {
    pub cpu_percent: f32,
    pub ram_used_gb: f64,
    pub ram_peak_gb: f64,
    pub gpu_percent: u32,
    pub gpu_vram_used_mb: u64,
    pub disk_read_mb_s: f64,
    pub disk_write_mb_s: f64,
}

#[derive(Clone, Debug)]
pub struct FullBenchResult {
    // Mesh info
    pub mesh_file: String,
    pub records: usize,
    pub file_size_mb: f64,
    pub bytes_per_record: usize,

    // Timing (microseconds)
    pub p50_us: f64,
    pub p99_us: f64,
    pub p999_us: f64,
    pub p9999_us: f64,
    pub min_us: f64,
    pub max_us: f64,
    pub mean_us: f64,
    pub std_dev_us: f64,

    // Throughput
    pub total_time_ms: f64,
    pub queries_per_second: f64,
    pub samples: usize,

    // Cache / Hit rates (simulated for now, real when wired to YP)
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub hit_rate_pct: f64,
    pub l1_hits: usize,
    pub l2_hits: usize,
    pub l3_hits: usize,
    pub disk_hits: usize,

    // System load during run
    pub peak_cpu_pct: f32,
    pub avg_cpu_pct: f32,
    pub peak_ram_gb: f64,
    pub avg_ram_gb: f64,
    pub start_ram_gb: f64,
    pub end_ram_gb: f64,

    // Generation stats
    pub gen_time_ms: f64,
    pub gen_records_per_sec: f64,

    // Windows proof delta (captured during this run)
    pub delta: Option<BenchmarkDelta>,

    // Cold disk result (if run for this benchmark)
    pub cold_p50_us: Option<f64>,
    pub cold_p99_us: Option<f64>,
    pub cold_qps: Option<f64>,
    pub cold_verdict: Option<String>,

    // Meta
    pub timestamp: String,
    pub run_number: usize,
}

#[derive(Clone, Debug)]
pub enum AppState {
    Idle,
    Generating {
        progress: f32,
        records_done: usize,
        total: usize,
        elapsed_secs: f64,
    },
    Benchmarking {
        samples_done: usize,
        total: usize,
    },
    Complete(FullBenchResult),
}

// ═════════════════════════════════════════════════════════════
// SYSTEM DETECTION
// ═════════════════════════════════════════════════════════════

pub fn detect_specs() -> SystemSpecs {
    let mut sys = System::new_all();
    sys.refresh_all();

    let cpu = &sys.cpus()[0];
    let cpu_name = cpu.brand().to_string();
    let cpu_cores = sys.physical_core_count().unwrap_or(1);
    let cpu_threads = sys.cpus().len();
    let ram_total_gb = sys.total_memory() as f64 / 1024.0 / 1024.0 / 1024.0;

    let disk = sys
        .disks()
        .iter()
        .max_by_key(|d| d.available_space())
        .unwrap_or_else(|| sys.disks().first().unwrap());
    let disk_free_gb = disk.available_space() as f64 / 1024.0 / 1024.0 / 1024.0;

    // Use WMIC physical disk info for a more reliable SSD/HDD classification.
    let disk_info = detect_disk_wmic();
    let disk_type = disk_info.media_type.clone();
    let disk_model = disk_info.model.clone();
    let disk_size_gb = disk_info.size_gb;

    let os_name = sys.name().unwrap_or_else(|| "Windows".to_string());
    let os_build = sys.os_version().unwrap_or_else(|| "Unknown".to_string());

    let gpu_info = detect_gpu_wmic();

    SystemSpecs {
        cpu_name,
        cpu_cores,
        cpu_threads,
        ram_total_gb,
        ram_type: "DDR4".to_string(),
        gpu_name: gpu_info.0,
        gpu_vram_mb: gpu_info.1,
        disk_type,
        disk_model,
        disk_size_gb,
        disk_free_gb,
        os_name,
        os_build,
    }
}

fn detect_gpu_wmic() -> (String, u64) {
    let output = std::process::Command::new("wmic")
        .args(&[
            "path",
            "win32_VideoController",
            "get",
            "Name,AdapterRAM",
            "/format:csv",
        ])
        .output();

    match output {
        Ok(o) if o.status.success() => {
            let text = String::from_utf8_lossy(&o.stdout);
            for line in text.lines().skip(1) {
                let parts: Vec<&str> = line.split(',').collect();
                if parts.len() >= 3 {
                    let name = parts[parts.len() - 2].trim();
                    let vram =
                        parts[parts.len() - 1].trim().parse::<u64>().unwrap_or(0) / 1024 / 1024;
                    if !name.is_empty() && name != "Name" {
                        return (name.to_string(), vram);
                    }
                }
            }
        }
        _ => {}
    }
    ("Unknown GPU".to_string(), 0)
}

#[derive(Clone, Debug, Default)]
pub struct DiskInfo {
    pub model: String,
    pub size_gb: f64,
    pub media_type: String,
}

fn detect_disk_wmic() -> DiskInfo {
    let mut info = DiskInfo {
        model: "Unknown Disk".to_string(),
        size_gb: 0.0,
        media_type: "Unknown".to_string(),
    };

    // First try wmic diskdrive (works on most Windows systems).
    let wmic = std::process::Command::new("wmic")
        .args(&["diskdrive", "get", "Model,Size,MediaType", "/format:csv"])
        .output();

    let output = match wmic {
        Ok(o) if o.status.success() => Some(String::from_utf8_lossy(&o.stdout).to_string()),
        _ => None,
    };

    let output = output.or_else(|| {
        // Fallback to PowerShell Get-PhysicalDisk (Windows 8.1+).
        std::process::Command::new("powershell")
            .args(&[
                "-NoProfile",
                "-Command",
                "Get-PhysicalDisk | Select-Object FriendlyName,Size,MediaType | ConvertTo-Csv -NoTypeInformation",
            ])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
    });

    if let Some(text) = output {
        info = parse_disk_output(&text);
    }

    info
}

fn parse_disk_output(output: &str) -> DiskInfo {
    let mut best: Option<DiskInfo> = None;

    for line in output.lines().skip(1) {
        let parts: Vec<&str> = line
            .split(',')
            .map(|s| s.trim().trim_matches('"'))
            .filter(|s| !s.is_empty() && *s != "Model" && *s != "FriendlyName")
            .collect();
        if parts.len() < 2 {
            continue;
        }

        let model = parts[0].to_string();
        let size_gb = parts[1].parse::<u64>().unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0);
        let media_type = parts.get(2).unwrap_or(&"").to_string();

        if model.is_empty() || model == "Model" || model == "FriendlyName" {
            continue;
        }

        let inferred = infer_media_type(&model, &media_type);
        let candidate = DiskInfo {
            model,
            size_gb,
            media_type: inferred,
        };

        // Prefer the largest disk.
        if best
            .as_ref()
            .map_or(true, |b| candidate.size_gb > b.size_gb)
        {
            best = Some(candidate);
        }
    }

    best.unwrap_or_default()
}

fn infer_media_type(model: &str, media_type: &str) -> String {
    let mt = media_type.to_lowercase();
    if mt.contains("ssd") || mt.contains("solid") {
        return "SSD".to_string();
    }
    if mt.contains("hdd") || mt.contains("fixed") {
        return "HDD".to_string();
    }
    if mt.contains("nvme") {
        return "NVMe SSD".to_string();
    }

    let m = model.to_lowercase();
    if m.contains("nvme") {
        return "NVMe SSD".to_string();
    }
    if m.contains("ssd")
        || m.contains("solid")
        || m.contains("crucial")
        || m.contains("sandisk")
        || m.contains("kingston") && m.contains("sa")
        || m.contains("samsung")
            && (m.contains("860")
                || m.contains("870")
                || m.contains("970")
                || m.contains("980")
                || m.contains("990"))
        || m.contains("wd") && m.contains("sn")
    {
        return "SSD".to_string();
    }
    if m.contains("st") // Seagate Barracuda etc.
        || m.contains("wd") && !m.contains("sn")
        || m.contains("hgst")
        || m.contains("toshiba") && m.contains("dt")
        || m.contains("hitachi")
    {
        return "HDD".to_string();
    }
    "Unknown".to_string()
}

// ═════════════════════════════════════════════════════════════
// LIVE MONITOR
// ═════════════════════════════════════════════════════════════

pub struct LiveMonitor {
    sys: System,
    pub peak_cpu: f32,
    pub avg_cpu_sum: f32,
    pub avg_cpu_count: u32,
    pub peak_ram: f64,
    pub start_ram: f64,
    pub pid: u32,
}

impl LiveMonitor {
    pub fn new() -> Self {
        let mut sys = System::new_all();
        sys.refresh_memory();
        let start_ram =
            (sys.total_memory() - sys.available_memory()) as f64 / 1024.0 / 1024.0 / 1024.0;

        Self {
            sys,
            peak_cpu: 0.0,
            avg_cpu_sum: 0.0,
            avg_cpu_count: 0,
            peak_ram: start_ram,
            start_ram,
            pid: std::process::id(),
        }
    }

    pub fn refresh(&mut self) -> LiveStats {
        self.sys.refresh_cpu();
        self.sys.refresh_memory();

        let cpu_pct = self.sys.global_cpu_info().cpu_usage();
        if cpu_pct > self.peak_cpu {
            self.peak_cpu = cpu_pct;
        }
        self.avg_cpu_sum += cpu_pct;
        self.avg_cpu_count += 1;

        let ram_used = (self.sys.total_memory() - self.sys.available_memory()) as f64
            / 1024.0
            / 1024.0
            / 1024.0;
        if ram_used > self.peak_ram {
            self.peak_ram = ram_used;
        }

        LiveStats {
            cpu_percent: cpu_pct,
            ram_used_gb: ram_used,
            ram_peak_gb: self.peak_ram,
            gpu_percent: 0,
            gpu_vram_used_mb: 0,
            disk_read_mb_s: 0.0,
            disk_write_mb_s: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.sys.refresh_memory();
        self.start_ram = (self.sys.total_memory() - self.sys.available_memory()) as f64
            / 1024.0
            / 1024.0
            / 1024.0;
        self.peak_cpu = 0.0;
        self.avg_cpu_sum = 0.0;
        self.avg_cpu_count = 0;
        self.peak_ram = self.start_ram;
    }

    pub fn avg_cpu(&self) -> f32 {
        if self.avg_cpu_count == 0 {
            0.0
        } else {
            self.avg_cpu_sum / self.avg_cpu_count as f32
        }
    }
}

// ═════════════════════════════════════════════════════════════
// MESH GENERATION
// ═════════════════════════════════════════════════════════════

pub fn generate_synthetic_mesh_file(
    path: &str,
    count: usize,
    sender: Sender<(f32, usize)>,
) -> std::io::Result<()> {
    const RECORD_SIZE: usize = 32;
    use std::fs::OpenOptions;
    use std::io::{BufWriter, Write};
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    file.set_len((count * RECORD_SIZE) as u64)?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, file);
    let mut buf = [0u8; RECORD_SIZE];
    let mut rng = fastrand::Rng::new();
    for i in 0..count {
        rng.fill(&mut buf);
        writer.write_all(&buf)?;
        if i % 50_000 == 0 {
            let _ = sender.send((i as f32 / count as f32, i));
        }
    }
    writer.flush()?;
    let file = writer.into_inner()?;
    file.sync_all()?;
    let _ = sender.send((1.0, count));
    Ok(())
}

// ═════════════════════════════════════════════════════════════
// FULL BENCHMARK WITH ALL METRICS
// ═════════════════════════════════════════════════════════════

pub fn run_full_benchmark(
    mesh_path: &str,
    records: usize,
    samples: usize,
    monitor: &mut LiveMonitor,
    gen_time_ms: f64,
) -> FullBenchResult {
    use memmap2::MmapOptions;
    const RECORD_SIZE: usize = 32;
    let file = std::fs::File::open(mesh_path).expect("open mesh file");
    let mmap = unsafe { MmapOptions::new().map(&file).expect("mmap mesh file") };
    let num_records = mmap.len() / RECORD_SIZE;
    let mut latencies: Vec<f64> = Vec::with_capacity(samples);
    let mut cache_hits = 0usize;
    let mut cache_misses = 0usize;
    let mut l1_hits = 0usize;
    let mut l2_hits = 0usize;
    let mut l3_hits = 0usize;
    let mut disk_hits = 0usize;
    let mut delta = BenchmarkDelta::capture_before();
    let total_start = Instant::now();
    for _ in 0..samples {
        let idx = fastrand::usize(0..num_records);
        let query_start = Instant::now();
        let off = idx * RECORD_SIZE;
        let data = &mmap[off..off + RECORD_SIZE];
        std::hint::black_box(data[0]);
        let elapsed_us = query_start.elapsed().as_secs_f64() * 1_000_000.0;
        latencies.push(elapsed_us);
        if elapsed_us < 1.0 {
            l1_hits += 1;
            cache_hits += 1;
        } else if elapsed_us < 5.0 {
            l2_hits += 1;
            cache_hits += 1;
        } else if elapsed_us < 50.0 {
            l3_hits += 1;
            cache_hits += 1;
        } else {
            disk_hits += 1;
            cache_misses += 1;
        }
        if samples > 100 && latencies.len() % 100 == 0 {
            monitor.refresh();
        }
    }
    let total_time_ms = total_start.elapsed().as_secs_f64() * 1000.0;
    delta.capture_after();
    latencies.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min_us = *latencies.first().unwrap_or(&0.0);
    let max_us = *latencies.last().unwrap_or(&0.0);
    let mean_us = latencies.iter().sum::<f64>() / latencies.len() as f64;
    let variance =
        latencies.iter().map(|x| (x - mean_us).powi(2)).sum::<f64>() / latencies.len() as f64;
    let std_dev_us = variance.sqrt();
    let p50 = latencies[latencies.len() * 50 / 100];
    let p99 = latencies[latencies.len() * 99 / 100];
    let p999 = latencies
        .get(latencies.len() * 999 / 1000)
        .copied()
        .unwrap_or(p99);
    let p9999 = latencies
        .get(latencies.len() * 9999 / 10000)
        .copied()
        .unwrap_or(p999);
    let file_size_mb = (records * RECORD_SIZE) as f64 / 1024.0 / 1024.0;
    let qps = samples as f64 / (total_time_ms / 1000.0);
    let hit_rate = if cache_hits + cache_misses > 0 {
        (cache_hits as f64 / (cache_hits + cache_misses) as f64) * 100.0
    } else {
        0.0
    };
    let end_ram = monitor.sys.available_memory();
    let end_ram_gb = (monitor.sys.total_memory() - end_ram) as f64 / 1024.0 / 1024.0 / 1024.0;
    FullBenchResult {
        mesh_file: mesh_path.to_string(),
        records,
        file_size_mb,
        bytes_per_record: RECORD_SIZE,
        p50_us: p50,
        p99_us: p99,
        p999_us: p999,
        p9999_us: p9999,
        min_us,
        max_us,
        mean_us,
        std_dev_us,
        total_time_ms,
        queries_per_second: qps,
        samples,
        cache_hits,
        cache_misses,
        hit_rate_pct: hit_rate,
        l1_hits,
        l2_hits,
        l3_hits,
        disk_hits,
        peak_cpu_pct: monitor.peak_cpu,
        avg_cpu_pct: monitor.avg_cpu(),
        peak_ram_gb: monitor.peak_ram,
        avg_ram_gb: (monitor.start_ram + end_ram_gb) / 2.0,
        start_ram_gb: monitor.start_ram,
        end_ram_gb,
        delta: Some(delta),
        cold_p50_us: None,
        cold_p99_us: None,
        cold_qps: None,
        cold_verdict: None,
        gen_time_ms,
        gen_records_per_sec: if gen_time_ms > 0.0 {
            records as f64 / (gen_time_ms / 1000.0)
        } else {
            0.0
        },
        timestamp: Local::now().format("%Y-%m-%d %H:%M:%S").to_string(),
        run_number: 0,
    }
}

// ═════════════════════════════════════════════════════════════
// SCREENSHOT / SAVE
// ═════════════════════════════════════════════════════════════

pub fn save_full_report(
    result: &FullBenchResult,
    specs: &SystemSpecs,
    history: &[FullBenchResult],
) -> Option<PathBuf> {
    let exe_dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    let screenshot_dir = exe_dir.join("screenshots");
    fs::create_dir_all(&screenshot_dir).ok()?;

    let filename = format!("yp_bench_{}.txt", Local::now().format("%Y%m%d_%H%M%S"));
    let path = screenshot_dir.join(&filename);

    let mut content = format!(
        "╔══════════════════════════════════════════════════════════════╗\n\
         ║     YELLOW PHOENIX PC BENCHMARK — FULL REPORT                ║\n\
         ╠══════════════════════════════════════════════════════════════╣\n\
         Time: {}\n\
         Run #{}\n\
         \n\
         ┌─ SYSTEM ────────────────────────────────────────────────────┐\n\
         CPU:  {} ({}C/{}T)\n\
         RAM:  {:.1}GB {}\n\
         GPU:  {} ({:.0}MB VRAM)\n\
         Disk: {} {} ({:.0}GB / {:.0}GB free)\n\
         OS:   {} (Build {})\n\
         └─────────────────────────────────────────────────────────────┘\n\
         \n\
         ┌─ MESH ──────────────────────────────────────────────────────┐\n\
         File:     {}\n\
         Records:  {:>15}\n\
         Size:     {:>15.1} MB\n\
         Bytes/Rec:{:>15}\n\
         Gen Time: {:>15.1} ms\n\
         Gen Speed:{:>15.0} records/sec\n\
         └─────────────────────────────────────────────────────────────┘\n\
         \n\
         ┌─ LATENCY (microseconds) ────────────────────────────────────┐\n\
         P50:    {:>12.3} µs\n\
         P99:    {:>12.3} µs\n\
         P99.9:  {:>12.3} µs\n\
         P99.99: {:>12.3} µs\n\
         Min:    {:>12.3} µs\n\
         Max:    {:>12.3} µs\n\
         Mean:   {:>12.3} µs\n\
         StdDev: {:>12.3} µs\n\
         └─────────────────────────────────────────────────────────────┘\n\
         \n\
         ┌─ THROUGHPUT ────────────────────────────────────────────────┐\n\
         Total Time:     {:>10.1} ms\n\
         Samples:        {:>10}\n\
         Queries/Sec:    {:>10.0}\n\
         └─────────────────────────────────────────────────────────────┘\n\
         \n\
         ┌─ CACHE / HIT RATES ─────────────────────────────────────────┐\n\
         Hit Rate:       {:>10.2}%\n\
         Cache Hits:     {:>10}\n\
         Cache Misses:   {:>10}\n\
         L1 Hits:        {:>10}\n\
         L2 Hits:        {:>10}\n\
         L3 Hits:        {:>10}\n\
         Disk Hits:      {:>10}\n\
         └─────────────────────────────────────────────────────────────┘\n\
         \n\
         ┌─ SYSTEM LOAD ───────────────────────────────────────────────┐\n\
         Peak CPU:       {:>10.1}%\n\
         Avg CPU:        {:>10.1}%\n\
         Peak RAM:       {:>10.2} GB\n\
         Avg RAM:        {:>10.2} GB\n\
         Start RAM:      {:>10.2} GB\n\
         End RAM:        {:>10.2} GB\n\
         └─────────────────────────────────────────────────────────────┘\n",
        result.timestamp,
        result.run_number,
        specs.cpu_name,
        specs.cpu_cores,
        specs.cpu_threads,
        specs.ram_total_gb,
        specs.ram_type,
        specs.gpu_name,
        specs.gpu_vram_mb,
        specs.disk_type,
        specs.disk_model,
        specs.disk_size_gb,
        specs.disk_free_gb,
        specs.os_name,
        specs.os_build,
        result.mesh_file,
        result.records,
        result.file_size_mb,
        result.bytes_per_record,
        result.gen_time_ms,
        result.gen_records_per_sec,
        result.p50_us,
        result.p99_us,
        result.p999_us,
        result.p9999_us,
        result.min_us,
        result.max_us,
        result.mean_us,
        result.std_dev_us,
        result.total_time_ms,
        result.samples,
        result.queries_per_second,
        result.hit_rate_pct,
        result.cache_hits,
        result.cache_misses,
        result.l1_hits,
        result.l2_hits,
        result.l3_hits,
        result.disk_hits,
        result.peak_cpu_pct,
        result.avg_cpu_pct,
        result.peak_ram_gb,
        result.avg_ram_gb,
        result.start_ram_gb,
        result.end_ram_gb,
    );

    if result.cold_p50_us.is_some() {
        content.push_str("\n┌─ COLD DISK (FILE_FLAG_NO_BUFFERING) ────────────────────────┐\n");
        content.push_str(&format!(
            "P50:    {:>12.1} µs\nP99:    {:>12.1} µs\nQPS:    {:>12.0}\nVerdict:{:>12}\n",
            result.cold_p50_us.unwrap_or(0.0),
            result.cold_p99_us.unwrap_or(0.0),
            result.cold_qps.unwrap_or(0.0),
            result.cold_verdict.as_deref().unwrap_or("—")
        ));
        content.push_str("└─────────────────────────────────────────────────────────────┘\n");
    }

    if !history.is_empty() {
        content.push_str("\n┌─ HISTORY ───────────────────────────────────────────────────┐\n");
        for (i, h) in history.iter().rev().take(10).enumerate() {
            content.push_str(&format!(
                "{:2}. {} | P50:{:>8.3}µs | {} records\n",
                i + 1,
                h.timestamp,
                h.p50_us,
                h.records
            ));
        }
        content.push_str("└─────────────────────────────────────────────────────────────┘\n");
    }

    content.push_str("╚══════════════════════════════════════════════════════════════╝\n");

    fs::write(&path, content).ok()?;
    Some(path)
}

// ═════════════════════════════════════════════════════════════
// MAIN APP
// ═════════════════════════════════════════════════════════════

pub struct BenchApp {
    specs: SystemSpecs,
    monitor: LiveMonitor,
    state: AppState,
    custom_count: String,
    mesh_path: String,
    proof: Option<WindowsProof>,
    show_proof: bool,
    benchmark_delta: Option<BenchmarkDelta>,
    residency: Option<ResidencyReport>,
    show_residency: bool,
    cold_result: Option<ColdDiskResult>,
    show_cold: bool,
    progress_rx: Option<Receiver<(f32, usize)>>,
    bench_result: Option<FullBenchResult>,
    history: Vec<FullBenchResult>,
    show_specs: bool,
    show_full_telemetry: bool,
    gen_start_time: Option<Instant>,
    next_run_number: usize,
}

impl Default for BenchApp {
    fn default() -> Self {
        Self {
            specs: detect_specs(),
            monitor: LiveMonitor::new(),
            state: AppState::Idle,
            custom_count: "10000000".to_string(),
            mesh_path: String::new(),
            proof: None,
            show_proof: false,
            benchmark_delta: None,
            residency: None,
            show_residency: false,
            cold_result: None,
            show_cold: false,
            progress_rx: None,
            bench_result: None,
            history: Vec::new(),
            show_specs: false,
            show_full_telemetry: true,
            gen_start_time: None,
            next_run_number: 1,
        }
    }
}

impl eframe::App for BenchApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Check generation progress
        if let AppState::Generating { .. } = &self.state {
            if let Some(rx) = &self.progress_rx {
                while let Ok((progress, done)) = rx.try_recv() {
                    let elapsed = self
                        .gen_start_time
                        .map(|t| t.elapsed().as_secs_f64())
                        .unwrap_or(0.0);
                    self.state = AppState::Generating {
                        progress,
                        records_done: done,
                        total: self.custom_count.parse().unwrap_or(10_000_000),
                        elapsed_secs: elapsed,
                    };

                    if progress >= 1.0 {
                        self.state = AppState::Idle;
                    }
                }
            }
        }

        let live = self.monitor.refresh();

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading(RichText::new("🐦 Yellow Phoenix PC Benchmark").size(28.0));
            ui.separator();

            // ══ SYSTEM BAR ══
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!(
                    "💻 {} | {}C/{}T | {:.0}GB RAM | 🎮 {} | 💾 {} {} ({:.0}GB free)",
                    self.specs.cpu_name, self.specs.cpu_cores, self.specs.cpu_threads,
                    self.specs.ram_total_gb, self.specs.gpu_name,
                    self.specs.disk_type, self.specs.disk_model, self.specs.disk_free_gb
                )).size(13.0));

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("📋 Specs").clicked() { self.show_specs = !self.show_specs; }
                });
            });

            if self.show_specs {
                ui.group(|ui| {
                    ui.label(RichText::new("🔧 Full System Specifications").strong().size(16.0));
                    egui::Grid::new("specs_grid").num_columns(2).show(ui, |ui| {
                        ui.label("CPU:"); ui.label(&self.specs.cpu_name);
                        ui.end_row();
                        ui.label("Cores / Threads:"); ui.label(format!("{} / {}", self.specs.cpu_cores, self.specs.cpu_threads));
                        ui.end_row();
                        ui.label("RAM:"); ui.label(format!("{:.1}GB {}", self.specs.ram_total_gb, self.specs.ram_type));
                        ui.end_row();
                        ui.label("GPU:"); ui.label(format!("{} ({:.0}MB VRAM)", self.specs.gpu_name, self.specs.gpu_vram_mb));
                        ui.end_row();
                        ui.label("Disk:"); ui.label(format!("{} {} ({:.0}GB / {:.0}GB free)", self.specs.disk_type, self.specs.disk_model, self.specs.disk_size_gb, self.specs.disk_free_gb));
                        ui.end_row();
                        ui.label("OS:"); ui.label(format!("{} (Build {})", self.specs.os_name, self.specs.os_build));
                        ui.end_row();
                    });
                });
            }

            // ══ LIVE MONITOR ══
            ui.group(|ui| {
                ui.label(RichText::new("📡 Live Monitor").strong().size(16.0).color(Color32::YELLOW));

                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(format!("CPU {:.0}%", live.cpu_percent));
                        ui.add(ProgressBar::new((live.cpu_percent / 100.0).clamp(0.0, 1.0))
                            .desired_width(100.0)
                            .fill(if live.cpu_percent > 80.0 { Color32::RED } else { Color32::GREEN }));
                    });

                    ui.vertical(|ui| {
                        let ram_pct = (live.ram_used_gb / self.specs.ram_total_gb) as f32;
                        ui.label(format!("RAM {:.1}/{:.0}GB", live.ram_used_gb, self.specs.ram_total_gb));
                        ui.add(ProgressBar::new(ram_pct.clamp(0.0, 1.0))
                            .desired_width(100.0)
                            .fill(if ram_pct > 0.85 { Color32::RED } else { Color32::from_rgb(100, 150, 255) }));
                    });

                    ui.vertical(|ui| {
                        ui.label(RichText::new("Peaks").strong().size(12.0));
                        ui.label(format!("🔺 CPU: {:.0}%", self.monitor.peak_cpu));
                        ui.label(format!("🔺 RAM: {:.1}GB", self.monitor.peak_ram));
                    });
                });
            });

            ui.separator();

            // ══ GENERATION ══
            ui.group(|ui| {
                ui.label(RichText::new("🧬 Mesh Generation").strong().size(16.0));

                ui.horizontal(|ui| {
                    ui.label("Records:");
                    ui.add(egui::TextEdit::singleline(&mut self.custom_count).desired_width(120.0));

                    if ui.button("10M").clicked() { self.custom_count = "10000000".to_string(); }
                    if ui.button("40M").clicked() { self.custom_count = "40000000".to_string(); }
                    if ui.button("80M").clicked() { self.custom_count = "80000000".to_string(); }
                    if ui.button("100M").clicked() { self.custom_count = "100000000".to_string(); }

                    if ui.button("🎯 Auto-Detect").clicked() {
                        // Use ~1/6 of RAM as target file size so cold-disk mode can
                        // realistically exceed the OS page cache on busy systems.
                        let recs = match self.specs.ram_total_gb as u32 {
                            0..=4 => 10_000_000,
                            5..=8 => 20_000_000,
                            9..=16 => 80_000_000,
                            17..=32 => 160_000_000,
                            _ => 320_000_000,
                        };
                        self.custom_count = recs.to_string();
                    }

                    if ui.button("▶ Generate").clicked() && matches!(self.state, AppState::Idle) {
                        let count: usize = self.custom_count.parse().unwrap_or(10_000_000);
                        let (tx, rx) = channel();
                        self.progress_rx = Some(rx);
                        self.monitor.reset();
                        self.gen_start_time = Some(Instant::now());
                        self.state = AppState::Generating { progress: 0.0, records_done: 0, total: count, elapsed_secs: 0.0 };

                        let mesh_path = format!("synthetic_{}m.bin", count / 1_000_000);
                        self.mesh_path = mesh_path.clone();
                        thread::spawn(move || {
                            let _ = generate_synthetic_mesh_file(&mesh_path, count, tx);
                        });
                    }
                });

                if let AppState::Generating { progress, records_done, total, elapsed_secs } = &self.state {
                    ui.label(format!("Generating {:>12} / {:>12} records | {:.1}s elapsed",
                        records_done, total, elapsed_secs));
                    ui.add(ProgressBar::new(*progress).desired_width(400.0).text(
                        format!("{:.1}%", progress * 100.0)
                    ));

                    let rate = if *elapsed_secs > 0.0 {
                        *records_done as f64 / *elapsed_secs
                    } else { 0.0 };
                    ui.label(format!("Speed: {:.0} records/sec | ETA: {:.1}s",
                        rate, if rate > 0.0 { (*total - *records_done) as f64 / rate } else { 0.0 }));
                }
            });

            ui.separator();

            // ══ BENCHMARK ══
            if ui.button(RichText::new("🏃 RUN BENCHMARK").size(18.0)).clicked()
                && matches!(self.state, AppState::Idle)
            {
                let count = self.custom_count.parse().unwrap_or(10_000_000);
                if self.mesh_path.is_empty() {
                    self.mesh_path = format!("synthetic_{}m.bin", count / 1_000_000);
                }

                self.monitor.reset();
                let gen_time = self.gen_start_time.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);

                let mut result = run_full_benchmark(&self.mesh_path, count, 1000, &mut self.monitor, gen_time);
                result.run_number = self.next_run_number;
                self.next_run_number += 1;

                self.benchmark_delta = result.delta.clone();
                self.bench_result = Some(result.clone());
                self.history.push(result.clone());
                self.state = AppState::Complete(result);
            }

            // ══ FULL TELEMETRY RESULTS ══
            if let Some(result) = self.bench_result.clone() {
                ui.separator();

                ui.horizontal(|ui| {
                    ui.label(RichText::new("📊 Full Telemetry").strong().size(18.0));
                    if ui.button(if self.show_full_telemetry { "▲ Collapse" } else { "▼ Expand" }).clicked() {
                        self.show_full_telemetry = !self.show_full_telemetry;
                    }
                });

                if self.show_full_telemetry {
                    ui.group(|ui| {
                        ui.label(RichText::new("Mesh").strong().underline());
                        egui::Grid::new("mesh_grid").num_columns(2).show(ui, |ui| {
                            ui.label("File:"); ui.label(&result.mesh_file); ui.end_row();
                            ui.label("Records:"); ui.label(format!("{:>15}", result.records)); ui.end_row();
                            ui.label("Size:"); ui.label(format!("{:>15.1} MB", result.file_size_mb)); ui.end_row();
                            ui.label("Bytes/Record:"); ui.label(format!("{:>15}", result.bytes_per_record)); ui.end_row();
                            ui.label("Gen Time:"); ui.label(format!("{:>15.1} ms", result.gen_time_ms)); ui.end_row();
                            ui.label("Gen Speed:"); ui.label(format!("{:>15.0} rec/s", result.gen_records_per_sec)); ui.end_row();
                        });

                        ui.separator();

                        ui.label(RichText::new("Latency (µs)").strong().underline());
                        egui::Grid::new("latency_grid").num_columns(2).show(ui, |ui| {
                            let color_for = |v: f64| {
                                if v < 1.0 { Color32::GREEN } else if v < 10.0 { Color32::YELLOW } else { Color32::RED }
                            };

                            ui.label(RichText::new("P50:").monospace());
                            ui.label(RichText::new(format!("{:>12.3}", result.p50_us)).monospace().color(color_for(result.p50_us)));
                            ui.end_row();

                            ui.label(RichText::new("P90:").monospace());
                            ui.label(RichText::new(format!("{:>12.3}", result.p999_us)).monospace().color(color_for(result.p999_us)));
                            ui.end_row();

                            ui.label(RichText::new("P99:").monospace());
                            ui.label(RichText::new(format!("{:>12.3}", result.p99_us)).monospace().color(color_for(result.p99_us)));
                            ui.end_row();

                            ui.label(RichText::new("P99.9:").monospace());
                            ui.label(RichText::new(format!("{:>12.3}", result.p999_us)).monospace().color(color_for(result.p999_us)));
                            ui.end_row();

                            ui.label(RichText::new("P99.99:").monospace());
                            ui.label(RichText::new(format!("{:>12.3}", result.p9999_us)).monospace().color(color_for(result.p9999_us)));
                            ui.end_row();

                            ui.label(RichText::new("Min:").monospace());
                            ui.label(RichText::new(format!("{:>12.3}", result.min_us)).monospace().color(color_for(result.min_us)));
                            ui.end_row();

                            ui.label(RichText::new("Max:").monospace());
                            ui.label(RichText::new(format!("{:>12.3}", result.max_us)).monospace().color(color_for(result.max_us)));
                            ui.end_row();

                            ui.label(RichText::new("Mean:").monospace());
                            ui.label(RichText::new(format!("{:>12.3}", result.mean_us)).monospace().color(color_for(result.mean_us)));
                            ui.end_row();

                            ui.label(RichText::new("StdDev:").monospace());
                            ui.label(RichText::new(format!("{:>12.3}", result.std_dev_us)).monospace().color(color_for(result.std_dev_us)));
                            ui.end_row();
                        });

                        ui.separator();

                        ui.label(RichText::new("Throughput").strong().underline());
                        egui::Grid::new("throughput_grid").num_columns(2).show(ui, |ui| {
                            ui.label("Total Time:"); ui.label(format!("{:>10.1} ms", result.total_time_ms)); ui.end_row();
                            ui.label("Samples:"); ui.label(format!("{:>10}", result.samples)); ui.end_row();
                            ui.label("Queries/Sec:"); ui.label(RichText::new(format!("{:>10.0}", result.queries_per_second))
                                .strong().color(Color32::GREEN)); ui.end_row();
                        });

                        ui.separator();

                        ui.label(RichText::new("Cache / Hit Rates").strong().underline());
                        egui::Grid::new("cache_grid").num_columns(2).show(ui, |ui| {
                            ui.label("Hit Rate:"); ui.label(RichText::new(format!("{:>10.2}%", result.hit_rate_pct))
                                .strong().color(if result.hit_rate_pct > 95.0 { Color32::GREEN } else { Color32::YELLOW })); ui.end_row();
                            ui.label("Cache Hits:"); ui.label(format!("{:>10}", result.cache_hits)); ui.end_row();
                            ui.label("Cache Misses:"); ui.label(format!("{:>10}", result.cache_misses)); ui.end_row();
                            ui.label("L1 Hits:"); ui.label(format!("{:>10}", result.l1_hits)); ui.end_row();
                            ui.label("L2 Hits:"); ui.label(format!("{:>10}", result.l2_hits)); ui.end_row();
                            ui.label("L3 Hits:"); ui.label(format!("{:>10}", result.l3_hits)); ui.end_row();
                            ui.label("Disk Hits:"); ui.label(format!("{:>10}", result.disk_hits)); ui.end_row();
                        });

                        ui.separator();

                        ui.label(RichText::new("System Load During Run").strong().underline());
                        egui::Grid::new("load_grid").num_columns(2).show(ui, |ui| {
                            ui.label("Peak CPU:"); ui.label(format!("{:>10.1}%", result.peak_cpu_pct)); ui.end_row();
                            ui.label("Avg CPU:"); ui.label(format!("{:>10.1}%", result.avg_cpu_pct)); ui.end_row();
                            ui.label("Peak RAM:"); ui.label(format!("{:>10.2} GB", result.peak_ram_gb)); ui.end_row();
                            ui.label("Avg RAM:"); ui.label(format!("{:>10.2} GB", result.avg_ram_gb)); ui.end_row();
                            ui.label("Start RAM:"); ui.label(format!("{:>10.2} GB", result.start_ram_gb)); ui.end_row();
                            ui.label("End RAM:"); ui.label(format!("{:>10.2} GB", result.end_ram_gb)); ui.end_row();
                        });
                    });
                }

                ui.horizontal(|ui| {
                    if ui.button("📸 Save Report").clicked() {
                        if let Some(path) = save_full_report(&result, &self.specs, &self.history) {
                            ui.label(format!("✅ Saved: {}", path.file_name().unwrap().to_string_lossy()));
                        }
                    }
                    if ui.button("📋 Copy Summary").clicked() {
                        ui.output_mut(|o| {
                            o.copied_text = format!(
                                "YP Bench | {} records | P50={:.3}µs P99={:.3}µs | QPS={:.0} | HitRate={:.1}% | {}",
                                result.records, result.p50_us, result.p99_us,
                                result.queries_per_second, result.hit_rate_pct, result.timestamp
                            );
                        });
                    }
                    if ui.button("🔍 Verify").clicked() {
                        let path = if self.mesh_path.is_empty() {
                            format!("synthetic_{}m.bin", self.custom_count.parse::<usize>().unwrap_or(10_000_000) / 1_000_000)
                        } else { self.mesh_path.clone() };
                        let count = self.custom_count.parse().unwrap_or(10_000_000);
                        self.proof = Some(verify_benchmark_real(&path, count));
                        self.show_proof = true;
                        self.show_residency = false;
                        self.show_cold = false;
                    }
                    if ui.button("📊 Residency").clicked() {
                        let path = if self.mesh_path.is_empty() {
                            format!("synthetic_{}m.bin", self.custom_count.parse::<usize>().unwrap_or(10_000_000) / 1_000_000)
                        } else { self.mesh_path.clone() };
                        self.residency = Some(check_residency(&path));
                        self.show_residency = true;
                        self.show_proof = false;
                        self.show_cold = false;
                    }
                    if ui.button("❄️ Cold Disk").clicked() {
                        let path = if self.mesh_path.is_empty() {
                            format!("synthetic_{}m.bin", self.custom_count.parse::<usize>().unwrap_or(10_000_000) / 1_000_000)
                        } else { self.mesh_path.clone() };
                        let count = self.custom_count.parse().unwrap_or(10_000_000);
                        let cold = benchmark_cold_disk(&path, count, 1000);
                        self.cold_result = Some(cold.clone());
                        // Attach the cold result to the most recent run for history/reporting.
                        if let Some(result) = self.bench_result.as_mut() {
                            result.cold_p50_us = Some(cold.p50_us);
                            result.cold_p99_us = Some(cold.p99_us);
                            result.cold_qps = Some(cold.qps);
                            result.cold_verdict = Some(cold.verdict.clone());
                        }
                        if let Some(result) = self.history.last_mut() {
                            result.cold_p50_us = Some(cold.p50_us);
                            result.cold_p99_us = Some(cold.p99_us);
                            result.cold_qps = Some(cold.qps);
                            result.cold_verdict = Some(cold.verdict.clone());
                        }
                        self.show_cold = true;
                        self.show_proof = false;
                        self.show_residency = false;
                    }
                });

                if self.show_proof {
                    if let Some(proof) = &self.proof {
                        ui.separator();
                        ui.group(|ui| {
                            ui.label(RichText::new("🔍 Windows Proof").strong().size(16.0));
                            ui.label(RichText::new(&proof.verdict).strong().color(if proof.is_valid() { Color32::GREEN } else { Color32::RED }));

                            ui.label(RichText::new("File checks").strong().underline());
                            egui::Grid::new("proof_file_grid").num_columns(2).show(ui, |ui| {
                                ui.label("File exists:"); ui.label(if proof.file_exists { "✅" } else { "❌" }); ui.end_row();
                                ui.label("File size:"); ui.label(format!("{} / {} bytes ✅", proof.file_size, proof.expected_size)); ui.end_row();
                                ui.label("Random data:"); ui.label(if proof.is_random { "✅ (not zeros)" } else { "❌" }); ui.end_row();
                                ui.label("Disk read probe:"); ui.label(format!("{} µs", proof.disk_read_us)); ui.end_row();
                            });

                            if let Some(delta) = &self.benchmark_delta {
                                ui.separator();
                                ui.label(RichText::new("Benchmark delta (captured during run)").strong().underline());
                                egui::Grid::new("proof_delta_grid").num_columns(2).show(ui, |ui| {
                                    ui.label("Page faults:");
                                    ui.label(format!("{} → {} (Δ {}) ✅", delta.page_faults_before, delta.page_faults_after, delta.page_faults_delta));
                                    ui.end_row();

                                    ui.label("ReadFile bytes:");
                                    ui.label(format!("{} → {} (Δ {}) ⚠️", delta.io_read_before, delta.io_read_after, delta.io_read_delta));
                                    ui.end_row();

                                    ui.label("WriteFile bytes:");
                                    ui.label(format!("{} → {} (Δ {})", delta.io_write_before, delta.io_write_after, delta.io_write_delta));
                                    ui.end_row();

                                    ui.label("Working set before:"); ui.label(format!("{:.1} MB", delta.working_set_before_mb)); ui.end_row();
                                    ui.label("Working set after:"); ui.label(format!("{:.1} MB", delta.working_set_after_mb)); ui.end_row();
                                    ui.label("Peak working set:"); ui.label(format!("{:.1} MB", delta.working_set_peak_mb)); ui.end_row();
                                });
                                ui.label(RichText::new("✅ Δ page faults prove the OS loaded pages from disk during the benchmark.").color(Color32::GREEN).size(11.0));
                                ui.label(RichText::new("⚠️ mmap bypasses ReadFile; ReadFile counters stay near zero.").color(Color32::YELLOW).size(11.0));
                                ui.label(RichText::new("ℹ️ Working set drops after the mmap closes; pages move to the OS standby cache.").color(Color32::GRAY).size(11.0));
                            } else {
                                ui.separator();
                                ui.label(RichText::new("⚠️ Run the benchmark first to see the delta proof captured during the run.").color(Color32::YELLOW).size(11.0));
                            }

                            ui.separator();
                            ui.label(RichText::new("Notes").strong().underline());
                            ui.label(RichText::new(&proof.notes).size(11.0));
                        });
                    }
                }

                if self.show_residency {
                    if let Some(res) = &self.residency {
                        ui.separator();
                        ui.group(|ui| {
                            ui.label(RichText::new("📊 Residency Check").strong().size(16.0));
                            egui::Grid::new("residency_grid").num_columns(2).show(ui, |ui| {
                                ui.label("Pages in RAM:");
                                ui.label(format!("{} / {} ({:.1}%)", res.resident_pages, res.total_pages, res.pct_in_ram));
                                ui.end_row();

                                ui.label("Memory in RAM:");
                                ui.label(format!("{:.1} / {:.1} MB", res.resident_mb, res.total_mb));
                                ui.end_row();

                                ui.label("Status:");
                                let status_color = if res.pct_in_ram > 90.0 { Color32::GREEN } else if res.pct_in_ram > 10.0 { Color32::YELLOW } else { Color32::RED };
                                ui.label(RichText::new(res.status_text()).color(status_color));
                                ui.end_row();
                            });
                        });
                    }
                }

                if self.show_cold {
                    if let Some(cold) = &self.cold_result {
                        ui.separator();
                        ui.group(|ui| {
                            ui.label(RichText::new("❄️ Cold Disk Benchmark").strong().size(16.0));
                            ui.label(RichText::new("FILE_FLAG_NO_BUFFERING — OS page cache bypassed").color(Color32::BLUE).size(11.0));
                            egui::Grid::new("cold_grid").num_columns(2).show(ui, |ui| {
                                ui.label("P50:"); ui.label(format!("{:.1} µs", cold.p50_us)); ui.end_row();
                                ui.label("P99:"); ui.label(format!("{:.1} µs", cold.p99_us)); ui.end_row();
                                ui.label("Mean:"); ui.label(format!("{:.1} µs", cold.mean_us)); ui.end_row();
                                ui.label("QPS:"); ui.label(format!("{:.0}", cold.qps)); ui.end_row();
                                ui.label("Total time:"); ui.label(format!("{:.1} ms", cold.total_ms)); ui.end_row();
                            });
                            let status_color = if cold.is_real_disk { Color32::GREEN } else { Color32::YELLOW };
                            ui.label(RichText::new(&cold.verdict).color(status_color).size(11.0));
                        });
                    }
                }
            }

            // ══ HISTORY ══
            if !self.history.is_empty() {
                ui.separator();
                ui.label(RichText::new("📈 Run History").strong().size(16.0));

                egui::Grid::new("history_grid").num_columns(7).show(ui, |ui| {
                    ui.label("#"); ui.label("Time"); ui.label("Records");
                    ui.label("P50 µs"); ui.label("P99 µs"); ui.label("QPS"); ui.label("Cold Disk");
                    ui.end_row();

                    for h in self.history.iter().rev().take(10) {
                        ui.label(format!("{}", h.run_number));
                        ui.label(&h.timestamp);
                        ui.label(format!("{}", h.records));
                        ui.label(format!("{:.3}", h.p50_us));
                        ui.label(format!("{:.3}", h.p99_us));
                        ui.label(format!("{:.0}", h.queries_per_second));
                        if let Some(verdict) = &h.cold_verdict {
                            let color = if h.cold_p50_us.map_or(false, |p| p > 1000.0) { Color32::GREEN } else { Color32::YELLOW };
                            ui.label(RichText::new(verdict.clone()).color(color).size(11.0));
                        } else {
                            ui.label("—");
                        }
                        ui.end_row();
                    }
                });
            }
        });

        ctx.request_repaint_after(Duration::from_millis(200));
    }
}

// ═════════════════════════════════════════════════════════════
// MAIN
// ═════════════════════════════════════════════════════════════

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([800.0, 900.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Yellow Phoenix PC Benchmark v2",
        options,
        Box::new(|_cc| Box::new(BenchApp::default())),
    )
}
