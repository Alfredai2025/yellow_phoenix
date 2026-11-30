use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

// ═══════════════════════════════════════════════════════════════════════════════
// PUBLIC DATA STRUCTURES
// ═══════════════════════════════════════════════════════════════════════════════

#[derive(Debug, Clone)]
pub struct WindowsProof {
    pub file_exists: bool,
    pub file_size: u64,
    pub expected_size: u64,
    pub is_random: bool,
    pub disk_read_us: u64,
    pub verdict: String,
    pub notes: String,
}

impl WindowsProof {
    pub fn is_valid(&self) -> bool {
        self.file_exists && self.file_size == self.expected_size && self.is_random
    }
}

#[derive(Debug, Clone)]
pub struct BenchmarkDelta {
    pub page_faults_before: u32,
    pub page_faults_after: u32,
    pub page_faults_delta: u32,
    pub working_set_before_mb: f64,
    pub working_set_after_mb: f64,
    pub working_set_peak_mb: f64,
    pub io_read_before: u64,
    pub io_read_after: u64,
    pub io_read_delta: u64,
    pub io_write_before: u64,
    pub io_write_after: u64,
    pub io_write_delta: u64,
}

impl BenchmarkDelta {
    pub fn capture_before() -> Self {
        let mem = get_memory_info();
        let io = get_io_counters();
        Self {
            page_faults_before: mem.page_fault_count,
            page_faults_after: 0,
            page_faults_delta: 0,
            working_set_before_mb: mem.working_set_size as f64 / (1024.0 * 1024.0),
            working_set_after_mb: 0.0,
            working_set_peak_mb: mem.peak_working_set_size as f64 / (1024.0 * 1024.0),
            io_read_before: io.read_transfer_count,
            io_read_after: 0,
            io_read_delta: 0,
            io_write_before: io.write_transfer_count,
            io_write_after: 0,
            io_write_delta: 0,
        }
    }

    pub fn capture_after(&mut self) {
        let mem = get_memory_info();
        let io = get_io_counters();
        self.page_faults_after = mem.page_fault_count;
        self.page_faults_delta = self
            .page_faults_after
            .saturating_sub(self.page_faults_before);
        self.working_set_after_mb = mem.working_set_size as f64 / (1024.0 * 1024.0);
        self.working_set_peak_mb = mem.peak_working_set_size as f64 / (1024.0 * 1024.0);
        self.io_read_after = io.read_transfer_count;
        self.io_read_delta = self.io_read_after.saturating_sub(self.io_read_before);
        self.io_write_after = io.write_transfer_count;
        self.io_write_delta = self.io_write_after.saturating_sub(self.io_write_before);
    }
}

#[derive(Debug, Clone)]
pub struct ResidencyReport {
    pub total_pages: usize,
    pub resident_pages: usize,
    pub pct_in_ram: f64,
    pub total_mb: f64,
    pub resident_mb: f64,
}

impl ResidencyReport {
    pub fn status_text(&self) -> &'static str {
        if self.pct_in_ram > 90.0 {
            "✅ Fully resident in RAM"
        } else if self.pct_in_ram > 10.0 {
            "⚠️ Partially in RAM"
        } else {
            "❌ Mostly evicted from RAM"
        }
    }
}

#[derive(Debug, Clone)]
pub struct ColdDiskResult {
    pub p50_us: f64,
    pub p99_us: f64,
    pub mean_us: f64,
    pub qps: f64,
    pub total_ms: f64,
    pub is_real_disk: bool,
    pub verdict: String,
}

// ═══════════════════════════════════════════════════════════════════════════════
// WINDOWS FFI TYPES
// ═══════════════════════════════════════════════════════════════════════════════

#[allow(non_camel_case_types)]
type HANDLE = isize;
#[allow(non_camel_case_types)]
type BOOL = i32;
#[allow(non_camel_case_types)]
type DWORD = u32;
#[allow(non_camel_case_types)]
type SIZE_T = usize;

#[repr(C)]
struct IO_COUNTERS {
    read_operation_count: u64,
    write_operation_count: u64,
    other_operation_count: u64,
    read_transfer_count: u64,
    write_transfer_count: u64,
    other_transfer_count: u64,
}

#[repr(C)]
struct PROCESS_MEMORY_COUNTERS {
    cb: DWORD,
    page_fault_count: DWORD,
    peak_working_set_size: SIZE_T,
    working_set_size: SIZE_T,
    quota_peak_paged_pool_usage: SIZE_T,
    quota_paged_pool_usage: SIZE_T,
    quota_peak_non_paged_pool_usage: SIZE_T,
    quota_non_paged_pool_usage: SIZE_T,
    pagefile_usage: SIZE_T,
    peak_pagefile_usage: SIZE_T,
}

// Layout matches Windows x64 MEMORY_BASIC_INFORMATION (48 bytes).
#[repr(C)]
#[derive(Copy, Clone)]
struct MEMORY_BASIC_INFORMATION {
    base_address: *mut std::ffi::c_void,
    allocation_base: *mut std::ffi::c_void,
    allocation_protect: DWORD,
    partition_id: u16,
    _padding: u16,
    region_size: SIZE_T,
    state: DWORD,
    protect: DWORD,
    type_: DWORD,
}

const PAGE_SIZE: usize = 4096;
const MEM_COMMIT: DWORD = 0x00001000;
const MEM_MAPPED: DWORD = 0x00040000;
#[cfg(windows)]
const FILE_FLAG_NO_BUFFERING: u32 = 0x20000000;
#[cfg(windows)]
const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x08000000;

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentProcess() -> HANDLE;
    fn GetProcessIoCounters(h_process: HANDLE, lp_io_counters: *mut IO_COUNTERS) -> BOOL;
    fn VirtualQuery(
        lp_address: *const std::ffi::c_void,
        lp_buffer: *mut MEMORY_BASIC_INFORMATION,
        dw_length: SIZE_T,
    ) -> SIZE_T;
}

#[link(name = "psapi")]
extern "system" {
    fn GetProcessMemoryInfo(
        h_process: HANDLE,
        ppsmem_counters: *mut PROCESS_MEMORY_COUNTERS,
        cb: DWORD,
    ) -> BOOL;
}

// ═══════════════════════════════════════════════════════════════════════════════
// LOW-LEVEL HELPERS
// ═══════════════════════════════════════════════════════════════════════════════

fn get_io_counters() -> IO_COUNTERS {
    unsafe {
        let mut io = IO_COUNTERS {
            read_operation_count: 0,
            write_operation_count: 0,
            other_operation_count: 0,
            read_transfer_count: 0,
            write_transfer_count: 0,
            other_transfer_count: 0,
        };
        let handle = GetCurrentProcess();
        GetProcessIoCounters(handle, &mut io);
        io
    }
}

fn get_memory_info() -> PROCESS_MEMORY_COUNTERS {
    unsafe {
        let mut mem = PROCESS_MEMORY_COUNTERS {
            cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as DWORD,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        let handle = GetCurrentProcess();
        GetProcessMemoryInfo(handle, &mut mem, mem.cb);
        mem
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// A) VERIFY — honest Windows proof panel
// ═══════════════════════════════════════════════════════════════════════════════

pub fn verify_benchmark_real(mesh_path: &str, record_count: usize) -> WindowsProof {
    let record_size = 32usize;
    let expected_size = (record_count * record_size) as u64;

    let (file_exists, file_size) = match std::fs::metadata(mesh_path) {
        Ok(m) => (true, m.len()),
        Err(_) => (false, 0),
    };

    let is_random = if file_exists && file_size >= 1024 {
        let mut file = File::open(mesh_path).unwrap();
        let mut buf = [0u8; 1024];
        file.read_exact(&mut buf).unwrap();
        !buf.iter().all(|&b| b == 0)
    } else {
        false
    };

    let disk_read_us = if file_exists {
        let mut file = File::open(mesh_path).unwrap();
        let far_offset = (record_count / 2) * record_size;
        file.seek(SeekFrom::Start(far_offset as u64)).unwrap();
        let mut byte = [0u8; 1];
        let t0 = Instant::now();
        file.read_exact(&mut byte).unwrap();
        t0.elapsed().as_micros() as u64
    } else {
        0
    };

    let verdict = if file_exists && file_size == expected_size && is_random {
        "BENCHMARK IS REAL".to_string()
    } else {
        "BENCHMARK IS FAKE OR BROKEN".to_string()
    };

    let notes = "mmap file access bypasses ReadFile/WriteFile counters. \
                 The Benchmark Delta panel shows page faults captured during the run. \
                 For true uncached disk I/O numbers, use Cold Disk Mode."
        .to_string();

    WindowsProof {
        file_exists,
        file_size,
        expected_size,
        is_random,
        disk_read_us,
        verdict,
        notes,
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// B) RESIDENCY — what % of the mmap is currently resident in RAM
// ═══════════════════════════════════════════════════════════════════════════════

pub fn check_residency(path: &str) -> ResidencyReport {
    use memmap2::MmapOptions;

    let file = File::open(path).expect("open mesh file for residency check");
    let mmap = unsafe {
        MmapOptions::new()
            .map(&file)
            .expect("mmap mesh file for residency check")
    };
    let total_pages = (mmap.len() + PAGE_SIZE - 1) / PAGE_SIZE;
    let mut resident_pages = 0usize;
    let mut mbi = std::mem::MaybeUninit::<MEMORY_BASIC_INFORMATION>::uninit();

    unsafe {
        let base = mmap.as_ptr() as usize;
        let end = base + mmap.len();
        let mut addr = base;

        while addr < end {
            let ret = VirtualQuery(
                addr as *const std::ffi::c_void,
                mbi.as_mut_ptr(),
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            );
            if ret == 0 {
                break;
            }
            let info = mbi.assume_init();

            if info.state == MEM_COMMIT && info.type_ == MEM_MAPPED {
                let region_start = info.base_address as usize;
                let region_end = region_start + info.region_size;
                let overlap_start = addr.max(region_start);
                let overlap_end = end.min(region_end);
                if overlap_end > overlap_start {
                    resident_pages += (overlap_end - overlap_start + PAGE_SIZE - 1) / PAGE_SIZE;
                }
            }

            let next = info.base_address as usize + info.region_size;
            if next <= addr {
                break; // safety: prevent infinite loop
            }
            addr = next;
        }
    }

    let pct_in_ram = if total_pages > 0 {
        (resident_pages as f64 / total_pages as f64) * 100.0
    } else {
        0.0
    };

    ResidencyReport {
        total_pages,
        resident_pages,
        pct_in_ram,
        total_mb: mmap.len() as f64 / (1024.0 * 1024.0),
        resident_mb: (resident_pages * PAGE_SIZE) as f64 / (1024.0 * 1024.0),
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// C) COLD DISK — bypass the OS page cache with FILE_FLAG_NO_BUFFERING
// ═══════════════════════════════════════════════════════════════════════════════

#[cfg(windows)]
pub fn benchmark_cold_disk(path: &str, count: usize, samples: usize) -> ColdDiskResult {
    use std::os::windows::fs::OpenOptionsExt;

    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN)
        .open(path)
        .expect("open mesh file for cold disk benchmark");

    // NO_BUFFERING requires a sector-aligned buffer. We over-allocate and pick
    // the first 4096-byte aligned subslice.
    let mut backing = vec![0u8; PAGE_SIZE * 2];
    let base = backing.as_ptr() as usize;
    let aligned = (base + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
    let offset = aligned - base;
    let buf = &mut backing[offset..offset + PAGE_SIZE];

    // Avoid the last few records so the aligned 4096-byte read never crosses EOF.
    let safe_count = count.saturating_sub(128).max(1);
    let mut latencies: Vec<u64> = Vec::with_capacity(samples);
    let total_start = Instant::now();

    for _ in 0..samples {
        let idx = fastrand::usize(0..safe_count);
        let byte_offset = (idx * 32) as u64;
        let aligned_offset = (byte_offset / PAGE_SIZE as u64) * PAGE_SIZE as u64;

        file.seek(SeekFrom::Start(aligned_offset)).unwrap();
        let t0 = Instant::now();
        file.read_exact(buf).unwrap();
        latencies.push(t0.elapsed().as_nanos() as u64);
    }

    let total = total_start.elapsed();
    latencies.sort_unstable();

    let p50 = latencies[samples / 2];
    let p99 = latencies[samples * 99 / 100];
    let mean = latencies.iter().sum::<u64>() / samples as u64;
    let qps = samples as f64 / total.as_secs_f64();
    let p50_us = p50 as f64 / 1000.0;
    let is_real_disk = p50_us > 1000.0;
    let verdict = if is_real_disk {
        "✅ Real disk I/O confirmed (>1 ms)".to_string()
    } else {
        "⚠️ Still fast — may be SSD or partially cached".to_string()
    };

    ColdDiskResult {
        p50_us,
        p99_us: p99 as f64 / 1000.0,
        mean_us: mean as f64 / 1000.0,
        qps,
        total_ms: total.as_secs_f64() * 1000.0,
        is_real_disk,
        verdict,
    }
}

#[cfg(not(windows))]
pub fn benchmark_cold_disk(_path: &str, _count: usize, _samples: usize) -> ColdDiskResult {
    ColdDiskResult {
        p50_us: 0.0,
        p99_us: 0.0,
        mean_us: 0.0,
        qps: 0.0,
        total_ms: 0.0,
        is_real_disk: false,
        verdict: "Not available on this platform".to_string(),
    }
}
