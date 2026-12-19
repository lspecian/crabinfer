//! Expert-offload hardware probe (Phase 14, plan 14-01).
//!
//! Measures the numbers that size expert offload on this host:
//! - CPU Q4_0 x Q8_0 expert throughput (GB/s of expert weights) by pool thread count;
//! - rayon fork-join latency of the dedicated expert pool;
//! - (cuda) pinned and pageable H2D bandwidth, cuMemHostRegister cost per GiB,
//!   and CPU read bandwidth from write-combined vs cached pinned memory;
//! - derived offload parameters (per-token PCIe budget, prefill tau, prefetch budget).
//!
//! Usage:
//!   cargo run --release -p crabinfer-core --no-default-features --features cuda \
//!     --example offload_probe -- --json /tmp/probe.json --md docs/validation/offload-probe-3060.md [--quick]
//!
//! The markdown output keeps everything after the `<!-- END GENERATED -->` marker
//! of an existing file, so hand-written analysis survives a re-run.
//! Load average is recorded next to every measurement; on a busy machine the
//! numbers are provisional.

use std::time::Instant;

use crabinfer_core::serving::expert_offload::cpu_kernel::{q4_0_row_bytes, quantize_row_q4_0, selected_dot};
use crabinfer_core::serving::expert_offload::cpu_pool::{read_topology, ExpertCpuPool, MissJob};
use crabinfer_core::serving::expert_offload::{ExpertProj, ExpertShape, HostExpertRef};
use rayon::prelude::*;
use serde_json::{json, Value};

const MARKER: &str = "<!-- END GENERATED -->";
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const MIB: usize = 1 << 20;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const GIB: usize = 1 << 30;
/// Decode step budget used for the per-token PCIe budget (about 60 tok/s target).
const TOKEN_MS: f64 = 17.0;
const MOE_LAYERS: f64 = 48.0;

struct Args {
    json: Option<String>,
    md: Option<String>,
    quick: bool,
}

fn parse_args() -> Args {
    let mut a = Args { json: None, md: None, quick: false };
    let mut it = std::env::args().skip(1);
    while let Some(s) = it.next() {
        match s.as_str() {
            "--json" => a.json = it.next(),
            "--md" => a.md = it.next(),
            "--quick" => a.quick = true,
            "-h" | "--help" => {
                eprintln!("offload_probe [--json PATH] [--md PATH] [--quick]");
                std::process::exit(0);
            }
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
    }
    a
}

fn loadavg() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .map(|s| s.split_whitespace().take(3).collect::<Vec<_>>().join(" "))
        .unwrap_or_else(|_| "n/a".into())
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() {
        return 0.0;
    }
    v[v.len() / 2]
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() {
        return 0.0;
    }
    v[((v.len() as f64 - 1.0) * p).round() as usize]
}

/// Anonymous mmap with MADV_HUGEPAGE (Linux); Vec-backed elsewhere.
struct HostBuf {
    ptr: *mut u8,
    len: usize,
    #[cfg(not(target_os = "linux"))]
    _v: Vec<u8>,
}

impl HostBuf {
    fn new(len: usize) -> Self {
        #[cfg(target_os = "linux")]
        unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            );
            assert!(p != libc::MAP_FAILED, "mmap of {len} bytes failed");
            libc::madvise(p, len, libc::MADV_HUGEPAGE);
            HostBuf { ptr: p as *mut u8, len }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let mut v = vec![0u8; len];
            HostBuf { ptr: v.as_mut_ptr(), len, _v: v }
        }
    }
    fn slice_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    fn slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn touch(&mut self) {
        let s = self.slice_mut();
        s.par_chunks_mut(4096).for_each(|c| c[0] = 1);
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            libc::munmap(self.ptr as *mut _, self.len);
        }
    }
}

/// AnonHugePages (kB) of the mapping that contains `addr`, from /proc/self/smaps.
fn anon_huge_kb(addr: usize) -> Option<u64> {
    let smaps = std::fs::read_to_string("/proc/self/smaps").ok()?;
    let mut in_region = false;
    for line in smaps.lines() {
        // VMA header: "start-end perms offset dev inode [path]".
        if let Some((range, _)) = line.split_once(' ') {
            if let Some((start, end)) = range.split_once('-') {
                if let (Ok(s), Ok(e)) =
                    (usize::from_str_radix(start, 16), usize::from_str_radix(end, 16))
                {
                    in_region = s <= addr && addr < e;
                    continue;
                }
            }
        }
        if in_region {
            if let Some(rest) = line.strip_prefix("AnonHugePages:") {
                return rest.trim().trim_end_matches("kB").trim().parse().ok();
            }
        }
    }
    None
}

fn thp_mode() -> String {
    std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "n/a".into())
}

/// SplitMix64.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

struct CpuResult {
    threads: usize,
    cpus: Vec<usize>,
    gbps_1tok: f64,
    us_1tok: f64,
    gbps_4tok: f64,
    us_4tok: f64,
    /// Decode-layer-like call: 5 missed experts x 1 token, rotating through
    /// the buffer so consecutive calls never hit L3.
    layer5_us: f64,
    layer5_gbps: f64,
    load: String,
}

fn fill_experts(buf: &mut HostBuf, shape: &ExpertShape, n_experts: usize) {
    let eb = shape.expert_bytes();
    let s = buf.slice_mut();
    s[..n_experts * eb].par_chunks_mut(eb).enumerate().for_each(|(e, blob)| {
        let mut rng = Rng(0x1234_5678 + e as u64);
        for p in [ExpertProj::Gate, ExpertProj::Up, ExpertProj::Down] {
            let (n, k) = shape.dims(p);
            let rb = q4_0_row_bytes(k);
            let off = shape.proj_offset(p);
            let scale = 1.7 / (k as f32).sqrt();
            let mut row = vec![0f32; k];
            for r in 0..n {
                row.iter_mut().for_each(|v| *v = rng.uniform() * scale);
                quantize_row_q4_0(&row, &mut blob[off + r * rb..off + (r + 1) * rb]);
            }
        }
    });
}

fn cpu_sweep(
    buf: &HostBuf,
    shape: &ExpertShape,
    n_experts: usize,
    thread_counts: &[usize],
    reps: usize,
) -> Vec<CpuResult> {
    let eb = shape.expert_bytes();
    let t_rows = 8usize;
    let mut rng = Rng(99);
    let x: Vec<f32> = (0..t_rows * shape.hidden).map(|_| rng.uniform()).collect();
    let mk_jobs = |tok_per_expert: usize| -> Vec<MissJob> {
        (0..n_experts)
            .map(|e| MissJob {
                expert_id: e as u32,
                blob: HostExpertRef { ptr: unsafe { buf.ptr.add(e * eb) }, len: eb, pinned: false },
                tokens: (0..tok_per_expert)
                    .map(|i| (((e + i) % t_rows) as u32, 0.125))
                    .collect(),
            })
            .collect()
    };
    let jobs1 = mk_jobs(1);
    let jobs4 = mk_jobs(4);
    let mut out = vec![0f32; x.len()];
    let mut results = Vec::new();
    for &n in thread_counts {
        let pool = match ExpertCpuPool::new(Some(n)) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("pool {n}: {e}");
                continue;
            }
        };
        let mut run = |jobs: &[MissJob]| -> (f64, f64) {
            pool.run_misses(shape, jobs, &x, &mut out); // warmup
            let mut gb = Vec::new();
            let mut us = Vec::new();
            for _ in 0..reps {
                let st = pool.run_misses(shape, jobs, &x, &mut out);
                let secs = st.elapsed_us.max(1) as f64 * 1e-6;
                gb.push(st.bytes_read as f64 / secs / 1e9);
                us.push(st.elapsed_us as f64);
            }
            (median(&mut gb), median(&mut us))
        };
        let load = loadavg();
        let (g1, u1) = run(&jobs1);
        let (g4, u4) = run(&jobs4);
        // Layer-like: 5 experts per call, 1 token each, rotating window.
        let calls = n_experts / 5;
        for c in 0..calls {
            pool.run_misses(shape, &jobs1[c * 5..c * 5 + 5], &x, &mut out); // warmup
        }
        let mut l_us = Vec::new();
        for rep in 0..(reps * 8).max(calls) {
            let w = (rep % calls) * 5;
            let st = pool.run_misses(shape, &jobs1[w..w + 5], &x, &mut out);
            l_us.push(st.elapsed_us as f64);
        }
        let l5 = median(&mut l_us);
        let l5_gbps = if l5 > 0.0 { (5 * eb) as f64 / (l5 * 1e-6) / 1e9 } else { 0.0 };
        println!(
            "cpu threads {n:>2} cpus {:?}: 1 tok/expert {g1:6.2} GB/s ({u1:.0} us / {n_experts} experts), \
             4 tok/expert {g4:6.2} GB/s ({u4:.0} us), layer-like 5x1 {l5:.0} us ({l5_gbps:.2} GB/s)  [load {load}]",
            pool.cpus()
        );
        results.push(CpuResult {
            threads: n,
            cpus: pool.cpus().to_vec(),
            gbps_1tok: g1,
            us_1tok: u1,
            gbps_4tok: g4,
            us_4tok: u4,
            layer5_us: l5,
            layer5_gbps: l5_gbps,
            load,
        });
    }
    results
}

fn join_latency(iters: usize) -> (f64, f64, usize, String) {
    let pool = ExpertCpuPool::new(None).expect("default pool");
    let n = pool.threads();
    let load = loadavg();
    for _ in 0..100 {
        pool.install(|| (0..n).into_par_iter().for_each(|_| {}));
    }
    let mut v = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        pool.install(|| (0..n).into_par_iter().for_each(|_| {}));
        v.push(t.elapsed().as_nanos() as f64 / 1e3);
    }
    let med = median(&mut v);
    let p99 = percentile(&mut v, 0.99);
    println!("rayon join ({n} threads, {iters} iters): median {med:.2} us, p99 {p99:.2} us  [load {load}]");
    (med, p99, n, load)
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn seq_read_gbps(ptr: *const u64, words: usize, reps: usize) -> f64 {
    let mut best = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        let mut acc = 0u64;
        let s = unsafe { std::slice::from_raw_parts(ptr, words) };
        for chunk in s.chunks(4) {
            for &w in chunk {
                acc = acc.wrapping_add(w);
            }
        }
        std::hint::black_box(acc);
        best.push((words * 8) as f64 / t.elapsed().as_secs_f64() / 1e9);
    }
    median(&mut best)
}

#[cfg(feature = "cuda")]
mod gpu {
    use super::*;
    use candle_core::cuda_backend::cudarc::driver::sys;
    use candle_core::Device;
    use crabinfer_core::serving::cuda_graphs::new_capturable_cuda_device;

    fn ck(r: sys::CUresult, what: &str) -> Result<(), String> {
        if r == sys::CUresult::CUDA_SUCCESS {
            Ok(())
        } else {
            Err(format!("{what}: {r:?}"))
        }
    }

    pub fn probe(quick: bool) -> Result<Value, String> {
        let device = new_capturable_cuda_device(0).map_err(|e| e.to_string())?;
        let Device::Cuda(cd) = &device else { return Err("not a CUDA device".into()) };
        let s0 = cd.cuda_stream();
        let ctx = s0.context().clone();
        ctx.bind_to_thread().map_err(|e| e.to_string())?;
        let s1 = ctx.new_stream().map_err(|e| e.to_string())?;
        let mut out = serde_json::Map::new();

        let size = 64 * MIB;
        let reps = 20usize;
        let mut dptr: sys::CUdeviceptr = 0;
        unsafe { ck(sys::cuMemAlloc_v2(&mut dptr, size), "cuMemAlloc")? };

        let timing = Some(sys::CUevent_flags::CU_EVENT_DEFAULT);
        let time_copies = |src: *const u8, n: usize| -> Result<f64, String> {
            let e0 = ctx.new_event(timing).map_err(|e| e.to_string())?;
            let e1 = ctx.new_event(timing).map_err(|e| e.to_string())?;
            e0.record(&s1).map_err(|e| e.to_string())?;
            for _ in 0..n {
                unsafe {
                    ck(sys::cuMemcpyHtoDAsync_v2(dptr, src as *const _, size, s1.cu_stream()), "H2D")?
                };
            }
            e1.record(&s1).map_err(|e| e.to_string())?;
            let ms = e0.elapsed_ms(&e1).map_err(|e| e.to_string())? as f64;
            Ok((n * size) as f64 / (ms * 1e-3) / 1e9)
        };

        // Pinned H2D: mmap + cuMemHostRegister_v2.
        let mut pinned = HostBuf::new(size);
        pinned.touch();
        unsafe {
            ck(
                sys::cuMemHostRegister_v2(pinned.ptr as *mut _, size, sys::CU_MEMHOSTREGISTER_PORTABLE),
                "cuMemHostRegister",
            )?
        };
        let load_pinned = loadavg();
        time_copies(pinned.ptr, 2)?; // warmup
        let mut v: Vec<f64> = (0..3).map(|_| time_copies(pinned.ptr, reps)).collect::<Result<_, _>>()?;
        let pinned_gbps = median(&mut v);
        // Link width/gen under load: queue a long copy burst, query nvidia-smi mid-flight.
        for _ in 0..150 {
            unsafe {
                ck(sys::cuMemcpyHtoDAsync_v2(dptr, pinned.ptr as *const _, size, s1.cu_stream()), "H2D")?
            };
        }
        let link = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=pcie.link.gen.current,pcie.link.width.current",
                "--format=csv,noheader",
            ])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_else(|e| format!("nvidia-smi failed: {e}"));
        s1.synchronize().map_err(|e| e.to_string())?;
        println!("pinned H2D: {pinned_gbps:.2} GB/s (64 MiB x {reps}, events on copy stream); link under load: {link}  [load {load_pinned}]");

        // Pageable H2D (staged synchronously by the driver).
        let pageable = vec![1u8; size];
        let load_pageable = loadavg();
        time_copies(pageable.as_ptr(), 2)?;
        let t = Instant::now();
        let mut v: Vec<f64> = (0..3).map(|_| time_copies(pageable.as_ptr(), reps)).collect::<Result<_, _>>()?;
        let pageable_wall = t.elapsed().as_secs_f64();
        let pageable_gbps = median(&mut v);
        println!("pageable H2D: {pageable_gbps:.2} GB/s (synchronous staging; {pageable_wall:.2} s wall for 3 x {reps})  [load {load_pageable}]");

        // CPU read: write-combined cudarc alloc_pinned vs mmap + registered (cached).
        let read_size = 256 * MIB;
        let words = read_size / 8;
        let load_read = loadavg();
        let mut wc = unsafe { ctx.alloc_pinned::<u64>(words) }.map_err(|e| e.to_string())?;
        {
            let s = wc.as_mut_slice().map_err(|e| e.to_string())?;
            s.iter_mut().enumerate().for_each(|(i, w)| *w = i as u64);
        }
        let wc_ptr = wc.as_ptr().map_err(|e| e.to_string())?;
        let wc_gbps = seq_read_gbps(wc_ptr, words, if quick { 2 } else { 3 });
        drop(wc);
        let mut reg = HostBuf::new(read_size);
        reg.slice_mut().par_chunks_mut(MIB).for_each(|c| c.fill(3));
        unsafe {
            ck(
                sys::cuMemHostRegister_v2(reg.ptr as *mut _, read_size, sys::CU_MEMHOSTREGISTER_PORTABLE),
                "cuMemHostRegister(read)",
            )?
        };
        let reg_gbps = seq_read_gbps(reg.ptr as *const u64, words, 5);
        unsafe { ck(sys::cuMemHostUnregister(reg.ptr as *mut _), "cuMemHostUnregister(read)")? };
        drop(reg);
        println!("CPU 1-thread sequential read: write-combined {wc_gbps:.2} GB/s vs mmap+registered {reg_gbps:.2} GB/s  [load {load_read}]");

        // Register cost per GiB (pages already faulted, as in the arena flow).
        let avail_gib = mem_available_gib();
        let reg_gib = if quick || avail_gib < 8.0 { 1 } else { 2 };
        let load_reg = loadavg();
        let mut big = HostBuf::new(reg_gib * GIB);
        big.slice_mut().par_chunks_mut(MIB).for_each(|c| c.fill(5));
        let thp_kb = anon_huge_kb(big.ptr as usize);
        let mut reg_ms = Vec::new();
        let mut unreg_ms = Vec::new();
        for c in 0..reg_gib {
            let p = unsafe { big.ptr.add(c * GIB) };
            let t = Instant::now();
            unsafe {
                ck(sys::cuMemHostRegister_v2(p as *mut _, GIB, sys::CU_MEMHOSTREGISTER_PORTABLE), "register 1 GiB")?
            };
            reg_ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        for c in 0..reg_gib {
            let p = unsafe { big.ptr.add(c * GIB) };
            let t = Instant::now();
            unsafe { ck(sys::cuMemHostUnregister(p as *mut _), "unregister 1 GiB")? };
            unreg_ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        drop(big);
        let reg_per_gib = reg_ms.iter().sum::<f64>() / reg_gib as f64;
        let unreg_per_gib = unreg_ms.iter().sum::<f64>() / reg_gib as f64;
        println!(
            "cuMemHostRegister: {reg_per_gib:.1} ms/GiB (chunks {reg_ms:.1?}), unregister {unreg_per_gib:.1} ms/GiB, \
             {reg_gib} GiB, AnonHugePages {thp_kb:?} kB  [load {load_reg}]"
        );

        unsafe {
            ck(sys::cuMemHostUnregister(pinned.ptr as *mut _), "cuMemHostUnregister")?;
            ck(sys::cuMemFree_v2(dptr), "cuMemFree")?;
        }
        drop(pinned);

        out.insert("pinned_h2d_gbps".into(), json!(pinned_gbps));
        out.insert("pinned_h2d_load".into(), json!(load_pinned));
        out.insert("pcie_link_under_load".into(), json!(link));
        out.insert("pageable_h2d_gbps".into(), json!(pageable_gbps));
        out.insert("pageable_h2d_load".into(), json!(load_pageable));
        out.insert("cpu_read_wc_gbps".into(), json!(wc_gbps));
        out.insert("cpu_read_registered_gbps".into(), json!(reg_gbps));
        out.insert("cpu_read_load".into(), json!(load_read));
        out.insert("register_ms_per_gib".into(), json!(reg_per_gib));
        out.insert("unregister_ms_per_gib".into(), json!(unreg_per_gib));
        out.insert("register_gib".into(), json!(reg_gib));
        out.insert("register_anon_huge_kb".into(), json!(thp_kb));
        out.insert("register_load".into(), json!(load_reg));
        Ok(Value::Object(out))
    }
}

fn mem_available_gib() -> f64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("MemAvailable:"))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok()))
        })
        .map(|kb| kb / (1024.0 * 1024.0))
        .unwrap_or(0.0)
}

fn host_facts() -> Value {
    let cpu = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("model name")).map(|l| l.split(':').nth(1).unwrap_or("").trim().to_string()))
        .unwrap_or_default();
    let mem_total = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| s.lines().next().map(|l| l.to_string()))
        .unwrap_or_default();
    let memlock = {
        #[cfg(target_os = "linux")]
        unsafe {
            let mut r: libc::rlimit = std::mem::zeroed();
            if libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut r) == 0 {
                if r.rlim_cur == libc::RLIM_INFINITY {
                    "unlimited".to_string()
                } else {
                    format!("{} KiB", r.rlim_cur / 1024)
                }
            } else {
                "n/a".into()
            }
        }
        #[cfg(not(target_os = "linux"))]
        "n/a".to_string()
    };
    json!({
        "cpu": cpu,
        "mem_total": mem_total,
        "mem_available_gib": mem_available_gib(),
        "thp": thp_mode(),
        "rlimit_memlock": memlock,
    })
}

fn main() {
    tracing_subscriber::fmt().with_max_level(tracing::Level::WARN).with_target(false).init();
    let args = parse_args();
    let started = Instant::now();
    let (_, kind) = selected_dot();
    let topo = read_topology();
    let host = host_facts();
    println!("kernel: {}; topology: {}", kind.as_str(), topo.summary());
    println!("host: {host}");

    // b. CPU expert GB/s.
    let shape = ExpertShape { hidden: 2048, inter: 768 };
    let n_experts = if args.quick { 16 } else { 64 };
    let eb = shape.expert_bytes();
    let mut buf = HostBuf::new(n_experts * eb);
    let t = Instant::now();
    fill_experts(&mut buf, &shape, n_experts);
    let fill_s = t.elapsed().as_secs_f64();
    let thp_kb = anon_huge_kb(buf.ptr as usize);
    println!(
        "experts: {n_experts} x {eb} B = {:.1} MB, filled in {fill_s:.2} s, AnonHugePages {:?} kB (THP {})",
        (n_experts * eb) as f64 / 1e6,
        thp_kb,
        thp_mode()
    );
    let threads: &[usize] = if args.quick { &[1, 7] } else { &[1, 2, 4, 7, 8, 15] };
    let cpu = cpu_sweep(&buf, &shape, n_experts, threads, if args.quick { 3 } else { 5 });
    let _ = buf.slice();
    drop(buf);

    // c. Join latency.
    let (join_med, join_p99, join_threads, join_load) =
        join_latency(if args.quick { 2_000 } else { 10_000 });

    // d. CUDA.
    #[cfg(feature = "cuda")]
    let gpu: Value = match gpu::probe(args.quick) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("cuda probe failed: {e}");
            json!({ "error": e })
        }
    };
    #[cfg(not(feature = "cuda"))]
    let gpu: Value = {
        println!("cuda feature off: skipping PCIe / pinned-memory measurements");
        json!({ "skipped": "cuda feature off" })
    };

    // e. Derived values.
    let c7 = cpu.iter().find(|c| c.threads == 7).or(cpu.last());
    let pinned_gbps = gpu.get("pinned_h2d_gbps").and_then(|v| v.as_f64());
    let expert_mb = eb as f64 / 1e6;
    let mut derived = serde_json::Map::new();
    if let Some(c) = c7 {
        let us_row_1 = c.us_1tok / n_experts as f64;
        let us_row_4 = c.us_4tok / (n_experts * 4) as f64;
        derived.insert("cpu_threads".into(), json!(c.threads));
        derived.insert("cpu_gbps".into(), json!(c.gbps_1tok));
        derived.insert("cpu_us_per_expert_1tok".into(), json!(us_row_1));
        derived.insert("cpu_us_per_row_4tok".into(), json!(us_row_4));
        // Decode miss cost: 211 misses/token at 45% hit (14-RESEARCH).
        derived.insert("decode_211_misses_ms".into(), json!(211.0 * us_row_1 / 1e3));
        // Layer-like: 211 misses / 48 layers = 4.4 per layer; 5-expert calls scaled.
        derived.insert("layer5_us".into(), json!(c.layer5_us));
        derived.insert("decode_layerlike_ms".into(), json!(c.layer5_us * 211.0 / 5.0 / 1e3));
        if let Some(p) = pinned_gbps {
            let h2d_us = eb as f64 / (p * 1e9) * 1e6;
            let budget = p * 1e9 * TOKEN_MS * 1e-3 / eb as f64;
            derived.insert("expert_h2d_us".into(), json!(h2d_us));
            derived.insert("pcie_experts_per_token_17ms".into(), json!(budget));
            derived.insert("prefetch_experts_per_layer".into(), json!((budget / MOE_LAYERS).floor()));
            derived.insert("prefetch_experts_per_layer_exact".into(), json!(budget / MOE_LAYERS));
            derived.insert("tau_1tok".into(), json!((h2d_us / us_row_1).ceil()));
            derived.insert("tau_4tok".into(), json!((h2d_us / us_row_4).ceil()));
        }
    }
    let derived = Value::Object(derived);

    let result = json!({
        "probe": "offload_probe",
        "quick": args.quick,
        "kernel": kind.as_str(),
        "topology": topo.summary(),
        "host": host,
        "expert_shape": { "hidden": shape.hidden, "inter": shape.inter, "bytes": eb },
        "experts_probed": n_experts,
        "expert_buffer_anon_huge_kb": thp_kb,
        "cpu": cpu.iter().map(|c| json!({
            "threads": c.threads, "cpus": c.cpus,
            "gbps_1tok": c.gbps_1tok, "us_1tok": c.us_1tok,
            "gbps_4tok": c.gbps_4tok, "us_4tok": c.us_4tok,
            "layer5_us": c.layer5_us, "layer5_gbps": c.layer5_gbps, "load": c.load,
        })).collect::<Vec<_>>(),
        "join": { "threads": join_threads, "median_us": join_med, "p99_us": join_p99, "load": join_load },
        "gpu": gpu,
        "derived": derived,
        "elapsed_s": started.elapsed().as_secs_f64(),
    });

    if let Some(p) = &args.json {
        std::fs::write(p, serde_json::to_string_pretty(&result).unwrap()).expect("write json");
        println!("wrote {p}");
    }
    if let Some(p) = &args.md {
        let md = render_md(&result, &cpu, n_experts, expert_mb);
        let tail = std::fs::read_to_string(p)
            .ok()
            .and_then(|s| s.find(MARKER).map(|i| s[i + MARKER.len()..].to_string()))
            .unwrap_or_default();
        if let Some(dir) = std::path::Path::new(p).parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        std::fs::write(p, format!("{md}{MARKER}{tail}")).expect("write md");
        println!("wrote {p}");
    }
}

fn f(v: &Value, k: &str) -> String {
    match v.get(k) {
        Some(Value::Number(n)) if n.is_u64() || n.is_i64() => n.to_string(),
        Some(Value::Number(n)) => {
            let x = n.as_f64().unwrap_or(0.0);
            if x.fract() == 0.0 && x.abs() < 1e15 { format!("{x:.0}") } else { format!("{x:.2}") }
        }
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => "n/a".into(),
        Some(o) => o.to_string(),
    }
}

fn render_md(r: &Value, cpu: &[CpuResult], n_experts: usize, expert_mb: f64) -> String {
    let mut s = String::new();
    let g = &r["gpu"];
    let d = &r["derived"];
    s.push_str("# Expert-offload hardware probe: RTX 3060 Laptop (6 GB)\n\n");
    s.push_str("Generated by `crabinfer-core/examples/offload_probe.rs` (plan 14-01). ");
    s.push_str("Everything above the `END GENERATED` marker is rewritten by the probe; ");
    s.push_str("hand-written analysis goes below it.\n\n");
    s.push_str(&format!(
        "- Kernel: **{}**; topology: {}\n- Host: {}\n- Expert shape: hidden {}, inter {}, {} B Q4_0 ({} experts probed, {:.1} MB; AnonHugePages {} kB)\n- Probe wall time: {:.1} s{}\n\n",
        r["kernel"].as_str().unwrap_or(""),
        r["topology"].as_str().unwrap_or(""),
        r["host"],
        r["expert_shape"]["hidden"],
        r["expert_shape"]["inter"],
        r["expert_shape"]["bytes"],
        n_experts,
        n_experts as f64 * expert_mb,
        r["expert_buffer_anon_huge_kb"],
        r["elapsed_s"].as_f64().unwrap_or(0.0),
        if r["quick"].as_bool() == Some(true) { " (**--quick**)" } else { "" },
    ));
    s.push_str("## PCIe and pinned memory\n\n| Measurement | Value | Load (1/5/15 min) |\n|---|---|---|\n");
    if g.get("pinned_h2d_gbps").is_some() {
        s.push_str(&format!("| pinned H2D (mmap + cuMemHostRegister, 64 MiB x 20, events on a non-blocking copy stream) | {} GB/s | {} |\n", f(g, "pinned_h2d_gbps"), f(g, "pinned_h2d_load")));
        s.push_str(&format!("| PCIe link during the H2D burst (gen, width) | {} | |\n", f(g, "pcie_link_under_load")));
        s.push_str(&format!("| pageable H2D (plain Vec; the driver stages it **synchronously**) | {} GB/s | {} |\n", f(g, "pageable_h2d_gbps"), f(g, "pageable_h2d_load")));
        s.push_str(&format!("| CPU 1-thread sequential read, write-combined (`CudaContext::alloc_pinned`) | {} GB/s | {} |\n", f(g, "cpu_read_wc_gbps"), f(g, "cpu_read_load")));
        s.push_str(&format!("| CPU 1-thread sequential read, mmap + registered (cached) | {} GB/s | {} |\n", f(g, "cpu_read_registered_gbps"), f(g, "cpu_read_load")));
        s.push_str(&format!("| cuMemHostRegister per GiB (pre-faulted, {} GiB in 1 GiB chunks; AnonHugePages {} kB) | {} ms | {} |\n", f(g, "register_gib"), f(g, "register_anon_huge_kb"), f(g, "register_ms_per_gib"), f(g, "register_load")));
        s.push_str(&format!("| cuMemHostUnregister per GiB | {} ms | |\n\n", f(g, "unregister_ms_per_gib")));
    } else {
        s.push_str(&format!("| CUDA | {} | |\n\n", g));
    }
    s.push_str(&format!(
        "## CPU expert throughput by threads\n\n`run_misses` over {n_experts} real-shape experts (weights larger than L3), median of the timed reps. GB/s = expert weight bytes streamed / wall time.\n\n| threads | cpus | 1 tok/expert GB/s | 1 tok/expert us (all experts) | 4 tok/expert GB/s | 4 tok/expert us | layer-like 5 experts x 1 tok, us/call | layer-like GB/s | load |\n|---|---|---|---|---|---|---|---|---|\n"
    ));
    for c in cpu {
        s.push_str(&format!(
            "| {} | {:?} | {:.2} | {:.0} | {:.2} | {:.0} | {:.0} | {:.2} | {} |\n",
            c.threads, c.cpus, c.gbps_1tok, c.us_1tok, c.gbps_4tok, c.us_4tok, c.layer5_us, c.layer5_gbps, c.load
        ));
    }
    let j = &r["join"];
    s.push_str(&format!(
        "\n## Fork-join latency\n\n| pool threads | median | p99 | load |\n|---|---|---|---|\n| {} | {} us | {} us | {} |\n\n",
        j["threads"], f(j, "median_us"), f(j, "p99_us"), f(j, "load")
    ));
    s.push_str("## Derived (from this run)\n\n| Quantity | Value |\n|---|---|\n");
    for (k, label) in [
        ("cpu_threads", "CPU pool threads used for the derivation"),
        ("cpu_gbps", "CPU expert GB/s (1 token per expert)"),
        ("cpu_us_per_expert_1tok", "CPU us per (expert, token), 1 token per expert"),
        ("cpu_us_per_row_4tok", "CPU us per (expert, token), 4 tokens per expert"),
        ("decode_211_misses_ms", "211 decode misses (45% hit) on CPU, ms per token"),
        ("layer5_us", "layer-like call (5 missed experts x 1 token), us"),
        ("decode_layerlike_ms", "211 decode misses from layer-like calls (x 211/5), ms per token"),
        ("expert_h2d_us", "one expert H2D (pinned), us"),
        ("pcie_experts_per_token_17ms", "PCIe expert budget per 17 ms token"),
        ("prefetch_experts_per_layer_exact", "PCIe experts per MoE layer window (48 layers)"),
        ("prefetch_experts_per_layer", "suggested prefetch experts per layer (floor)"),
        ("tau_1tok", "tau = expert H2D / CPU per row (1 tok/expert cost)"),
        ("tau_4tok", "tau = expert H2D / CPU per row (4 tok/expert cost)"),
    ] {
        s.push_str(&format!("| {label} | {} |\n", f(d, k)));
    }
    s.push('\n');
    s
}
