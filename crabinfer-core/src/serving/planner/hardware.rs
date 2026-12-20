//! Hardware probe for the planner (17-02). Never touches the CUDA driver:
//! VRAM comes from `nvidia-smi`, host RAM from the shared host-RAM accountant
//! (`HostRamAccountant::info()`, which is `read_host_ram_info()` unless the
//! accountant has an injected probe). No /proc parsing here.

use crate::serving::expert_offload::budget::{self, HostRamAccountant, HostRamInfo, DEFAULT_HEADROOM};

const MIB: u64 = 1 << 20;

/// The device the plan targets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanDevice {
    /// NVIDIA GPU ordinal 0: name and compute capability (major, minor).
    Cuda { name: String, sm: (u32, u32) },
    Cpu,
}

/// Facts the planner sizes against.
#[derive(Debug, Clone)]
pub struct HardwareInfo {
    pub device: PlanDevice,
    pub vram_total: u64,
    pub vram_free: u64,
    pub ram: HostRamInfo,
    /// Accountant free-RAM floor (`HostRamAccountant::free_floor`).
    pub ram_floor: u64,
    /// Pending (not yet resident) reservations of other consumers.
    pub ram_reserved_elsewhere: u64,
    pub cpu_avx2: bool,
}

/// Runs a command (`argv[0]` + args) and returns its stdout on success.
pub type CmdRunner = fn(&[&str]) -> Option<String>;

fn run_cmd(argv: &[&str]) -> Option<String> {
    let (cmd, args) = argv.split_first()?;
    let out = std::process::Command::new(cmd).args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// The query `detect()` runs.
pub const NVIDIA_SMI_QUERY: &[&str] = &[
    "nvidia-smi",
    "--query-gpu=name,memory.total,memory.free,compute_cap",
    "--format=csv,noheader,nounits",
];

/// GPU 0 driver-reserved VRAM (MiB). nvidia-smi's memory.total includes it, CUDA's
/// total (cudaMemGetInfo, which `--gpu-memory-utilization` applies to) does not:
/// 6144 total, 340 reserved, CUDA total 5806 MiB on the RTX 3060 Laptop (17-07,
/// docs/validation/autofit-3060.md). Separate query: older drivers lack the field.
pub const NVIDIA_SMI_RESERVED_QUERY: &[&str] =
    &["nvidia-smi", "--query-gpu=memory.reserved", "--format=csv,noheader,nounits"];

/// Parsed GPU 0 line: (name, total MiB, free MiB, (major, minor)).
pub type GpuLine = (String, u64, u64, (u32, u32));

/// Parse `nvidia-smi --query-gpu=name,memory.total,memory.free,compute_cap
/// --format=csv,noheader,nounits` output (one line per GPU); takes ordinal 0.
pub fn parse_nvidia_smi(out: &str) -> Option<GpuLine> {
    let line = out.lines().map(str::trim).find(|l| !l.is_empty())?;
    // The name may contain commas; the last three fields never do.
    let mut f: Vec<&str> = line.rsplitn(4, ',').map(str::trim).collect();
    if f.len() != 4 {
        return None;
    }
    f.reverse();
    let total: u64 = f[1].parse().ok()?;
    let free: u64 = f[2].parse().ok()?;
    let (maj, min) = f[3].split_once('.')?;
    Some((f[0].to_string(), total, free, (maj.parse().ok()?, min.parse().ok()?)))
}

fn avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

impl HardwareInfo {
    /// Probe this host with the process-wide accountant (`read_host_ram_info()`).
    pub fn detect() -> HardwareInfo {
        Self::detect_with_accountant(HostRamAccountant::global())
    }

    /// Probe with an explicit accountant (the server's per-AppState one, 16-05).
    pub fn detect_with_accountant(acct: &HostRamAccountant) -> HardwareInfo {
        Self::detect_with(acct, run_cmd)
    }

    /// Probe with an injectable command runner (tests).
    pub fn detect_with(acct: &HostRamAccountant, runner: CmdRunner) -> HardwareInfo {
        let gpu = runner(NVIDIA_SMI_QUERY).as_deref().and_then(parse_nvidia_smi);
        let (device, vram_total, vram_free) = match gpu {
            Some((name, total, free, sm)) => {
                let reserved = runner(NVIDIA_SMI_RESERVED_QUERY)
                    .and_then(|o| o.lines().map(str::trim).find(|l| !l.is_empty()).and_then(|l| l.parse::<u64>().ok()))
                    .filter(|r| *r < total)
                    .unwrap_or(0);
                (PlanDevice::Cuda { name, sm }, (total - reserved) * MIB, free * MIB)
            }
            None => (PlanDevice::Cpu, 0, 0),
        };
        HardwareInfo {
            device,
            vram_total,
            vram_free,
            ram: acct.info(),
            ram_floor: acct.free_floor(),
            ram_reserved_elsewhere: acct.pending_bytes(),
            cpu_avx2: avx2(),
        }
    }

    /// Fixed hardware for tests and `--vram/--ram` overrides: a CUDA sm_86 GPU
    /// with `vram_mib` (all free; `Cpu` when 0) and `ram_mib` total = available,
    /// floor [`DEFAULT_HEADROOM`].
    pub fn fixed(vram_mib: u64, ram_mib: u64) -> HardwareInfo {
        let device = if vram_mib > 0 {
            PlanDevice::Cuda { name: "fixed".into(), sm: (8, 6) }
        } else {
            PlanDevice::Cpu
        };
        HardwareInfo {
            device,
            vram_total: vram_mib * MIB,
            vram_free: vram_mib * MIB,
            ram: HostRamInfo { mem_total: ram_mib * MIB, mem_available: ram_mib * MIB, ..HostRamInfo::default() },
            ram_floor: DEFAULT_HEADROOM,
            ram_reserved_elsewhere: 0,
            cpu_avx2: true,
        }
    }

    /// Host RAM the plan may still commit: `ram_budget(ram, floor) - reserved elsewhere`.
    pub fn ram_budget(&self) -> u64 {
        budget::ram_budget(&self.ram, self.ram_floor).saturating_sub(self.ram_reserved_elsewhere)
    }

    /// One-line summary (the `crabinfer plan` header).
    pub fn summary(&self) -> String {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let dev = match &self.device {
            PlanDevice::Cuda { name, sm } => format!(
                "{name} (sm_{}{}) VRAM {} MiB (free {})",
                sm.0,
                sm.1,
                self.vram_total / MIB,
                self.vram_free / MIB
            ),
            PlanDevice::Cpu => "CPU (no CUDA GPU)".to_string(),
        };
        let cg = self.ram.cgroup_max.map(|m| format!("{:.1} GiB", gib(m))).unwrap_or_else(|| "none".into());
        format!(
            "Hardware: {dev} | RAM {:.1} GiB (avail {:.1}, cgroup {cg}) | AVX2 {}",
            gib(self.ram.mem_total),
            gib(self.ram.mem_available),
            if self.cpu_avx2 { "yes" } else { "no" }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_fixed() {
        let h = HardwareInfo::fixed(6144, 30720);
        assert_eq!(h.vram_total, 6144 * MIB);
        assert_eq!(h.vram_free, 6144 * MIB);
        assert_eq!(h.ram.mem_total, 30720 * MIB);
        assert_eq!(h.ram.mem_available, 30720 * MIB);
        assert_eq!(h.ram_floor, DEFAULT_HEADROOM);
        assert_eq!(h.ram_budget(), 30720 * MIB - DEFAULT_HEADROOM);
        assert!(matches!(h.device, PlanDevice::Cuda { sm: (8, 6), .. }));
        assert_eq!(HardwareInfo::fixed(0, 1024).device, PlanDevice::Cpu);
        assert!(h.summary().contains("VRAM 6144 MiB"));
    }

    #[test]
    fn hardware_detect_without_nvidia_smi_is_cpu() {
        let acct = HostRamAccountant::new();
        let h = HardwareInfo::detect_with(&acct, |_| None);
        assert_eq!(h.device, PlanDevice::Cpu);
        assert_eq!((h.vram_total, h.vram_free), (0, 0));
        assert_eq!(h.ram_floor, DEFAULT_HEADROOM);
        assert!(h.ram.mem_total > 0, "RAM from read_host_ram_info");
    }

    #[test]
    fn hardware_detect_uses_runner_and_accountant() {
        let acct = HostRamAccountant::new();
        acct.set_free_floor(1 << 30);
        let h = HardwareInfo::detect_with(&acct, |argv| {
            if argv == NVIDIA_SMI_RESERVED_QUERY {
                return None; // driver without memory.reserved
            }
            assert_eq!(argv, NVIDIA_SMI_QUERY);
            Some("NVIDIA GeForce RTX 3060 Laptop GPU, 6144, 6000, 8.6\n".into())
        });
        assert_eq!(h.device, PlanDevice::Cuda { name: "NVIDIA GeForce RTX 3060 Laptop GPU".into(), sm: (8, 6) });
        assert_eq!(h.vram_total, 6144 * MIB);
        assert_eq!(h.vram_free, 6000 * MIB);
        assert_eq!(h.ram_floor, 1 << 30);
        assert_eq!(h.ram_reserved_elsewhere, 0);
    }

    #[test]
    fn hardware_detect_subtracts_reserved() {
        let acct = HostRamAccountant::new();
        let h = HardwareInfo::detect_with(&acct, |argv| {
            Some(if argv == NVIDIA_SMI_RESERVED_QUERY {
                "340\n".into()
            } else {
                "NVIDIA GeForce RTX 3060 Laptop GPU, 6144, 5788, 8.6\n".into()
            })
        });
        assert_eq!(h.vram_total, (6144 - 340) * MIB, "CUDA-visible total");
        assert_eq!(h.vram_free, 5788 * MIB);
        // Garbage or reserved >= total: ignored.
        let h = HardwareInfo::detect_with(&acct, |argv| {
            Some(if argv == NVIDIA_SMI_RESERVED_QUERY { "[N/A]".into() } else { "G, 6144, 5788, 8.6".into() })
        });
        assert_eq!(h.vram_total, 6144 * MIB);
    }

    #[test]
    fn hardware_detect_parse() {
        let out = "NVIDIA GeForce RTX 3060 Laptop GPU, 6144, 5890, 8.6\nNVIDIA H100 80GB HBM3, 81559, 81000, 9.0\n";
        assert_eq!(
            parse_nvidia_smi(out),
            Some(("NVIDIA GeForce RTX 3060 Laptop GPU".into(), 6144, 5890, (8, 6)))
        );
        // Commas in the name survive (rsplit on the numeric fields).
        assert_eq!(parse_nvidia_smi("Odd, Name GPU, 100, 50, 7.5").unwrap().0, "Odd, Name GPU");
        assert_eq!(parse_nvidia_smi(""), None);
        assert_eq!(parse_nvidia_smi("garbage"), None);
        assert_eq!(parse_nvidia_smi("GPU, [N/A], 1, 8.6"), None);
    }
}
