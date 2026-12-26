use serde::Serialize;
use std::process::Command;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Some 8 GB cards report 8151 MiB or 8192 MiB depending on driver/reserved memory.
pub const MIN_VRAM_MIB: u64 = 7900;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuInfo {
    pub available: bool,
    pub name: Option<String>,
    pub vram_mib: u64,
    pub vram_gb: f64,
    pub driver_version: Option<String>,
    pub meets_requirement: bool,
    pub min_vram_gb: u64,
    pub message: String,
}

pub fn detect_gpu() -> GpuInfo {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let output = match cmd.output() {
        Ok(out) if out.status.success() => out,
        _ => {
            return GpuInfo {
                available: false,
                name: None,
                vram_mib: 0,
                vram_gb: 0.0,
                driver_version: None,
                meets_requirement: false,
                min_vram_gb: 8,
                message: "No NVIDIA GPU detected (nvidia-smi unavailable). The current version requires an NVIDIA GPU with at least 8 GB VRAM.".to_string(),
            };
        }
    };

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut best: Option<(String, u64, String)> = None;

    for line in stdout.lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 3 {
            continue;
        }
        let name = parts[0].to_string();
        let vram = parts[1].parse::<u64>().unwrap_or(0);
        let driver = parts[2].to_string();
        if best.as_ref().map(|b| vram > b.1).unwrap_or(true) {
            best = Some((name, vram, driver));
        }
    }

    let Some((name, vram_mib, driver)) = best else {
        return GpuInfo {
            available: false,
            name: None,
            vram_mib: 0,
            vram_gb: 0.0,
            driver_version: None,
            meets_requirement: false,
            min_vram_gb: 8,
            message: "No NVIDIA GPU detected. The current version requires an NVIDIA GPU with at least 8 GB VRAM.".to_string(),
        };
    };

    let vram_gb = ((vram_mib as f64) / 1024.0 * 10.0).round() / 10.0;
    let meets_requirement = vram_mib >= MIN_VRAM_MIB;
    let message = if meets_requirement {
        format!("{name} ({vram_gb:.1} GB VRAM) — ready for CUDA FP16 inference.")
    } else {
        format!("{name} has only {vram_gb:.1} GB VRAM. The current version requires an NVIDIA GPU with at least 8 GB VRAM.")
    };

    GpuInfo {
        available: true,
        name: Some(name),
        vram_mib,
        vram_gb,
        driver_version: Some(driver),
        meets_requirement,
        min_vram_gb: 8,
        message,
    }
}
