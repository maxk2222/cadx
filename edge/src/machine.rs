//! machine telemetry — contract §2. mem via sysinfo; vram via nvidia-smi
//! shell-out (the 80% path — pynvml-equivalent bindings would drag in
//! cuda linkage, nvidia-smi is present on every cuda workstation).

use serde_json::{json, Value};
use sysinfo::System;

pub fn memory_mb() -> (Option<u64>, Option<u64>) {
    let mut sys = System::new();
    sys.refresh_memory();
    // sysinfo reports bytes since 0.30
    (
        Some(sys.available_memory() / 1_000_000),
        Some(sys.total_memory() / 1_000_000),
    )
}

/// (free_mb, total_mb) summed across gpus, or None when nvidia-smi is
/// absent/unusable — honest unknown beats a wrong number (contract §3).
pub fn vram_mb() -> Option<(f64, f64)> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut free = 0.0f64;
    let mut total = 0.0f64;
    let mut any = false;
    for line in text.lines() {
        let mut parts = line.split(',').map(|p| p.trim());
        if let (Some(f), Some(t)) = (parts.next(), parts.next()) {
            if let (Ok(f), Ok(t)) = (f.parse::<f64>(), t.parse::<f64>()) {
                free += f;
                total += t;
                any = true;
            }
        }
    }
    any.then_some((free, total))
}

pub fn device() -> &'static str {
    // cuda when nvidia-smi answers — rocm/mlx probing lands with the
    // platform-specific adapters; cpu is the honest floor
    if vram_mb().is_some() {
        "cuda"
    } else {
        "cpu"
    }
}

pub fn machine_block() -> Value {
    let (mem_free, mem_total) = memory_mb();
    let mut m = json!({ "device": device() });
    if let Some(v) = mem_free {
        m["mem_free_mb"] = json!(v);
    }
    if let Some(v) = mem_total {
        m["mem_total_mb"] = json!(v);
    }
    if let Some((free, total)) = vram_mb() {
        m["vram_free_mb"] = json!(free);
        m["vram_total_mb"] = json!(total);
    }
    m
}
