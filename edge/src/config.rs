//! Edge configuration — env-compatible with the python mesh-server where
//! the names overlap, so deployments can swap binaries without re-keying
//! their compose/systemd units.

use anyhow::{bail, Context, Result};
use std::net::IpAddr;
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct Config {
    pub host: IpAddr,
    pub port: u16,
    /// bearer key — mandatory on non-loopback binds (fail-closed, §1 of
    /// docs/sidecar-contract.md)
    pub api_key: Option<String>,
    /// directory scanned for *.gguf weights — one llama.cpp child serves
    /// one model at a time, the edge swaps on demand
    pub model_dir: PathBuf,
    /// llama-server binary — auto-detected from PATH when unset
    pub llama_bin: PathBuf,
    /// port the supervised llama-server child listens on (loopback only)
    pub child_port: u16,
    /// llama.cpp --parallel slots
    pub parallel: u32,
    /// llama.cpp -ngl (-1 = all layers on gpu)
    pub gpu_layers: i32,
    /// llama.cpp --ctx-size per the model catalog default
    pub ctx_size: u32,
    /// vllm CLI — explicit EDGE_VLLM_BIN or PATH probe result; None means
    /// the vllm lane is unavailable on this host and safetensors models
    /// report unavailable instead of failing at spawn
    pub vllm_bin: Option<PathBuf>,
    /// --gpu-memory-utilization (vllm pre-allocates weights+kv+graphs in
    /// one budget — same semantics as the python sidecar)
    pub vllm_gpu_util: f32,
    /// --kv-cache-dtype override; empty = engine default. fp8 halving is
    /// the documented capacity lever but quality-unsafe without scales —
    /// explicit operator opt-in only
    pub vllm_kv_dtype: String,
    /// --enforce-eager: skip cuda graphs (less vram, slower decode)
    pub vllm_enforce_eager: bool,
    /// --tool-call-parser value (model-family specific — qwen3 etc).
    /// when set, --enable-auto-tool-choice is emitted alongside
    pub vllm_tool_parser: String,
    /// operator escape hatch for the dozens of engine knobs v1 does not
    /// model individually (speculative config, compilation config…) —
    /// whitespace-split verbatim onto the spawn argv
    pub vllm_extra_args: Vec<String>,
}

impl Config {
    pub fn from_env() -> Result<Self> {
        let host: IpAddr = std::env::var("MESH_HOST")
            .or_else(|_| std::env::var("EDGE_HOST"))
            .unwrap_or_else(|_| "127.0.0.1".into())
            .parse()
            .context("MESH_HOST/EDGE_HOST is not a valid ip")?;
        let port: u16 = std::env::var("MESH_PORT")
            .or_else(|_| std::env::var("EDGE_PORT"))
            .unwrap_or_else(|_| "8765".into())
            .parse()
            .context("MESH_PORT/EDGE_PORT is not a valid port")?;
        let api_key = std::env::var("MESH_API_KEY")
            .ok()
            .filter(|k| !k.is_empty());

        // fail-closed: a public bind without a key must never come up —
        // the python sidecar enforces the same rule at startup
        if !host.is_loopback() && api_key.is_none() {
            bail!(
                "refusing to bind {host} without MESH_API_KEY — \
                 non-loopback sidecars fail closed (contract §1)"
            );
        }

        let model_dir = std::env::var("EDGE_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("models"));
        let llama_bin = std::env::var("EDGE_LLAMA_BIN")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("llama-server"));
        let child_port: u16 = std::env::var("EDGE_CHILD_PORT")
            .unwrap_or_else(|_| "8766".into())
            .parse()
            .unwrap_or(8766);
        let parallel: u32 = std::env::var("MESH_LLM_PARALLEL")
            .unwrap_or_else(|_| "1".into())
            .parse()
            .unwrap_or(1);
        let gpu_layers: i32 = std::env::var("MESH_LLM_GPU_LAYERS")
            .unwrap_or_else(|_| "-1".into())
            .parse()
            .unwrap_or(-1);
        let ctx_size: u32 = std::env::var("MESH_LLM_CTX")
            .unwrap_or_else(|_| "40960".into())
            .parse()
            .unwrap_or(40960);

        // vllm lane: explicit env first, then a PATH probe — absence is
        // not an error, it just disables the safetensors lane honestly
        let vllm_bin = std::env::var("EDGE_VLLM_BIN")
            .map(PathBuf::from)
            .ok()
            .filter(|p| p.exists())
            .or_else(|| {
                std::process::Command::new("sh")
                    .args(["-c", "command -v vllm"])
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .and_then(|o| {
                        let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
                        if s.is_empty() { None } else { Some(PathBuf::from(s)) }
                    })
            });
        let vllm_gpu_util: f32 = std::env::var("MESH_LLM_VLLM_GPU_UTIL")
            .unwrap_or_else(|_| "0.90".into())
            .parse()
            .unwrap_or(0.90);
        let vllm_kv_dtype = std::env::var("MESH_LLM_VLLM_KV_DTYPE").unwrap_or_default();
        let vllm_enforce_eager = std::env::var("MESH_LLM_VLLM_ENFORCE_EAGER")
            .is_ok_and(|v| matches!(v.as_str(), "1" | "true" | "yes"));
        let vllm_tool_parser = std::env::var("EDGE_VLLM_TOOL_PARSER").unwrap_or_default();
        let vllm_extra_args = std::env::var("EDGE_VLLM_EXTRA_ARGS")
            .unwrap_or_default()
            .split_whitespace()
            .map(|s| s.to_string())
            .collect();

        Ok(Self {
            host,
            port,
            api_key,
            model_dir,
            llama_bin,
            child_port,
            parallel,
            gpu_layers,
            ctx_size,
            vllm_bin,
            vllm_gpu_util,
            vllm_kv_dtype,
            vllm_enforce_eager,
            vllm_tool_parser,
            vllm_extra_args,
        })
    }
}
