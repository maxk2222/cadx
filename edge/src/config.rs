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
        })
    }
}
