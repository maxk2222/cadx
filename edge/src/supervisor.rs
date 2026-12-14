//! llama-server child supervision — the python sidecar's adapter pattern
//! ported honestly: one child serves one model at a time; a request for a
//! different runnable model swaps the child (kill+spawn+wait-ready).
//! Concurrency: a single tokio mutex serializes load decisions — parallel
//! completions for the SAME model multiplex through the child itself
//! (llama.cpp --parallel).

use anyhow::{bail, Context, Result};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tracing::{info, warn};

use crate::config::Config;
use crate::rtcfg::RuntimeCfg;
use std::sync::Arc as StdArc;

pub struct Supervisor {
    cfg: Config,
    rtcfg: StdArc<RuntimeCfg>,
    inner: Mutex<State>,
}

struct State {
    child: Option<Child>,
    loaded_model: Option<String>,
}

impl Supervisor {
    pub fn new(cfg: Config, rtcfg: StdArc<RuntimeCfg>) -> Arc<Self> {
        Arc::new(Self {
            cfg,
            rtcfg,
            inner: Mutex::new(State {
                child: None,
                loaded_model: None,
            }),
        })
    }

    pub async fn loaded_model(&self) -> Option<String> {
        // liveness-honest: the flag alone is stale the moment the child
        // crashes — health/model reporting must never present a corpse
        // as resident. recovery itself stays demand-driven (the next
        // ensure_loaded respawns); only the reporting is corrected here
        let mut st = self.inner.lock().await;
        if let Some(child) = st.child.as_mut() {
            if child.try_wait().ok().flatten().is_some() {
                st.loaded_model = None;
                st.child = None;
                return None;
            }
        }
        st.loaded_model.clone()
    }

    /// scan *.gguf directly under model_dir — ids are file stems, which is
    /// also what the request body's `model` field must name
    pub fn scan_models(&self) -> Vec<(String, PathBuf)> {
        let mut out = vec![];
        if let Ok(rd) = std::fs::read_dir(&self.cfg.model_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().is_some_and(|e| e == "gguf") {
                    if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                        // mmproj-*.gguf files are llama.cpp multimodal
                        // projectors — weights for the vision tower, not
                        // servable models. listing them as models invites
                        // a load that can only fail
                        if stem.to_lowercase().starts_with("mmproj") {
                            continue;
                        }
                        out.push((stem.to_string(), p));
                    }
                }
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// the multimodal projector paired with this model dir, if exactly
    /// one exists — llama.cpp vision serving needs --mmproj at spawn and
    /// there is no honest auto-pairing for multiple projectors (operator
    /// discretion required there; zero or many means none)
    pub fn scan_mmproj(&self) -> Option<PathBuf> {
        let mut found: Vec<PathBuf> = vec![];
        if let Ok(rd) = std::fs::read_dir(&self.cfg.model_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                let is_proj = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.to_lowercase().starts_with("mmproj"))
                    && p.extension().is_some_and(|e| e == "gguf");
                if is_proj {
                    found.push(p);
                }
            }
        }
        if found.len() == 1 {
            found.pop()
        } else {
            None
        }
    }

    /// guarantee: returns with the requested model loaded and the child
    /// answering, or an error the proxy maps to the honest 503 admission
    /// class. serialized by the state mutex.
    pub async fn ensure_loaded(&self, model: &str) -> Result<()> {
        let mut st = self.inner.lock().await;
        if st.loaded_model.as_deref() == Some(model) {
            if let Some(child) = st.child.as_mut() {
                if child.try_wait().ok().flatten().is_none() {
                    return Ok(()); // already serving
                }
                warn!(model, "llama-server child died — respawning");
            }
        }

        let weights = self
            .scan_models()
            .into_iter()
            .find(|(id, _)| id == model)
            .map(|(_, p)| p)
            .with_context(|| format!("model '{model}' not found in {}", self.cfg.model_dir.display()))?;

        // swap: stop the old resident before spawning — llama.cpp allocates
        // its full VRAM share up front, two residents never coexist
        if let Some(mut child) = st.child.take() {
            info!(old = ?st.loaded_model, "unloading resident model");
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
        st.loaded_model = None;

        info!(model, "loading llama-server child");
        // next_model_load knobs: the overlay values are read AT SPAWN —
        // a mid-generation config write never mutates the running child,
        // it applies to the next load exactly as the contract labels it
        let (ctx_size, parallel, gpu_layers) = (
            self.rtcfg.effective_ctx(),
            self.rtcfg.effective_parallel(),
            self.rtcfg.effective_gpu_layers(),
        );
        let mut cmd = Command::new(&self.cfg.llama_bin);
        cmd.arg("--model")
            .arg(&weights)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(self.cfg.child_port.to_string())
            .arg("--ctx-size")
            .arg(ctx_size.to_string())
            .arg("--parallel")
            .arg(parallel.to_string())
            .arg("-ngl")
            .arg(gpu_layers.to_string());
        // vision: when the model dir pairs exactly one projector, the
        // child serves multimodal — the capability bit in /v1/models
        // reads the same scan so the surface never overclaims
        if let Some(mmproj) = self.scan_mmproj() {
            cmd.arg("--mmproj").arg(mmproj);
        }
        cmd
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            // the child must not outlive the edge — dropping the supervisor
            // takes the whole process group with it (unix: killpg lands in
            // a later hardening pass; v0 relies on child.kill on swap/exit)
            .kill_on_drop(true);
        let child = cmd.spawn().context("spawning llama-server failed")?;
        st.child = Some(child);

        // wait-ready: llama-server answers /health (or /v1/models on old
        // builds) once weights are mmap'd — poll bounded, then fail honest
        let deadline = Instant::now() + Duration::from_secs(600);
        let client = reqwest::Client::new();
        let url = format!("http://127.0.0.1:{}/health", self.cfg.child_port);
        loop {
            if let Some(c) = st.child.as_mut() {
                if let Some(status) = c.try_wait().ok().flatten() {
                    bail!("llama-server exited during load: {status}");
                }
            }
            match client.get(&url).send().await {
                Ok(r) if r.status().is_success() => break,
                _ if Instant::now() > deadline => {
                    bail!("llama-server did not become ready within 600s");
                }
                _ => tokio::time::sleep(Duration::from_millis(500)).await,
            }
        }
        st.loaded_model = Some(model.to_string());
        info!(model, "model ready");
        Ok(())
    }

    /// stop the child on shutdown — kill_on_drop covers process exit, this
    /// covers graceful axum shutdown ordering
    pub async fn shutdown(&self) {
        let mut st = self.inner.lock().await;
        if let Some(mut child) = st.child.take() {
            let _ = child.kill().await;
        }
        st.loaded_model = None;
    }
}
