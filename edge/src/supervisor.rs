//! llm-server child supervision — the python sidecar's adapter pattern
//! ported honestly: one child serves one model at a time; a request for a
//! different runnable model swaps the child (kill+spawn+wait-ready).
//! Two backends share the contract: llama.cpp for *.gguf files, vllm for
//! safetensors checkpoint directories (the throughput-default on cuda —
//! continuous batching + fp4 kernels vs llama.cpp's fixed slots).
//! Concurrency: a single tokio mutex serializes load decisions — parallel
//! completions for the SAME model multiplex through the child itself.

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Llama,
    Vllm,
}

impl Backend {
    pub fn label(self) -> &'static str {
        match self {
            Backend::Llama => "llama.cpp",
            Backend::Vllm => "vllm",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelEntry {
    pub id: String,
    pub path: PathBuf,
    pub backend: Backend,
}


/// honest vision detection for safetensors checkpoints: the config.json
/// carries a vision_config / vision tower declaration when the model is
/// multimodal — claiming vision without it sends image requests to a
/// text-only engine, the exact overclaiming failure the contract forbids
pub fn checkpoint_has_vision(dir: &std::path::Path) -> bool {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    text.contains("\"vision_config\"") || text.contains("\"vision_tower\"")
}

pub struct Supervisor {
    cfg: Config,
    rtcfg: StdArc<RuntimeCfg>,
    inner: Mutex<State>,
}

struct State {
    child: Option<Child>,
    loaded_model: Option<String>,
}



/// llama.cpp feature probe — flags churn across builds (the python sidecar
/// probes the same way), so embedding support is detected from --help instead
/// of assumed. failure to probe means do-not-pass: a spawn dying on an
/// unknown flag would take the whole lane down for a capability kiara barely
/// consumes. runs once per model load (~20ms for --help), no caching needed.
fn probe_llama_flag(bin: &std::path::Path, flag: &str) -> bool {
    std::process::Command::new(bin)
        .arg("--help")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .map(|o| {
            let mut text = String::from_utf8_lossy(&o.stdout).into_owned();
            text.push_str(&String::from_utf8_lossy(&o.stderr));
            text.contains(flag)
        })
        .unwrap_or(false)
}

/// vllm tool-call parser preference — mirrors the python mesh adapter:
/// qwen3_xml is what the Qwen3.8 field reports settled on, hermes covers
/// the older qwen/llama family. Probed against `vllm serve --help` output
/// (>=0.34 hides flags behind --help=all) because valid parser names are a
/// registry keyed by vllm version — hardcoding one breaks upgrades.
const VLLM_TOOL_PARSER_PREFERENCE: &[&str] = &["qwen3_xml", "qwen3_coder", "hermes"];

fn probe_vllm_tool_parser(bin: &std::path::Path) -> Option<String> {
    use std::sync::OnceLock;
    static CACHE: OnceLock<Option<String>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            // --help=all first (vllm >=0.34 group-summarizes plain --help),
            // plain --help as fallback for old versions
            for args in [["serve", "--help=all"], ["serve", "--help"]] {
                let out = std::process::Command::new(bin)
                    .args(args)
                    .stdin(Stdio::null())
                    .stderr(Stdio::null())
                    .output();
                if let Ok(o) = out {
                    let text = String::from_utf8_lossy(&o.stdout);
                    for parser in VLLM_TOOL_PARSER_PREFERENCE {
                        if text.contains(parser) {
                            return Some((*parser).to_string());
                        }
                    }
                }
            }
            None
        })
        .clone()
}


/// Kill the child's whole process group, then reap the direct child.
/// `child.kill()` alone only reaches the frontend process — vllm's
/// EngineCore worker is a grandchild (spawned via multiprocessing, then
/// reparented to init when the frontend dies) and keeps its CUDA context
/// alive: observed live on kiara-dev as gigabytes of orphan VRAM after a
/// SIGTERMed edge. The grandchild does NOT call setsid, so it stays in the
/// child's process group and killpg reaches it. Best-effort everywhere:
/// the reap-after-kill still runs on any error.
#[cfg(unix)]
async fn kill_child_tree(child: &mut tokio::process::Child) {
    if let Some(pid) = child.id() {
        // negative pid = the process group the child leads (process_group(0)
        // at spawn); SIGKILL because a graceful SIGTERM of a cuda process
        // tree regularly wedges in driver cleanup
        unsafe { libc::killpg(pid as libc::pid_t, libc::SIGKILL) };
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

#[cfg(not(unix))]
async fn kill_child_tree(child: &mut tokio::process::Child) {
    let _ = child.kill().await;
    let _ = child.wait().await;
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

    /// scan the model dir for servable weights — ids are file stems for
    /// gguf, directory names for safetensors; either way the request
    /// body's `model` field names exactly this id. two lanes:
    ///   - *.gguf files directly under model_dir → llama.cpp
    ///   - subdirectories holding config.json + at least one *.safetensors
    ///     → vllm (the HF checkpoint layout)
    pub fn scan_models(&self) -> Vec<ModelEntry> {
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
                        out.push(ModelEntry {
                            id: stem.to_string(),
                            path: p,
                            backend: Backend::Llama,
                        });
                    }
                } else if p.is_dir() {
                    let has_config = p.join("config.json").exists();
                    let has_weights = std::fs::read_dir(&p).is_ok_and(|rd2| {
                        rd2.flatten().any(|e2| {
                            e2.path().extension().is_some_and(|e| e == "safetensors")
                        })
                    });
                    if has_config && has_weights {
                        if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                            out.push(ModelEntry {
                                id: name.to_string(),
                                path: p,
                                backend: Backend::Vllm,
                            });
                        }
                    }
                }
            }
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        // same id offered by both lanes (foo.gguf next to foo/) — vllm
        // wins: it is the throughput-default backend on cuda and the
        // deployment story stages safetensors for exactly that reason.
        // first-wins after the sort, so partition order decides: vllm
        // entries sort before llama ones for equal ids by construction
        // below
        out.sort_by(|a, b| {
            a.id.cmp(&b.id).then_with(|| {
                match (a.backend, b.backend) {
                    (Backend::Vllm, Backend::Llama) => std::cmp::Ordering::Less,
                    (Backend::Llama, Backend::Vllm) => std::cmp::Ordering::Greater,
                    _ => std::cmp::Ordering::Equal,
                }
            })
        });
        out.dedup_by(|next, prev| {
            if next.id == prev.id {
                // prev keeps the slot — next is the shadowed duplicate
                tracing::warn!(
                    id = %next.id,
                    shadowed = next.backend.label(),
                    preferred = prev.backend.label(),
                    "model id offered by both lanes — vllm precedence"
                );
                true
            } else {
                false
            }
        });
        out
    }

    /// the multimodal projector paired with this model dir, if exactly
    /// pair the mmproj companion for ONE specific model — llama.cpp vision
    /// serving needs --mmproj at spawn, and a wrong projector is worse than
    /// none: observed in production, a dir-global "exactly one exists" rule
    /// attached the 27B vision tower's mmproj to a text-only 0.6b, and
    /// llama-server died on every load ("failed to load multimodal model").
    ///
    /// pairing rules, in order:
    /// 1. name affinity — strip the mmproj marker, separators and dtype
    ///    tokens (bf16/f16/f32/q8_0 …): if the remaining significant stem
    ///    is non-empty and appears in the model stem (or the model stem in
    ///    it), the projector belongs to this model family. unambiguous
    ///    even in multi-model dirs.
    /// 2. singleton fallback — exactly one mmproj AND exactly one gguf
    ///    model in the whole dir: the 1:1 case needs no name evidence.
    /// 3. anything else (generic projector like `mmproj-BF16.gguf` in a
    ///    multi-model dir, or several candidates) pairs NOTHING — honest
    ///    degradation beats a broken spawn.
    /// whether the llama lane can actually serve embeddings right now:
    /// the binary must probe-positive for BOTH flags (pair-gate like the
    /// spawn) and at least one gguf model must be present — otherwise the
    /// caps advertisement would be the overclaim the audit killed. the
    /// vllm lane never counts: generative checkpoints don't serve
    /// embeddings regardless of version.
    pub fn embeddings_capable(&self) -> bool {
        let probes = probe_llama_flag(&self.cfg.llama_bin, "--embeddings")
            && probe_llama_flag(&self.cfg.llama_bin, "--pooling");
        probes && self.scan_models().iter().any(|m| m.backend == Backend::Llama)
    }

    pub fn scan_mmproj_for(&self, model: &ModelEntry) -> Option<PathBuf> {
        let mut projs: Vec<PathBuf> = vec![];
        let mut gguf_models = 0usize;
        if let Ok(rd) = std::fs::read_dir(&self.cfg.model_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if !p.extension().is_some_and(|e| e == "gguf") {
                    continue;
                }
                let stem = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_lowercase();
                if stem.starts_with("mmproj") {
                    projs.push(p);
                } else {
                    gguf_models += 1;
                }
            }
        }
        if projs.is_empty() {
            return None;
        }
        // rule 1: name affinity. dtype markers carry no model evidence —
        // a projector named mmproj-BF16 pairs with nothing by itself
        let dtype_tokens = ["bf16", "f16", "f32", "q8", "q8_0", "q4", "q4_0", "q4k", "iq4"];
        let model_stem = model.id.to_lowercase();
        let mut affinity: Vec<PathBuf> = vec![];
        for p in &projs {
            let stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_lowercase();
            let stripped = stem
                .trim_start_matches("mmproj")
                .trim_start_matches(['-', '_', '.'])
                .to_string();
            let mut significant = stripped.clone();
            for tok in &dtype_tokens {
                significant = significant
                    .replace(&format!("-{tok}"), "")
                    .replace(&format!("_{tok}"), "")
                    .replace(&format!(".{tok}"), "");
                // bare dtype-only stem (e.g. exactly "bf16") must go empty
                if significant.trim_start_matches(['-', '_', '.']) == *tok {
                    significant = String::new();
                }
            }
            let significant = significant.trim_matches(['-', '_', '.']).to_string();
            if significant.len() >= 3
                && (model_stem.contains(&significant) || significant.contains(&model_stem))
            {
                affinity.push(p.clone());
            }
        }
        if affinity.len() == 1 {
            return affinity.pop();
        }
        if affinity.len() > 1 {
            return None; // ambiguous evidence — operator must name or remove
        }
        // rule 2: the 1:1 dir needs no name evidence
        if projs.len() == 1 && gguf_models == 1 {
            return projs.pop();
        }
        None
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
                warn!(model, "llm child died — respawning");
            }
        }

        let entry = self
            .scan_models()
            .into_iter()
            .find(|e| e.id == model)
            .with_context(|| format!("model '{model}' not found in {}", self.cfg.model_dir.display()))?;
        if entry.backend == Backend::Vllm && self.cfg.vllm_bin.is_none() {
            bail!(
                "model '{model}' is a safetensors checkpoint but no vllm binary is available —                  set EDGE_VLLM_BIN or install vllm onto PATH"
            );
        }

        // swap: stop the old resident before spawning — llama.cpp allocates
        // its full VRAM share up front, two residents never coexist
        if let Some(mut child) = st.child.take() {
            info!(old = ?st.loaded_model, "unloading resident model");
            kill_child_tree(&mut child).await;
        }
        st.loaded_model = None;

        info!(model, backend = entry.backend.label(), "loading llm child");
        // next_model_load knobs: the overlay values are read AT SPAWN —
        // a mid-generation config write never mutates the running child,
        // it applies to the next load exactly as the contract labels it
        let (ctx_size, parallel, gpu_layers) = (
            self.rtcfg.effective_ctx(),
            self.rtcfg.effective_parallel(),
            self.rtcfg.effective_gpu_layers(),
        );
        let mut cmd = match entry.backend {
            Backend::Llama => {
                let mut cmd = Command::new(&self.cfg.llama_bin);
                cmd.arg("--model")
                    .arg(&entry.path)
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
                // vision: the projector is paired per-model (name affinity
                // or the unambiguous 1:1 dir) — see scan_mmproj_for; the
                // capability bit in /v1/models reads the same decision so
                // the surface never overclaims
                if let Some(mmproj) = self.scan_mmproj_for(&entry) {
                    cmd.arg("--mmproj").arg(mmproj);
                }
                // embeddings: the caps surface claims them — pass the flag
                // when the binary knows it rather than 501ing every call.
                // generative models pool their hidden state, which is what
                // the python sidecar serves too
                // pair-gated like the python adapter: causal-lm weights
                // default pooling to 'none', which is not OAI-compatible —
                // embeddings without --pooling support would 400 every call,
                // so honest absence beats a wrong-shaped surface. `last` is
                // the standard final-hidden-state pooling for generative
                // models and harmless for the rare true embedding model.
                if probe_llama_flag(&self.cfg.llama_bin, "--embeddings")
                    && probe_llama_flag(&self.cfg.llama_bin, "--pooling")
                {
                    cmd.arg("--embeddings");
                    cmd.arg("--pooling").arg("last");
                }
                cmd
            }
            Backend::Vllm => {
                let bin = self.cfg.vllm_bin.clone().expect("vllm presence checked above");
                // explicit env override wins; otherwise probe the binary's
                // parser registry like the python adapter does — valid parser
                // names are versioned so hardcoding one breaks other installs
                let tool_parser = if !self.cfg.vllm_tool_parser.is_empty() {
                    Some(self.cfg.vllm_tool_parser.clone())
                } else {
                    probe_vllm_tool_parser(&bin)
                };
                let mut cmd = Command::new(bin);
                cmd.arg("serve")
                    .arg(&entry.path)
                    // the served name is the edge-local id, not the path —
                    // clients name the same id they listed, matching the
                    // gguf lane's contract exactly
                    .arg("--served-model-name")
                    .arg(&entry.id)
                    .arg("--host")
                    .arg("127.0.0.1")
                    .arg("--port")
                    .arg(self.cfg.child_port.to_string())
                    // vllm's max-model-len is the REAL per-request bound
                    // (continuous batching preempts instead of slicing a
                    // shared pool) — the same semantics the python sidecar
                    // documents, so ctx maps unshared here
                    .arg("--max-model-len")
                    .arg(ctx_size.to_string())
                    .arg("--gpu-memory-utilization")
                    .arg(format!("{:.2}", self.cfg.vllm_gpu_util));
                if parallel > 1 {
                    cmd.arg("--max-num-seqs").arg(parallel.to_string());
                }
                if !self.cfg.vllm_kv_dtype.is_empty() {
                    cmd.arg("--kv-cache-dtype").arg(&self.cfg.vllm_kv_dtype);
                }
                if self.cfg.vllm_enforce_eager {
                    cmd.arg("--enforce-eager");
                }
                if let Some(parser) = tool_parser {
                    cmd.arg("--enable-auto-tool-choice")
                        .arg("--tool-call-parser")
                        .arg(parser);
                }
                for extra in &self.cfg.vllm_extra_args {
                    cmd.arg(extra);
                }
                cmd
            }
        };
        cmd
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            // own process group: vllm's EngineCore is a grandchild (reparented
            // on parent death but NOT setsid — it stays in the group) so only
            // group-level kills reap the whole tree; see kill_child_tree
            .process_group(0)
            // the child must not outlive the edge — dropping the supervisor
            // takes the whole process group with it
            .kill_on_drop(true);
        let child = cmd.spawn().context("spawning llm server child failed")?;
        st.child = Some(child);

        // wait-ready: llama-server answers /health (or /v1/models on old
        // builds) once weights are mmap'd — poll bounded, then fail honest
        let deadline = Instant::now() + Duration::from_secs(600);
        let client = reqwest::Client::new();
        let url = format!("http://127.0.0.1:{}/health", self.cfg.child_port);
        loop {
            if let Some(c) = st.child.as_mut() {
                if let Some(status) = c.try_wait().ok().flatten() {
                    bail!("llm child exited during load: {status}");
                }
            }
            match client.get(&url).send().await {
                Ok(r) if r.status().is_success() => break,
                _ if Instant::now() > deadline => {
                    bail!("llm child did not become ready within 600s");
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
            kill_child_tree(&mut child).await;
        }
        st.loaded_model = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_dir() -> PathBuf {
        // unique per invocation — cargo runs tests on parallel threads and
        // a pid-keyed dir makes neighbors delete each other's fixtures
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "edge-test-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn cfg_with(dir: &std::path::Path) -> Config {
        Config {
            host: "127.0.0.1".parse().unwrap(),
            port: 0,
            api_key: None,
            model_dir: dir.to_path_buf(),
            llama_bin: PathBuf::from("llama-server"),
            child_port: 0,
            parallel: 1,
            gpu_layers: -1,
            ctx_size: 4096,
            vllm_bin: Some(PathBuf::from("/usr/bin/vllm")),
            vllm_gpu_util: 0.9,
            vllm_kv_dtype: String::new(),
            vllm_enforce_eager: false,
            vllm_tool_parser: String::new(),
            vllm_extra_args: vec![],
        }
    }

    #[test]
    fn scan_discovers_both_lanes_honestly() {
        let dir = fixture_dir();
        // gguf lane
        std::fs::write(dir.join("qwen3-small.gguf"), b"GGUF").unwrap();
        // mmproj must never list as a model
        std::fs::write(dir.join("mmproj-qwen3.gguf"), b"GGUF").unwrap();
        // vllm lane: config.json + safetensors in a subdirectory
        let ckpt = dir.join("daisyrose-27b-nvfp4");
        std::fs::create_dir_all(&ckpt).unwrap();
        std::fs::write(ckpt.join("config.json"), b"{}").unwrap();
        std::fs::write(ckpt.join("model-00001-of-00006.safetensors"), b"x").unwrap();
        // a directory WITHOUT weights is not a model
        let incomplete = dir.join("partial-download");
        std::fs::create_dir_all(&incomplete).unwrap();
        std::fs::write(incomplete.join("config.json"), b"{}").unwrap();

        let sup = {
            let rtcfg = crate::rtcfg::RuntimeCfg::load(&dir, 4096, 1, -1).unwrap();
            Supervisor::new(cfg_with(&dir), std::sync::Arc::new(rtcfg))
        };
        let entries = sup.scan_models();
        let ids: Vec<_> = entries.iter().map(|e| (e.id.as_str(), e.backend)).collect();
        assert_eq!(ids.len(), 2, "mmproj + incomplete dirs excluded: {ids:?}");
        assert!(ids.contains(&("qwen3-small", Backend::Llama)));
        assert!(ids.contains(&("daisyrose-27b-nvfp4", Backend::Vllm)));

        // same id in both lanes — vllm shadows llama (throughput-default)
        std::fs::write(dir.join("daisyrose-27b-nvfp4.gguf"), b"GGUF").unwrap();
        let entries2 = {
            let rtcfg2 = crate::rtcfg::RuntimeCfg::load(&dir, 4096, 1, -1).unwrap();
            Supervisor::new(cfg_with(&dir), std::sync::Arc::new(rtcfg2)).scan_models()
        };
        let dupe: Vec<_> = entries2.iter().filter(|e| e.id == "daisyrose-27b-nvfp4").collect();
        assert_eq!(dupe.len(), 1, "collision must dedupe: {dupe:?}");
        assert_eq!(dupe[0].backend, Backend::Vllm, "vllm wins the collision");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vision_detection_reads_checkpoint_config() {
        let dir = fixture_dir();
        let ckpt = dir.join("m");
        std::fs::create_dir_all(&ckpt).unwrap();
        std::fs::write(ckpt.join("config.json"), br#"{"architectures":["X"],"vision_config":{}}"#.as_slice()).unwrap();
        assert!(checkpoint_has_vision(&ckpt));
        std::fs::write(ckpt.join("config.json"), br#"{"architectures":["X"]}"#.as_slice()).unwrap();
        assert!(!checkpoint_has_vision(&ckpt));
        // unreadable/missing config is honest no-claim
        assert!(!checkpoint_has_vision(&dir.join("nonexistent")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn kill_child_tree_reaches_grandchildren() {
        // the vllm failure shape live on kiara-dev: the direct child (here a
        // shell) forks a grandchild that survives the child's own death —
        // only a process-GROUP kill reaps it. spawn mirrors production:
        // process_group(0) makes the child a group leader.
        let mut child = tokio::process::Command::new("sh")
            .arg("-c")
            .arg("sleep 3000 & echo $! > /tmp/kiara-edge-test-grandchild.pid; wait")
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sh");
        // let the shell fork the grandchild + write its pid
        for _ in 0..50 {
            if std::path::Path::new("/tmp/kiara-edge-test-grandchild.pid").exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        }
        let grandchild_pid: i32 = std::fs::read_to_string("/tmp/kiara-edge-test-grandchild.pid")
            .expect("grandchild pid file")
            .trim()
            .parse()
            .expect("numeric pid");
        let alive = |pid: i32| unsafe { libc::kill(pid, 0) } == 0;
        assert!(alive(grandchild_pid), "grandchild running before kill");

        kill_child_tree(&mut child).await;

        // reap timing is async on the kernel side — poll briefly
        let mut reaped = false;
        for _ in 0..50 {
            // kill(pid,0) succeeds for zombies too — the grandchild is a
            // zombie-or-dead either way once init reaps it; both prove the
            // signal landed. ESRCH means fully gone.
            if !alive(grandchild_pid) {
                reaped = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        }
        let _ = std::fs::remove_file("/tmp/kiara-edge-test-grandchild.pid");
        assert!(reaped, "grandchild must die with the group, not orphan");
    }


    fn write_file(dir: &std::path::Path, name: &str) {
        std::fs::write(dir.join(name), b"x").unwrap();
    }

    fn model_entry(id: &str, dir: &std::path::Path) -> ModelEntry {
        ModelEntry {
            id: id.to_string(),
            path: dir.join(format!("{id}.gguf")),
            backend: Backend::Llama,
        }
    }

    /// the exact production failure shape from the 2026-12-14 audit:
    /// mmproj-BF16.gguf (the 27B vision tower's projector, dtype-only name)
    /// sitting next to a TEXT-ONLY model must pair NOTHING — before the fix
    /// it attached to every model and llama-server died on every spawn.
    #[test]
    fn mmproj_dtype_only_name_pairs_nothing_in_multimodel_dir() {
        let dir = fixture_dir();
        write_file(&dir, "qwen3-0.6b-q8.gguf");
        write_file(&dir, "Qwen3.8-27B-UD-Q4_K_M.gguf");
        write_file(&dir, "mmproj-BF16.gguf");
        let rt = crate::rtcfg::RuntimeCfg::load(&dir, 4096, 1, -1).unwrap();
        let sup = Supervisor::new(cfg_with(&dir), std::sync::Arc::new(rt));
        for id in ["qwen3-0.6b-q8", "Qwen3.8-27B-UD-Q4_K_M"] {
            let entry = model_entry(id, &dir);
            assert!(
                sup.scan_mmproj_for(&entry).is_none(),
                "generic dtype-only projector must never attach to {id}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mmproj_name_affinity_pairs_in_multimodel_dir() {
        let dir = fixture_dir();
        write_file(&dir, "qwen3-0.6b-q8.gguf");
        write_file(&dir, "qwen3vl-8b-q8.gguf");
        // community naming: mmproj-<model>-<dtype>.gguf — affinity by stem
        write_file(&dir, "mmproj-qwen3vl-8b-f16.gguf");
        write_file(&dir, "mmproj-BF16.gguf"); // noise: must not disturb
        let rt = crate::rtcfg::RuntimeCfg::load(&dir, 4096, 1, -1).unwrap();
        let sup = Supervisor::new(cfg_with(&dir), std::sync::Arc::new(rt));
        let vl = model_entry("qwen3vl-8b-q8", &dir);
        let text = model_entry("qwen3-0.6b-q8", &dir);
        let paired = sup.scan_mmproj_for(&vl);
        assert!(
            paired.is_some_and(|p| p.ends_with("mmproj-qwen3vl-8b-f16.gguf")),
            "affinity pairs the matching projector"
        );
        assert!(
            sup.scan_mmproj_for(&text).is_none(),
            "text model stays clean even with projectors present"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mmproj_singleton_dir_pairs_without_name_evidence() {
        let dir = fixture_dir();
        write_file(&dir, "onevisionmodel.gguf");
        write_file(&dir, "mmproj-BF16.gguf");
        let rt = crate::rtcfg::RuntimeCfg::load(&dir, 4096, 1, -1).unwrap();
        let sup = Supervisor::new(cfg_with(&dir), std::sync::Arc::new(rt));
        let entry = model_entry("onevisionmodel", &dir);
        assert!(
            sup.scan_mmproj_for(&entry).is_some(),
            "1:1 dir is unambiguous — pairing needs no name match"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }


    fn fake_llama_bin(dir: &std::path::Path, help: &str) -> PathBuf {
        let bin = dir.join("llama-server-fake");
        std::fs::write(&bin, format!("#!/bin/sh\necho '{}'", help)).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        bin
    }

    #[test]
    fn embeddings_capable_follows_probe_and_model_presence() {
        let dir = fixture_dir();
        let mut cfg = cfg_with(&dir);
        // gguf vorhanden + beide flags probed → true
        std::fs::write(dir.join("m.gguf"), b"x").unwrap();
        cfg.llama_bin = fake_llama_bin(&dir, "--embeddings --pooling --ctx-size");
        let sup = Supervisor::new(cfg.clone(), std::sync::Arc::new(crate::rtcfg::RuntimeCfg::load(&dir, 4096, 1, -1).unwrap()));
        assert!(sup.embeddings_capable());

        // nur --embeddings ohne --pooling → ehrlich false (pair-gate)
        let dir2 = fixture_dir();
        std::fs::write(dir2.join("m.gguf"), b"x").unwrap();
        let mut cfg2 = cfg_with(&dir2);
        cfg2.llama_bin = fake_llama_bin(&dir2, "--embeddings --ctx-size");
        let sup2 = Supervisor::new(cfg2, std::sync::Arc::new(crate::rtcfg::RuntimeCfg::load(&dir2, 4096, 1, -1).unwrap()));
        assert!(!sup2.embeddings_capable());

        // volle probe aber kein gguf-modell → false (nichts zu embedden)
        let dir3 = fixture_dir();
        let mut cfg3 = cfg_with(&dir3);
        cfg3.llama_bin = fake_llama_bin(&dir3, "--embeddings --pooling");
        let sup3 = Supervisor::new(cfg3, std::sync::Arc::new(crate::rtcfg::RuntimeCfg::load(&dir3, 4096, 1, -1).unwrap()));
        assert!(!sup3.embeddings_capable());
    }
}

