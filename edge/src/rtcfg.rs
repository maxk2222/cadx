//! runtime-mutable config — contract §5 parity with the python sidecar:
//! an overlay json in the model dir, per-key type validation, provenance
//! (overlay/env/default) and `applies` semantics ("immediate" vs
//! "next_model_load"). The overlay file is even the SAME file
//! (`server_config.json`) so a host can swap python<->rust binaries
//! without losing operator tuning.
//!
//! Scope note: the python sidecar carries ~30 keys; the edge implements
//! the subset its supervisor/admission actually wires. Unknown keys are
//! rejected with 422 exactly like python — typo protection beats silent
//! no-ops, and the honest answer for unsupported knobs is an error, not
//! a pretend-write.

use anyhow::{Context, Result};
use serde_json::{json, Map, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::sync::RwLock;

/// key → (type tag, applies). type drives coercion exactly like python:
/// bool strict, int rejects bool/float-nonintegral, float accepts
/// int|float, string trimmed.
const KEYS: &[(&str, &str, &str)] = &[
    ("llm_ctx", "int", "next_model_load"),
    ("llm_parallel", "int", "next_model_load"),
    ("llm_gpu_layers", "int", "next_model_load"),
    ("llm_max_concurrent", "int", "immediate"),
    ("llm_queue_wait_s", "float", "immediate"),
];

fn key_meta(key: &str) -> Option<(&'static str, &'static str)> {
    KEYS.iter()
        .find(|(k, _, _)| *k == key)
        .map(|(_, t, a)| (*t, *a))
}

/// process-wide runtime state carved out of the startup Config plus the
/// persisted overlay — single source both for spawn-time knob reads
/// (supervisor) and immediate admission reads (proxy).
pub struct RuntimeCfg {
    pub overlay_path: PathBuf,
    overlay: RwLock<Map<String, Value>>,
    // env fallbacks captured once at startup
    env_ctx: u32,
    env_parallel: u32,
    env_gpu_layers: i32,
    env_max_concurrent: usize,
    env_queue_wait_s: f64,
    // immediate-application live values — Arc-shared so the admission
    // registry reads the same cell the overlay writes
    max_concurrent: Arc<AtomicUsize>,
    queue_wait_ms: Arc<AtomicU64>,
}

impl RuntimeCfg {
    pub fn load(
        model_dir: &std::path::Path,
        env_ctx: u32,
        env_parallel: u32,
        env_gpu_layers: i32,
    ) -> Result<Self> {
        let overlay_path = model_dir.join("server_config.json");
        let overlay: Map<String, Value> = match std::fs::read_to_string(&overlay_path) {
            Ok(text) => serde_json::from_str::<Value>(&text)
                .context("server_config.json is not valid json")?
                .as_object()
                .cloned()
                .unwrap_or_default(),
            Err(_) => Map::new(),
        };
        let env_max_concurrent: usize = std::env::var("MESH_LLM_MAX_CONCURRENT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        let env_queue_wait_s: f64 = std::env::var("MESH_LLM_QUEUE_WAIT_S")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(30.0);
        let rc = Self {
            overlay_path,
            overlay: RwLock::new(overlay),
            env_ctx,
            env_parallel,
            env_gpu_layers,
            env_max_concurrent,
            env_queue_wait_s,
            max_concurrent: Arc::new(AtomicUsize::new(0)),
            queue_wait_ms: Arc::new(AtomicU64::new(0)),
        };
        // seed the live immediate values from the effective resolution
        rc.max_concurrent
            .store(rc.effective_max_concurrent(), Ordering::SeqCst);
        rc.queue_wait_ms.store(
            (rc.effective_queue_wait_s() * 1000.0) as u64,
            Ordering::SeqCst,
        );
        Ok(rc)
    }

    pub fn max_concurrent_shared(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.max_concurrent)
    }

    pub fn queue_wait_ms_shared(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.queue_wait_ms)
    }

    fn overlay_get(&self, key: &str) -> Option<Value> {
        self.overlay.read().ok()?.get(key).cloned()
    }

    fn effective_i64(&self, key: &str, env_val: i64) -> i64 {
        self.overlay_get(key)
            .and_then(|v| v.as_i64())
            .unwrap_or(env_val)
    }

    pub fn effective_ctx(&self) -> u32 {
        self.effective_i64("llm_ctx", self.env_ctx as i64) as u32
    }
    pub fn effective_parallel(&self) -> u32 {
        self.effective_i64("llm_parallel", self.env_parallel as i64)
            .max(1) as u32
    }
    pub fn effective_gpu_layers(&self) -> i32 {
        self.effective_i64("llm_gpu_layers", self.env_gpu_layers as i64) as i32
    }
    pub fn effective_max_concurrent(&self) -> usize {
        self.effective_i64("llm_max_concurrent", self.env_max_concurrent as i64)
            .max(1) as usize
    }
    pub fn effective_queue_wait_s(&self) -> f64 {
        self.overlay_get("llm_queue_wait_s")
            .and_then(|v| v.as_f64())
            .unwrap_or(self.env_queue_wait_s)
    }

    fn source_of(&self, key: &str, env_name: &str) -> &'static str {
        if self.overlay.read().ok().is_some_and(|o| o.contains_key(key)) {
            "overlay"
        } else if std::env::var(env_name).is_ok_and(|v| !v.is_empty()) {
            "env"
        } else {
            "default"
        }
    }

    /// GET /v1/config shape — mirrors python: {"config": {key: {value,
    /// applies, source}}, "overlay_path": str}
    pub fn view(&self) -> Value {
        let env_names: &[(&str, &str)] = &[
            ("llm_ctx", "MESH_LLM_CTX"),
            ("llm_parallel", "MESH_LLM_PARALLEL"),
            ("llm_gpu_layers", "MESH_LLM_GPU_LAYERS"),
            ("llm_max_concurrent", "MESH_LLM_MAX_CONCURRENT"),
            ("llm_queue_wait_s", "MESH_LLM_QUEUE_WAIT_S"),
        ];
        let mut cfg = Map::new();
        for (key, env_name) in env_names {
            let (_, applies) = key_meta(key).unwrap();
            let value = match *key {
                "llm_ctx" => json!(self.effective_ctx()),
                "llm_parallel" => json!(self.effective_parallel()),
                "llm_gpu_layers" => json!(self.effective_gpu_layers()),
                "llm_max_concurrent" => json!(self.effective_max_concurrent()),
                "llm_queue_wait_s" => json!(self.effective_queue_wait_s()),
                _ => unreachable!(),
            };
            cfg.insert(
                key.to_string(),
                json!({
                    "value": value,
                    "applies": applies,
                    "source": self.source_of(key, env_name),
                }),
            );
        }
        json!({
            "config": cfg,
            "overlay_path": self.overlay_path.display().to_string(),
        })
    }

    /// PUT /v1/config — validate each key, null deletes (env/default
    /// applies again), persist atomically, apply immediate keys live.
    /// Unknown keys → 422 with the same honesty as python.
    pub fn patch(&self, patch: &Map<String, Value>) -> Result<Value, (u16, String)> {
        let unknown: Vec<&str> = patch
            .keys()
            .filter(|k| key_meta(k).is_none())
            .map(|k| k.as_str())
            .collect();
        if !unknown.is_empty() {
            return Err((
                422,
                format!(
                    "unknown config key(s): {} — the edge implements {{{}}}",
                    unknown.join(", "),
                    KEYS.iter().map(|(k, _, _)| *k).collect::<Vec<_>>().join(", ")
                ),
            ));
        }
        // validate everything before mutating — a half-applied patch is
        // worse than a rejected one
        let mut coerced: Vec<(String, Option<Value>)> = vec![];
        for (key, value) in patch {
            if value.is_null() {
                coerced.push((key.clone(), None));
                continue;
            }
            let (typ, _) = key_meta(key).unwrap();
            let v = coerce(typ, value).map_err(|e| (422, format!("'{key}': {e}")))?;
            coerced.push((key.clone(), Some(v)));
        }
        {
            let mut overlay = self.overlay.write().map_err(|_| (500, "lock".into()))?;
            for (key, v) in &coerced {
                match v {
                    Some(val) => {
                        overlay.insert(key.clone(), val.clone());
                    }
                    None => {
                        overlay.remove(key);
                    }
                }
            }
            persist(&self.overlay_path, &overlay).map_err(|e| (500, e.to_string()))?;
        }
        // immediate keys take effect now
        self.max_concurrent
            .store(self.effective_max_concurrent(), Ordering::SeqCst);
        self.queue_wait_ms.store(
            (self.effective_queue_wait_s() * 1000.0) as u64,
            Ordering::SeqCst,
        );
        Ok(self.view())
    }
}

fn coerce(typ: &str, value: &Value) -> Result<Value, String> {
    match typ {
        "int" => {
            if value.is_boolean() {
                return Err("expects an integer".into());
            }
            if let Some(i) = value.as_i64() {
                return Ok(json!(i));
            }
            if let Some(f) = value.as_f64() {
                if f.fract() == 0.0 {
                    return Ok(json!(f as i64));
                }
            }
            Err("expects an integer".into())
        }
        "float" => {
            if value.is_boolean() {
                return Err("expects a number".into());
            }
            value
                .as_f64()
                .map(|f| json!(f))
                .ok_or_else(|| "expects a number".into())
        }
        _ => Err("internal type tag".into()),
    }
}

/// atomic replace — write tmp + rename, same pattern as the python side
fn persist(path: &PathBuf, overlay: &Map<String, Value>) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&Value::Object(overlay.clone()))?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}
