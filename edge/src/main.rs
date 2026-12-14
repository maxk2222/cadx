//! kiara-edge — the rust sidecar for GPU workstations. server mode:
//! drop-in replacement for the python mesh-server's LLM surface per
//! docs/sidecar-contract.md.

mod admission;
mod config;
mod guardstream;
mod link;
mod machine;
mod rtcfg;
mod supervisor;

use anyhow::Result;
use axum::{
    body::Body,
    extract::{Request, State},
    http::{header, HeaderMap, Method, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{any, get},
    Json, Router,
};
use serde_json::{json, Value};
use std::sync::Arc;
use tracing::{info, warn};

use admission::Admission;
use config::Config;
use rtcfg::RuntimeCfg;
use supervisor::Supervisor;

struct AppState {
    cfg: Config,
    sup: Arc<Supervisor>,
    rtcfg: Arc<RuntimeCfg>,
    admission: Arc<Admission>,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();

    let cfg = Config::from_env()?;
    let rtcfg = Arc::new(RuntimeCfg::load(
        &cfg.model_dir,
        cfg.ctx_size,
        cfg.parallel,
        cfg.gpu_layers,
    )?);
    let sup = Supervisor::new(cfg.clone(), rtcfg.clone());
    // admission reads the SAME atomics the rtcfg writes — an overlay
    // change to llm_max_concurrent/llm_queue_wait_s applies live
    let admission = Arc::new(Admission::new(
        rtcfg.max_concurrent_shared(),
        rtcfg.queue_wait_ms_shared(),
    ));
    let state = Arc::new(AppState {
        cfg: cfg.clone(),
        sup: sup.clone(),
        rtcfg: rtcfg.clone(),
        admission,
    });

    let app = Router::new()
        // health is the sole unauthenticated endpoint (contract §1)
        .route("/v1/health", get(health))
        .route("/v1/models", get(models))
        // runtime-mutable scheduling knobs — exact path wins over the
        // wildcard below (contract §5)
        .route("/v1/config", get(get_config).put(put_config))
        // everything else: proxied to the supervised llama-server child
        .route("/v1/{*path}", any(proxy))
        .layer(middleware::from_fn_with_state(state.clone(), auth))
        .with_state(state.clone());

    // reverse-connect (ws-d3): when EDGE_LINK_URL is set the edge dials
    // out to the backend's websocket and serves tunnel requests through
    // its own loopback surface — the local http server keeps running
    // regardless (local debugging + uniform execution path)
    if let Some(link_cfg) = link::LinkCfg::from_env() {
        let link_state = state.clone();
        tokio::spawn(async move {
            link::run_link(link_state, link_cfg).await;
        });
    }

    let addr = std::net::SocketAddr::new(cfg.host, cfg.port);
    info!(%addr, "kiara-edge listening");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let _ = tokio::signal::ctrl_c().await;
            info!("shutdown — stopping llama-server child");
            sup.shutdown().await;
        })
        .await?;
    Ok(())
}

/// bearer auth on everything that reached the router protected layer —
/// health is mounted outside... axum layering note: the layer applies to
/// ALL routes in this router, so health explicitly passes through inside
/// the middleware instead of escaping the layer.
async fn auth(State(st): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    if req.uri().path() == "/v1/health" || req.method() == Method::OPTIONS {
        return next.run(req).await;
    }
    if let Some(key) = &st.cfg.api_key {
        let ok = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v == format!("Bearer {key}"));
        if !ok {
            return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"})))
                .into_response();
        }
    }
    next.run(req).await
}

async fn health(State(st): State<Arc<AppState>>) -> Json<Value> {
    let (mem_free, mem_total) = machine::memory_mb();
    let (vram_free, vram_total) = machine::vram_mb()
        .map(|(f, t)| (Some(f), Some(t)))
        .unwrap_or((None, None));
    let model_list: Vec<Value> = st
        .sup
        .scan_models()
        .into_iter()
        .map(|e| json!({"id": e.id, "kind": "llm", "backend": e.backend.label()}))
        .collect();
    Json(json!({
        "ok": true,
        "device": machine::device(),
        "backend": "local",
        "edge": true,
        "models": model_list,
        "mem_free_mb": mem_free,
        "mem_total_mb": mem_total,
        "vram_free_mb": vram_free,
        "vram_total_mb": vram_total,
        "llm_in_flight": st.admission.in_flight(),
        "llm_max_concurrent": st.rtcfg.effective_max_concurrent(),
    }))
}

/// dual-shape catalog — contract §3: management `models[]` + machine
/// block + OpenAI `data[]`. context_len is the per-request guarantee
/// (ctx_size // parallel), never the pool total.
async fn models(State(st): State<Arc<AppState>>) -> Json<Value> {
    let loaded = st.sup.loaded_model().await;
    let ctx = st.rtcfg.effective_ctx();
    let parallel = st.rtcfg.effective_parallel().max(1);
    let entries: Vec<Value> = st
        .sup
        .scan_models()
        .into_iter()
        .map(|e| {
            // context_len is the per-request guarantee, never the pool
            // total — but the backends budget differently: llama.cpp
            // slices one shared kv pool into --parallel slots, while
            // vllm's max-model-len is a real unshared per-request bound
            // (continuous batching preempts) — same distinction the
            // python sidecar's contract documents
            let per_request_ctx = match e.backend {
                supervisor::Backend::Llama => ctx / parallel,
                supervisor::Backend::Vllm => ctx,
            };
            // vision honesty per backend: llama needs the paired mmproj,
            // vllm reads it off the checkpoint's own config — a missing
            // vision tower must never be claimed (config scan shared with
            // the management shape so neither lane overclaims)
            let vision = match e.backend {
                // per-model pairing — a dir-global yes/no both overclaims
                // on text models and misrepresents the spawn, which uses
                // the same scan_mmproj_for decision
                supervisor::Backend::Llama => st.sup.scan_mmproj_for(&e).is_some(),
                supervisor::Backend::Vllm => supervisor::checkpoint_has_vision(&e.path),
            };
            json!({
                "id": e.id,
                "name": e.id,
                "kind": "llm",
                "backend": e.backend.label(),
                "device": machine::device(),
                "context_len": per_request_ctx,
                "loaded": loaded.as_deref() == Some(e.id.as_str()),
                "supports_vision": vision,
                "supports_audio": false,
            })
        })
        .collect();
    // data[] carries the capability fields too, not just ids: kiara's
    // caps prober reads the OpenAI shape FIRST (data or-short-circuits
    // models), and the python reference implementation has always
    // emitted context_len/max_model_len/supports_vision there. sparse
    // data entries would blind the prober even though the management
    // shape is complete — the tunnel integration test caught exactly
    // this divergence
    let data: Vec<Value> = entries
        .iter()
        .map(|e| {
            json!({
                "id": e["id"],
                "object": "model",
                "owned_by": "kiara-edge",
                "context_len": e["context_len"],
                "max_model_len": e["context_len"],
                "supports_vision": e["supports_vision"],
                "loaded": e["loaded"],
            })
        })
        .collect();
    let mut out = json!({ "models": entries, "data": data });
    out["machine"] = machine::machine_block();
    Json(out)
}

async fn get_config(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(st.rtcfg.view())
}

async fn put_config(State(st): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    let patch = match body.as_object() {
        Some(p) => p,
        None => {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({"error": "config patch must be a json object"})),
            )
                .into_response()
        }
    };
    match st.rtcfg.patch(patch) {
        Ok(view) => Json(view).into_response(),
        Err((code, msg)) => (StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST), Json(json!({"error": msg}))).into_response(),
    }
}

/// transparent streaming proxy to the supervised child. auto-load: the
/// request body's `model` field selects which weights serve (contract §9 —
/// the client never orchestrates loading). SSE streams forward verbatim.

/// reqwest error classification for the auto-heal retry: only a failed
/// connect is the child-crash signature. timeouts or mid-stream errors
/// mean the child was reachable — retrying those would double-execute
/// generations, which is strictly worse than an honest error
fn is_connect_error(e: &reqwest::Error) -> bool {
    let mut cur: Option<&dyn std::error::Error> = Some(e);
    while let Some(err) = cur {
        if err.to_string().contains("connection refused")
            || err.to_string().contains("error trying to connect")
        {
            return true;
        }
        cur = err.source();
    }
    e.is_connect()
}

async fn proxy(State(st): State<Arc<AppState>>, req: Request) -> Response {
    let path = req
        .uri()
        .path()
        .strip_prefix("/v1/")
        .unwrap_or("")
        .to_string();
    let method = req.method().clone();
    let body_bytes = match axum::body::to_bytes(req.into_body(), 64 * 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, format!("body read: {e}")).into_response();
        }
    };

    // model selection — completions/embeddings name it in the body; the
    // auto-load invariant applies whenever we can determine one
    let mut requested_model: Option<String> = None;
    if method == Method::POST {
        if let Ok(v) = serde_json::from_slice::<Value>(&body_bytes) {
            if let Some(model) = v.get("model").and_then(|m| m.as_str()) {
                if !st.sup.scan_models().iter().any(|e| e.id == model) {
                    return (
                        StatusCode::NOT_FOUND,
                        Json(json!({"error": {"message": format!("model '{model}' not found"), "type": "invalid_request"}})),
                    )
                        .into_response();
                }
                requested_model = Some(model.to_string());
                if let Err(e) = st.sup.ensure_loaded(model).await {
                    warn!(%e, model, "auto-load failed");
                    return (
                        StatusCode::SERVICE_UNAVAILABLE,
                        Json(json!({"error": {"message": format!("loading: {e}"), "type": "admission", "retry_after_s": 10}})),
                    )
                        .into_response();
                }
            }
        }
    }

    // no model determinable (e.g. GETs) — proxy only if something is loaded
    if st.sup.loaded_model().await.is_none() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": {"message": "no model loaded", "type": "admission", "retry_after_s": 5}})),
        )
            .into_response();
    }

    // bounded admission for generation calls — POSTs carry the gpu cost;
    // GETs are cheap metadata and pass unthrottled. saturation answers the
    // contract's honest 503 with retry_after_s after the queue budget is
    // exhausted, never a silent hang (contract §5).
    let permit = if method == Method::POST {
        match st.admission.acquire().await {
            Some(p) => Some(p),
            None => {
                let retry = (st.rtcfg.effective_queue_wait_s().ceil() as u64).max(5);
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({
                        "error": {
                            "message": "at capacity — all llm slots busy",
                            "type": "admission",
                            "loading": true,
                            "retry_after_s": retry,
                        }
                    })),
                )
                    .into_response();
            }
        }
    } else {
        None
    };

    let url = format!("http://127.0.0.1:{}/v1/{}", st.cfg.child_port, path);
    let client = reqwest::Client::new();
    let rb = client
        .request(method.clone(), &url)
        .header("content-type", "application/json")
        .body(body_bytes.clone());

    // auto-heal: if the child died in the ensure→request window the
    // connect fails — re-ensure once and retry rather than handing the
    // caller a spurious 502 for a recoverable crash. exactly one retry:
    // a crash-looping model must surface its failure, not spin forever
    let first = rb.send().await;
    let send_result = match first {
        Err(e) if requested_model.is_some() && is_connect_error(&e) => {
            let model = requested_model.clone().unwrap();
            warn!(%e, model, "upstream connect failed — re-ensuring once");
            match st.sup.ensure_loaded(&model).await {
                Ok(()) => {
                    let rb2 = client
                        .request(method.clone(), &url)
                        .header("content-type", "application/json")
                        .body(body_bytes);
                    rb2.send().await
                }
                Err(ensure_err) => {
                    warn!(%ensure_err, model, "re-ensure after crash failed");
                    Err(e)
                }
            }
        }
        other => other,
    };

    match send_result {
        Ok(upstream) => {
            let status = StatusCode::from_u16(upstream.status().as_u16())
                .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            let mut headers = HeaderMap::new();
            if let Some(ct) = upstream.headers().get("content-type") {
                if let Ok(v) = ct.to_str() {
                    if let Ok(hv) = v.parse() {
                        headers.insert(header::CONTENT_TYPE, hv);
                    }
                }
            }
            // stream the body — SSE frames must flow token-by-token, not
            // after a full buffering pass. the admission permit rides the
            // stream: the slot frees at stream end or client disconnect,
            // not at handler return.
            let stream = upstream.bytes_stream();
            let body = match permit {
                Some(p) => Body::from_stream(guardstream::GuardedStream::new(stream, p)),
                None => Body::from_stream(stream),
            };
            (status, headers, body).into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({"error": {"message": format!("upstream: {e}"), "type": "admission", "retry_after_s": 5}})),
        )
            .into_response(),
    }
}
