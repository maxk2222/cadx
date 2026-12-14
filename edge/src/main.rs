//! kiara-edge — the rust sidecar for GPU workstations. server mode:
//! drop-in replacement for the python mesh-server's LLM surface per
//! docs/sidecar-contract.md.

mod config;
mod machine;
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

use config::Config;
use supervisor::Supervisor;

struct AppState {
    cfg: Config,
    sup: Arc<Supervisor>,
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
    let sup = Supervisor::new(cfg.clone());
    let state = Arc::new(AppState {
        cfg: cfg.clone(),
        sup: sup.clone(),
    });

    let app = Router::new()
        // health is the sole unauthenticated endpoint (contract §1)
        .route("/v1/health", get(health))
        .route("/v1/models", get(models))
        // everything else: proxied to the supervised llama-server child
        .route("/v1/{*path}", any(proxy))
        .layer(middleware::from_fn_with_state(state.clone(), auth))
        .with_state(state);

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
        .map(|(id, _)| json!({"id": id, "kind": "llm", "backend": "llama.cpp"}))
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
    }))
}

/// dual-shape catalog — contract §3: management `models[]` + machine
/// block + OpenAI `data[]`. context_len is the per-request guarantee
/// (ctx_size // parallel), never the pool total.
async fn models(State(st): State<Arc<AppState>>) -> Json<Value> {
    let loaded = st.sup.loaded_model().await;
    let per_request_ctx = st.cfg.ctx_size / st.cfg.parallel.max(1);
    let entries: Vec<Value> = st
        .sup
        .scan_models()
        .into_iter()
        .map(|(id, _)| {
            json!({
                "id": id,
                "name": id,
                "kind": "llm",
                "backend": "llama.cpp",
                "device": machine::device(),
                "context_len": per_request_ctx,
                "loaded": loaded.as_deref() == Some(id.as_str()),
                "supports_vision": false,
                "supports_audio": false,
            })
        })
        .collect();
    let data: Vec<Value> = entries
        .iter()
        .map(|e| json!({"id": e["id"], "object": "model", "owned_by": "kiara-edge"}))
        .collect();
    let mut out = json!({ "models": entries, "data": data });
    out["machine"] = machine::machine_block();
    Json(out)
}

/// transparent streaming proxy to the supervised child. auto-load: the
/// request body's `model` field selects which weights serve (contract §9 —
/// the client never orchestrates loading). SSE streams forward verbatim.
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
    if method == Method::POST {
        if let Ok(v) = serde_json::from_slice::<Value>(&body_bytes) {
            if let Some(model) = v.get("model").and_then(|m| m.as_str()) {
                if !st.sup.scan_models().iter().any(|(id, _)| id == model) {
                    return (
                        StatusCode::NOT_FOUND,
                        Json(json!({"error": {"message": format!("model '{model}' not found"), "type": "invalid_request"}})),
                    )
                        .into_response();
                }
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

    let url = format!("http://127.0.0.1:{}/v1/{}", st.cfg.child_port, path);
    let client = reqwest::Client::new();
    let rb = client
        .request(method.clone(), &url)
        .header("content-type", "application/json")
        .body(body_bytes);

    match rb.send().await {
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
            // after a full buffering pass
            let stream = upstream.bytes_stream();
            let body = Body::from_stream(stream);
            (status, headers, body).into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({"error": {"message": format!("upstream: {e}"), "type": "admission", "retry_after_s": 5}})),
        )
            .into_response(),
    }
}
