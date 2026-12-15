//! reverse-connect tunnel client — ws-d3. When EDGE_LINK_URL is set the
//! edge dials OUT to the backend's /api/sidecar/link and serves tunnel
//! requests alongside (not instead of) its local http surface.
//!
//! Central design decision — loopback reuse: a tunnel request executes
//! as an ordinary reqwest call against the edge's OWN local server.
//! One hop of loopback latency buys complete uniformity: admission,
//! auto-load, config overlay and auth logic exist exactly once, and the
//! tunnel can never drift from the http contract. Streaming responses
//! flow back chunk-by-chunk as they arrive — SSE token streaming works
//! end-to-end through the tunnel.
//!
//! Writer sharing: tungstenite write halves are not cloneable, so one
//! drain task owns the write half and every request task pushes frames
//! into an unbounded mpsc. Frames are small and ws messages are atomic,
//! so per-request-id chunk ordering is preserved while independent
//! requests interleave freely — no head-of-line blocking beyond the
//! single socket, which is inherent.

use anyhow::{Context, Result};
use base64::Engine;
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message;
use tracing::{info, warn};

use crate::machine;
use crate::AppState;

/// env contract: EDGE_LINK_URL="ws://host:8000/api/sidecar/link",
/// token via EDGE_LINK_TOKEN or a ?token= already inside the url,
/// EDGE_NAME optional (defaults to the machine hostname).
pub struct LinkCfg {
    pub url: String,
    pub token: String,
    pub name: String,
}

impl LinkCfg {
    pub fn from_env() -> Option<Self> {
        let url = std::env::var("EDGE_LINK_URL").ok()?.trim().to_string();
        if url.is_empty() {
            return None;
        }
        let token = std::env::var("EDGE_LINK_TOKEN").unwrap_or_default();
        let name = std::env::var("EDGE_NAME")
            .ok()
            .filter(|n| !n.trim().is_empty())
            .unwrap_or_else(|| {
                hostname::get()
                    .ok()
                    .and_then(|h| h.into_string().ok())
                    .unwrap_or_else(|| "edge".into())
            });
        Some(Self { url, token, name })
    }
}

fn connect_url(cfg: &LinkCfg) -> String {
    // token rides the query exactly like the backend contract expects;
    // an operator-provided ?token= in the url wins (explicit beats env)
    if cfg.url.contains("token=") || cfg.token.is_empty() {
        cfg.url.clone()
    } else {
        let sep = if cfg.url.contains('?') { '&' } else { '?' };
        format!("{}{sep}token={}", cfg.url, cfg.token)
    }
}

fn b64e(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn b64d(s: &str) -> Vec<u8> {
    base64::engine::general_purpose::STANDARD
        .decode(s.as_bytes())
        .unwrap_or_default()
}

/// one tunnel request, executed against the loopback surface; frames go
/// into the shared outbox. runs in its own task so parallel tunnel
/// traffic multiplexes exactly like parallel http traffic.
async fn execute(
    state: Arc<AppState>,
    outbox: mpsc::UnboundedSender<String>,
    id: String,
    method: String,
    path: String,
    body_b64: String,
) {
    let send = |payload: Value| {
        let _ = outbox.send(payload.to_string());
    };
    let url = format!(
        "http://127.0.0.1:{}/{}",
        state.cfg.port,
        path.trim_start_matches('/')
    );
    let method: reqwest::Method = method.parse().unwrap_or(reqwest::Method::POST);
    // per-request client construction matches the http proxy's existing
    // style — loopback pooling is a marginal optimization either way
    let mut rb = reqwest::Client::new()
        .request(method, &url)
        .body(b64d(&body_b64))
        .header("content-type", "application/json");
    if let Some(key) = &state.cfg.api_key {
        rb = rb.header("authorization", format!("Bearer {key}"));
    }
    let resp = match rb.send().await {
        Ok(r) => r,
        Err(e) => {
            send(json!({"type": "error", "id": id, "message": format!("local exec: {e}")}));
            return;
        }
    };
    let status = resp.status().as_u16();
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    send(json!({
        "type": "response_start",
        "id": id,
        "status": status,
        "headers": {"content-type": ct},
    }));
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        match chunk {
            Ok(bytes) => {
                send(json!({"type": "chunk", "id": id, "data_b64": b64e(&bytes)}));
            }
            Err(e) => {
                send(json!({"type": "error", "id": id, "message": format!("stream: {e}")}));
                return;
            }
        }
    }
    send(json!({"type": "response_end", "id": id}));
}

/// reconnect loop with exponential backoff — the tunnel is a
/// best-effort long-running service, never a fatal dependency of the
/// local server. 1s → capped at 60s, reset on a clean session.
pub async fn run_link(state: Arc<AppState>, cfg: LinkCfg) -> ! {
    let url = connect_url(&cfg);
    let mut backoff = Duration::from_secs(1);
    loop {
        match connect_once(&state, &cfg, &url).await {
            Ok(()) => {
                info!("link closed cleanly — reconnecting");
                backoff = Duration::from_secs(1);
            }
            Err(e) => {
                warn!(error = %e, wait_s = backoff.as_secs(), "link failed — backing off");
            }
        }
        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(Duration::from_secs(60));
    }
}

async fn connect_once(state: &Arc<AppState>, cfg: &LinkCfg, url: &str) -> Result<()> {
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;
    let request = url.into_client_request().context("bad link url")?;
    let (ws, _) = tokio_tungstenite::connect_async(request).await?;
    // secrets never ride the log line: the token lives in the query, so
    // the logged url stops at the path — host+path identify the
    // deployment just as well
    let log_url = url.split('?').next().unwrap_or(url);
    info!(url = log_url, name = %cfg.name, "edge link connected");
    let (mut write, mut read) = ws.split();

    // shared outbox: every producer (hello, request tasks) pushes here,
    // one drain task owns the socket write half
    let (outbox, mut inbox) = mpsc::unbounded_channel::<String>();
    let drain = tokio::spawn(async move {
        while let Some(text) = inbox.recv().await {
            if write.send(Message::Text(text.into())).await.is_err() {
                break;
            }
        }
    });

    let _ = outbox.send(
        json!({
            "type": "hello",
            "name": cfg.name,
            "caps": {"llm": true, "embeddings": state.sup.embeddings_capable()},
            "machine": machine::machine_block(),
        })
        .to_string(),
    );

    while let Some(msg) = read.next().await {
        let msg = match msg {
            Ok(m) => m,
            Err(e) => {
                drain.abort();
                return Err(e.into());
            }
        };
        let Message::Text(text) = msg else { continue };
        let Ok(v) = serde_json::from_str::<Value>(&text) else { continue };
        if v.get("type").and_then(|t| t.as_str()) != Some("request") {
            continue;
        }
        let id = v.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string();
        if id.is_empty() {
            continue;
        }
        let method = v
            .get("method")
            .and_then(|x| x.as_str())
            .unwrap_or("POST")
            .to_string();
        let path = v.get("path").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let body = v
            .get("body_b64")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        tokio::spawn(execute(state.clone(), outbox.clone(), id, method, path, body));
    }
    drain.abort();
    Ok(())
}
