# client contract — the frozen surface a kiara client must serve

This is the **consumer-derived** contract: exactly what kiara (backend +
frontend) depends on when talking to a GPU client, distilled from
`backend/kiara/llm/client.py`, `backend/kiara/api/routers/mesh.py`,
`backend/kiara/images/` and the mesh access layer. The full python runtime
API reference lives in `docs/mesh-server-api.md` — this document freezes
the **subset that is contractual** for the Rust `kiara-edge` client, which
is the managed deployment path (the python `meshserver` survives as the
dev lane + the edge-managed gen runtime). Where behavior is pinned, it is
pinned because kiara's client logic branches on it.

Topology: a paired edge reaches kiara through the tunnel — kiara consumes
`http://<api>/api/edge/v1/*` (server-token auth; `/api/edge/{name}/v1/*`
selects a specific edge). The edge serves the OpenAI surface below
directly; the managed python child (`MESH_GEN_ONLY=1`) owns mesh/image
jobs and the edge proxies them. GPU admission lives in the edge's lease
ledger (`/internal/gpu/*`, child-token auth) — one authority per box.

## 1. Transport & auth

- HTTP/1.1, JSON; SSE for streaming chat (`text/event-stream`,
  `data: {json}\n\n` frames, terminal `data: [DONE]\n\n`).
- **Bearer auth on everything except `GET /v1/health` and `OPTIONS`** —
  `Authorization: Bearer <MESH_API_KEY>`. Missing/wrong → 401. A server
  bound to a non-loopback address MUST refuse to start without a key
  configured (fail-closed; this is a hard rule, not a convention).
- CORS: permissive for LAN use (`Access-Control-Allow-Origin: *`).

## 2. `GET /v1/health` — liveness + machine telemetry

Unauthenticated. Response (all machine fields optional but expected when
knowable — kiara's machine-fit annotation degrades to honest "unknown",
never guesses):

```json
{
  "ok": true,
  "device": "cuda|rocm|mlx|cpu|fake",
  "backend": "local",
  "models": [ /* same shape as /v1/models entries */ ],
  "mem_free_mb": 60254,
  "mem_total_mb": 128000,
  "vram_free_mb": 12515,
  "vram_total_mb": 34190
}
```

## 3. `GET /v1/models` — dual-shape catalog (CONTRACT-CRITICAL)

kiara consumes BOTH shapes:

```json
{
  "models": [
    {
      "id": "qwen3.8-27b-gguf",
      "name": "Qwen3.8 27B",
      "kind": "llm|mesh|image|embedding",
      "backend": "llama.cpp|vllm|mlx|diffusers|fake",
      "device": "cuda",
      "runnable": true,
      "est_mem_mb": 22000,
      "context_len": 40960,
      "supports_vision": true,
      "supports_audio": false,
      "loaded": false
    }
  ],
  "machine": {
    "device": "cuda",
    "mem_free_mb": 60254, "mem_total_mb": 128000,
    "vram_free_mb": 12515, "vram_total_mb": 34190
  },
  "data": [ { "id": "omni", "object": "model", "owned_by": "kiara-edge" } ]
}
```

Pinned semantics:
- **`context_len` is the per-request guarantee**, not the pool total: with
  parallel slots it is `ctx // parallel` (or tighter KV-per-slot). kiara's
  prompt budgeting trusts this number — inflating it causes mid-decode
  overflow failures.
- **`data[]` is the OpenAI listing shape** stock SDKs enumerate; ids must
  match the `models[]` ids. **data[] entries MUST carry the capability
  fields too** (`context_len`, `max_model_len`, `supports_vision`,
  `loaded`) — kiara's caps prober reads the OpenAI shape first, and the
  python reference implementation has always populated both. Sparse
  data[] entries blind the prober even when models[] is complete
  (rust-edge divergence found by the tunnel integration test, 2026-12-14).
- `machine` lets kiara annotate `runnable`/`unavailable_reason` per model
  (VRAM decisive on cuda/rocm, RAM otherwise). Missing machine data must
  mean "unknown", never implicit "fits".

## 4. `POST /v1/chat/completions` — the hot path

OpenAI-shaped request/response. kiara uses: `messages[]` with multimodal
parts (`{"type":"image_url","image_url":{"url":"data:image/png;base64,…"}}`
and text parts), `tools`/`tool_calls` (function calling), `stream: true`
and `false`, `max_tokens`, `temperature`, `seed`, `stop`.

Pinned dialects:
- **vision gating**: vision parts must never be routed to text-only
  models — the client selects/admits per model capabilities
  (`supports_vision`); kiara relies on the client knowing.
- **reasoning effort**: kiara sends `reasoning_effort` BOTH top-level and
  inside `chat_template_kwargs` (low/medium/xhigh — the Qwen3.8 template
  enum; never bare `"high"`), and `chat_template_kwargs.enable_thinking`
  for the off state. The client forwards these to llama.cpp/vLLM
  verbatim; it must not strip unknown extra_body fields.
- **think-tag splitting**: the proxy (kiara) splits `<think>` itself —
  the client must NOT enable a server-side reasoning parser that eats
  the tags.
- **errors**: context overflow at admission → 400 with a body containing
  the parseable context size (`n_ctx`/`exceed_context_size_error` style —
  kiara's `_learn_ctx` regexes it); overflow during decode → 500 with
  "Context size has been exceeded." (kiara shrinks its assumed window
  on this exact class — it must NOT be rewritten into a generic error).
- **usage**: responses carry `usage.prompt_tokens` /
  `completion_tokens` — kiara's prompt estimator is usage-calibrated
  against these real numbers; omitting usage silently corrupts budgeting.

## 5. Admission control — honest 503

When the model is loading or all slots are busy:

```json
HTTP 503
{ "error": { "message": "loading|busy", "type": "admission",
             "retry_after_s": 12 } }
```

kiara catches this exact class and backs off — a hang or a timeout instead
of a 503 is a contract violation. Runtime-mutable concurrency config via:

- `GET /v1/config` → current overlay (json)
- `PUT /v1/config` → merge + apply (auth'd)

## 6. `POST /v1/images/generations` + `/v1/images/edits`

OpenAI image shape, synchronous (the python runtime internally queues —
the response only returns when images are ready):

```json
{ "created": 1734, "data": [ { "b64_json": "…", "revised_prompt": null } ] }
```

kiara submits prompt/size/n/seed/steps/guidance extras; the client may
ignore unknown extras but must not error on them.

## 7. `POST /v1/embeddings`

OpenAI shape: `{ "input": "…", "model": "…" }` →
`{ "data": [ { "embedding": […], "index": 0 } ] }`.

## 8. Model lifecycle (management surface)

kiara's models tab drives these (bearer-auth'd):

- `POST /v1/models/{id}/load` / `unload` — explicit control
- `GET /v1/models/{id}/weights` — download state
- `POST /v1/models/{id}/download` — fetch weights
- `POST /v1/models/register` — register custom model
  (`audio: true` support flag among the fields)
- `GET /v1/queue` — job queue snapshot (loaded model, running/waiting
  jobs with ages; used by the queue UI)

The edge additionally serves `/internal/admin/*` (status, residents,
config GET/PUT, runtime start/stop/restart, logs, gpu leases, hf
downloads, merged catalog) — reachable only through the tunnel via
`ANY /api/edges/{name}/admin/{path}` (admin session) and never with a
consumer bearer key: `/internal/*` is gated by the edge's per-boot
`child_token`.

## 9. Behavioral invariants

- **Auto-load**: a completion request for an unloaded-but-runnable model
  loads it (evicting per LRU if the VRAM ledger demands), then serves —
  the client never has to orchestrate loading.
- **Admission is budgeted by measured VRAM**, not configured guesses:
  free VRAM + evictable residents must cover the model's requirement.
- **No silent degradation**: anything unservable answers with a precise
  error class, never a fabricated completion.

*Golden verification: `backend/tests/contract/test_sidecar_surface.py`
pins the response shapes against the python runtime (fake mode); the Rust
edge must pass the same suite against its own server.*
