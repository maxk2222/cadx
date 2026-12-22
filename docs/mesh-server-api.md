# mesh-server HTTP API

Contract between `kiara` (worker → `agent/mesh_client.py` /
`agent/image_client.py`, LLM via `llm/client.py`) and the `mesh_server/`
sidecar. Both sides keep their own pydantic models — there is
**no code sharing** between the two projects; this document is the contract.

The sidecar is a multi-model inference host with three adapter families:
`mesh` (image→3D), `image` (text-to-image / image edit) and `llm`
(OpenAI-compatible chat completions).

Base URL: `MESH_BASE_URL`, e.g. `http://localhost:8765` (native) or
`http://mesh-server:8765` (compose `gpu` profile).

## LAN exposure & auth

The server binds `MESH_HOST` (default `127.0.0.1`). Any **non-loopback
bind requires bearer credentials** — `create_app` refuses to start and
`meshserver serve --host` exits non-zero when neither `MESH_API_KEY` nor
`MESH_API_KEYS` (comma list, multiple valid keys) is set. `MESH_LAN=1`
without an explicit `MESH_HOST` binds `0.0.0.0`. Generate the key yourself
(`openssl rand -hex 24` → `MESH_API_KEY` env or `.env`) — deployments
normally skip this path entirely: a kiara-edge client dials OUT over the
tunnel and never needs an inbound port.

With keys configured, every request needs `Authorization: Bearer <key>`
— the standard OpenAI client credential, so stock SDKs work unchanged.
Only `GET /v1/health` and `OPTIONS` preflights are exempt; failures
return `401 {"error": {"type": "authentication_error"}}`. Managed LLM
subprocesses always stay loopback — LAN terminates at the sidecar. CORS
defaults to `*` in LAN mode (`MESH_CORS_ORIGINS` overrides with a list).

The backend clients send the key automatically: `MESH_API_KEY` in the
api/worker env wins over the DB row (infrastructure plumbing), otherwise
the write-only `mesh_api_key` in Settings → Mesh Server applies. The
`X-HF-Token` header stays separate (Hugging Face auth, not sidecar auth).

The backend forwards the Hugging Face token stored in WebUI Settings →
Models → Hugging Face as an `X-HF-Token` request header on every call; a
middleware applies it process-wide as `HF_TOKEN`, so managed weight
downloads and adapter loads against gated repos authenticate transparently.
`HF_TOKEN` in the sidecar's own environment works the same for non-backend
callers.

## Endpoints

### `GET /v1/health`

```json
{
  "ok": true,
  "device": "mlx",                 // cuda | mps | mlx | cpu | fake
  "backend": "local",
  "models": [MeshModelInfo],
  "mem_free_mb": 41000             // host RAM available to new jobs
}
```

### `GET /v1/models`

```json
{
  "models": [MeshModelInfo],   // internal management view (KIARA)
  "data": [                   // OpenAI listing — stock SDK discovery
    {"id": "…", "object": "model", "created": 0, "owned_by": "meshserver",
     "supports_vision": true, "supports_tools": true, "context_len": 262144,
     "supports_edit": false, "max_count": 4, "loaded": false, "downloaded": true}
    // context_len/max_model_len = per-request guarantee, per backend:
    // llama.cpp — ctx//parallel (shared KV pool, or MESH_LLM_KV_PER_SLOT
    // when tighter); vllm — --max-model-len verbatim (the engine
    // preempts/reshares KV instead of slicing); mlx — ctx as served
  ]
}
```

`MeshModelInfo`:

```json
{
  "id": "hunyuan3d-2.1-mlx",
  "name": "Hunyuan3D-2.1 Shape (MLX)",
  "device": "mlx",
  "backend": "mlx",
  "kind": "mesh",                   // "mesh" | "image" | "llm" — adapter family
  "supports_multiview": false,
  "max_images": 1,
  "supports_edit": false,           // image: accepts an init image
  "requires_image": false,          // image: edit-only — never wins a txt2img auto pick
  "max_count": 4,                   // image: max result images per job
  "license_note": "Tencent Hunyuan Community License — …",
  "loaded": false,
  "available": true,                // deps + weights usable on this host
  "last_error": null,               // set after a load/OOM failure ("badlisted")
  // model-management fields (llm family + downloadable adapters)
  "downloaded": true,               // weights present in the local cache
  "downloading": false,             // a download job is in flight
  "size_gb": null,                  // on-disk weights size once known
  "est_mem_mb": 5600,               // estimated resident footprint (measured peak wins)
  "supports_vision": true,          // llm: accepts image_url content parts
  "supports_tools": true,           // llm: accepts OpenAI tool calls
  "pinned": false,                  // never evicted under memory pressure
  "custom": false                   // registered via POST /v1/models/register
}
```

### `POST /v1/jobs`

`multipart/form-data` with:

- `json` — a part (filename `params.json`, `application/json`) containing `GenParams`
- `images` — one part per image (hero image first; up to `max_images` used)

`GenParams`:

```json
{
  "model": "auto",          // adapter id or "auto" (server picks by device)
  "seed": 42,
  "subject": "round domed furniture knob",
  "image_roles": ["front", "back"],   // front|back|left|right|iso|other (aligned with images)
  "steps": 30,              // optional inference steps
  "guidance": 5.0,          // optional
  "resolution": 256,        // optional octree/voxel hint
  "batch": [{"seed": 1}, {"seed": 2}],   // optional: N variants in ONE job —
                                         // candidate screening shares the load
  "control_type": "bbox",   // optional conditioning (hunyuan3d-omni):
                            // bbox | voxel | point | pose
  "control_input": [60, 40, 12]          // bbox = [dx,dy,dz] mm; ignored elsewhere
}
```

Response `200`: `{ "job_id": "…" }` — `422` if no image, `429` when the queue
is full or free host RAM is below `MESH_JOB_MIN_FREE_MB`. One generation job
runs at a time; the rest queue.

### `GET /v1/jobs/{id}`

```json
{
  "status": "queued|running|succeeded|failed|cancelled",
  "progress": 0.42,
  "eta_s": null,
  "message": "diffusion steps",
  "model": "hunyuan3d-2.1-mlx",
  "backend": "mlx",
  "seed": 42,
  "steps": 30,
  "guidance": 5.0,
  "resolution": 256,
  "duration_s": 12.3,
  "triangles": 18420,
  "busy": true,            // subprocess liveness: child CPU >2% recently
  "outputs": [0, 2],       // batch jobs: succeeded variant indices
  "error": null
}
```

### `GET /v1/jobs/{id}/mesh`

`200` → GLB bytes (`model/gltf-binary`) in **generator-normalized space**
(not mm, not oriented — the cad-executor pipeline handles that). `?i=N`
selects batch variant `N` (see `outputs` on the job status); `409` while the
job is not `succeeded`, `404` unknown id/variant.

### `DELETE /v1/jobs/{id}`

Cancels a queued job and deletes its result. A running job is marked
cancelled; its result is discarded (model calls are not interruptible
mid-flight). `200 {"ok": true, "deleted": bool}`.

## Text-to-image jobs

Second adapter family (`kind: "image"` in `/v1/models`): FLUX.1-schnell via
`mflux` on Apple Silicon, FLUX.1-schnell / SDXL / SD1.5 via diffusers on CUDA,
`fake-image` for tests. Same job queue — a running mesh job blocks image jobs
and vice versa; residency is governed by the memory ledger (see
[Queue & memory](#queue--memory)) — several models may stay loaded as long
as they fit, LRU residents are evicted when a newcomer needs the room.

### `POST /v1/image-jobs`

Plain JSON body `ImageGenParams` (no multipart — there are no inputs):

```json
{
  "prompt": "studio photo of a red gear",
  "negative": "",
  "model": "auto",          // image adapter id or "auto"
  "seed": 42,
  "count": 1,               // 1..max_count per adapter
  "width": 768,
  "height": 768,
  "steps": 4,               // optional
  "guidance": 3.5           // optional
}
```

Response `200`: `{ "job_id": "…" }` — `422` on invalid params, `429` when the
queue is full. With no usable adapter (none installed / all badlisted) the
submitted job lands in `failed` with a "no image adapter available" error.

### `POST /v1/image-edit-jobs`

Multipart variant carrying an init image for edit-capable adapters
(`supports_edit` in `/v1/models`): fields `json` (same `ImageGenParams`,
plus optional `strength` 0..1) and `image` (the PNG/JPEG to edit). Job
lifecycle + result download are the same as `/v1/image-jobs`. `model="auto"`
picks only adapters that accept an init image.

### `GET /v1/image-jobs/{id}`

Same shape as mesh jobs plus `"images": <n>` (result count) and `"backend"`.

### `GET /v1/image-jobs/{id}/image?i=0`

`200` → PNG bytes of result image `i` (0-indexed). `409` while the job is not
`succeeded`, `404` unknown id, `400` index out of range.

### `DELETE /v1/image-jobs/{id}`

Same semantics as mesh job deletion.

## OpenAI-compatible surface

Stock OpenAI SDKs can point at the sidecar
(`base_url=http://host:8765/v1`, `api_key=<MESH_API_KEY>`).

### `POST /v1/images/generations`

`{"model": "auto|<id>", "prompt": "…", "negative_prompt": "…", "n": 1..4,
"size": "WxH", "seed": n, "steps": n, "guidance": f, "quality": "hd",
"response_format": "b64_json"|"url"}` — synchronously runs an internal
`ImageJob` through the shared queue (same memory admission + model
affinity as `/v1/image-jobs`, no separate scheduler). Waits up to
`openai_image_wait_s` (default 600 s) then returns an honest `504` while
the job keeps running — the job id rides in `X-Mesh-Job-Id` and stays
fetchable via `GET /v1/image-jobs/{id}[/image?i=n]`. `data[]` entries are
`b64_json` (default) or `url` pointing at the job's image endpoint.
`429` when the queue/memory gate rejects; `404` unknown/incapable model;
`422` missing prompt.

### `POST /v1/images/edits`

`multipart/form-data`: `image` (required init image), optional `mask`
(currently ignored — `X-Mesh-Warning` notes it), plus the generation
fields as form fields. Only `supports_edit` adapters are eligible.

### `POST /v1/embeddings`

Standard OpenAI embeddings body → proxied to the managed llm server's
`/v1/embeddings` through the same resolve→admit→load path as chat
(llama.cpp + mlx_lm both serve it).

### `POST /v1/chat/completions`

Standard OpenAI chat-completions body (`model`, `messages`, `tools`,
`temperature`, `stream`, …) — forwarded as-is, only `model` is rewritten.

Model resolution (`select_llm`) is **capability-aware**: an explicit
catalog id wins but only when it supports the request's needs — an
`image_url` content part requires `supports_vision` (a text-only model
returns `400` instead of silently dropping the image; mlx_lm strips
image parts server-side), `tools` requires `supports_tools`. `"auto"`
(or an empty/unknown id — e.g. an external provider's model name leaking
through) picks the first available **and downloaded** adapter matching
the capabilities. **`"omni"`** is the discovery alias — like `"auto"` but
forcing the full capability set (vision + tools), so a client that just
wants "the best local model" needs no catalog knowledge. An explicit id
whose weights aren't on disk returns `404` (fetch via
`POST /v1/models/{id}/download` first) instead of stalling inside an
implicit download. Check `/v1/models` first.

Request admission is a **priority/model-aware queue** (`_LlmQueue`,
replacing the old flat semaphore). Dispatch order is scored:

```
score = waited_s + llm_queue_fair_s * (affinity + priority)
```

- `affinity` = 1 when the entry's model is already loaded or currently
  loading — same-model requests batch and ride the single-flight load
  instead of thrashing weights.
- `priority` is classified **server-side per caller**, never self-declared
  (see "Caller priority" below).
- `waited_s` grows unbounded, so a step of priority or affinity buys at
  most one `llm_queue_fair_s` (default 60) window — nothing starves.

Runtime-mutable knobs (`PUT /v1/config`, env `MESH_LLM_*`):

- `llm_max_concurrent` (default 4, 0 = unbounded) — granted in-flight
  slots (load + generation + stream).
- `llm_queue_max` (default 32) — queue depth cap; overflow → `503`.
- `llm_queue_wait_s` (default 30) — wait bound for `stream:false` AND the
  memory-admission wait → honest `503 {retry_after_s}`.
- `llm_stream_queue_wait_s` (default 600) — longer bound for streaming
  requests (their clients see live progress the whole time).
- `llm_keepalive_s` (default 5) — SSE keepalive cadence while queued.
- `llm_queue_fair_s` (default 60) — one fairness window of head start per
  affinity/priority step.
- `llm_parallel` (default 1) — llama.cpp `--parallel N` slots / vLLM
  `--max-num-seqs N` (only emitted when >1), baked into argv at the
  **next model load** (KV cache scales with slots × ctx).
- vLLM backend (`backend:"vllm"`, linux-cuda; safetensors incl. NVFP4):
  `vllm_bin` — vllm CLI path (install_llm_vllm.sh creates the dedicated
  `.venv-vllm`), `vllm_gpu_util` (0.72) — `--gpu-memory-utilization`, the
  VRAM reservation vLLM pre-allocates; `vllm_enforce_eager`,
  `vllm_kv_dtype` (fp8* only — llama quant names are rejected, not
  mapped), `vllm_quantization` (empty = checkpoint auto-detect).
- `llm_pin` — keep resident llm models out of idle eviction.
- `llm_upstream_timeout_s` / `llm_stream_idle_s` — upstream watchdogs:
  bounds a wedged managed server on JSON posts (504) and silent gaps in
  a relayed stream (SSE error chunk + [DONE]).

Non-resident loads pass `JobManager.admit_resolved` — the same
ledger/LRU-eviction memory gate the job queue uses (KV-pool-aware via
`admission_mem_mb`) — and the load itself runs
`registry.get(strict=True, protected=<in-flight llm ids>)`: an llm model
with a live request is never an eviction candidate, including from
`unload_all`/idle sweeps, and a model that still can't fit raises
`InsufficientMemoryError` → `503 {loading: true, retry_after_s: 5,
Retry-After: 5}` instead of falling into the "load anyway" OOM path the
batch lane keeps. `/v1/queue` shows the interactive lane
(`llm.in_flight/waiting/loading`) plus score-ranked `llm.entries[]`
(position/model/priority/waited_s).

**Caller priority** — one global policy for the llm queue and the job
lane (`GenParams.priority`). Classification (`auth.request_priority`):

- *internal* — `X-Mesh-Internal: 1` (stamped by the KIARA backend) or any
  loopback peer → `llm_prio_internal` (default 0).
- *external* — authenticated LAN clients → `llm_prio_external`
  (default 10).
- `X-Mesh-Priority: <int>` is honored **only from loopback** — the header
  is for operator tooling; a LAN client forging `X-Mesh-Internal` can at
  most select the (lower) internal class, never escalate.

**Streaming** — `stream:true` commits `200 text/event-stream`
immediately (`X-Accel-Buffering: no`). While queued/loading the client
receives `: keepalive` comments every `llm_keepalive_s` plus
`reasoning_content` deltas ("queued #2", "loading model 'x'…") — the
field thinking models already use, so OpenAI clients render progress
natively. Errors found **after** the commit arrive as
`data: {"error": …}` + `[DONE]` (OpenAI mid-stream convention);
pre-commit failures stay real HTTP statuses. `stream:false` remains a
bounded wait + JSON `503` — a JSON body can't carry incremental status.

**Reasoning normalization** — thinking models (Qwen3.8-thinking,
DeepSeek-R1, gpt-oss) emit `<think>…</think>` regions. Adapters differ:
llama.cpp can split server-side (`--reasoning-format`), mlx_lm/mlx_vlm
always stream raw tags inside `content`. The proxy normalizes every lane
(`llm_reasoning_parse`, default on): think regions in `delta.content`
become `delta.reasoning_content` — across arbitrary chunk boundaries,
including mid-tag splits — and `message.reasoning_content` on the
non-stream path. Chunks that already carry `reasoning_content` (or have
no tags) pass through; untouched chunks stay byte-identical. Clients get
the same OpenAI/DeepSeek wire format on every adapter.

Responses:

- `200` — upstream JSON or SSE relayed verbatim (streams include
  keepalive/reasoning during prepare).
- `400` — capability mismatch (vision/tools vs. explicit model).
- `404` — unknown model, or an explicit id without downloaded weights.
- `503` — queue full (`queue_max`), slot/admission timeout
  (`loading: true`, `retry_after_s`), load failure/timeout.
- `502`/`504` — upstream unreachable / watchdog timeout.

## Runtime config

### `GET /v1/config` / `PUT /v1/config`

`GET` returns every `RUNTIME_MUTABLE` knob as
`{key: {value, applies, source}}` — `applies` is `"immediate"`
(re-read per call) or `"next_model_load"` (baked into the managed
server's argv); `source` is `default`/`env`/`overlay`. `PUT` accepts a
partial patch `{key: value}`, validates type + range, persists the
overlay atomically to `model_dir/server_config.json`, and returns the
full new view. `null` removes a key from the overlay (env/default wins
again); unknown keys are `422`. Mutable keys today:
`llm_max_concurrent`, `llm_queue_wait_s`, `llm_queue_max`,
`llm_queue_fair_s`, `llm_stream_queue_wait_s`, `llm_keepalive_s`,
`llm_prio_internal`, `llm_prio_external`, `llm_upstream_timeout_s`,
`llm_stream_idle_s`, `llm_failed_ttl_s`, `llm_reasoning_parse`,
`llm_parallel`, `llm_pin`,
`llm_ctx`, `llm_kv_bits`, `llm_prefill_step`, `llm_draft`,
`llm_max_num_seqs`, `llm_prompt_cache_mb`, `llm_gpu_layers`,
`llm_kv_unified`, `llm_kv_per_slot`, `llm_kv_cache_type`,
`llm_flash_attn`, `llm_apc`, `llm_kv_scheme`,
`openai_image_wait_s`, `unload_idle_s`, `job_min_free_mb`,
`mem_headroom_mb`.

## LLM chat completions (adapter detail)

Third adapter family (`kind: "llm"`): local LLMs served as managed
OpenAI-compatible **server subprocesses** on a loopback port —
`mlx-lm`/`mlx-vlm` (`python -m mlx_lm.server` / `python -m
mlx_vlm.server`, Apple Silicon) and `llama.cpp` (`llama-server` binary or
`python -m llama_cpp.server`, GGUF weights; a `gguf_mmproj` projector file
enables vision). Vision adapters spawn `mlx_vlm.server`, not
`mlx_lm.server` — mlx_lm's server has no Qwen-family vision processor and
would silently drop image parts; the adapter picks the module itself
(`vision=True` → `mlx_vlm`). The proxy resolves the requested model, loads
its server through the registry's single-flight `get()` (concurrent
requests converge on ONE load), rewrites `model` to the id the inner server
actually serves, then relays the response verbatim — `stream: true` bodies
pass through as SSE.

#### Catalog

The built-in catalog is **platform-gated** — MLX quants on darwin-arm64,
llama.cpp GGUFs (each with a `mmproj-BF16` vision projector) on
CUDA/ROCm/other hosts. All entries are natively multimodal
(image-text-to-text), 262k context:

| id (darwin-arm64 / other) | weights | size |
|---|---|---|
| `qwen3.5-9b-mlx` / `qwen3.5-9b-gguf` | `mlx-community/Qwen3.5-9B-4bit` / `unsloth/Qwen3.5-9B-GGUF` Q4_K_M | ~6 GB |
| `qwen3.8-27b-mlx` / `qwen3.8-27b-gguf` | `mlx-community/Qwen3.8-27B-4bit` / `unsloth/Qwen3.8-27B-GGUF` Q4_K_M | ~16/~17 GB |
| `qwen3.6-35b-a3b-mlx` / `qwen3.6-35b-a3b-gguf` | `mlx-community/Qwen3.6-35B-A3B-4bit` / `unsloth/Qwen3.6-35B-A3B-GGUF` Q4_K_M (MoE) | ~20/~21 GB |
| `qwen3.5-122b-a10b-mlx` / `qwen3.5-122b-a10b-gguf` | `mlx-community/Qwen3.5-122B-A10B-4bit` / `unsloth/…-GGUF` split Q4_K_M (MoE; MLX needs ≥96 GB RAM) | ~70 GB |
| `qwen3.8-flash-next-mlx` (darwin only) | `mlx-community/Qwen3.8-Flash-Next-4bit` (≥128 GB RAM) | ~112 GB |

Image parts arrive as OpenAI `image_url` data-URIs; there is no model-side
image-count limit — context is the bound (the KIARA worker caps at 8
images/message anyway). User-registered repos are added via
`POST /v1/models/register` and persisted in
`model_dir/custom_models.json`. Adapter subprocess logs land in
`job_dir/llm-<id>.log`.

#### Install

`mesh_server/scripts/install_llm.sh` sets up the backend deps. On
darwin-arm64 it creates a dedicated `mesh_server/.venv-llm` holding
`mlx-lm>=0.32` + `mlx-vlm>=0.7` — both need `transformers>=5`, which
conflicts with the shared venv's `transformers<5` pin (torch/diffusers
extras). The mlx adapter resolves its interpreter as `MESH_LLM_PYTHON` →
`mesh_server/.venv-llm/bin/python` → `sys.executable`; a legacy
`mlx-lm<0.30` stays in the shared venv (`llm` extra) as fallback for older
architectures. On other hosts the script installs the `llm` extra
(`llama-cpp-python[server]`) into the shared venv — a system
`llama-server` binary or `LLAMA_SERVER_BIN` also works. GGUF vision needs
a llama.cpp build that supports the `qwen3_5` architecture family plus
`--mmproj` (added automatically for `gguf_mmproj` entries).

#### llama.cpp flag suite (CUDA/ROCm hosts)

On CUDA workstations prefer a real `llama-server` binary over the
`llama_cpp.server` Python fallback — only the binary does parallel
sequence slots and the unified KV pool. `mesh_server/scripts/
install_llm_cuda.sh` installs a current CUDA build (release binary or
`git clone && cmake` fallback; RTX 5090 / sm_120 needs CUDA ≥ 12.8 —
the repo's `Dockerfile.cuda` already ships that toolchain). Resolution
order stays `LLAMA_SERVER_BIN` → `PATH` → python fallback.

`server_argv` now probes `llama-server --help` once per binary (cached)
and only emits flags the build advertises — an unknown flag would crash
the spawn, so nothing below is passed blindly:

| knob | flag | effect |
|---|---|---|
| `llm_gpu_layers` (default -1) | `-ngl` / `--n-gpu-layers` | full GPU offload; a positive cap leaves VRAM for image/mesh models. **Also fixes the python fallback** whose `n_gpu_layers=0` default would run on CPU |
| `llm_kv_unified` (default on) | `--kv-unified` | `-c` becomes ONE KV pool shared dynamically by all parallel slots (vLLM-style) instead of ctx/parallel per slot — the concurrency lever |
| `llm_kv_per_slot` | `--kv-unified-per-slot` | optional per-sequence cap inside the shared pool (0 = pool limit only) |
| `llm_kv_cache_type` | `--cache-type-k/-v` | KV quant e.g. `q8_0` (≈½ KV VRAM) or `q4_0` |
| `llm_flash_attn` (default on) | `-fa` / `--flash-attn` | fused attention — less VRAM, faster long ctx |
| `llm_prompt_cache_mb` | `--cache-ram` (+`--cache-idle-slots`) | RAM prompt cache — repeat system prompts skip re-prefill |
| `llm_parallel` | `--parallel N` | sequence slots; **with `--kv-unified` the pool is shared, without it each slot gets ctx/N** — that combination is why the probe exists |

`--ctx-size` stays the pool size, `--jinja` the chat template, `--mmproj`
the vision projector. Adapters may carry `kv_bytes_per_token` (Qwen3.8
hybrid: only 16 of 64 layers are full-attention → ~256 KiB/token/seq);
the argv builder logs a `kv_budget` estimate at load.

The `llama_cpp.server` fallback gets `--n_gpu_layers`, `--cache_type_k/v`
and `--flash_attn` but stays **serial** (no slots, no KVU) — install the
binary for concurrent LAN traffic; the spawn log warns when knobs can't
apply on the resolved flavor.

#### RTX 5090 LAN preset

Recommended `/v1/config` values for a 32 GB Blackwell workstation serving
Qwen3.8-27B + concurrent image jobs on the LAN:

```json
{
  "llm_parallel": 8,          // shared-pool slots
  "llm_ctx": 32768,           // ONE unified KV pool (~8 GiB fp16)
  "llm_kv_unified": true,
  "llm_kv_cache_type": "q8_0",// halves the KV pool to ~4 GiB
  "llm_kv_per_slot": 8192,    // one client cannot hog the pool
  "llm_flash_attn": true,
  "llm_max_concurrent": 8,    // proxy admission matches slot count
  "llm_prompt_cache_mb": 4096,
  "llm_gpu_layers": -1        // cap e.g. 40 if Flux/TRELLIS must share VRAM
}
```

Q4_K_M weights ≈ 17 GB + ~4 GiB KV pool + overhead ≈ 22–24 GB — leaves
headroom for an image model; LLM and image jobs still compete for VRAM,
so either cap `llm_gpu_layers` or let the memory ledger evict/queue.

LAN exposure: `MESH_LAN=1` + `MESH_API_KEYS` (or `MESH_API_KEY`)
binds `0.0.0.0:8765`; **any non-loopback bind without an API
key refuses to start** — the Bearer middleware covers every endpoint but
`/v1/health` + `OPTIONS`. Keep the port firewalled to the LAN segment,
rotate keys when sharing the box, and point KIARA at it via
`base_url=http://<host>:8765/v1`.

#### Media-part gating

Chat content parts map to capabilities: `image_url`/`input_image` and
`video_url`/`input_video`/`video` all need `supports_vision` (mtmd
decodes video through the same mmproj), `input_audio`/`audio_url`/
`audio` need `supports_audio`. Auto/unknown-model requests pick only
capable adapters; a request that asks for a capability no loaded model
has gets an explicit `model_not_found`/`capability` error instead of a
silent modality drop. **Qwen3.8 does image+video, not audio** — audio
parts need a separate audio-encoder model (Qwen-Omni/Ultravox family,
registered via `/v1/models/register` with `supports_audio`).

`HF_TOKEN` in the environment — or the token stored via WebUI settings,
which the backend forwards per request — makes downloads of gated repos
work transparently. Gated means the HF account behind the token must
**accept the repo license first**: `black-forest-labs/FLUX.1-schnell`
(BFL license — instant accept), `facebook/dinov3-vitl16-pretrain-lvd1689m`
(Meta license — **manual review**, can take hours/days; TRELLIS.2 needs
it for its image encoder and has no workaround). Ungated:
`stabilityai/stable-diffusion-xl-base-1.0`, `stabilityai/sd-v1-5`,
`Qwen/Qwen-Image-Edit-2509`, `microsoft/TRELLIS` TripoSG weights.

The chat endpoint contract (capability-aware resolution, bounded
admission, error shapes) is documented under *OpenAI-compatible surface*
above.

## Model management

Weight downloads run on a `DownloadManager` thread per model — no model is
loaded while weights stream in, HF transfers resume partial files, and a
cancel just flags the job back to `idle`. Only llm adapters are
downloadable today (`hf_repo` snapshot / `gguf_files`); mesh/image adapters
report `downloaded` via availability and reject `POST …/download` with
`400`.

### `POST /v1/models/{id}/download`

Start (idempotent — an in-flight download returns its current status, an
already-downloaded model short-circuits to `done`). `404` unknown id.

### `GET /v1/models/{id}/download`

```json
{
  "status": "idle|downloading|done|error",
  "bytes_done": 0,
  "bytes_total": null,
  "error": null
}
```

### `DELETE /v1/models/{id}/download`

Flag a running download to stop → `{"ok": bool}` (`false` when nothing is
downloading).

### `DELETE /v1/models/{id}/weights`

Remove cached weights from disk. Guarded — refuses while the model is
loaded or downloading → `{"deleted": false, "error": "…"}`; on success
`{"deleted": true}`.

### `POST /v1/models/register`

Persist a custom HuggingFace repo as an llm catalog entry (effective
immediately, survives restarts):

```json
{
  "repo": "org/name",               // required
  "kind": "llm",                    // only "llm" is accepted today
  "backend": "mlx-lm",              // "mlx-lm"|"llama.cpp"|"" — "" = auto by device
  "name": "friendly name",
  "vision": false,
  "audio": false,
  "tools": true,
  "est_mem_mb": null                // admission estimate until measured
}
```

`200` → the created `ModelInfo`; `422` on an invalid repo or an entry
incomplete for its backend. For `llama.cpp` the server tries to infer the
GGUF file list from the repo (Q4_K_M preferred, `mmproj` detected →
`vision: true`); entries that stay unresolvable are skipped on load.

### `DELETE /v1/models/{id}/custom`

Remove a registered custom model → `{"ok": bool}`; `409` while the model
is loaded, `{"ok": false}` when the id isn't a custom entry.

## Queue & memory

Generation jobs share a model-affine scheduling queue and a **memory
ledger** (`model_dir/model_stats.json` persists measured peak RSS per
model):

- **Admission**: a queued job runs only when `free_mb ≥ est_mb +
  MESH_MEM_HEADROOM_MB`, where `est_mb = max(declared est_mem_mb,
  1.1 × measured peak)`. When it doesn't fit, idle warm workers then LRU
  registry residents are evicted; `pinned` models (llm with `MESH_LLM_PIN`)
  are never evicted. Jobs that can't fit wait as `"waiting for memory"` and
  fail with `insufficient host memory` after `MESH_QUEUE_MEM_WAIT_S`
  instead of OOM-crashing (or head-of-line blocking the queue).
- **Scheduling**: pick score = `waited_s` plus a `MESH_QUEUE_FAIR_S` bonus
  when the job's `resolved_model` matches the last-used model or an idle
  warm worker — same-model bursts batch on resident weights, but a job
  older than the fairness window always wins, so affinity can't starve.
- **Warm workers** (`MESH_WARM_WORKERS`): `gen_worker --serve` children
  keep one resolved model resident and serve subsequent same-model jobs via
  stdin/stdout (saves the per-job reload); bounded by `MESH_WARM_MAX`, they
  self-exit after `MESH_WARM_IDLE_S` of stdin silence and the parent falls
  back to a cold subprocess on death or model mismatch.
- **Multi-residency**: several models (any kind, incl. llm servers) may
  stay loaded simultaneously while they fit — the old single-resident
  invariant is replaced by memory admission.

### `GET /v1/queue`

```json
{
  "jobs": [
    {
      "id": "…",
      "kind": "mesh",               // "mesh" | "image"
      "model": "auto",              // requested
      "resolved_model": "triposg",  // adapter picked at submit/pick time
      "status": "queued",
      "waited_s": 12.3,
      "est_mem_mb": 6200,
      "message": "queued"           // "waiting for memory" while blocked
    }
  ],
  "free_mb": 41000,
  "residents": [
    {"id": "qwen3.5-9b-mlx", "mb": 5200, "kind": "model", "pinned": true, "idle_s": 3.1},
    {"id": "warm:triposg", "mb": 6100, "kind": "warm", "pinned": false, "idle_s": 41.0}
  ],
  "llm": {                            // interactive request lane (llm_proxy)
    "in_flight": 2,                   // requests holding a semaphore slot
    "waiting": 1,                     // requests queued for a slot
    "loading": [{"model": "…", "waited_s": 4.2}]  // loads inside admission
  }
}
```

## VRAM / OOM behaviour

- Residency is admission-controlled (see [Queue & memory](#queue--memory)):
  models only coexist while `MESH_MEM_HEADROOM_MB` stays free; non-pinned
  LRU residents are evicted for newcomers, `unload_all()` is the OOM
  recovery path.
- OOM during load or inference → job `failed` with a human-readable message
  ("VRAM exhausted — try a smaller model or fewer/smaller images"), the
  adapter is `unload()`ed and badlisted (`last_error` in `/v1/models`).
- `model: "auto"` selection skips badlisted adapters (automatic fallback
  flux → sdxl → sd15); an explicitly requested model surfaces its real error.
- `MESH_CUDA_OFFLOAD=auto|model|sequential|none` controls diffusers
  CPU offload on CUDA (default `auto` resolves the fastest tier that
  fits the card's *total* VRAM — `none` when the full bf16 pipeline fits,
  else `model`, else `sequential`; with `MESH_TORCH_QUANT=bnb8` the
  quantized `none` tier is what makes 20B-class models resident).
- Admission tracks **two** resources: host RAM (the `est_mem_mb` ledger)
  and VRAM (per-resident `vram_mb` committed at admission + a pynvml
  probe). Effective free VRAM = `min(probe, total − committed −
  MESH_VRAM_HEADROOM_MB)` — committed accounting covers in-flight loads
  (a model allocating 0→N GB over ~a minute is invisible to a probe).
  VRAM pressure evicts LRU idle warm workers, then registry residents —
  never an in-flight llm server.
- Request `width`/`height`/`count` are clamped per adapter before generation.

## New environment variables

In addition to the existing `MESH_*` knobs (see
[configuration.md](configuration.md) for the full table):

| Variable | Default | Notes |
|----------|---------|-------|
| `MESH_MEM_HEADROOM_MB` | `4096` | host RAM kept free when admitting a model |
| `MESH_WARM_WORKERS` | `1` | keep `gen_worker --serve` children resident between jobs |
| `MESH_WARM_IDLE_S` | `300` | warm worker self-exit after stdin silence |
| `MESH_WARM_MAX` | `2` | max concurrent warm workers |
| `MESH_QUEUE_FAIR_S` | `120` | fairness window — jobs older than this beat model affinity |
| `MESH_QUEUE_MEM_WAIT_S` | `300` | queued job waiting on memory fails after this (0 = never) |
| `MESH_JOB_MIN_FREE_MB` | `0` | refuse new jobs (→ `429`) when host free RAM is below this (0 = off) |
| `MESH_VRAM_HEADROOM_MB` | `1500` | device VRAM kept free when admitting a GPU-resident model — covers driver reclaim lag + the probe's own CUDA context |
| `MESH_TORCH_QUANT` | `none` | bitsandbytes weight quant for torch-image adapters (`bnb8`/`bnb4`/`none`/`auto`): transformer + text-encoder int8/fp4, VAE stays bf16. `bnb8` puts FLUX (~19 GB) and Qwen-Image-Edit fully VRAM-resident on 32 GB cards (needs `bitsandbytes` in the venv) |
| `MESH_LLM_PIN` | `0` | pin loaded llm servers — never evicted for memory pressure |
| `MESH_LLM_LOAD_TIMEOUT_S` | `300` | readiness bound for a managed llm server subprocess |
| `MESH_LLM_CTX` | `16384` | context size passed to llama.cpp servers |
| `MESH_LLM_PYTHON` | `""` | interpreter for mlx llm servers (else `mesh_server/.venv-llm/bin/python`, else the shared venv) |
| `LLAMA_SERVER_BIN` | `""` | explicit `llama-server` binary (else PATH, else `llama_cpp.server`) |
| `MESH_API_KEY` / `MESH_API_KEYS` | `""` | bearer token(s) — **required** for any non-loopback bind |
| `MESH_LAN` | `0` | `1` binds `0.0.0.0` when `MESH_HOST` is unset (requires keys) |
| `MESH_CORS_ORIGINS` | `""` | comma list; empty = `*` in LAN mode, off otherwise |
| `MESH_LLM_MAX_CONCURRENT` | `4` | proxy semaphore over concurrent llm requests (0 = unbounded) |
| `MESH_LLM_QUEUE_WAIT_S` | `30` | bound on llm slot + memory-admission waits before `503` |
| `MESH_LLM_PARALLEL` | `1` | llama.cpp `--parallel N` — applies at next model load |
| `MESH_LLM_GPU_LAYERS` | `-1` | `-ngl` — -1 = full offload, positive cap leaves VRAM for image models |
| `MESH_LLM_KV_UNIFIED` | `1` | `--kv-unified` shared KV pool (probed; skipped on old binaries) |
| `MESH_LLM_KV_PER_SLOT` | `0` | `--kv-unified-per-slot` per-seq cap inside the pool (0 = pool limit) |
| `MESH_LLM_KV_CACHE_TYPE` | `""` | `--cache-type-k/-v` e.g. `q8_0` ("" = f16 default) |
| `MESH_LLM_FLASH_ATTN` | `1` | `-fa`/`--flash-attn` when the binary advertises it |
| `MESH_LLM_PROMPT_CACHE_MB` | `0` | `--cache-ram` host prompt cache (llama.cpp; skipped with mmproj) |
| `MESH_LLM_APC` | `0` | mlx_vlm `APC_ENABLED=1` block-level prefix cache |
| `MESH_LLM_KV_SCHEME` | `""` | mlx_vlm-only `--kv-quant-scheme` (`uniform`\|`turboquant`, needs `llm_kv_bits`) |
| `MESH_OPENAI_IMAGE_WAIT_S` | `600` | sync-wait bound for `/v1/images/*` wrappers |

## Semantics

- Meshes are cleaned on the server (floaters, normals, holes) but **not**
  scaled/oriented — KIARA's `cad/mesh_ops.py` owns the frame contract.
- Results expire after `MESH_JOB_TTL_S` (default 1 h).
- The client cancels the server job whenever its own agent job is cancelled.

## Error behaviour expected by the backend

- `GET /v1/health` non-200/timeout → `mesh_available = false` → mode falls
  back to CAD.
- `status == "failed"` → `MeshGenError` → iteration retry with a new seed.
- Poll timeout (`MESH_TIMEOUT_S`) → `MeshGenError`; client issues `DELETE`.

## See also

- [Mesh generation](mesh-generation.md) — how the backend drives this API
- [`mesh_server/README.md`](../mesh_server/README.md) — adapters and setup
