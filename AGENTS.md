# AGENTS.md — working rules for this repo

## What this is
LLM-driven CAD agent ("KIARA"): images + text prompt → parametric build123d code →
verified 3D model (STEP/STL/3MF/GLB/DXF/SVG) for 3D printing & CNC.
Stack: FastAPI + SQLModel/Postgres + arq/Redis + build123d/bd_warehouse + React/Vite/Three.js.
The authoritative design document is `docs/architecture.md` (derived from the master plan).
Documentation index: `docs/README.md`; human-facing dev guide: `CONTRIBUTING.md`.

## Commands (run from repo root)
- One-command start:     `make start` / `./scripts/start.sh` — auto-detects GPU
  tier (mlx|cuda|rocm|none), installs the mesh adapter (start re-probes the
  tier's default mesh+image adapters and re-runs setup when they rot — a
  surviving venv is no proof of availability; `GPU_TIER=none` opts out),
  starts the docker stack. GPU generation itself is served by a **kiara-edge
  client** (pairs itself over the tunnel) or a dev `make mesh-server` —
  start.sh never spawns a mesh server; it only seeds `MESH_BASE_URL` when
  one already answers on :8765 or the env pins it. `make stop`,
  `make status`, `make autosetup`,
  `scripts/setup.sh --doctor`, `make help` lists every annotated target.
- Launcher scripts share `scripts/lib/ui.sh` (spinner/step output, `run_step`
  live-log, `wait_for_url`, port/disk/pidfile helpers, failure traps —
  bash 3.2, TTY+NO_COLOR aware) and `scripts/lib/pkg.sh` (venv/installer/
  clone/HF-download helpers used by `mesh_server/scripts/install_*.sh`).
  Per-run logs land in `logs/<name>-<ts>.log`. Extend the libs rather than
  duplicating output/detect code in a new script.
- Self-update: `make update` / `scripts/update.sh` (`--check`, `--ref`,
  `--rollback`, `--force`) — pull + **pg_dump backup** + deps + rebuild +
  restart + verify, driven on the host by the token-authed updater daemon
  `scripts/update_server.py` (:8766, survives the restart it drives); the api
  only proxies it via `/api/system/*` and the GUI card lives in Settings →
  System. Never put update/git logic inside the api container — it can't see
  the repo. See `docs/updating.md`.
- Local-production hardening (`docs/local-production.md`): the updater daemon
  doubles as the **watchdog** — stalled-update kill and compose healing
  (never resurrects an intentional `stop.sh` down / ExitCode 0), all
  suppressed mid-update. The GPU client supervises itself (systemd unit on
  the box kills/restarts its whole child tree — verified `kill -9` clean).
  Job recovery: `Job.payload` envelopes + Redis AOF +
  a 60s sweeper re-enqueueing lost `queued` rows (deterministic arq job ids).
  Ops: `make backup` (pg_dump → data/backups), `make prune` (aged logs/tmp +
  docker dangling), `make autostart` (launchd/systemd supervisor install),
  `GET /api/system/stack`, `POST /api/system/stack/restart/<svc>`,
  `run/watchdog.json`. Frontend: ErrorBoundary + webglcontextlost recovery —
  every user-facing string goes through `t()` in all 9 locales.
- Setup env once:        `python3 -m venv .venv && .venv/bin/python -m pip install uv`
- Install backend deps:  `make sync`            (creates backend/.venv via uv)
- Infra for local dev:   `make infra`           (postgres+redis via docker-compose.dev.yml)
- Run api (local):       `make dev-api`
- Run agent worker:      `make dev-worker`
- Run cad executor:      `make dev-executor`
- Run frontend dev:      `cd frontend && npm install && npm run dev`
- Full stack (docker):   `make up` → http://localhost:8080
- Tests:                 `make test`  (or `cd backend && ../.venv/bin/uv run pytest tests -x -q -m "not verify"`)
- FEM verification:      `make fem-verify` — `tests/femverify/` declarative
  suite (fast analytical cases + `verify`-marked heavy benchmarks/convergence
  trends + MMS order check + TopOpt invariants; opt-in CalculiX same-mesh
  cross-check via `CCX_PATH`). Cases are JSON in `tests/femverify/cases/`;
  see `docs/fem-verification.md`.
- Lint/format check:     `make lint`, autofix `make fmt`
- Evalkit (durable):     `make eval` — runs `evals/suite/*.json` through the live
  API; every stage spawns real versions/jobs under fixed `eval:*` projects,
  archives under `evals/results/` (gitignored). Options via `ARGS`, e.g.
  `make eval ARGS="--case l_bracket_rib --stages codegen"`.
- Evalkit (scratch):     `make eval-quick` — same suite in-process on a
  throwaway sqlite+data dir (`evals/scratch/`, ephemeral, excluded from
  reports/baselines); no API/Redis/Docker needed.
- Eval reports:          `make eval-cases` (suite overview), `make eval-report`
  (variant x case table, `ARGS="--include-scratch"` folds in scratch runs),
  `make eval-baseline ARGS="save <label>"` / `ARGS="diff a b"`,
  `make eval-clean` (guarded dry-run; `ARGS="--wipe-db --purge-files --yes"`
  executes — preserves runtime settings/secrets unless `--with-settings`).
- Mesh runtime (dev lane): `make mesh-sync && make mesh-server`  (own uv env in
  `mesh_server/`; `MESH_FAKE=1` for GPU-free runs; see `docs/mesh-generation.md`).
  Deployments never run this natively — a kiara-edge client manages the
  gen-only child instead (`MESH_GEN_ONLY=1`, edge owns VRAM via lease RPCs).
  Point kiara at a standalone meshserver via `mesh_base_url` (env seed or
  Settings); `start.sh` auto-seeds when one already answers on :8765.
- Mesh-server tests:     `cd mesh_server && uv run pytest`
- Mesh runtime (standalone): `meshserver serve` — binds `MESH_HOST:MESH_PORT`;
  any non-loopback bind WITHOUT `MESH_API_KEY` refuses to
  start (BearerAuthMiddleware enforces `Authorization: Bearer` per request,
  only `/v1/health`+`OPTIONS` exempt). OpenAI-compatible surface:
  `/v1/chat/completions` (multimodal, capability-aware `select_llm` — vision
  requests never land on text-only models), `/v1/embeddings`,
  `/v1/images/generations|edits` (sync wrappers over the shared job queue),
  `/v1/models` dual-shape. LLM admission is bounded (`MESH_LLM_MAX_CONCURRENT`
  semaphore + `MESH_LLM_QUEUE_WAIT_S` → honest `503{loading,retry_after_s}`,
  `MESH_LLM_PARALLEL` = llama.cpp `--parallel` at next load) — runtime-mutable
  via auth'd `GET/PUT /v1/config` (overlay `model_dir/server_config.json`;
  see `docs/mesh-server-api.md`). llama.cpp flag suite (CUDA hosts):
  `MESH_LLM_KV_UNIFIED` (`--kv-unified` shared KV pool — the vLLM-style
  concurrency lever), `MESH_LLM_KV_PER_SLOT`, `MESH_LLM_KV_CACHE_TYPE`
  (`q8_0` etc.), `MESH_LLM_FLASH_ATTN`, `MESH_LLM_GPU_LAYERS` (`-ngl`,
  -1 = all) and `MESH_LLM_PROMPT_CACHE_MB` (`--cache-ram`) — all
  feature-probed against `llama-server --help` so old binaries stay safe;
  `mesh_server/scripts/install_llm_cuda.sh` installs a current CUDA build
  (RTX 50xx/sm_120 needs CUDA ≥ 12.8). Multimodal gating: video parts map
  to `supports_vision`, audio parts to `supports_audio` (registered via
  `/v1/models/register` `audio: true` — Qwen3.8 itself does image+video
  but NOT audio). vLLM backend (linux-cuda, safetensors incl. NVFP4):
  `adapters/llm_vllm.py` — `vllm serve` subprocess from a dedicated
  `mesh_server/.venv-vllm` (`scripts/install_llm_vllm.sh`,
  `MESH_LLM_VLLM_BIN`); `MESH_LLM_CTX`→`--max-model-len` (the REAL
  per-request bound — vLLM preempts instead of slicing, so
  `Adapter.per_request_ctx` reports it unshared and the
  `/v1/models`+max_tokens clamp follows), `MESH_LLM_PARALLEL`→
  `--max-num-seqs`, `MESH_LLM_VLLM_GPU_UTIL` (VRAM pre-allocation —
  admission is util×total, NOT weights+ctx), `MESH_LLM_VLLM_KV_DTYPE`
  (fp8* only — llama quant names never map), `MESH_LLM_VLLM_ENFORCE_EAGER`,
  `MESH_LLM_VLLM_QUANTIZATION`, `MESH_LLM_VLLM_MAX_LEN` (vllm-only ctx —
  admission `free-headroom >= util×total` and vLLM's internal KV check
  collide on 32 GB cards at 131k, so the backend serves its own
  max_model_len while llama keeps `llm_ctx`). Tool calls need the probed
  `--tool-call-parser`; `--reasoning-parser` is deliberately NOT emitted
  (the proxy splits think-tags itself; also dodges the sm_120+NVFP4 init
  segfault vllm#66423). Deploy gotchas: vLLM ≥0.34 hides flags behind
  `serve --help=all` (plain `--help` is a group summary — the flag probe
  tries both), flashinfer JIT-builds kernels outside the cubin cache
  (xqa decode) so the child PATH gets the venv's bin dir (pip-installed
  ninja) plus `CUDA_HOME/bin`. Cold-start: `MESH_LLM_AUTOLOAD=<model>`
  warms the model at startup through the real request path. Orphan
  reaping: every llm child lands in `/tmp/meshserver-jobs/llm-children.json`
  (pgid state) — vllm EngineCore grandchildren outlive a SIGKILLed parent;
  supervised deployments delegate the sweep to the kiara-edge client
  (its supervisor kills the child tree; systemd `KillMode=control-group`
  reaps whatever survives). qwen3.x chat templates pre-open `<think>` in the prompt —
  output starts mid-reasoning with only a lone `</think>` ever arriving;
  the proxy splits that implicit-open dialect on BOTH levels (split logic
  + byte prefilter), but a completion truncated INSIDE reasoning still
  leaks CoT into `content` (open item — needs per-request thinking state
  threaded into the split).
- Edge pairing (kiara-edge auto-connect): GPU workstations pair zero-config
  exactly like the AR headsets — `kiara/edge_devices.py` mirrors
  `sync_devices.py` semantics (registrations inert, only admin decisions
  change access, token change on a known id forces re-pending). Open by
  construction: `POST /api/edges/register` + `GET /api/edges/pair/{id}/status`
  (self-authed); admin surface `GET/POST/DELETE /api/edges/devices*` sits on
  endpoint-level `require_admin` because the edge_link router carries
  per-endpoint auth (websockets can't ride browser sessions). The websocket
  `/api/edge/link` (legacy alias `/api/sidecar/link`) accepts approved per-edge tokens (cryptographically
  bound to the device row via the hello) OR the deployment credential
  (env `KIARA_EDGE_TOKEN` else auto-generated+persisted `edge_link_token`
  AppSetting — the unbound bootstrap path); with neither any approved edge
  nor any deployment credential the surface is closed entirely. db outages
  read as pairing-unavailable, never as stricter-than-pre-pairing lockout.
  Reverse view `/api/edge/v1/*` uses server-token auth — edge tokens are
  tunnel credentials and never pass as consumer credentials (separation).
  The admin management view `/api/edges/{name}/admin/*` rides the same
  tunnel to the edge's `/internal/admin/*` surface, gated by
  `require_admin` (session auth — the UI never holds a tunnel
  credential). It backs the Clients UI (`ClientCard.tsx` inside
  `EdgesTab.tsx`): status/residents, config GET/PUT, runtime
  start/stop/restart, llm+gen log tails, repo downloads and the merged
  model catalog all proxy through it; `api.edgeAdmin*` in `lib/api.ts`.
  Auto-integration (`_maybe_auto_integrate`): the first approved edge's
  connect wires untouched-factory runtime config (`mesh_base_url`→tunnel,
  llm flip only when mesh IS the edge tunnel) — never over operator
  settings; `save_runtime_settings` does not commit, the integration owns
  that commit. UI: Settings → Clients tab (`EdgesTab.tsx`). Tests mirror the
  headset suite: `tests/unit/test_edge_pairing.py`.

## CI (GitLab RWTH)
`.gitlab-ci.yml` mirrors `make lint` + `make test` on the project runner
(kiara-dev, systemd-user `gitlab-runner.service`); RWTH provides no shared
runners. Details + the kiara-dev bridge-NAT root cause: `docs/ci.md`.
Never merge with red lint — `ruff check`, `ruff format --check`, tsc and
i18n parity are hard gates.

## Conventions (must follow)
- Python: type hints everywhere; `ruff` line-length 100; async FastAPI handlers;
  pydantic v2 for all JSON; no business logic in routers; `structlog` not `print`.
- TypeScript strict; functional components; TanStack Query for server state; Tailwind only.
- Never put LLM/HF secrets in logs/traces or return them via the API — stored
  runtime secrets are Fernet-encrypted at rest (`kiara/secrets_crypto.py`,
  `enc:v1:` in DB, key `KIARA_SETTINGS_KEY` or `data/.settings.key`).
  Never commit `.env*` or `data/.settings.key` — `.env.example` is the only
  tracked env file (docker-compose overrides; the app reads config from the
  DB). Keep secrets out of screenshots/docs.
  Trace messages replace image data with placeholders.
- Every prompt lives in `backend/kiara/agent/prompts/*.md` — never inline prompt text in Python.
- All file paths go through `kiara/storage.py`. All DB writes in short transactions.
- LLM-generated code must ONLY ever run through `cad/sandbox.py` (AST allow-list + subprocess
  rlimits + import hook) inside the executor environment. Never `exec()` user code in-process.
  With `exec_warm_runner` (default on) the sandbox forks a pre-warmed `cad/zygote.py`
  child instead of a cold subprocess — identical isolation; falls back to cold on any
  zygote failure. Keep both paths' limits/guards in sync when touching either.
- CPU/memory budgets come from `cad/resources.py` (cgroup-aware: `cpus:` in
  compose is a CFS quota, NOT a cpuset — always intersect affinity with
  cpu.max). `exec_threads`/`exec_pool_workers`/`audit_parallel_runs`/
  `exec_mem_limit_mb` are `0` = auto; explicit values win. Fork pools share
  state via the module-global `_POOL` (COW) — `CaseSolve.factor` is not
  picklable. Parallel audits must run the cold path (zygote serializes).
  RLIMIT_CPU counts CPU-seconds across threads — scale it via
  `resources.rlimit_cpu_s`; the proc timeout stays the wall-clock deadline.
  Container caps auto-size via `scripts/lib/host_detect.sh` → `.env`
  (`KIARA_EXECUTOR_CPUS/_MEM`, `KIARA_WORKER_*`); user keys win.
- Allowed imports for generated code: build123d, bd_warehouse.*, cadlib, math, numpy,
  typing, dataclasses. `cadlib` (`kiara/cad/cadlib/`) is the reviewed helper library —
  extend it deliberately, never import unlisted modules from it (the runtime guard
  treats its internals like generated code).
- Data hierarchy: `Project → Part → Version` — every version belongs to one
  part; each part has at most one **accepted master version**
  (`Version.accepted_at` non-null, user-verified). Set/clear only via
  `parts_svc.set_version_accepted` (clears siblings atomically; REST PATCH
  `{accepted}`, chat/MCP `accept_version`, `PartOut.accepted_version_id`).
  Newer versions never inherit the flag; deleting a master returns
  `deleted_master:true` and leaves the part masterless — no auto-reassign.
  List endpoints (`/projects/{id}/versions`, `/projects/{id}/parts`) and all
  version trees are newest-first (number desc); `buildVersionRows` /
  `groupVersionsByPart` enforce the same order client-side.
- Standard-part contract: `spec.standard_parts` (StandardPartSpec) is the structured
  catalog intent — `standard_parts.build_standard_part_code` turns it into a
  sandbox recipe (PARAMS + `KIARA_FEATURES` + `KIARA_BOM` declarations), never a
  free-form guess. Threads are level-of-detail split by the executor-injected
  `KIARA_DETAIL_MODE`: "preview" = fast simple body + helix-line render overlay,
  "export" = real helix (`simple=False`) — the orchestrator re-runs the winning
  candidate in export mode and fails if `thread_count` falls short.
- Agent robustness pipeline (local-model friendly): `cad/errordiag.py` classifies
  exec failures, `cad/patch.py` applies `PatchResponse` find/replace hunks
  (contract-validated), `cad/features.py` measures geometry (holes, countersinks,
  rounds, chamfers — plus quiddity patterns/bosses/fillets via
  `cad/recognition.py`) for feedback, `agent/autofix.py` retries dim errors via
  `params_override` without an LLM call, `agent/steps/improve.py` patches the
  best-so-far code instead of regenerating. Structured iteration issues persist
  on `Version.issues`; `cad/verifyspec.py` adds the canonical
  PASS/FAIL/UNVERIFIED conformance report on top.
- build123d-mcp ports (the sandbox boundary still rules): `cad/inspect_tools.py`
  injects `measure`/`find_holes`/`cross_sections`/`clearance`/`bbox_dims` into
  generated code via runner_entry — never import them from generated code or
  cadlib (the ImportGuard blocks it). Staged `kind="build"` codegen sessions
  construct parts feature-by-feature (`add_block`/`checkpoint`/`rollback` +
  sandbox `verify`) when `agent_staged_build` != off. `cad/design_audit.py`
  perturbs PARAMS ±ε for robustness (audit_params task + run_params
  pre-flight), `cad/editfeature.py` resizes plain through-holes on existing
  B-Reps behind a hard gate (`POST /versions/{id}/edit-feature`),
  `cad/defects.py` locates BRepCheck faults with coordinates and the STEP
  roundtrip gate catches "valid in memory, broken on export",
  `cad/compare.py` diffs/interference-checks solids.
- Context-window detection (`llm/capabilities.py` + `LLMClient._ensure_caps`): the
  effective window resolves manual `llm_context_tokens` (>0) → DB cache
  (`AppSetting` row `llm_caps`, keyed by model id) → live probe
  (`/models` vLLM `max_model_len` / OpenRouter `context_length` / client
  `context_len` → LM Studio `/api/v1|v0/models` → llama.cpp `/props` →
  Ollama `/api/show` → static name table), plus opportunistic learning from
  provider error bodies (`parse_ctx_from_error`). Probing is lazy, once per
  role per client; results persist via `caps_cb`. `llm_max_tokens=0` means
  auto → `clamp(ctx//4, 2048, 128k)`, additionally clamped so
  prompt (`estimate_prompt_tokens`) + completion fits the window; explicit
  values are hard caps still clamped to fit. When the estimated prompt
  exceeds `agent_context_budget_frac` of the window, the tool loop condenses
  early and `chat_worker` collapses history into a `[EARLIER CONVERSATION
  SUMMARY]` digest instead of silently truncating. Cached probes expire
  after `_CAPS_TTL_S` (6h) and re-validate live — the served window is a
  deploy property, not a model constant. The mesh client reports its
  effective ctx as `context_len` in `/v1/models` (`MESH_LLM_CTX` beats
  the adapter catalog max) — and with `llm_parallel>1` it reports the
  **per-request guarantee** (`ctx//parallel`, or `llm_kv_per_slot` when
  tighter), because llama.cpp slots share one KV pool and clients must
  budget for the fair share, not the pool total. The prompt estimator
  (`estimate_prompt_tokens`) is usage-calibrated: real
  `usage.prompt_tokens` feeds an EMA `est_scale` back into future
  estimates (persisted in `llm_caps`, survives re-probes and restarts).
  llama.cpp's decode-time pool overflow (`500 "Context size has been
  exceeded."` — no limit number) shrinks the client's assumed window
  in-memory below the just-failed request size; admission-400 overflow
  (`exceed_context_size_error`, `n_ctx`) is learned via `_learn_ctx` and
  must NOT trigger `_handle_400` payload stripping (tools_ok would latch
  False for the role).
- Adaptive reasoning: `agent/thinking.py` resolves per-call `extra_body`
  (provider-dialect JSON in `llm_thinking_body_on/_off/_medium/_high`) —
  `llm_thinking` defaults to `"always"` (thinking on, bounded effort);
  `"auto"` enables it only for `llm_thinking_hard_steps` (empty by
  default) and once the orchestrator latches `ctx.thinking_escalated`. The
  escalation is staged on `ctx.thinking_level` (1 → medium, 2 → high) and
  fires ONLY on stall (`llm_thinking_escalate_after` iterations without
  progress) or a measured dq regression ≥ 10 — never on a single patch miss.
  Empty body settings fall back to a built-in dialect on the client
  backend: off → `{"chat_template_kwargs": {"enable_thinking": false}}`,
  on/medium/high → `reasoning_effort` low/medium/xhigh sent BOTH top-level
  and inside `chat_template_kwargs` (never bare `"high"` — the Qwen3.8
  template enum is low/medium/xhigh). External providers keep the
  empty-body contract (provider default). Thinking calls get
  `max_tokens=llm_thinking_max_tokens` when set — reasoning shares the
  completion budget.
  `agent/quickref.py` serves runtime-introspected signatures to the `quickref`
  tool.
- Loop progress is measured by `agent/quality.py` `det_quality` (verify_spec
  PASS/FAIL → 0..100) — the critique score saturates at 0 and cannot detect
  stalls. A stall gets ONE fresh-codegen escape before finalising; a
  mesh/hybrid→CAD fallback rewrites the plan via `cad_fallback_plan` so
  `load_mesh_solid` never reaches the prompt.
- `cadlib.strut(p0, p1, width, thickness)` builds a straight diagonal bar
  between two points — a "Strebe/brace" is never a filled triangular gusset
  (`rib` is). Bound hole snippets cut only through their declared host plate
  (`through_hole(depth=host_span+0.5)` on the hi face) so struts/ribs on the
  same bore line stay intact.
- Coordinate frame contract: X=length, Y=width (+Y front), Z=height; part rests on XY plane,
  centered at origin; mm units. Result must be assigned to `result`; flat parts may also
  assign `flat_profile`. The same contract applies to post-processed meshes
  (`cad/mesh_ops.py`) — raw generator output lives in normalized space and is
  oriented/scaled by the executor pipeline, never by the mesh server.
  Guide/assembly side words are OPERATOR-relative (`solver.GUIDE_*` is the
  single source): facing the +Y front, operator-left = +X — a manual's
  "links" therefore binds to +X, which is the part's authored RIGHT side.
  Never mix left=-X with front=+Y (that pair only fits a -Y front).
  Unity emission (`guide/unity*.py`) maps the working face +Y -> -Z and
  operator-left +X -> -X — the published suite convention (verified on a
  reference guide); the scene/GLB display map (-x,z,y) is its flipZ dual.
- Mesh generation: only the worker talks to `mesh_server` (`MeshPort` in
  `agent/mesh_client.py`); the executor receives GLBs as `DATA_DIR` files via
  the `process_mesh` task. `load_mesh_solid()` exists in generated code only
  for `resolved_mode="hybrid"`.
- Mesh refine: agent mesh transforms are recorded as `MeshOp` lists
  (`cad/mesh_ops.py` `OPS_REGISTRY` → `MeshPostParams.ops` → `version.params`)
  and replayed deterministically in the executor (`baseline_mesh` +
  `apply_ops`). The worker-side workbench (`agent/mesh_tools.py`) previews
  the same code path — never treat the workbench mesh as the authoritative
  output.
- Hybrid mesh booleans: `cad/mesh_boolean.py` is the trusted manifold3d
  backend (no `kiara` imports — it loads inside the sandbox). `runner_entry`
  injects it via `cadlib.ops.set_boolean_backend()` so `mesh_cut`/`mesh_fuse`/
  `mesh_intersect`/`trim_below` keep OCC first and only rescue on
  None/exception/wreckage. The runner also attaches the source trimesh to the
  imported solid (`_kiara_mesh` attr) — re-tessellating a sewn solid costs
  minutes, never drop that attachment. `mesh_to_solid` returns a
  `UnifySameDomain`-unified solid; anchor bores measured on the image are
  deterministically re-cut by the runner when generated code missed them.
- Structural verification hardening (`docs/fem-topopt.md`): the headline
  safety factor is `sf_verified` — the worst case across the nominal /
  eroded / dilated export-mask realizations solved by
  `engine._verify_export_structure` (shared by the topopt, infill and
  resample pipelines). `sf_export` is the nominal printed-mesh value and
  `sf_mask` the idealized voxel mask — gate on `sf_verified`, never on the
  mask number alone. `voxelize(coverage=True)` records per-cell fill
  fractions (`fem_verify_coverage_e`) which scale `elem_E` at the boundary;
  `fem_loadpath_cert` attaches the FEM-independent min-cut certificate
  (`load_path_ok`, `bottleneck_mm2`, `sf_floor` — `load_path_ok=false`
  invalidates the run); `fem_verify_mesh_shift` flags grid sensitivity.
  Infill runs may add the homogenized lattice model (`sf_homog`,
  `sf_micro`; `elem_class`/`class_D`/`micro_amp` into `run_fem_domain`,
  `model="homogenized"`). Every auxiliary layer degrades to warnings —
  only a nominal-solve failure falls back to the mask report. When adding
  SF-bearing fields, thread them through `toolloop._METRIC_KEYS` so
  compaction doesn't drop them, and chain fallbacks on `is None` (a solved
  SF of 0.0 is a verdict, not a missing value).
- Native kernels (`backend/kiara_native`, optional Rust/PyO3): build with
  `cd backend/kiara_native && uvx maturin develop --release` — **re-run after
  every `make sync`** (uv sync removes non-locked packages). The module is
  strictly additive: `kiara/cad/native.py` is the only import point, every
  helper returns `None` on missing/failed native and the caller keeps the
  Python path. Kill switches: `KIARA_NATIVE=0` (master), `KIARA_NATIVE_GEOM=0`
  / `KIARA_NATIVE_FEM=0` (bisect). Rules for crate changes: NO global thread
  pools (the executor forks sandbox/pool children — `std::thread::scope`
  only), deterministic output per input, trimesh/scipy conventions
  replicated verbatim (parity tests in `tests/native/` gate every swap).
  In Docker the `rust-builder` stage builds the wheel; install it AFTER
  each stage's last `uv sync`.
- Commits: one per milestone step, descriptive message.

## MCP server (`kiara/mcpserver/`)
- Exposes the deterministic tool surface to external agents over MCP —
  **strictly LLM-free**. `McpToolSession` runs with `ctx.llm = None`;
  `generate_part`/`edit_version`/`answer_questions`/`enqueue_resume` and every
  `delete_*` tool must never appear in `MCP_TOOL_SCHEMAS`/`MCP_HANDLERS`.
- New MCP-only tools go in `mcpserver/tools.py` (schemas use the agent
  `_fn()` format; handlers are async `(session, args) -> dict` and must
  delegate to `session`/spawn/executor helpers — never duplicate business
  logic). `MCP_HANDLERS` shadows same-named `_tool_*` methods on MCP
  sessions only (`_mcp_handlers_enabled`).
- Transports: `kiara mcp` (stdio) and `/mcp` on the API (Streamable HTTP,
  `KIARA_MCP_TOKEN` bearer when configured). Spawn tools default `wait=false`
  on this surface. See `docs/mcp-server.md`.

- Anleitungsbuilder (PDF manual → Unity AR guide, `docs/anleitungsbuilder.md`,
  master plan `docs/anleitungsbuilder-masterplan.md`): `kiara/guide/` package,
  `JobType.guide`/`VersionKind.guide` (migration `v3l4m5n6o7p8`), `AssetKind.pdf`/
  `cad_glb`. Missions run as bounded `run_session` calls with per-mission tool
  allowlists (`guide/tools.py`); `GuideState` is the atomic blackboard keyed by
  the guide Version's `guide/` dir (never the job id). Placement math is
  server-side only (`guide/solver.py`) — the LLM picks preview
  `candidate_id`s, never transforms. Heavy CAD work (`extract_ports`,
  `render_assembly`) runs on the `cad-light` executor lane; collisions use
  manifold3d. Unity export converts mm/Z-up RH → m/Y-up LH explicitly
  (`guide/unity.py`, golden-tested). Guide jobs need `KIARA_AGENT_MAX_JOBS ≥ 2`
  when generating missing parts. Scene texts live in `state.annotations`
  (kind `arrow`: `part_id`+`approach_axis`+`label`; kind `text`:
  `position`+`text`) — edited via the guide REST endpoints and the
  GuideEditor (step cards + clickable 3D labels). Free-text placard
  placement is ONE shared rule — `solver.text_field_pos` pushes radially
  OUT of the silhouette of the parts visible at that step
  (`placed_in_step ≤ step`) and lifts above the anchor's bbox top;
  `annotate_tools`, the REST default, the unity fallback and the TS
  mirror `guidePlacement.ts` must stay in sync. Text `part_id` is stored
  as the INSTANCE id (leader line → that copy's bbox top); arrows keep
  their caller-given anchor.
  - Step caption: `step.display_text` is THE one step text — it renders
    as the step card, the AR `display_text` banner, AND a synthetic
    in-scene caption placard (`solver.step_caption_pos`, emitted as a
    `caption:true` text row; frontend `CaptionPlacard` in
    `guideAnnotations.tsx`). It is NOT a stored annotation — `add_text`
    placards stay extra notes and must never restate the caption
    (`guide_annotate.md` enforces).
  - Arrow parity: `state.annotations` is the single arrow source for
    frontend + AR. `add_arrow` AND the REST POST/PATCH endpoints both
    resolve part + snap to `_joint_arrow_evidence` (moving-port pos +
    negated fixed-port normal) — `direction` words/raw vecs are only the
    joint-less fallback; PATCH explicit `approach_axis` wins verbatim
    (gizmo path). The editor sends `direction`, stores the vec only as
    pre-POST preview and adopts the response verbatim. Unity emit dedupes
    authored arrows over `_joint_arrows` for the same (step, moving
    part/instance) and anchors at the stored `position`.
  - Scene parity: `guideSceneShell.tsx` is the ONE canvas chrome
    (bg/lights/AdaptiveGrid/frame wrappers/CameraFit/OrbitControls) used
    by GuideScene AND GuideEditor — the editor is WYSIWYG; its extras
    (selection tint, TransformControls via root portal, hit-proxies,
    context menu) are interaction layers only, plus opt-in
    isolate/play toggles defaulting off.
  - Mission-loop guards: every guide-side dir goes through
    `storage.ensure` (worker is root, the executor uid-1000 writes
    renders/media — a root-owned 0o755 dir is Errno-13). `render_assembly`
    distinguishes "nothing placed" (empty scene) from "render failed"
    (executor/infra error) — a render outage is never a review blocker
    (`guide_review.md`). `unplace_instance` lists `stranded_dependents`
    (joints it orphans). `find_matching_ports`/`alternative_pairs`/
    `suggested_pair` exclude ports already dead-pair-capped this session
    (`_dead_fixed_ports`, threshold = `_DEAD_PAIR_CAP`, not 1). A failed
    `assembly` mission restores the preassembly snapshot and DEGRADES to
    done when `_completeness_issues` is empty (`_restore_floor`) —
    review judges the real floor quality. `get_page_text` warns on the
    2nd re-read, refuses on the 3rd; session-wide error spend past 10 is
    named in guardrail tails (`_err_total`). Step-write tools get a
    mission-aware "use create_step" hint vs the "valid steps" list.
- **Generalizability is a hard requirement for the guide/assembly pipeline**
  (user rule, repeated many times — do NOT forget): every mechanism in
  `kiara/guide/` must work for ANY assembly manual, not the one currently being
  debugged. FORBIDDEN in pipeline code: manual-specific hacks, hard-coded part
  names/categories (e.g. "adapter", "elbow", "pipe", "casing", product names),
  hard-coded step counts/sequences/orderings, thresholds or special cases tuned
  to one fixture's geometry or wording, fallbacks that silently guess instead
  of failing honestly. What IS allowed: domain-general mechanics (port/socket
  mating, positional-qualifier parsing for target selection, premount/premount
  semantics, joint/bridge reconciliation) that derive decisions from the plan,
  the parts' port data, and the document — never from fixture knowledge. When
  unsure whether a heuristic generalizes, prefer honest failure/evidence over
  a guess that happens to fit the current fixture.
- **Deep root-cause work, never quick fixes** (user rule, repeated many
  times — do NOT forget): before implementing, reproduce the problem, trace
  the full code path, and identify the actual root cause — not the nearest
  symptom. Plan the fix at the correct level of abstraction, then implement
  it completely (mechanism + audit evidence + tests). No band-aid patches.

## Testing
- `tests/cad` must run both natively and inside the executor image
  (`docker compose run cad-executor pytest tests/cad` — requires tests mounted; use local run).
- Agent loop tests use `FakeLLM` — never call a real LLM in tests.
- Renders: pyvista offscreen; tests must skip gracefully if rendering unavailable.
