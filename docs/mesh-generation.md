# Mesh generation

Generation modes: `cad | mesh | hybrid | topopt | auto`.

KIARA can generate geometry in three ways and lets a planner pick:

| mode | what runs | output |
|------|-----------|--------|
| `cad` | build123d code → B-Rep | analytic STEP, all 6 exports |
| `mesh` | image→3D model → trimesh pipeline | STL/3MF/GLB (+ tessellated STEP when convertible) |
| `hybrid` | mesh → faceted B-Rep solid → build123d booleans | organic shape + exact features, all exports (STEP tessellated) |
| `auto` | planner decides (`plan.approach`) | — |

`auto` is the default (`agent_default_gen_mode` runtime setting, project settings,
`GenerateRequest.mode`, CLI `--mode`). Guard rails: `mesh`/`hybrid` need
**at least one image** and a **reachable mesh server** — otherwise the run
falls back to CAD with a note in the job log and `resolved_mode="cad"`.

## Architecture

```
worker ──HTTP──► mesh-server (own uv project, runs NATIVELY)
   │               adapters: trellis2 | triposg | hunyuan3d-2.1-mlx | hunyuan3d-2(mini|mv) | fake
   │  GLB (normalized space)
   ▼
cad-executor  process_mesh → clean → decimate → orient → scale →
                            analysis → renders → DfM(mesh) → exports
   │            (make_solid → mesh_to_solid → solid.brep for hybrid)
   ▼
hybrid only:  runner_entry injects load_mesh_solid() + MESH_BBOX
              → normal CAD loop adds exact features via booleans
```

- The **worker** calls the mesh server (`public` network); the **executor**
  only sees files under `DATA_DIR` (internal, sealed). The provider is
  switchable: `mesh_backend="sidecar"` (default) drives the local
  mesh-server below; `mesh_backend="tripo"` uses the Tripo3D cloud API
  instead (`tripo_api_key`/`tripo_api_base`/`tripo_model` —
  `TripoMeshClient` implements the same `MeshPort`: upload →
  `image_to_model` task → poll → GLB download, `GET /balance` as health).
  Both are overridable per project and per run (`RunOptions.mesh_backend`).
- The watertight repair ladder is `clean → manifold3d → PyMeshLab alpha
  wrap → bounded voxel fallback` (`cad/mesh_repair_pml.py`). PyMeshLab is
  **GPL and optional** — installed as the `repair` extra
  (`backend/pyproject.toml`, installed in the worker/executor images);
  when absent every rung degrades to the previous stock implementation.
  Remesh/decimate/Taubin-smooth also prefer PyMeshLab when available.
- Mesh post-params (scale, up, front, rotate_z, decimate, flatten, mirror)
  plus the recorded transform **ops** are stored as `version.params` — the
  params job re-runs the pipeline **without any LLM call**
  (`MeshPostParams`/`MeshOp` in `cad/mesh_ops.py`).
- Mesh versions have `code = None` — the "show code" UI is hidden and
  `model.py` is only written when code exists.

## Models & hardware

| adapter id | model | device | license |
|---|---|---|---|
| `trellis2` | TRELLIS.2-4B (shape only) | CUDA ≥ ~24 GB | **MIT** |
| `triposg` | TripoSG 1.5B | CUDA, ROCm, MPS exp. | **MIT** |
| `triposg-scribble` | TripoSG-scribble (sketch+text) | CUDA, ROCm, MPS exp. | **MIT** (experimental) |
| `step1x-3d` | Step1X-3D geometry 1.3B | CUDA only | **Apache-2.0** |
| `hunyuan3d-omni` | Hunyuan3D-Omni (controllable) | torch MPS, CUDA/ROCm | Tencent* |
| `hunyuan3d-2.1-mlx` | Hunyuan3D-2.1 shape | arm64 Mac (MLX) | Tencent* |
| `hunyuan3d-2mini` / `-turbo` | Hunyuan3D-2 mini | torch MPS, ROCm | Tencent* |
| `hunyuan3d-2mv` / `-mv-turbo` | Hunyuan3D-2 multi-view | torch MPS, ROCm | Tencent* |
| `fake` | deterministic fixture | any | MIT |

\* **The Tencent Hunyuan Community License excludes the EU/UK/South Korea.**
Check applicability; TRELLIS.2/TripoSG are MIT defaults where available.
Model + license are surfaced in Settings → "Mesh generator" and in
`version.mesh.generation.model`.

`model="auto"` chooses: `trellis2` on CUDA, `hunyuan3d-2.1-mlx` on arm64 Macs
with MLX, the `mv` variant when ≥2 view-tagged images exist, otherwise
`hunyuan3d-2mini`/`triposg`. Note: `hunyuan3d-2mv` on torch-MPS has been
observed to stall mid-generation under memory pressure (job pinned at ~10 %
progress, worker polling until the stall watchdog fires) — on MPS hosts
prefer `hunyuan3d-2.1-mlx` or a `mini`/`turbo` variant as `mesh_model`. When `DATA_DIR/mesh_bench.json` exists (written
by `mesh_server/scripts/bench_adapters.py`), `auto` additionally ranks
available adapters by their measured per-class results (`agent/model_pick.py`).
Rows include `roughness_deg` (mean dihedral on non-horizontal faces —
stair-stepping proxy) and the corpus carries `detailed_gear.json`
(14-tooth silhouette + bore) to catch fine-detail loss; the flat-class
pick score weights edge sharpness slightly.

`hunyuan3d-omni` additionally accepts a conditioning signal
(`control_type`/`control_input` on `MESH_GENERATE`): the worker sends the
stated spec dims as a `bbox` control (`[L, W, H]` mm — the adapter
normalises proportions internally), so dimensions are enforced at
generation time rather than retro-fitted afterwards. `voxel`/`point`/`pose`
controls exist adapter-side; the worker currently only emits `bbox`.
Adapters without control support ignore both fields.

## Generation inputs & candidates

- **View roles** come from intake `image_roles`, overridden by the measure
  step's deterministic plan-view classification for flat parts.
- **Synthetic back view**: a flat part without a real bottom view gets a
  filled-silhouette PNG rendered from the measured outline (`back` role) —
  anchors the underside without inventing features.
- **Synthetic side views**: a non-flat part with exactly ONE real image
  gets up to two orthographic side views synthesised from the hero image
  (`role_hint="synth_view"`, assigned `left`/`right` multiview slots) so
  multiview adapters get real conditioning instead of guessing depth from
  one perspective shot. They are generator conditioning only — excluded
  from the reference-mask/silhouette/scoring paths (not ground truth) and
  never take the hero slot during per-iteration view rotation. Failures
  degrade to the unchanged single-image path.
- **Best-of-N screening** (`mesh_candidates_per_iter`, default 2): cheap
  low-step candidates are scored deterministically (aspect + footprint IoU +
  height agreement + hole count) before the full run; all-hopeless
  candidates skip generation entirely and degrade to CAD.
- **Multi-adapter candidates** (`mesh_candidate_adapters`, csv): candidates
  spread over several models; the winning adapter is reused for the full
  generation. "" spreads over all available adapters automatically.
- **Heightfield candidate** (`mesh_heightfield_flat`, default on): flat parts
  get a deterministic watertight column-solid built from the measured
  outline + stated height (optional luminance relief). It competes on score
  and stands alone when no candidate screening runs — this eliminates the
  classic "standing banana" failure for flat parts structurally.

## Install

`scripts/setup.sh` auto-detects the GPU tier and installs the matching
adapter — see [Getting started](getting-started.md) for the full flow. Manual
alternatives:

```bash
# macOS (native — docker has no GPU access)
make mesh-sync
mesh_server/scripts/install_hunyuan_mlx.sh     # or install_hunyuan_torch.sh
make mesh-server                               # :8765
# native dev: Settings → mesh_base_url = http://localhost:8765
# docker: start.sh seeds host.docker.internal automatically

# CUDA box
docker build -f mesh_server/Dockerfile.cuda -t meshserver:cuda .
docker run --gpus all -p 8765:8765 -v mesh_models:/models meshserver:cuda
# or: docker compose --profile gpu up -d mesh-server
#     → MESH_BASE_URL=http://mesh-server:8765 for the worker
# native (no container): scripts/setup.sh picks trellis2 (>=20 GB VRAM,
# override via MESH_TRELLIS_MIN_VRAM_GB) or triposg automatically
mesh_server/scripts/install_trellis2.sh   # TRELLIS.2-4B on the CUDA box —
#   auto-installs the matching cuda-toolkit-12-x via apt when the NVIDIA repo
#   is configured and sudo is passwordless (else sets CUDA_HOME/NVCC yourself);
#   the adapter swaps upstream's gated briaai/RMBG-2.0 rembg for the public
#   ZhengPeng7/BiRefNet (override the repo id with MESH_TRELLIS_REMBG)
mesh_server/scripts/install_triposg.sh    # TripoSG (+ -scribble via same pkg)

# AMD box (Linux + ROCm) — TripoSG is the default; TRELLIS.2 is CUDA-only
mesh_server/scripts/install_rocm.sh       # ROCm torch wheel + TripoSG
HUNYUAN=1 mesh_server/scripts/install_rocm.sh   # + Hunyuan3D-2 torch (multiview)
docker build -f mesh_server/Dockerfile.rocm -t meshserver:rocm .
docker run --device=/dev/kfd --device=/dev/dri --group-add video \
    --group-add render --ipc=host -p 8765:8765 -v mesh_models:/models \
    meshserver:rocm
# or: docker compose --profile gpu-rocm up -d mesh-server-rocm
# gfx arch not covered by the torch wheel? → HSA_OVERRIDE_GFX_VERSION, see
# troubleshooting.md

# optional extras (not auto-picked by setup.sh)
mesh_server/scripts/install_step1x.sh    # Step1X-3D (CUDA only)
mesh_server/scripts/install_omni.sh      # Hunyuan3D-Omni (torch MPS/CUDA/ROCm)

# local LLMs for model_provider=client (kind="llm" catalog — see mesh-server-api.md)
mesh_server/scripts/install_llm.sh     # dedicated .venv-llm on arm64 macOS,
                                       # llama.cpp llm extra on other hosts
```

## Adapter benchmark

```bash
cd mesh_server && uv run python scripts/bench_adapters.py \
    --out <DATA_DIR>/mesh_bench.json          # all available adapters
uv run python scripts/bench_adapters.py --adapters triposg,hunyuan3d-2.1-mlx \
    --seeds 2                                # subset / more rolls
```

Measures per model × part class (`flat` | `organic`): success, latency,
footprint IoU, aspect/height error, watertightness, hole recall — plus
`side_iou` (side-silhouette IoU vs the corpus `side_outline`, the
grip/waist failure metric), `circularity` (median cross-section
circularity — revolve fidelity) and `wall_min` (minimum wall thickness
probe). The corpus includes `grip_waist.json`, `dome_knob.json` and
`thin_wall.json` for exactly these failure modes. The backend
uses the report for `auto` adapter selection; stale reports are harmless
(absent → static heuristic).

## Flow details

**mesh**: `MESH_GENERATE` (seed = `mesh_seed` or per-version base + iteration)
→ `ORIENT` (6 candidates rendered in the executor, vision LLM picks
`MeshOrientation{up,front}`; heuristic fallback; parent orientation is reused
on edits) → `PROCESS_MESH` → deterministic dim-fit → **deterministic spec
ops** → `CRITIQUE` on the baseline → issues-seeded `MESH_REFINE` repair
round(s) only on failure → best candidate → exports.

Deterministic spec ops run without an LLM between dim-fit and the baseline
critique — measured evidence beats generative retry loops:

- `spec_drill`: a *centred* spec'd through-bore (position text or
  `Feature.axis` says so; image→3D structurally cannot produce tunnels) is
  drilled immediately on the measured axis — skipped when the mesh already
  has a matching tunnel.
- `spec_silhouette`: the reference-image side silhouette (worker-extracted
  mask → mm outline) reshapes the part when the executor's measured
  silhouette IoU leaves room. A spec'd/measured revolve gets
  `radial_profile_auto` stations read off the outline (constructive — a
  too-deep waist is filled back up); other parts get `silhouette_carve`,
  a visual-hull trim that only removes material outside the reference
  silhouette. An aspect-consistency gate rejects junk masks.
  Before contouring, the mask crop is **deskewed** (PCA principal axis →
  axis-aligned): photos routinely show the subject tilted, and the
  vertical-slice profile of a diagonal band reads ~half the true diameter.
  Profile stations are then anchored to the fitted outer radius, so the
  photo's proportions taper the waist without shrinking spec dims.

A **pre-gate** rejects hopeless candidates *before* spending a critique
call: deterministic score < 0.35, or measured silhouette IoU < 0.3 AND a
dim mismatch (either alone is fixable; both means wrong part). Repeated
rejections count as hard fails and can trigger the CAD fallback. The
pristine baseline is always a scored candidate: a regressed refine round
is reverted to its previous op list, and passing baselines skip the
session entirely. After two repair regressions in a session the repair
round is skipped for the rest of the run (a fresh seed is cheaper than
another wreck). The loop also exits early after `agent_stall_patience`
(default 2) iterations without a new best. When the orient step decided
on measurement evidence (`orientation_source` deterministic/plan-view/parent),
rigid-orientation tools are locked out of the session. Remaining iterations
vary the seed (a repair session can also force a re-roll via `regenerate`);
`edit` = regenerate, `params` = post-params+ops rerun.

**MESH_REFINE** (`agent/steps/mesh_refine.py`, workbench in
`agent/mesh_tools.py`) is a tool session on the vision role: the agent
inspects the baseline-processed mesh (`mesh_inspect`), renders it
(`mesh_preview`, capped at `agent_mesh_preview_max`), applies bounded
transforms — `set_up`, `rotate` (any axis), `mirror`, `scale` (uniform or
per-axis), `flatten_bottom`, `slice`, `crop`, `decimate`, `smooth`,
`keep_largest`, `drop_small`, `repair`, `clip_height` (Z-clamp + cap),
`symmetrize` (mirror best half), `remesh` (voxel rebuild), `drill_holes`
(explicit positions or `from_anchors` using the measured hole anchors),
`shell` (hollow + opening), `boolean_add`/`boolean_cut` with
box/cylinder/sphere primitives, `silhouette_carve` (visual-hull trim to a
reference outline — removes only, never fills) and `radial_profile_auto`
(revolve cross-section from absolute station radii — fills a too-deep
waist) — plus inspection tools `mesh_measure`
(bbox/volume/watertight), `mesh_section` (cross-section image),
`mesh_overlay` (mesh footprint vs measured outline) — and commits with
`done`. Every call is
validated through the op's pydantic model (`OPS_REGISTRY`), applied to a
worker-side trimesh state, and the mesh is re-grounded after each op so
session preview and executor output can never drift. The session only
*records* ops — the authoritative result is re-produced by a
`process_mesh` run in the executor. Limits: `agent_mesh_tools`,
`agent_mesh_max_ops`, `agent_mesh_preview_max`, `agent_mesh_refine_rounds`;
unavailable sessions fall back to the plain seed-rotation loop.

**hybrid**: same mesh prep in `iterations/0` → `mesh_to_solid` (decimated to
`mesh_max_faces_for_cad` first; one retry at ≤15k faces) → CAD loop with
`load_mesh_solid()`/`MESH_BBOX` injected into the sandbox → the code contract
restricts hybrid code to boolean ops (no fillet/edge-select on mesh faces).
`mesh_to_solid` failure → `resolved_mode="mesh"` fallback; generation failure
→ CAD. Edits reuse `versions/<parent>/mesh/solid.brep` unless
`regenerate_mesh=true`.

## Exports & artifacts per version

```
versions/<vid>/mesh/mesh_raw.glb    raw generator output (ArtifactKind mesh_raw)
versions/<vid>/mesh/mesh_clean.stl  post-processed (mm, oriented, scaled)
versions/<vid>/mesh/solid.brep      hybrid: faceted solid fed into build123d
versions/<vid>/mesh/mesh.json       provenance: model, seed, orientation, post-params, ops, ops_report
versions/<vid>/iterations/0/        hybrid mesh prep (generation + orient + solid)
versions/<vid>/iterations/<n>/      per-iteration runs
```

STEP export for mesh/hybrid results is **tessellated** (faceted), marked
`{"tessellated": true}` on the artifact and labelled in the UI.

## Troubleshooting

Common mesh-server and pipeline failures are indexed in
[troubleshooting.md](troubleshooting.md). Mesh-specific quick hits:

- **wrong up/front axis** — change the `up`/`front` post-params and re-run
  params (no LLM); the orientation source is recorded
  (`mesh.orientation_source`: `llm | heuristic | parent`).
- **wrong size** — scale comes from *stated* spec dims (uniform only);
  correct via the `scale` post-param. Aspect mismatches appear as
  `mesh.dim_issues` / dim warnings.
- **hybrid boolean failures** — faceted solids stress OCCT; the system
  retries with stronger decimation, then falls back to mesh-only
  (`needs_review`).
- **rembg download** — `MESH_BG_REMOVAL=auto` only uses an already-cached
  model; set `always` to allow the one-time download.
- **gated-repo 401 / weight download fails** — set a Hugging Face token in
  Settings → Models → Hugging Face; the backend forwards it as `X-HF-Token`
  on every sidecar request and the sidecar applies it as `HF_TOKEN`
  (an `HF_TOKEN` env on the sidecar host works the same).

## See also

- [mesh-server API](mesh-server-api.md) — sidecar contract
- [Image generation](image-generation.md) — text-to-image adapters + `mesh_regen_edit`
- [Agent loop](agent-loop.md) — MESH_GENERATE / ORIENT / MESH_REFINE steps
- [`mesh_server/README.md`](../mesh_server/README.md) — adapter install details
