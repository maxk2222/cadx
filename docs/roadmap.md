# Roadmap & backlog

Current capabilities and what is intentionally not built yet. Shipped features
have their own docs — this file is only for orientation and ideas.

## Shipped

- Generation modes `auto` / `cad` / `mesh` / `hybrid` / `topopt` with strategy
  chains and deterministic fallbacks — [mesh-generation.md](mesh-generation.md)
- Agent tool sessions (native OpenAI function calling) with budgeted
  edit/check/verify loops — [agent-loop.md](agent-loop.md)
- **Assembly-instruction generation** — PDF manual + part bodies → step-wise
  3D guide with in-scene annotations, deterministic plan linting, bounded
  repair loop with stall detection, `unity_guide.json` export —
  [anleitungsbuilder.md](anleitungsbuilder.md)
- **Guide editor** — steps, instances, in-scene placards/arrows editable
  with WYSIWYG parity; edits publish back into the AR store —
  [webgui-ux.md](webgui-ux.md)
- **AR guide store** — CAS-versioned store the headsets sync against;
  web edits and headset pushes flow both ways, gated on accepted+passed —
  [anleitungsbuilder.md](anleitungsbuilder.md)
- **Multi-user with login enforcement** — bootstrap admin, coarse admin/user
  roles, shared project data; settings/users/system admin-only —
  [architecture.md](architecture.md)
- **Basic/advanced interface modes** — the UI collapses to the lay guide
  flow (upload → generate → review → glasses); basic is the default for new
  browsers, the choice persists locally and syncs server-side —
  [webgui-ux.md](webgui-ux.md)
- Voxel FEM + SIMP topology optimization with agent-driven parameter search —
  [fem-topopt.md](fem-topopt.md)
- Local text-to-image and image editing (FLUX/SDXL/Qwen adapters) —
  [image-generation.md](image-generation.md)
- Local LLM hosting in the mesh-server sidecar (llama.cpp / vLLM / MLX lanes,
  capability-probed, admission-controlled) — [mesh-server-api.md](mesh-server-api.md)
- **kiara-edge** — Rust edge sidecar for GPU workstations implementing the
  frozen sidecar contract, plus reverse-connect tunnel client —
  [sidecar-contract.md](sidecar-contract.md), edge repo: [edge_model_router](https://git.rwth-aachen.de/kiara/kiara_main/kiara_web_suite/edge_model_router)
- bd_warehouse catalog + `cadlib` helpers + user part library + BOM —
  [parts-library.md](parts-library.md)
- Mesh editor and structural editor in the WebGUI — [webgui-ux.md](webgui-ux.md)
- Mesh refinement sessions replayed as deterministic `MeshOp` lists
- manifold3d boolean fallback — mesh-hosted rescue booleans behind OCC,
  wired via `cadlib.ops.set_boolean_backend` (`cad/mesh_boolean.py`)
- Chat agent with the full spawn/inspect tool surface — [chat.md](chat.md)
- MCP server exposing the deterministic tool surface (stdio + `/mcp`,
  LLM-free) — [mcp-server.md](mcp-server.md)
- Organic restyle (gyroid/trabecular/voronoi/branches) — [organic.md](organic.md)
- Version compare endpoint + side-by-side UI
  (`GET /versions/{a}/compare/{b}`) — [webgui-ux.md](webgui-ux.md)
- Job finish/restart controls (Jobs page + `/api/jobs/{id}/finish|restart`)
- Structural editor pick tools (face/edge/hole) — [webgui-ux.md](webgui-ux.md)
- Benchmark/eval harness, including external guide corpora (IKEA subset,
  AssemblyBench subset) with per-run gate matrices — [eval.md](eval.md)

## Backlog

- **CAD multi-part assemblies** — parametric multi-body versions in the CAD
  pipeline itself (the guide pipeline assembles existing parts for
  instructions; it does not design multi-body products).
- **Mesh-native edits** — in-painting / partial regeneration instead of full
  regenerate + CAD features.
- **Textures/PBR** — the pipeline is shape-only; texture baking is out of
  scope for manufacturing output.
- **Photo→dimension auto-calibration** — ArUco / credit-card scale reference.
- **Slicer hand-off** — OrcaSlicer CLI profile push, printability preview.
- **KiCad/PCB outline import** → automatic enclosure shells.
- **G-code / CAM preview** for the CNC process.
- **Fine-grained ACLs** — per-project ownership/sharing beyond the coarse
  admin/user split.

## Explicit non-goals

- Certification-grade structural analysis — FEM/TopOpt is design feedback
  only; see the limits in [fem-topopt.md](fem-topopt.md).
- Internet-facing deployment — KIARA targets trusted-LAN operation; anything
  beyond that is the operator's reverse-proxy/networking responsibility
  (see the security model in [architecture.md](architecture.md)).
