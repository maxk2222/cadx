# HTTP API

The FastAPI backend serves all endpoints under `/api` (nginx proxies `/api/*`
to `api:8000`; the same prefix carries the SSE job stream). Routers live in
`backend/kiara/api/routers/`. Interactive docs are available at `/docs` on the
api service in dev mode.

**Auth**: once the first user exists (the bootstrap admin is created
automatically on first start), the endpoints below require a login session
cookie; settings/system/user management are admin-only. Exceptions by
design: the AR sync surface (`/sync`, `/api/sync`, media assets — optional
`KIARA_SYNC_TOKEN` bearer) and `/mcp` (always bearer-token gated when login
is enforced). See the security model in [architecture.md](architecture.md).

## Projects

```
GET|POST      /api/projects                              list / create
GET|PATCH|DELETE /api/projects/{id}                      detail / rename+settings / delete
GET           /api/projects/{id}/assets                  list assets
POST          /api/projects/{id}/assets                  upload images/STEP/STL/DXF/GLB/PDF (multipart)
POST          /api/projects/{id}/images                  local text-to-image → generated_image assets
GET           /api/projects/{id}/versions                version tree
POST          /api/projects/{id}/generate                {prompt, asset_ids, library_part_ids, mode, options}
POST          /api/projects/{id}/meshgen                 {asset_ids, subject, prompt, model, seed, post} — image→mesh
GET           /api/projects/{id}/parts                   parts incl. version_count, thumbnail, accepted_version_id
```

## Parts

Every version belongs to exactly one part; a part has at most one
**accepted master version** (the user-verified pick an assembly should
use — `accepted_version_id`, null when unset).

```
GET|POST      /api/projects/{id}/parts                   list / create
PATCH|DELETE  /api/parts/{id}                          rename / cascade-delete versions+jobs
```

## Assets

```
GET           /api/assets/{id}/file                      raw file download
POST          /api/assets/{id}/derivative                save an edited image (PNG, keeps alpha) as a new asset
POST          /api/assets/{id}/remove-bg                 rembg subject cutout → PNG bytes
PATCH         /api/assets/{id}                           caption / role_hint (e.g. "sketch")
DELETE        /api/assets/{id}
```

## Versions

```
GET|DELETE    /api/versions/{id}                         full detail (BOM/FEM/artifacts) / delete —
                                                         response `deleted_master:true` when the accepted master was removed
PATCH         /api/versions/{id}                         {name?, accepted?} — accepted:true marks the version as
                                                         the part's user-verified master (clears siblings)
POST          /api/versions/{id}/edit                    {prompt, asset_ids, library_part_ids, mode, regenerate_mesh, options}
POST          /api/versions/{id}/params                  {params} — re-run code/ops without an LLM call
GET           /api/versions/{id}/editable-features       recognised through-holes the parametric editor can resize
POST          /api/versions/{id}/edit-feature            {feature_id, parameter:"diameter", value} — verified hole resize → kind=edit child
POST          /api/versions/{id}/optimize                manual FEM/SIMP TopOpt child version
POST          /api/versions/{id}/topopt-resample         re-extract the stored density field at a new threshold
POST          /api/versions/{id}/refine                  post-TopOpt feature finishing (bores/threads/inserts, keep-surface restore)
POST          /api/versions/{id}/organic                 procedural organic restyle child — see organic.md
POST          /api/versions/{id}/reexport                re-run export pipeline
GET           /api/versions/{id}/jobs                    jobs for this version
GET           /api/versions/{id}/code                    generated model.py (text/plain)
GET           /api/versions/{id}/live-renders            render manifest for in-progress preview (views + freshest iteration)
GET           /api/versions/{id}/preview?view=…          live render image — render stems (`iso`, `front`, …) plus
                                                         `contact_sheet`, `orient_sheet`, `thumbnail`, `fem:<stem>`
GET           /api/versions/{a}/compare/{b}              geometry diff (STEP load, STL fallback) + `params_diff`; `ok:false` partial when booleans are skipped
```

## Editors

Endpoints behind the mesh and structural editors — see
[Web GUI](webgui-ux.md) and [FEM & TopOpt](fem-topopt.md).

```
POST          /api/versions/{id}/mesh-preview            replay a MeshOp stack → preview GLB + report
POST          /api/versions/{id}/mesh-edit               apply an op stack as a new mesh_edit child version
GET           /api/versions/{id}/scratch/{path}          whitelisted preview artifact (ops GLBs, region PNGs)
PATCH         /api/versions/{id}/editor-state            persist editor drafts (merged into options.ui_editor)
POST          /api/versions/{id}/fem-preview             resolve regions / voxel preview (preview_only)
POST          /api/versions/{id}/fem                     standalone FEM check on this version
GET           /api/versions/{id}/anchors                 merged measured-anchor table
```

## Jobs

```
GET           /api/jobs                                  global job list (?active=true, ?limit=N default 200)
GET           /api/jobs/{id}                             job detail incl. live state + log tail
GET           /api/jobs/{id}/trace                       AgentTrace records (?limit=N, ?full=1 adds messages/response)
GET           /api/jobs/{id}/events                      SSE progress stream
POST          /api/jobs/{id}/answer                      clarification answers → resume a waiting job
POST          /api/jobs/{id}/cancel                      abort
POST          /api/jobs/{id}/finish                      stop early, keep the best candidate
POST          /api/jobs/{id}/restart                     replay a terminal job
```

## Chat

```
POST          /api/chats                                 create a chat {project_id?, title?} — project_id optional
GET           /api/chats                                 all chats, newest first (project_name included)
GET           /api/projects/{id}/chats                   chats of a project
POST          /api/chats/{id}/project                    bind chat {project_id} | {name, description?} → creates+binds
GET           /api/chats/{id}                            chat + full message history
PATCH|DELETE  /api/chats/{id}                            rename / delete
POST          /api/chats/{id}/messages                   user message {content, asset_ids} → 201
POST          /api/chats/{id}/run                        ensure a turn is running (retry/continue)
POST          /api/chats/{id}/cancel                     cancel the running turn (409 if idle)
GET           /api/chats/{id}/events                     SSE: snapshot + delta/tool/turn events
```

See [chat.md](chat.md) for the turn lifecycle, tool surface and SSE event
payloads.

## Stats

```
GET           /api/stats?days=N                          aggregated generation stats (N=7/30/90, 0 = all time)
```

Read-only aggregate for the Stats page: totals, status/mode/kind
distributions, score buckets + pass rate, per-day activity (created counts,
job outcomes by finish day, average score), token usage by model and
pipeline step (from `AgentTrace`), job durations by type (avg/p50/max),
per-mode performance (`mode_stats`), issue sources from `Version.issues`,
mesh generation stats, FEM coverage (`avg_worst_sf`), asset/artifact kinds,
per-project leaderboard. Aggregation happens over column selects — the heavy
JSON columns (`messages`, `log`, `code`, …) are never loaded.

## Library

```
GET|POST      /api/library                               list / upload reusable STEP/STL parts
GET|PATCH|DELETE /api/library/{id}                       detail / edit metadata / remove
GET           /api/library/{id}/file                     download a library body
POST          /api/library/from-version/{id}             save a version as STEP body or code template
```

## Catalog

```
GET           /api/catalog                               bd_warehouse types + sizes
GET           /api/catalog/search?q=…                    name/type/size search
GET           /api/catalog/lookup                        instantiate a part → real published dims
GET           /api/catalog/{category}/{class_name}       class detail
```

## Settings, mesh, images, health

```
GET|PUT       /api/settings                              runtime settings (see configuration.md) — secrets
                                                         (`llm_api_key`, `tripo_api_key`, `image_api_key`,
                                                         `hf_token`) are write-only: GET reports `*_set` flags,
                                                         PUT stores a new value or `clear_*` removes it
                                                         (Fernet-encrypted at rest, `enc:v1:`)
POST          /api/settings/test                         probe code + vision models without exposing the key
GET           /api/settings/health                       same probe, GET — polled by the status cards/sidebar
GET           /api/settings/llm-models                   models the active llm backend can serve (model pickers)
GET           /api/mesh/health                           mesh-server reachability + device
GET           /api/mesh/models                           installed adapter/model info + licenses
GET           /api/mesh/queue                            sidecar queue snapshot: jobs + residents + free_mb
POST|GET|DELETE /api/mesh/models/{id}/download           start / status / cancel a sidecar weight download
DELETE        /api/mesh/models/{id}/weights              delete cached weights (refused while loaded/downloading)
POST          /api/mesh/models/register                  register a custom HF repo (llm kind)
DELETE        /api/mesh/models/{id}/custom               unregister a custom model
GET           /api/images/models                         installed image adapters
GET           /api/health                                liveness
GET           /api/artifacts/{id}/file                   artifact downloads (step/stl/3mf/glb/dxf/svg/png/json)
```

## Conventions

- Requests/responses are JSON (`pydantic` v2); uploads are `multipart/form-data`.
- Errors are `{"detail": …}` with the usual status codes (`422` validation,
  `404` unknown id, `409` wrong state, `413` payload over the nginx/API cap).
- The SSE stream emits `step` / `status` / `question` / `snapshot` events; see
  `backend/kiara/events.py` for the payload shapes.
- The mesh-server sidecar has its own API — documented in
  [mesh-server-api.md](mesh-server-api.md).
- The MCP Streamable-HTTP endpoint is mounted at `/mcp` on the API — see
  [mcp-server.md](mcp-server.md).
