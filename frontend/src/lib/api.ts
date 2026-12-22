import i18n from "../i18n";
import type {
  AnchorsResult,
  AuthUser,
  InstructionGuide,
  Asset,
  CatalogEntry,
  CatalogSearchHit,
  Chat,
  ChatListItem,
  ChatMessage,
  ChatState,
  CompareResult,
  EditableFeature,
  FemPreviewResult,
  GenMode,
  GuideAnnotation,
  GuideAnnotationPatch,
  GuideDetail,
  GuideInstancePatch,
  GuideRewriteResult,
  GuideStepDetail,
  GuideStepPatch,
  GuideTranslateResult,
  GuideVariantResult,
  Job,
  JobListItem,
  LibraryPart,
  LiveRenders,
  LoadCase,
  LlmModelsResult,
  MeshDownloadStatus,
  MeshConfigView,
  MeshHealth,
  MeshModelInfo,
  MeshOp,
  MeshPreviewResult,
  MeshQueue,
  OptimizeSpec,
  OrganicParams,
  Part,
  Project,
  ProviderTestResult,
  RegionSpec,
  RunOptions,
  Settings,
  SettingsUpdate,
  Stats,
  SystemVersion,
  UpdateCheck,
  UpdateStatus,
  VersionDetail,
  VersionSummary,
} from "./types";

const BASE = "/api";

/** Friendly message for a failed response — JSON detail, else status text
 *  (proxies may answer with an HTML error page that must not reach the UI).
 *  FastAPI validation errors arrive as a detail array of {loc, msg}. */
async function errText(r: Response): Promise<string> {
  const body = await r.text();
  try {
    const d = (JSON.parse(body) as { detail?: unknown }).detail;
    if (Array.isArray(d)) {
      return d
        .map((x) => {
          const loc = Array.isArray(x?.loc)
            ? x.loc.filter((p: unknown) => p !== "body").join(".")
            : "";
          return loc ? `${loc}: ${x?.msg}` : String(x?.msg ?? x);
        })
        .join("; ");
    }
    if (typeof d === "string" && d) return d;
    if (d) return JSON.stringify(d).slice(0, 300);
  } catch {
    /* not JSON */
  }
  if (body.trimStart().startsWith("<")) return `${r.status} ${r.statusText}`;
  return `${r.status} ${body.slice(0, 300)}`;
}

/** Error type that carries the HTTP status so callers can tell real
 *  auth/permission failures apart from validation or transport trouble —
 *  fetch's own network failures surface as TypeError instead, which is
 *  exactly the distinction the auth gate needs. */
export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(BASE + path, init);
  if (!r.ok) {
    // session expired or revoked mid-use — the auth gate listens for this
    // and swaps the app for the login screen
    if (r.status === 401 && !path.startsWith("/auth/"))
      window.dispatchEvent(new Event("kiara:unauthorized"));
    throw new ApiError(r.status, await errText(r));
  }
  return r.json();
}

const json = (body: unknown) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

const patch = (body: unknown) => ({
  method: "PATCH",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

/** User-facing error text: strips the `Error:` wrapper and maps common
 *  transport failures to something actionable. Use instead of `String(e)`. */
export function errMsg(e: unknown): string {
  const s = e instanceof Error ? e.message : String(e);
  if (/failed to fetch|networkerror|load failed|err_connection/i.test(s))
    return i18n.t("common:err_unreachable");
  return s || "unknown error";
}

export const api = {
  health: () => req<{ ok: boolean; llm_configured: boolean }>("/health"),

  // auth — /auth/state is deliberately reachable logged-out (the login
  // page itself needs it); everything else follows the session cookie
  authState: () => req<{ users_exist: boolean; login_required: boolean }>("/auth/state"),
  me: () => req<AuthUser>("/auth/me"),
  setUiModePref: (ui_mode: string) => req<AuthUser>("/auth/me/ui-mode", patch({ ui_mode })),
  login: (username: string, password: string) =>
    req<AuthUser>("/auth/login", json({ username, password })),
  logout: () => req<{ ok: boolean }>("/auth/logout", json({})),
  changePassword: (old_password: string, new_password: string) =>
    req<{ ok: boolean }>("/auth/password", json({ old_password, new_password })),
  // AR guide store — the management view over /instructions (sync surface):
  // glasses pushes and web edits land here alike, arVisible marks what the
  // glasses actually pull
  listInstructions: () => req<InstructionGuide[]>("/instructions"),
  deleteInstruction: (guideId: string, expectedBaseVersion?: number) =>
    req<void>(`/instructions/${guideId}${expectedBaseVersion != null ? `?expectedBaseVersion=${expectedBaseVersion}` : ""}`, { method: "DELETE" }),

  listEdges: () =>
    req<
      {
        name: string;
        connected_at: number;
        caps: Record<string, boolean>;
        machine: Record<string, unknown>;
        edge_id: string | null;
      }[]
    >("/edges"),
  listUsers: () => req<AuthUser[]>("/auth/users"),
  createUser: (username: string, password: string, role: string) =>
    req<AuthUser>("/auth/users", json({ username, password, role })),
  patchUser: (id: string, body: { disabled?: boolean; role?: string; password?: string }) =>
    req<AuthUser>(`/auth/users/${id}`, patch(body)),

  listProjects: () => req<Project[]>("/projects"),
  getProject: (id: string) => req<Project>(`/projects/${id}`),
  createProject: (name: string, description = "", settings?: unknown) =>
    req<Project>("/projects", json({ name, description, settings })),
  updateProject: (id: string, body: Partial<{ name: string; description: string; settings: unknown }>) =>
    req<Project>(`/projects/${id}`, patch(body)),
  deleteProject: (id: string) => req<{ ok: boolean }>(`/projects/${id}`, { method: "DELETE" }),

  listAssets: (pid: string) => req<Asset[]>(`/projects/${pid}/assets`),
  uploadAssets: async (pid: string, files: File[], caption = ""): Promise<Asset[]> => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    const r = await fetch(`${BASE}/projects/${pid}/assets?caption=${encodeURIComponent(caption)}`, {
      method: "POST",
      body: fd,
    });
    if (!r.ok) throw new Error(await errText(r));
    return r.json();
  },
  deleteAsset: (id: string) => req<{ ok: boolean }>(`/assets/${id}`, { method: "DELETE" }),
  deriveAsset: async (id: string, png: Blob): Promise<Asset> => {
    const fd = new FormData();
    fd.append("file", png, "edit.png");
    const r = await fetch(`${BASE}/assets/${id}/derivative`, { method: "POST", body: fd });
    if (!r.ok) throw new Error(await errText(r));
    return r.json();
  },
  removeAssetBg: async (id: string): Promise<Blob> => {
    const r = await fetch(`${BASE}/assets/${id}/remove-bg`, { method: "POST" });
    if (!r.ok) throw new Error(await errText(r));
    return r.blob();
  },
  updateAsset: (id: string, body: { caption?: string; role_hint?: string }) =>
    req<Asset>(`/assets/${id}`, patch(body)),

  // local text-to-image generation (mesh-server image adapters)
  imageModels: () => req<MeshModelInfo[]>("/images/models"),
  generateImages: (
    pid: string,
    body: {
      prompt: string;
      negative?: string;
      model?: string;
      seed?: number;
      count?: number;
      width?: number;
      height?: number;
      steps?: number;
      guidance?: number;
      caption?: string;
      reference_asset_id?: string;
      strength?: number;
      mark_sketch?: boolean;
    },
  ) => req<Asset[]>(`/projects/${pid}/images`, json(body)),

  generate: (
    pid: string,
    prompt: string,
    asset_ids: string[],
    mode?: GenMode,
    options?: RunOptions,
    library_part_ids?: string[],
    part_id?: string | null,
  ) =>
    req<{ version_id: string; job_id: string }>(
      `/projects/${pid}/generate`,
      json({ prompt, asset_ids, library_part_ids: library_part_ids ?? [], part_id: part_id ?? null, mode, options })
    ),
  startGuide: (
    pid: string,
    body: {
      pdf_asset_id: string;
      cad_asset_ids?: string[];
      prompt?: string;
      allow_generation?: boolean;
      attach_images?: boolean;
      language?: string;
      audience?: string;
    }
  ) =>
    req<{ version_id: string; job_id: string }>(
      `/projects/${pid}/guide`,
      json(body)
    ),
  listParts: (pid: string) => req<Part[]>(`/projects/${pid}/parts`),
  createPart: (pid: string, name: string) =>
    req<Part>(`/projects/${pid}/parts`, json({ name })),
  updatePart: (id: string, name: string) =>
    req<Part>(`/parts/${id}`, patch({ name })),
  deletePart: (id: string) =>
    req<{ ok: boolean; versions_deleted: number }>(`/parts/${id}`, { method: "DELETE" }),
  edit: (vid: string, prompt: string, asset_ids: string[], opts?: { mode?: GenMode; regenerate_mesh?: boolean; options?: RunOptions; library_part_ids?: string[] }) =>
    req<{ version_id: string; job_id: string }>(
      `/versions/${vid}/edit`,
      json({ prompt, asset_ids, library_part_ids: opts?.library_part_ids ?? [], mode: opts?.mode, regenerate_mesh: opts?.regenerate_mesh ?? false, options: opts?.options })
    ),
  setParams: (vid: string, params: Record<string, unknown>) =>
    req<{ version_id: string; job_id: string }>(`/versions/${vid}/params`, json({ params })),
  reexport: (vid: string) =>
    req<{ version_id: string; job_id: string }>(`/versions/${vid}/reexport`, { method: "POST" }),
  optimize: (vid: string, body: { load_cases: LoadCase[]; optimize: Partial<OptimizeSpec>; material?: string; allow_reopt?: boolean }) =>
    req<{ version_id: string; job_id: string }>(`/versions/${vid}/optimize`, json(body)),
  topoptResample: (vid: string, body: { density_threshold?: number; min_member_mm?: number }) =>
    req<{ version_id: string; job_id: string }>(`/versions/${vid}/topopt-resample`, json(body)),
  refine: (vid: string, body: { features?: Record<string, unknown>[]; load_cases?: LoadCase[]; keep_regions?: RegionSpec[]; material?: string; voxel_mm?: number; restore_planes?: boolean; helical_threads?: boolean; auto_plane_restore?: boolean }) =>
    req<{ version_id: string; job_id: string }>(`/versions/${vid}/refine`, json(body)),
  organic: (vid: string, body: OrganicParams) =>
    req<{ version_id: string; job_id: string }>(`/versions/${vid}/organic`, json(body)),
  anchors: (vid: string) => req<AnchorsResult>(`/versions/${vid}/anchors`),
  editableFeatures: (vid: string) =>
    req<{ features: EditableFeature[]; reason?: string }>(
      `/versions/${vid}/editable-features`
    ),
  editFeature: (vid: string, body: { feature_id: string | number; parameter: string; value: number }) =>
    req<{ version_id: string; job_id: string }>(`/versions/${vid}/edit-feature`, json(body)),

  // visual mesh editor + structural editor
  meshPreview: (vid: string, body: { ops: MeshOp[]; post?: Record<string, unknown> }) =>
    req<MeshPreviewResult>(`/versions/${vid}/mesh-preview`, json(body)),
  meshEdit: (vid: string, body: { ops: MeshOp[]; post?: Record<string, unknown>; note?: string }) =>
    req<{ version_id: string; job_id: string }>(`/versions/${vid}/mesh-edit`, json(body)),
  femPreview: (vid: string, body: { load_cases: LoadCase[]; keep_regions?: RegionSpec[]; render_pngs?: boolean }) =>
    req<FemPreviewResult>(`/versions/${vid}/fem-preview`, json(body)),
  runFem: (vid: string, body: { load_cases: LoadCase[]; keep_regions?: RegionSpec[]; material?: string }) =>
    req<{ version_id: string; job_id: string }>(`/versions/${vid}/fem`, json(body)),
  saveEditorState: (vid: string, ui_editor: Record<string, unknown>) =>
    req<{ ok: boolean }>(`/versions/${vid}/editor-state`, patch({ ui_editor })),

  listVersions: (pid: string, partId?: string) =>
    req<VersionSummary[]>(
      `/projects/${pid}/versions${partId ? `?part_id=${encodeURIComponent(partId)}` : ""}`
    ),
  getVersion: (id: string) => req<VersionDetail>(`/versions/${id}`),
  getGuide: (vid: string) => req<GuideDetail>(`/versions/${vid}/guide`),
  guideNote: (vid: string, note: string) =>
    req<{ ok: boolean }>(`/versions/${vid}/guide/notes`, json({ note })),
  patchGuideStep: (vid: string, n: number, body: GuideStepPatch) =>
    req<GuideStepDetail>(`/versions/${vid}/guide/steps/${n}`, patch(body)),
  rewriteGuide: (vid: string, audience: string, language: string) =>
    req<GuideRewriteResult>(
      `/versions/${vid}/guide/rewrite`,
      json({ audience, language })
    ),
  applyGuideVariant: (vid: string, key: string) =>
    req<GuideVariantResult>(
      `/versions/${vid}/guide/variant`,
      json({ key })
    ),
  translateGuide: (vid: string, language: string) =>
    req<GuideTranslateResult>(
      `/versions/${vid}/guide/translate`,
      json({ language })
    ),
  addGuideStep: (vid: string, body: { insert_at?: number; title?: string; text?: string; display_text?: string }) =>
    req<{ ok: boolean; step: GuideStepDetail }>(
      `/versions/${vid}/guide/steps`,
      json(body)
    ),
  deleteGuideStep: (vid: string, n: number) =>
    req<{ ok: boolean; deleted: number; steps: number }>(
      `/versions/${vid}/guide/steps/${n}`,
      { method: "DELETE" }
    ),
  patchGuideInstance: (vid: string, iid: string, body: GuideInstancePatch) =>
    req<{ ok: boolean; id: string; transform: number[][] }>(
      `/versions/${vid}/guide/instances/${encodeURIComponent(iid)}`,
      patch(body)
    ),
  addGuideInstance: (vid: string, part_id: string, step_no: number) =>
    req<{ ok: boolean; id: string; placed_in_step: number; transform: number[][] }>(
      `/versions/${vid}/guide/instances`,
      json({ part_id, step_no })
    ),
  deleteGuideInstance: (vid: string, iid: string) =>
    req<{ ok: boolean }>(
      `/versions/${vid}/guide/instances/${encodeURIComponent(iid)}`,
      { method: "DELETE" }
    ),
  addGuideAnnotation: (
    vid: string,
    body: Partial<GuideAnnotation> & { direction?: string }
  ) =>
    req<{ ok: boolean; index: number; annotation: GuideAnnotation }>(
      `/versions/${vid}/guide/annotations`,
      json(body)
    ),
  patchGuideAnnotation: (vid: string, idx: number, body: GuideAnnotationPatch) =>
    req<{ ok: boolean; index: number; annotation: GuideAnnotation }>(
      `/versions/${vid}/guide/annotations/${idx}`,
      patch(body)
    ),
  deleteGuideAnnotation: (vid: string, idx: number) =>
    req<{ ok: boolean; annotations: number }>(
      `/versions/${vid}/guide/annotations/${idx}`,
      { method: "DELETE" }
    ),
  uploadGuideMedia: async (
    vid: string,
    blob: Blob,
    filename: string
  ): Promise<{ ok: boolean; name: string }> => {
    const fd = new FormData();
    fd.append("file", blob, filename);
    const r = await fetch(`${BASE}/versions/${vid}/guide/media`, {
      method: "POST",
      body: fd,
    });
    if (!r.ok) throw new Error(await errText(r));
    return r.json();
  },
  guideMediaFromAsset: (vid: string, asset_id: string) =>
    req<{ ok: boolean; name: string }>(
      `/versions/${vid}/guide/media/from-asset`,
      json({ asset_id })
    ),
  updateVersion: (id: string, body: { name?: string; accepted?: boolean; guide_passed?: boolean }) =>
    req<VersionDetail>(`/versions/${id}`, patch(body)),
  compareVersions: (vid: string, otherId: string) =>
    req<CompareResult>(`/versions/${vid}/compare/${otherId}`),
  previewUrl: (id: string, view?: string) =>
    `${BASE}/versions/${id}/preview${view ? `?view=${encodeURIComponent(view)}` : ""}`,
  liveRenders: (id: string) => req<LiveRenders>(`/versions/${id}/live-renders`),
  deleteVersion: (id: string) => req<{ ok: boolean }>(`/versions/${id}`, { method: "DELETE" }),
  getCode: (id: string) => fetch(`${BASE}/versions/${id}/code`).then((r) => r.text()),

  getJob: (id: string) => req<Job>(`/jobs/${id}`),
  listJobs: (vid: string) => req<Job[]>(`/versions/${vid}/jobs`),
  listJobsAll: (opts?: { active?: boolean; limit?: number }) => {
    const q = new URLSearchParams();
    if (opts?.active) q.set("active", "true");
    if (opts?.limit) q.set("limit", String(opts.limit));
    return req<JobListItem[]>(`/jobs${q.size ? `?${q}` : ""}`);
  },
  answerJob: (id: string, answers: { answer: string }[]) =>
    req<{ version_id: string; job_id: string }>(`/jobs/${id}/answer`, json({ answers })),
  cancelJob: (id: string) => req<{ ok: boolean }>(`/jobs/${id}/cancel`, { method: "POST" }),
  finishJob: (id: string) => req<{ ok: boolean }>(`/jobs/${id}/finish`, { method: "POST" }),
  restartJob: (id: string) =>
    req<{ version_id: string; job_id: string }>(`/jobs/${id}/restart`, { method: "POST" }),

  getSettings: () => req<Settings>("/settings"),
  updateSettings: (body: SettingsUpdate) =>
    req<Settings>("/settings", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  testProvider: () => req<ProviderTestResult>("/settings/test", { method: "POST" }),
  llmHealth: () => req<ProviderTestResult>("/settings/health"),
  llmModels: () => req<LlmModelsResult>("/settings/llm-models"),

  getCatalog: () => req<Record<string, Record<string, CatalogEntry>>>("/catalog"),
  searchCatalog: (q: string) =>
    req<{ results: CatalogSearchHit[] }>(`/catalog/search?q=${encodeURIComponent(q)}`),
  lookupPart: (p: { class_name: string; fastener_type?: string; size?: string }) =>
    req<Record<string, unknown>>(
      `/catalog/lookup?${new URLSearchParams(
        Object.fromEntries(Object.entries(p).filter(([, v]) => v != null)) as Record<
          string,
          string
        >
      ).toString()}`
    ),

  listLibrary: () => req<LibraryPart[]>("/library"),
  uploadLibrary: async (files: File[], name = "", caption = ""): Promise<LibraryPart[]> => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    const q = new URLSearchParams({ name, caption });
    const r = await fetch(`${BASE}/library?${q}`, { method: "POST", body: fd });
    if (!r.ok) throw new Error(await errText(r));
    return r.json();
  },
  saveToLibrary: (vid: string, name: string, asTemplate: boolean, caption = "") =>
    req<LibraryPart>(
      `/library/from-version/${vid}`,
      json({ name, caption, as_template: asTemplate })
    ),
  updateLibraryPart: (id: string, body: { name?: string; caption?: string }) =>
    req<LibraryPart>(`/library/${id}`, patch(body)),
  deleteLibraryPart: (id: string) =>
    req<{ ok: boolean }>(`/library/${id}`, { method: "DELETE" }),

  meshHealth: () => req<MeshHealth>("/mesh/health"),
  meshConfig: () => req<MeshConfigView>("/settings/mesh-config"),
  updateMeshConfig: (body: Record<string, number | string | boolean | null>) =>
    req<MeshConfigView>("/settings/mesh-config", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  meshModels: () => req<MeshModelInfo[]>("/mesh/models"),
  meshQueue: () => req<MeshQueue>("/mesh/queue"),
  meshModelDownload: (id: string) =>
    req<MeshDownloadStatus>(`/mesh/models/${encodeURIComponent(id)}/download`, { method: "POST" }),
  meshModelDownloadStatus: (id: string) =>
    req<MeshDownloadStatus>(`/mesh/models/${encodeURIComponent(id)}/download`),
  meshModelDownloadCancel: (id: string) =>
    req<{ ok: boolean }>(`/mesh/models/${encodeURIComponent(id)}/download`, { method: "DELETE" }),
  meshModelDeleteWeights: (id: string) =>
    req<{ deleted: boolean; error: string | null }>(
      `/mesh/models/${encodeURIComponent(id)}/weights`,
      { method: "DELETE" }
    ),
  meshModelRegister: (body: {
    repo: string;
    kind?: "llm" | "mesh" | "image";
    backend?: string;
    name?: string;
    vision?: boolean;
    tools?: boolean;
    est_mem_mb?: number;
  }) => req<MeshModelInfo>("/mesh/models/register", json(body)),
  meshModelUnregister: (id: string) =>
    req<{ ok: boolean }>(`/mesh/models/${encodeURIComponent(id)}/custom`, { method: "DELETE" }),

  getStats: (days = 0) => req<Stats>(`/stats${days ? `?days=${days}` : ""}`),

  // chat agent
  listChats: (pid: string) => req<Chat[]>(`/projects/${pid}/chats`),
  listAllChats: () => req<ChatListItem[]>("/chats"),
  createChat: (pid: string | null, title?: string) =>
    req<Chat>("/chats", json({ project_id: pid, title })),
  attachChatProject: (
    id: string,
    body: { project_id?: string; name?: string; description?: string },
  ) => req<Chat>(`/chats/${id}/project`, json(body)),
  getChat: (id: string) => req<ChatState>(`/chats/${id}`),
  renameChat: (id: string, title: string) =>
    req<Chat>(`/chats/${id}`, patch({ title })),
  deleteChat: (id: string) => req<{ ok: boolean }>(`/chats/${id}`, { method: "DELETE" }),
  postChatMessage: (id: string, body: { content: string; asset_ids?: string[] }) =>
    req<ChatMessage>(`/chats/${id}/messages`, json(body)),
  runChat: (id: string) => req<{ ok: boolean }>(`/chats/${id}/run`, { method: "POST" }),
  cancelChat: (id: string) => req<{ ok: boolean }>(`/chats/${id}/cancel`, { method: "POST" }),

  // system update — proxied to the host-side updater daemon (port 8766)
  systemVersion: () => req<SystemVersion>("/system/version"),
  updateCheck: () => req<UpdateCheck>("/system/update/check"),
  updateCheckRun: (ref?: string) =>
    req<{ started: boolean }>("/system/update/check", json({ ref: ref ?? null })),
  updateStart: (body: { ref?: string; confirm_jobs?: boolean }) =>
    req<{ started: boolean }>("/system/update", json(body)),
  updateStatus: () => req<UpdateStatus>("/system/update/status"),
  updateRollback: () =>
    req<{ started: boolean }>("/system/update/rollback", json({ confirm: true })),

  // sync-device pairing administration (F-026) — the approval of a headset is
  // the trust decision of the whole flow, so it lives on the admin surface
  syncDevices: () => req<SyncDeviceView[]>("/system/sync-devices"),
  decideSyncDevice: (deviceId: string, decision: "approved" | "rejected" | "pending") =>
    req<SyncDeviceView>(`/system/sync-devices/${encodeURIComponent(deviceId)}/decision`, json({ decision })),
  deleteSyncDevice: (deviceId: string) =>
    req<{ deleted: boolean }>(`/system/sync-devices/${encodeURIComponent(deviceId)}`, { method: "DELETE" }),

  // edge pairing — the approval click is the trust decision of the whole
  // edge auto-connect flow, so it lives on the admin surface (mirrors the
  // sync-device pairing above; backend: kiara/api/routers/edge_link.py)
  edgeDevices: () => req<EdgeDeviceView[]>("/edges/devices"),
  decideEdgeDevice: (edgeId: string, decision: "approved" | "rejected" | "pending") =>
    req<EdgeDeviceView>(`/edges/devices/${encodeURIComponent(edgeId)}/decision`, json({ decision })),
  deleteEdgeDevice: (edgeId: string) =>
    req<{ deleted: boolean }>(`/edges/devices/${encodeURIComponent(edgeId)}`, { method: "DELETE" }),

  // client management — admin-proxied to the edge's /internal/admin/* over
  // the tunnel (backend: edge_link.py _edge_admin_impl). name="" hits the
  // default-edge route, a connected edge name addresses it directly
  edgeAdminStatus: (name: string) =>
    req<EdgeAdminStatus>(`/edges/${encodeURIComponent(name)}/admin/status`),
  edgeAdminResidents: (name: string) =>
    req<EdgeResidents>(`/edges/${encodeURIComponent(name)}/admin/residents`),
  edgeAdminConfig: (name: string) =>
    req<EdgeConfigView>(`/edges/${encodeURIComponent(name)}/admin/config`),
  edgeAdminPutConfig: (name: string, patchBody: Record<string, unknown>) =>
    req<EdgeConfigView>(`/edges/${encodeURIComponent(name)}/admin/config`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patchBody),
    }),
  edgeAdminRuntime: (name: string, action: "start" | "stop" | "restart") =>
    req<EdgeRuntimeStatus>(`/edges/${encodeURIComponent(name)}/admin/runtime`, json({ action })),
  edgeAdminLogs: (name: string, src: "runtime" | "edge", tail = 200) =>
    req<EdgeLogView>(`/edges/${encodeURIComponent(name)}/admin/logs?src=${src}&tail=${tail}`),
  edgeAdminDownload: (name: string, repo: string, dlName?: string) =>
    req<EdgeDownloadEntry>(`/edges/${encodeURIComponent(name)}/admin/download`, json({ repo, name: dlName })),
  edgeAdminDownloads: (name: string) =>
    req<{ downloads: EdgeDownloadEntry[] }>(`/edges/${encodeURIComponent(name)}/admin/downloads`),
  edgeAdminCancelDownload: (name: string, id: string) =>
    req<{ ok: boolean }>(`/edges/${encodeURIComponent(name)}/admin/downloads/${encodeURIComponent(id)}`, { method: "DELETE" }),
  edgeAdminModels: (name: string) =>
    req<EdgeCatalog>(`/edges/${encodeURIComponent(name)}/admin/models`),
  edgeAdminGenDownload: (name: string, modelId: string) =>
    req<unknown>(`/edges/${encodeURIComponent(name)}/admin/gen-download`, json({ model_id: modelId })),
};

/** merged catalog entry — llm entries come from the edge's model_dir scan,
 *  mesh/image entries fold in from the managed runtime (their `downloaded`
 *  flag is the gen lane's managed-weight state; llm rows only exist once
 *  the weights are on disk) */
export interface EdgeCatalogEntry {
  id: string;
  kind?: string;
  backend?: string;
  downloaded?: boolean;
  loaded?: boolean;
  supports_vision?: boolean;
  context_len?: number;
}

export interface EdgeCatalog {
  models?: EdgeCatalogEntry[];
  data?: unknown[];
  machine?: Record<string, unknown>;
}

export interface EdgeRuntimeStatus {
  enabled: boolean;
  paused: boolean;
  up: boolean;
  alive: boolean;
  pid: number | null;
  generation: number;
  port: number;
  log: string;
}

export interface EdgeAdminStatus {
  edge: boolean;
  version: string;
  mode: "lite" | "full";
  device: string;
  machine: Record<string, unknown>;
  llm: { loaded_model: string | null; models: number };
  runtime: EdgeRuntimeStatus;
  gpu: Record<string, unknown>;
  admission: { in_flight: number };
}

export interface EdgeResidents {
  llm: { lane: string; id: string; backend: string; loaded: boolean }[];
  runtime_queue: unknown;
  gpu: Record<string, unknown>;
}

export interface EdgeConfigView {
  config: Record<string, { value: unknown; applies: string; source: string }>;
  overlay_path: string;
}

export interface EdgeLogView {
  src: string;
  path?: string;
  unit?: string;
  lines: string[];
  error?: string;
}

export interface EdgeDownloadEntry {
  id: string;
  repo: string;
  dir: string;
  status: "running" | "done" | "error" | "cancelled";
  bytes_done: number;
  bytes_total: number | null;
  error: string | null;
  pid: number | null;
  started_at: number;
}

export interface SyncDeviceView {
  deviceId: string;
  name: string;
  status: "pending" | "approved" | "rejected";
  createdAt: string | null;
  decidedAt: string | null;
  lastSeenAt: string | null;
}

export interface EdgeDeviceView {
  edgeId: string;
  name: string;
  status: "pending" | "approved" | "rejected";
  machine: Record<string, unknown>;
  connected: boolean;
  createdAt: string | null;
  decidedAt: string | null;
  lastSeenAt: string | null;
}

export function jobEventsUrl(jobId: string): string {
  return `${BASE}/jobs/${jobId}/events`;
}

export function jobsEventsUrl(): string {
  return `${BASE}/jobs/events`;
}

export function chatEventsUrl(chatId: string): string {
  return `${BASE}/chats/${chatId}/events`;
}
