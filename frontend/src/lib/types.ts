export interface Project {
  id: string;
  name: string;
  description: string;
  settings: Record<string, unknown>;
  created_at: string;
  updated_at: string;
  version_count: number;
  parts_count: number;
  latest_version_status: VersionStatus | null;
  latest_thumbnail_url: string | null;
  latest_version_id: string | null;
  /** newest finished guide — basic mode deep-links project cards here */
  latest_guide_version_id: string | null;
  running_version_id: string | null;
}

/** A named part inside a project — owns one or more root version trees. */
export interface Part {
  id: string;
  project_id: string;
  /** per-project sequential — shown as `P{n}` */
  number: number;
  name: string;
  version_count: number;
  thumbnail_url: string | null;
  /** user-verified master version of this part (null when none accepted) */
  accepted_version_id?: string | null;
  created_at: string;
}

export interface Asset {
  id: string;
  project_id: string;
  kind: "image" | "generated_image" | "reference_step" | "reference_stl" | "reference_dxf" | "pdf" | "cad_glb" | "note";
  filename: string;
  mime: string;
  width: number | null;
  height: number | null;
  caption: string;
  derived_from: string | null;
  /** provenance for generated images (prompt/model/seed/…) */
  gen_params: Record<string, unknown> | null;
  created_at: string;
  url: string;
}

export type VersionStatus =
  | "queued"
  | "running"
  | "waiting_for_input"
  | "succeeded"
  | "needs_review"
  | "failed"
  | "cancelled";

/** AR-store guide as listed by GET /api/instructions — the wire shape is
 * the CAS document; the list view only needs the management fields. */
export interface InstructionGuide {
  guideId: string;
  databaseId?: string;
  title: string;
  version: number;
  baseVersion?: number | null;
  contentHash?: string | null;
  updatedAt: string;
  createdAt?: string;
  arVisible?: boolean;
  steps?: unknown[];
  translations?: Record<string, unknown>;
}

export interface AuthUser {
  id: string;
  username: string;
  role: string;
  disabled: boolean;
  ui_mode?: string;
}

export type GenMode = "auto" | "cad" | "mesh" | "hybrid" | "topopt";

/** Start-wizard goal: parametric 3D part vs. interactive assembly guide. */
export type WizardGoal = "part" | "guide";

/** Spawn-time guide text variant — "" ships the original step text. */
export type GuideAudience = "" | "beginner" | "intermediate" | "pro";

/** Guide-run options collected in the wizard review step. */
export interface GuideOpts {
  /** generate missing CAD parts through the normal pipeline (default on) */
  allowGeneration: boolean;
  /** feed page/render images to the LLM (default on; off = degraded mode) */
  attachImages: boolean;
  /** output language BCP-47 — "" = auto-detect from the manual */
  language: string;
  /** text-variant rewrite applied at job end — "" = ship original */
  audience: GuideAudience;
}

export type ProcessType = "fdm" | "sla" | "cnc3" | "cnc2d";

/** Per-run overrides from the options panel (merged over project settings). */
export interface RunOptions {
  process?: ProcessType;
  material?: string;
  include_fasteners?: boolean;
  fem?: boolean;
  fem_note?: string;
  topopt?: boolean;
  topopt_volfrac?: number;
  max_iterations?: number;
  max_repairs?: number;
  pass_score?: number;
  /** backend overrides — null/undefined = use the global setting */
  llm_backend?: "external" | "sidecar" | null;
  mesh_backend?: "sidecar" | "tripo" | null;
  image_backend?: "sidecar" | "openai" | null;
  mesh_model?: string | null;
  image_model?: string | null;
  image_edit_model?: string | null;
  /** persisted GUI editor state (options['ui_editor']) — stripped before
   *  the backend merges options into run settings. */
  ui_editor?: UiEditorState;
}

/** `options.ui_editor` — draft state persisted by the visual editors
 *  (merge target server-side; see backend EditorStateRequest). */
export interface UiEditorState {
  /** mesh-editor op draft (EditPage). */
  ops?: MeshOp[];
  /** structural editor (StructuralEditor) painted/resolved state. */
  load_cases?: LoadCase[];
  keep_regions?: RegionSpec[];
  void_regions?: RegionSpec[];
  material?: string;
  volfrac?: number;
  keep_mode?: "manual" | "auto";
  min_member_mm?: number;
  density_threshold?: number;
  auto_refine?: boolean;
  self_supporting?: boolean;
  print_direction?: "+x" | "-x" | "+y" | "-y" | "+z" | "-z";
  multires?: boolean;
  solver?: "oc" | "mma";
  case_objective?: "weighted" | "minmax";
  max_displacement_mm?: number;
  max_stress_mpa?: number;
  min_gap_mm?: number;
  penal_init?: number;
}

export interface VersionSummary {
  id: string;
  project_id: string;
  /** owning part — groups this version's tree on the project page */
  part_id: string;
  parent_id: string | null;
  number: number;
  kind: "generate" | "edit" | "params" | "optimize" | "refine" | "mesh_edit" | "organic" | "code" | "meshgen" | "guide";
  prompt: string;
  /** optional user-assigned label ("" when unset) */
  name: string;
  status: VersionStatus;
  score: number | null;
  iterations: number;
  error: string | null;
  gen_mode: GenMode;
  resolved_mode: "cad" | "mesh" | "hybrid" | "topopt" | null;
  /** non-null while this version is the user-verified master of its part */
  accepted_at?: string | null;
  /** manual "passed" mark on guide runs — AR sync shows accepted AND passed
   * (status succeeded or this flag) guide versions only */
  guide_passed_at?: string | null;
  created_at: string;
  thumbnail_url: string | null;
  /** newest non-terminal job on this version — live step/iteration state */
  active_job?: {
    id: string;
    type: string;
    status: string;
    step: string | null;
    iteration: number;
    progress: number;
    max_iterations: number | null;
  } | null;
}

export interface Artifact {
  id: string;
  kind: string;
  view: string | null;
  path: string;
  size: number;
  url: string;
  meta: Record<string, unknown>;
}

export interface MeshInfo {
  generation?: {
    model?: string;
    backend?: string;
    seed?: number;
    steps?: number | null;
    duration_s?: number;
    triangles?: number | null;
  };
  orientation?: { up?: string; front?: string };
  orientation_source?: string;
  post?: Record<string, unknown>;
  organic?: OrganicReport;
  topopt?: TopOptInfo;
  refine?: RefineInfo;
  triangles?: number;
  scale_factor?: number;
  solid_ok?: boolean;
  step_tessellated?: boolean;
  bbox_size?: number[];
  best_iteration?: number;
  dim_issues?: string[];
  reused_solid?: boolean;
  // evolving backend dict — new report fields appear without a frontend
  // release, so unknown keys stay reachable as `unknown` (never `any`).
  [key: string]: unknown;
}

/* ---------- topology optimization / refine reports ---------- */

export interface TopOptRun {
  it?: number;
  volfrac?: number | null;
  achieved?: number | null;
  iterations?: number;
  worst_sf?: number | null;
  min_member_mm?: number | null;
  thin_fraction?: number | null;
  chosen?: boolean;
  reasoning?: string;
  warnings?: string[];
  /** in-job feature-finishing report (applied/skipped/probes/step). */
  refine?: RefineInfo;
}

export interface TopOptHistoryEntry {
  it?: number;
  compliance?: number;
  volfrac?: number;
  change?: number;
  solve_s?: number;
}

/** `MeshInfo.topopt` — the SIMP optimization report persisted on a version. */
export interface TopOptInfo {
  volfrac_achieved?: number;
  iterations?: number;
  converged?: boolean;
  agent_runs?: TopOptRun[];
  /** compact SIMP convergence trace (persisted on the version). */
  history?: TopOptHistoryEntry[];
  /** multiresolution coarse-pass stats. */
  multires?: {
    coarse_pitch_mm?: number;
    coarse_cells?: number;
    coarse_iterations?: number;
    seconds?: number;
  };
  /** base-mesh provenance / spec-envelope normalization. */
  base_mesh_relpath?: string;
  input_bbox?: number[];
  spec_bbox?: number[];
  input_normalized?: boolean;
  /** stored density field — enables resampling without a new SIMP run. */
  density_relpath?: string;
  density_threshold?: number;
  /** export-verification hardening: worst-case SF over the eroded/
   * nominal/dilated export-mask realizations (headline metric). */
  sf_verified?: number;
  /** per-realization export SF: {nominal, eroded, dilated} (null = unsolved). */
  sf_realizations?: { nominal?: number | null; eroded?: number | null; dilated?: number | null };
  /** half-pitch mesh-shift rerun diverged >20% — voxel-grid sensitivity. */
  sf_mesh_sensitive?: boolean;
  /** homogenized infill model: macro SF / member-scale micro SF. */
  sf_homog?: number;
  sf_micro?: number;
  /** min-cut load-path certificate on the export solid. */
  bottleneck_mm2?: number;
  sf_floor?: number | null;
  load_path_ok?: boolean;
  /** achieved strut-direction alignment (deg; struts_aligned runs). */
  strut_align_deg?: number;
  warnings?: string[];
}

export interface RefineFeature {
  kind?: string;
  name?: string;
  axis?: string;
  dia?: number;
  depth?: number;
  anchor_index?: number;
  /** measured-vs-declared deviations reported by the verify pass. */
  measured_dia_mm?: number;
  dia_deviation_mm?: number;
}

/** `MeshInfo.refine` — feature-finishing report (exact bores/threads,
 *  restored keep surfaces, blind probes) on a refined version. */
export interface RefineInfo {
  applied?: RefineFeature[];
  skipped?: { feature?: RefineFeature; reason?: string }[];
  restored_regions?: number;
  warnings?: string[];
  /** analytic cuts applied to the exported STEP (feature name/kind/axis). */
  step_features?: { name?: string; kind?: string; axis?: string; analytic?: boolean }[];
  /** blind-feature probe results (non-through holes verified by raycast). */
  probes?: {
    name?: string;
    open?: boolean;
    found?: boolean;
    measured_depth_mm?: number | null;
    measured_dia_mm?: number | null;
  }[];
}

export interface ParamDef {
  name: string;
  value: number | string | boolean;
  unit: string;
  min: number | null;
  max: number | null;
  description: string;
}

export interface DfmWarning {
  severity: "high" | "medium" | "low";
  code: string;
  message: string;
}

export interface SpecDim {
  value?: number;
  unit?: string;
  source?: "stated" | "inferred" | "assumed" | string;
}

export interface SpecFeature {
  name?: string;
  type?: string;
  description?: string;
  dims?: Record<string, number>;
  position?: string;
  count?: number;
  source?: string;
  standard?: string;
}

export interface OpenQuestion {
  question: string;
  why_it_matters?: string;
  default_assumption?: string;
  blocking?: boolean;
}

export interface PartSpec {
  name?: string;
  summary?: string;
  units?: string;
  length_x?: SpecDim;
  width_y?: SpecDim;
  height_z?: SpecDim;
  orientation_note?: string;
  features?: SpecFeature[];
  symmetry?: string;
  process?: string;
  material?: string;
  tolerances_note?: string;
  assumptions?: string[];
  open_questions?: OpenQuestion[];
  must_keep?: string[];
  load_cases?: LoadCase[];
  optimize?: OptimizeSpec | null;
}

export interface RegionSpec {
  kind?:
    | "face"
    | "surface"
    | "area"
    | "cylinder"
    | "rim"
    | "border"
    | "box"
    | "hole"
    | "anchor"
    | "bore"
    | "points"
    | "all";
  axis?: string;
  center?: number[];
  diameter_mm?: number | null;
  /** hollow cylinder/annulus inner diameter (cylinder/area/rim). */
  inner_diameter_mm?: number | null;
  margin_mm?: number;
  polygon?: number[][];
  x_range?: number[];
  y_range?: number[];
  /** [min,max] mm clip along Z (area/surface/rim/border/cylinder). */
  z_range?: number[];
  hole_index?: number | null;
  /** anchor kind filter for anchor/bore regions (hole|thread|insert|bearing_seat). */
  anchor_kind?: string;
  /** fixed regions only: "all" = encastre, "normal" = pin only the axis DOF (roller). */
  fix_mode?: "all" | "normal";
  /** keep regions only: material override inside the region (insert zones). */
  material?: string;
  /** GUI brush: painted surface points [x,y,z] mm + brush radius + avg normal. */
  points?: number[][];
  radius_mm?: number | null;
  normal?: number[];
  description?: string;
}

export interface LoadSpec {
  region: RegionSpec;
  force_n?: number[];
  pressure_mpa?: number | null;
  /** cosine-distributed shaft/bearing load (N) on a bore wall region. */
  bearing_n?: number | null;
  bearing_dir?: number[];
  /** pure couple [mx,my,mz] in N·m. */
  moment_nm?: number[];
  /** total force in N orthogonal to the region surface (+ pushes in, - pulls). */
  normal_force_n?: number | null;
  /** bolt pretension along the bore axis (N). */
  preload_n?: number | null;
  /** apply force_n at this point — adds the induced moment to the region. */
  remote_point?: number[];
  /** body acceleration in g units, e.g. [0,0,-1] = gravity. */
  g_load?: number[];
  /** robust TopOpt: sample force directions within this cone (degrees). */
  direction_cone_deg?: number | null;
}

export interface LoadCase {
  name: string;
  fixed: RegionSpec[];
  loads: LoadSpec[];
  /** relative objective weight in TopOpt (default 1). */
  weight?: number;
}

export interface OptimizeSpec {
  enabled?: boolean;
  target_volume_fraction?: number;
  safety_factor_min?: number;
  keep_regions?: RegionSpec[];
  /** regions forced EMPTY (forbidden material). */
  void_regions?: RegionSpec[];
  /** "auto" adds a keep ring around every detected anchor. */
  keep_mode?: "manual" | "auto";
  min_member_mm?: number | null;
  density_threshold?: number | null;
  /** re-optimize an already-optimized version instead of refusing. */
  allow_reopt?: boolean;
  /** auto-enqueue feature finishing (exact bores/threads) after optimize. */
  auto_refine_features?: boolean;
  /** 45° AM support filter — no unsupported overhangs (print_direction). */
  self_supporting?: boolean;
  print_direction?: "+x" | "-x" | "+y" | "-y" | "+z" | "-z";
  /** density filter — heaviside gives crisp 0/1 fields; helmholtz is the
   * PDE filter with consistent feature size at the domain boundary. */
  filter?: "cone" | "heaviside" | "helmholtz" | "helmholtz+heaviside";
  /** coarse 2x-pitch SIMP warm-starts the fine grid (~3x faster). */
  multires?: boolean;
  /** union original keep-region surfaces back during refine (default on). */
  restore_planes?: boolean;
  /** auto-detect dominant planar base faces and restore them after TopOpt. */
  auto_plane_restore?: boolean;
  /** refine: cut real helical thread grooves (experimental, FDM). */
  helical_threads?: boolean;
  /** optimizer: "oc" (fast, volume-only), "mma" (enables the constraint
   * fields below) or "beso" (binary evolution — crisp 0/1 designs). */
  solver?: "oc" | "mma" | "beso";
  /** "minmax" optimizes the worst load case (smooth P-norm, mma only). */
  case_objective?: "weighted" | "minmax";
  /** displacement cap per load case, mm (mma only). */
  max_displacement_mm?: number | null;
  /** von-Mises cap, MPa — P-norm + qp-relaxation (mma only). */
  max_stress_mpa?: number | null;
  /** penal continuation start exponent (< penal ⇒ enabled, e.g. 1.5). */
  penal_init?: number | null;
  /** warn when void gaps below this size survive extraction, mm. */
  min_gap_mm?: number | null;
  /** volfrac continuation start (> target, e.g. 0.7 — OC only). */
  volfrac_init?: number | null;
  /** volfrac_init → target ramp length in iterations (default 20). */
  volfrac_ramp_iters?: number | null;
  /** corridor width for warmstart="loadpath", mm (default 2.5×pitch). */
  loadpath_corridor_mm?: number | null;
  /** mma only: Heaviside sharpness for the returned density (e.g. 8). */
  mma_final_beta?: number | null;
  /** "loadpath" seeds density from load-path corridors (Dijkstra) —
   * typically 20-40% fewer SIMP iterations. */
  warmstart?: "uniform" | "loadpath";
  /** design-domain dilation — the optimizer may also ADD material up to
   * grow_mm beyond the part silhouette (reinforcement ribs). */
  grow_mm?: number;
  /** orthotropic FDM stiffness along print_direction (weaker layers). */
  aniso_material?: boolean;
  /** layer-normal stiffness factor when aniso_material (default 0.6). */
  aniso_factor?: number | null;
  /** BESO evolutionary ratio — volume-ramp step/iter (default 0.02). */
  beso_er?: number;
  /** structural strategy: "simp" (density TopOpt) or "infill" (closed
   * shell + physics-graded lattice, ~2 FEM solves). */
  structure_mode?: "simp" | "infill";
  /** "full" fills the whole part; "guided" restricts the lattice to what
   * a coarse SIMP retains. */
  infill_scope?: "full" | "guided";
  /** "struts_aligned" orients struts to principal stress directions. */
  infill_style?: "gyroid_graded" | "struts_aligned";
  /** closed outer skin thickness, mm (default 2.0). */
  infill_shell_mm?: number;
  /** lattice cell size, mm (default 8.0). */
  infill_period_mm?: number;
  /** lattice occupancy floor (default 0.25). */
  infill_min_density?: number;
  /** lattice occupancy cap at hotspots (default 0.9). */
  infill_max_density?: number;
  /** energy→density grading exponent (default 0.7). */
  infill_alpha?: number;
  /** deterministic lattice phase (same seed + mesh = same part). */
  infill_seed?: number;
  /** body-diagonal strut families for struts_aligned; omit = runtime default. */
  infill_octet?: boolean;
  /** export realizations + coverage-E; omit = runtime default. */
  verify_robust?: boolean;
  /** homogenized infill verification model; omit = runtime default. */
  verify_homogenized?: boolean;
  note?: string;
}

/* ---------- pseudo-topology "organic" restyle ---------- */

export type OrganicStyle = "gyroid" | "trabecular" | "voronoi" | "branches";

/** OrganicParams — identical to the `organic` mesh-op args and the
 *  POST /versions/{id}/organic request body, so live preview == commit. */
export interface OrganicParams {
  style?: OrganicStyle;
  volfrac?: number;
  seed?: number;
  period_mm?: number;
  /** fraction of the skin the field may carve: 0=solid shell, 1=open skeleton. */
  surface_open?: number;
  /** skin depth carved by surface_open; 0/omitted = auto. */
  shell_mm?: number;
  floor_mm?: number;
  min_member_mm?: number | null;
  min_gap_mm?: number | null;
  density_threshold?: number | null;
  auto_keep?: boolean;
  auto_keep_margin_mm?: number;
  keep_regions?: RegionSpec[];
  void_regions?: RegionSpec[];
  voxel_mm?: number | null;
  max_elements?: number | null;
  smooth_iterations?: number | null;
}

/** MeshInfo.organic — the report stored on an organic child version. */
export interface OrganicReport {
  style?: string;
  seed?: number;
  period_mm?: number;
  volfrac_target?: number;
  volfrac_achieved?: number;
  threshold?: number;
  pitch_mm?: number;
  solid_elements?: number;
  n_components?: number;
  floor_mm?: number;
  /** fraction of the skin carved away (0=solid shell, 1=open skeleton). */
  surface_open?: number;
  shell_mm?: number;
  skin_cells?: number;
  /** share of the original skin that survived — recognizability metric. */
  surface_coverage?: number | null;
  min_member_mm?: number;
  keep_regions?: number;
  void_regions?: number;
  triangles?: number;
  watertight?: boolean;
  warnings?: string[];
  disclaimer?: string;
  density_relpath?: string;
  [key: string]: unknown;
}

/** Measured feature anchor (hole/thread/insert/bearing seat), any axis. */
export interface FeatureAnchor {
  index: number;
  kind: string;
  axis: string;
  x: number;
  y: number;
  z?: number | null;
  dia: number;
  depth_mm?: number | null;
  bolt_size?: string;
  name?: string;
  source?: string;
  /** full 3D position for non-+z anchors (axial coord may be null). */
  pos?: (number | null)[] | null;
}

export interface AnchorsResult {
  ok: boolean;
  anchors: FeatureAnchor[];
}

/** One recorded mesh transform (server-side OPS_REGISTRY). */
export interface MeshOp {
  op: string;
  args: Record<string, unknown>;
}

export interface MeshPreviewResult {
  ok: boolean;
  glb_url: string | null;
  stats: {
    faces?: number;
    watertight?: boolean;
    bbox_size?: number[];
    ops_applied?: number;
    /** 0-based index of the op that failed (error responses). */
    failed_op?: number;
    /** per-op report: faces in/out + watertight (up to and excluding the failed op). */
    report?: {
      op: string;
      args?: Record<string, unknown>;
      faces_in?: number;
      faces_out?: number;
      watertight?: boolean;
      salvaged?: boolean;
      reverted?: boolean;
      /** op-stashed metrics (organic restyle: recognizability + warnings). */
      organic?: {
        surface_coverage?: number | null;
        volfrac_achieved?: number;
        n_components?: number;
        shell_mm?: number;
        warnings?: string[];
      };
    }[];
  };
  error: string | null;
}

/** Load-case equilibrium report — see cad/fem/regions.py::case_reactions.
 *  moments are N·m about the constrained-node centroid; the direct/induced
 *  split separates declared couples (moment_nm) from remote-lever moments
 *  (force_n + remote_point). */
export interface FemCaseReactions {
  resultant_n?: number[];
  resultant_mag_n?: number;
  fixed_nodes?: number;
  fixed_dofs?: number[];
  /** total applied moment about the support centroid (N·m). */
  moment_nm?: number[];
  moment_mag_nm?: number;
  /** pure-couple share (declared moment_nm), N·m. */
  moment_direct_nm?: number[];
  moment_mag_direct_nm?: number;
  /** remote-lever share ((p-c)×F from force_n + remote_point), N·m. */
  moment_induced_nm?: number[];
  moment_mag_induced_nm?: number;
  /** requested minus achieved couple — nonzero only when a region could
   *  not carry part of its moment (N·m). */
  moment_deficit_nm?: number[];
  moment_mag_deficit_nm?: number;
}

/** Per-load resolution record — what each load region actually received
 *  (cad/fem/regions.py::resolve_case_dofs applied_out). */
export interface FemAppliedLoad {
  kind: string;
  axis?: string;
  hole_index?: number | null;
  nodes: number;
  cells: number;
  centroid_mm: number[];
  mechanisms: string[];
  /** measured resultant force as applied (N). */
  force_n?: number[];
  force_mag_n?: number;
  /** measured couple about the region centroid as applied (N·m). */
  couple_nm?: number[];
  couple_mag_nm?: number;
  couple_direct_nm?: number[];
  couple_induced_nm?: number[];
  /** region node span per axis (mm). */
  extent_mm?: number[];
  /** declared moment + remote-lever request (N·m) — only when a couple
   *  was requested. */
  couple_requested_nm?: number[];
  /** requested minus achieved couple (N·m); nonzero = the region could
   *  not carry that share. */
  couple_deficit_nm?: number[];
  /** span perpendicular to the couple axis (mm). */
  couple_footprint_mm?: number;
}

export interface FemPreviewResult {
  ok: boolean;
  pitch_mm: number | null;
  dims: number[];
  solid_elements: number;
  cases: {
    case: string;
    fixed_nodes: number;
    loaded_nodes: number;
    total_force_n: number;
    /** equilibrium report incl. applied moment about the support centroid. */
    reactions?: FemCaseReactions;
    /** per-load resolution records — which mechanisms landed, with what. */
    applied?: FemAppliedLoad[];
    warnings: string[];
  }[];
  /** measured feature anchors (same table as GET /anchors). */
  anchors?: FeatureAnchor[];
  /** resolved selection on the voxel domain — subsampled cell centres (mm)
   *  per case, for the 3D overlay in the structural editor. */
  cells: {
    case: string;
    fixed: number[][];
    load: number[][];
    keep: number[][];
  }[];
  pngs: string[];
  error: string | null;
}

export interface FemCaseResult {
  name: string;
  max_vm_mpa: number;
  max_disp_mm: number;
  safety_factor: number | null;
  compliance_j: number;
  converged: boolean;
  solver: string;
  /** equilibrium report — resultant/moment about the fixed supports. */
  reactions?: FemCaseReactions | null;
  /** per-load resolution records (same shape as the preview's applied). */
  applied?: FemAppliedLoad[];
  residual?: number | null;
  warnings: string[];
  vonmises_png?: string | null;
  deformed_png?: string | null;
}

export interface FemReport {
  material: Record<string, unknown>;
  grid: Record<string, unknown>;
  cases: FemCaseResult[];
  warnings: string[];
  /** false = degenerate solve detected (disconnected mesh, rigid-body mode,
   *  nonsense compliance) — numbers must not be trusted. */
  valid?: boolean;
  note?: string;
}

/** `VersionDetail.analysis` — measured geometry from `cad/analysis.py::Analysis`
 *  plus agent-merged `anchors`/`measurements` extras (orchestrator outcome). */
export interface VersionAnalysis {
  bbox_min?: number[];
  bbox_max?: number[];
  bbox_size?: number[];
  volume?: number;
  surface_area?: number;
  center_of_mass?: number[];
  solid_count?: number;
  is_valid?: boolean;
  watertight?: boolean | null;
  watertight_after_repair?: boolean | null;
  face_count?: number;
  edge_count?: number;
  sits_on_xy?: boolean;
  centered_xy?: boolean;
  warnings?: string[];
  source?: string;
  triangle_count?: number;
  roughness_deg?: number;
  footprint_iou?: number | null;
  /** agent-merged spec/image anchors (agent/anchors.py FeatureAnchors) —
   *  plus an optional executor-side minimal `spec` sub-dict. */
  anchors?: {
    holes?: FeatureAnchor[];
    image_outline?: number[][];
    mirror_x?: boolean;
    note?: string;
    spec?: Record<string, unknown>;
  };
  /** agent-merged image measurements — free-form per pipeline step. */
  measurements?: Record<string, unknown>;
}

export interface CritiqueDiscrepancy {
  what: string;
  where: string;
  severity: "major" | "minor" | string;
  fix_hint: string;
  source?: string;
}

export interface FeatureVerdict {
  name: string;
  status: "present" | "missing" | "wrong" | "unsure" | string;
  note: string;
}

export interface VerificationAnswer {
  question: string;
  answer: "yes" | "no" | "unclear" | string;
  evidence?: string;
}

/** `VersionDetail.critique` — `llm/schemas.py::Critique.model_dump()`. */
export interface VersionCritique {
  score: number;
  passed: boolean;
  discrepancies: CritiqueDiscrepancy[];
  feature_verdicts?: FeatureVerdict[];
  /** aspects of the request the critic verified as present (plain strings). */
  matches?: string[];
  verification_answers?: VerificationAnswer[];
  confidence?: number;
}

export interface ModelingPlan {
  approach?: string;
  approach_reason?: string;
  mesh_subject?: string;
  mesh_source_images?: string[];
  mesh_up_hint?: string;
  hybrid_cad_features?: string[];
  steps?: string[];
  params?: ParamDef[];
  standard_parts?: string[];
  notes?: string;
}

export interface VersionDetail extends VersionSummary {
  options: RunOptions;
  spec: PartSpec | null;
  plan: ModelingPlan | null;
  code: string | null;
  params: Record<string, unknown> | null;
  params_schema: ParamDef[] | null;
  analysis: VersionAnalysis | null;
  critique: VersionCritique | null;
  dfm: { warnings: DfmWarning[]; metrics?: Record<string, unknown> } | null;
  bom?: BomEntry[] | null;
  issues: { source: string; severity: string; what: string; where?: string; fix_hint?: string }[] | null;
  mesh: MeshInfo | null;
  fem: FemReport | null;
  usage: Record<string, number>;
  asset_ids: string[];
  library_part_ids: string[];
  artifacts: Artifact[];
}

/** Structured live progress state persisted on Job.live. */
export interface JobLive {
  max_iterations?: number;
  scores?: { it: number; score: number }[];
  step?: string;
  step_started_ts?: string;
  step_history?: { step: string; it: number; dt_s: number }[];
  sub_progress?: number;
  sub_label?: string;
  tokens?: Record<string, number>;
  /** Flat live metrics published by the worker (job-type specific keys). */
  metrics?: Record<string, number>;
  /** Rolling agent-activity feed (recent tool calls), newest last. */
  activity?: { ts: string; text: string }[];
  /** Latest render a tool produced (live preview on the job page). */
  preview?: { path: string; label?: string; ts: string };
  /** Per-run stats for multi-run jobs (topopt / refine sweeps). */
  runs?: {
    index?: number;
    type?: string; // "topopt" | "refine"
    volfrac?: number | null; // target
    achieved?: number | null; // achieved volfrac
    worst_sf?: number | null;
    applied?: number;
  }[];
}

export interface Job {
  id: string;
  version_id: string;
  type: string;
  status: string;
  step: string | null;
  iteration: number;
  progress: number;
  log: string;
  live: JobLive | null;
  questions: { question: string; why_it_matters: string; default_assumption: string; blocking: boolean }[] | null;
  cancel_requested: boolean;
  finish_requested: boolean;
  queue_position?: number | null;
  queue_depth?: number | null;
  started_at: string | null;
  finished_at: string | null;
  created_at: string;
}

/** Job row with version/project context — GET /jobs. */
export interface JobListItem extends Job {
  version_number: number;
  version_status: VersionStatus;
  prompt: string;
  project_id: string;
  project_name: string;
  part_id: string | null;
  part_name: string;
}

/** Available live render views of a version — GET /versions/{id}/live-renders. */
export interface LiveRenders {
  iteration: number | null;
  /** union of view names across all render sets (newest instance wins) */
  views: string[];
  /** max mtime across all views — global freshness signal */
  mtime: number;
  /** per-view mtime — a fem-only rewrite does not bump the model frames */
  mtimes?: Record<string, number>;
  final: boolean;
}

export interface Settings {
  llm_backend: "external" | "sidecar";
  llm_base_url: string;
  llm_model_vision: string;
  llm_model_code: string;
  llm_json_mode: string;
  llm_api_key_set: boolean;
  llm_temperature_code: number;
  /** context window override — 0 = auto-detect from the provider */
  llm_context_tokens: number;
  /** completion cap — 0 = auto (derived from the detected context window) */
  llm_max_tokens: number;
  llm_timeout_s: number;
  llm_stream: boolean;
  llm_idle_timeout_s: number;
  llm_total_timeout_s: number;
  llm_degenerate_stall_s: number;
  llm_extra_body: string;
  llm_tools: "auto" | "on" | "off";
  llm_sidecar_model: string;
  agent_max_iterations: number;
  agent_max_repairs: number;
  agent_pass_score: number;
  agent_dim_tolerance_pct: number;
  agent_dim_tolerance_mm: number;
  agent_clarification_mode: "assume" | "ask";
  agent_max_input_images: number;
  /** fraction of the detected context window a prompt may occupy before condensing */
  agent_context_budget_frac: number;
  agent_max_tokens_per_job: number;
  agent_max_wall_s: number;
  agent_default_gen_mode: GenMode;
  agent_param_autofix: boolean;
  agent_patch_mode: "auto" | "always" | "never";
  agent_patch_retries: number;
  agent_feature_feedback: boolean;
  agent_critique_reask: boolean;
  agent_tool_max_calls: number;
  agent_tool_max_calls_info: number;
  agent_tool_verify: boolean;
  agent_tool_verify_max: number;
  agent_mesh_tools: boolean;
  agent_mesh_max_ops: number;
  agent_mesh_preview_max: number;
  agent_mesh_refine_rounds: number;
  agent_mesh_hard_fail_score: number;
  agent_mesh_hard_fail_limit: number;
  chat_model_role: "vision" | "code";
  chat_tool_max_calls: number;
  chat_max_turns: number;
  chat_spawn_timeout_s: number;
  chat_history_messages: number;
  chat_image_max: number;
  fem_voxel_mm: number;
  fem_max_elements: number;
  fem_timeout_s: number;
  /** hardened export verification — see docs/fem-topopt.md */
  fem_verify_realizations: boolean;
  /** erode/dilate depth of the worst-case realization masks (voxels) */
  fem_verify_realization_cells: number;
  /** scale elem_E by the per-cell mesh fill fraction at the boundary */
  fem_verify_coverage_e: boolean;
  /** half-pitch re-voxelization probe — flags grid-sensitive verdicts */
  fem_verify_mesh_shift: boolean;
  /** FEM-independent min-cut certificate: bottleneck / sf_floor / load_path_ok */
  fem_loadpath_cert: boolean;
  /** solve the infill lattice on homogenized C_H(rho) class tensors */
  fem_homogenized_infill: boolean;
  /** voxel edge length of one representative lattice cell for homogenization */
  fem_homog_cell_voxels: number;
  /** struts_aligned: include the 45° body-diagonal strut families */
  infill_octet: boolean;
  topopt_timeout_s: number;
  topopt_max_iterations: number;
  topopt_default_volfrac: number;
  topopt_default_rmin_mm: number;
  mesh_base_url: string;
  mesh_backend: "sidecar" | "tripo";
  mesh_model: string;
  tripo_api_base: string;
  tripo_model: string;
  tripo_api_key_set: boolean;
  image_backend: "sidecar" | "openai";
  image_model: string;
  image_edit_model: string;
  image_openai_model: string;
  image_api_base: string;
  image_api_key_set: boolean;
  hf_token_set: boolean;
  mesh_api_key_set: boolean;
  image_default_strength: number;
  image_steps: number | null;
  image_guidance: number | null;
  image_max_side: number;
  image_max_count: number;
  image_autogen_mesh: boolean;
  image_tool_budget: number;
  image_timeout_s: number;
  mesh_timeout_s: number;
  mesh_stall_timeout_s: number;
  mesh_min_free_mb: number;
  mesh_decimate_faces: number;
  mesh_max_faces_for_cad: number;
  exec_timeout_s: number;
  /** 0 = auto (60% of detected memory, clamped) */
  exec_mem_limit_mb: number;
  /** 0 = auto (min(detected cpus, 8)) — BLAS/OCC/llvmpipe threads per stage */
  exec_threads: number;
  /** 0 = auto (min(4, cpus-1)); 1 disables fork pools and pipeline fan-out */
  exec_pool_workers: number;
  /** 0 = auto — parallel ±ε perturbation runs in the design audit */
  audit_parallel_runs: number;
  data_dir: string;
  /** model id → detected context window (read-only; from the llm_caps cache) */
  llm_detected: Record<string, number>;
  /** read-only: executor-reported host budget {cpus, mem_mb, threads, pool} */
  resources_detected: Record<string, number>;
}

/** PUT /settings payload — all fields optional; keys are write-only. */
export interface SettingsUpdate
  extends Partial<
    Omit<
      Settings,
      | "llm_api_key_set"
      | "tripo_api_key_set"
      | "image_api_key_set"
      | "hf_token_set"
      | "mesh_api_key_set"
      | "data_dir"
      | "llm_detected"
      | "resources_detected"
    >
  > {
  llm_api_key?: string;
  clear_llm_api_key?: boolean;
  tripo_api_key?: string;
  clear_tripo_api_key?: boolean;
  image_api_key?: string;
  clear_image_api_key?: boolean;
  hf_token?: string;
  clear_hf_token?: boolean;
  mesh_api_key?: string;
  clear_mesh_api_key?: boolean;
}

export interface ProviderTestResult {
  ok: boolean;
  vision_ok: boolean;
  latency_ms: number;
  error: string | null;
  vision_error?: string;
  /** detected context window per role — populated by the lazy probe */
  context?: Record<
    string,
    { model: string; context_tokens: number | null; source: string }
  >;
}

export interface MeshModelInfo {
  id: string;
  name: string;
  device: string;
  backend: string;
  /** the sidecar hosts llm / mesh / image adapter families */
  kind: "mesh" | "image" | "llm";
  supports_multiview: boolean;
  max_images: number;
  license_note: string;
  loaded: boolean;
  available: boolean;
  last_error: string | null;
  default_size: number | null;
  max_count: number | null;
  /** accepts an init image (img2img / instruction edit) */
  supports_edit: boolean;
  /** edit-only adapter — cannot do text-to-image */
  requires_image: boolean;
  /** weights present on the sidecar host (downloadable when false) */
  downloaded: boolean;
  /** a download job is currently running for this model */
  downloading: boolean;
  /** on-disk footprint of the weights, GiB */
  size_gb: number | null;
  /** estimated RAM/VRAM needed to serve the model */
  est_mem_mb: number | null;
  supports_vision: boolean;
  supports_tools: boolean;
  /** machine-capacity verdict computed server-side: false = this host
      cannot serve the model (unavailable_reason says why), null = unknown */
  runnable?: boolean | null;
  unavailable_reason?: string | null;
  /** effective context window the llm adapter serves at (llm kind only) */
  context_len: number | null;
  /** pinned residents are never evicted by the sidecar queue */
  pinned: boolean;
  /** user-registered model (custom HF repo) — can be unregistered */
  custom: boolean;
}

/** GET /mesh/queue — scheduler state of the sidecar. */
export interface MeshQueue {
  jobs: {
    id: string;
    kind: string;
    model: string;
    resolved_model: string;
    status: string;
    waited_s: number;
    est_mem_mb: number | null;
    message: string | null;
  }[];
  free_mb: number | null;
  residents: {
    id: string;
    mb: number;
    kind: string;
    pinned: boolean;
    idle_s: number;
  }[];
}

/** POST/GET /mesh/models/{id}/download — transfer progress. */
export interface MeshDownloadStatus {
  status: "idle" | "downloading" | "done" | "error";
  bytes_done: number;
  bytes_total: number | null;
  error: string | null;
}

/** GET /settings/llm-models — models offered by the active LLM backend. */
export interface LlmModelsResult {
  backend: "external" | "sidecar";
  models: {
    id: string;
    vision: boolean;
    downloaded?: boolean;
    context_tokens?: number | null;
  }[];
  error: string | null;
}

export interface MeshHealth {
  ok: boolean;
  device: string;
  backend: string;
  error: string | null;
  models: MeshModelInfo[];
  mem_free_mb?: number | null;
  mem_total_mb?: number | null;
  vram_free_mb?: number | null;
  vram_total_mb?: number | null;
}

/** GET/PUT /settings/mesh-config — the sidecar's runtime-mutable scheduling
 * knobs, proxied by the backend (the GUI never holds the bearer key). */
export interface MeshConfigView {
  config: Record<
    string,
    { value: number | string | boolean; applies: string; source: string }
  >;
  error?: string | null;
}

export interface CatalogEntry {
  kind: "normed" | "parametric";
  category: string;
  doc: string;
  types?: Record<string, string[]>;
  params?: string[];
  holes?: string[];
}

export interface CatalogSearchHit {
  class: string;
  category: string;
  kind: string;
  score: number;
  matched_sizes: string[];
}

export interface BomEntry {
  part_class: string;
  type: string | null;
  size: string | null;
  count: number;
}

export interface LibraryPart {
  id: string;
  name: string;
  kind: string; // step | stl | template
  filename: string;
  caption: string;
  params: Record<string, unknown> | null;
  source_version_id: string | null;
  created_at: string;
  url: string;
}

/* ---------- /stats ---------- */

export type NamedCount = {
  name: string;
  count: number;
};

export interface StatsDayBucket {
  date: string; // YYYY-MM-DD
  versions: number;
  jobs: number;
  tokens: number;
  succeeded: number; // jobs finished this day with status=succeeded
  failed: number; // jobs finished this day with status=failed
  cancelled: number; // jobs finished this day with status=cancelled
  score_avg: number | null; // avg score of versions created this day
}

export interface ModelStat {
  model: string;
  calls: number;
  prompt_tokens: number;
  completion_tokens: number;
  avg_latency_ms: number;
}

export interface StepStat {
  step: string;
  calls: number;
  tokens: number;
  avg_latency_ms: number | null;
  wall_seconds: number;
}

export interface JobTypeStat {
  type: string;
  count: number;
  failed: number;
  avg_duration_s: number | null;
  p50_duration_s: number | null;
  max_duration_s: number | null;
}

export interface ModeStat {
  mode: string;
  versions: number;
  succeeded: number;
  pass_rate: number | null;
  avg_score: number | null;
  avg_iterations: number | null;
  tokens: number;
}

export interface IssueStat {
  source: string;
  major: number;
  minor: number;
  total: number;
}

export interface ProjectStat {
  id: string;
  name: string;
  versions: number;
  succeeded: number;
  avg_score: number | null;
  tokens: number;
  last_activity: string | null;
}

export interface Stats {
  days: number;
  generated_at: string;
  totals: {
    projects: number;
    versions: number;
    jobs: number;
    assets: number;
    artifacts: number;
    parts: number;
    library_parts: number;
    artifact_bytes: number;
    prompt_tokens: number;
    completion_tokens: number;
    llm_calls: number;
    compute_seconds: number;
  };
  versions_by_status: NamedCount[];
  versions_by_kind: NamedCount[];
  versions_by_mode_requested: NamedCount[];
  versions_by_mode_resolved: NamedCount[];
  jobs_by_status: NamedCount[];
  job_types: JobTypeStat[];
  score: {
    avg: number | null;
    best: number | null;
    pass_rate: number | null;
    buckets: NamedCount[];
  };
  iterations_avg: number | null;
  activity: StatsDayBucket[];
  models: ModelStat[];
  steps: StepStat[];
  top_errors: NamedCount[];
  failed_steps: NamedCount[];
  mesh: {
    generations: number;
    cached: number;
    avg_duration_s: number | null;
    models: NamedCount[];
  };
  fem: {
    versions: number;
    avg_worst_sf: number | null;
  };
  mode_stats: ModeStat[];
  issue_sources: IssueStat[];
  assets_by_kind: NamedCount[];
  artifacts_by_kind: NamedCount[];
  projects: ProjectStat[];
}

/** Chat thread — GET /projects/{pid}/chats. */
export interface Chat {
  id: string;
  project_id: string | null;
  title: string;
  turn_running: boolean;
  created_at: string;
  updated_at: string;
}

/** Chat row with the bound project's name — GET /chats. */
export interface ChatListItem extends Chat {
  project_name: string | null;
}

/** Tool-call record stored in assistant message meta.tool_log. */
export interface ToolLogEntry {
  name: string;
  args?: Record<string, unknown>;
  result?: Record<string, unknown>;
}

export interface SpawnedRef {
  /** tool that spawned the job */
  tool?: string;
  kind?: string;
  job_id?: string;
  version_id?: string;
  version_number?: number;
  status?: string;
  questions?: { question: string }[];
}

export interface ChatMessage {
  id: string;
  chat_id: string;
  role: "user" | "assistant" | "system";
  content: string;
  asset_ids: string[];
  meta: {
    streaming?: boolean;
    tool_log?: ToolLogEntry[];
    spawned?: SpawnedRef[];
    assets?: { id: string; url?: string; caption?: string; kind?: string }[];
    error?: string;
    cancelled?: boolean;
    exhausted?: boolean;
  };
  pending: boolean;
  created_at: string;
}

/** GET /chats/{id} — thread + full message history. */
export interface ChatState {
  chat: Chat;
  messages: ChatMessage[];
}

/** GET /versions/{id}/editable-features — a recognised feature the
 *  parametric editor can resize (M9: plain through-holes). */
export interface EditableFeature {
  feature_id: string | number;
  kind: string;
  diameter: number;
  axis?: string;
  direction?: string;
  opening?: number[];
  depth?: number;
  editable?: boolean;
  refusal?: string;
}

/* ---------- version compare ---------- */

export interface CompareBBox {
  min: number[];
  max: number[];
  size: number[];
}

/** `CompareResult.shape` — geometric diff metrics; null when neither side
 *  has geometry to compare. `volume_delta`/`bbox_delta` are b − a. */
export interface CompareShape {
  volume_a: number | null;
  volume_b: number | null;
  volume_delta: number | null;
  bbox_a: CompareBBox;
  bbox_b: CompareBBox;
  bbox_delta: CompareBBox;
  solids_a: number;
  solids_b: number;
  faces_a: number;
  faces_b: number;
  /** mm³ of material only in b / only in a (boolean diff). */
  added_volume: number | null;
  removed_volume: number | null;
  added_bbox: CompareBBox | null;
  removed_bbox: CompareBBox | null;
  added_solids: number;
  removed_solids: number;
  boolean: "ok" | "failed" | "skipped";
  note?: string;
  error?: string;
}

/** One differing param — `a`/`b` null means absent on that side. */
export interface ParamDiff {
  key: string;
  a: unknown;
  b: unknown;
}

/** GET /versions/{vid}/compare/{other_id}. */
export interface CompareResult {
  a: string;
  b: string;
  ok: boolean;
  diff_summary: string;
  shape: CompareShape | null;
  params_diff: ParamDiff[];
  error?: string;
}

/** GET /system/version — git info comes from the host updater daemon. */
export interface SystemVersion {
  version: string;
  updater_ok: boolean;
  git: { sha: string; branch: string; dirty: number; ts: string | null } | null;
}

export interface UpdateCommit {
  sha: string;
  subject: string;
  date: string;
}

/** GET /system/update/check — update.sh --check result, daemon-cached. */
export interface UpdateCheck {
  behind: number | null;
  ahead: number | null;
  commits: UpdateCommit[];
  branches: string[];
  current_ref: string;
  target_ref: string;
  current_sha: string;
  target_sha: string | null;
  update_available: boolean;
  dirty: string[];
  checked_at: string | null;
  stale: boolean;
  refreshing: boolean;
}

/** GET /system/update/status — update-state.json + log tail from the daemon. */
export interface UpdateStatus {
  state: "idle" | "checking" | "running" | "rolling-back" | "done" | "failed";
  phase: string | null;
  error: string | null;
  ref: string | null;
  prev_sha: string | null;
  new_sha: string | null;
  active_jobs: number;
  mode: string;
  log: string | null;
  log_tail: string[];
  started_at: string | null;
  finished_at: string | null;
  version?: { sha: string; branch: string; dirty: number } | null;
}

// ---------- guide versions (anleitungsbuilder) ----------

export interface GuideSubStep {
  action: string;
  part: string;
  target: string;
  text: string;
  side: string;
}

export interface GuideStepDetail {
  number: number;
  title: string;
  text: string;
  display_text: string;
  action_type: string;
  required_parts: string[];
  safety_hint: string;
  media_image: string | null;
  source_pages: number[];
  sub_steps: GuideSubStep[];
}

export interface GuidePartInfo {
  id: string;
  name: string;
  source: string;
  status: string;
  has_mesh: boolean;
  /** local-space AABB (solver frame) — text-placard placement + leader
   *  lines compute world boxes via the instance transform. */
  bbox_min?: number[];
  bbox_max?: number[];
}

export interface GuideInstance {
  id: string;
  part_id: string;
  placed_in_step: number;
  transform: number[][];
  color?: string | null;
  opacity?: number | null;
}

export interface GuideInstancePatch {
  transform?: number[][];
  placed_in_step?: number;
  color?: string;
  opacity?: number;
}

export interface GuideVariantStep {
  number: number;
  title: string;
  text: string;
  display_text: string;
}

export interface GuideAnnotation {
  kind: string; // "arrow" | "text"
  step: number;
  /** arrow: instance the arrow anchors to; text: leader-line target —
   *  instance id preferred (part id resolves to its first instance) */
  part_id?: string;
  /** arrow: unit direction the arrow points along */
  approach_axis?: number[];
  label?: string;
  /** text field: world position [x,y,z] */
  position?: number[];
  text?: string;
  color?: string;
  size?: number;
}

export interface GuideAnnotationPatch {
  step?: number;
  part_id?: string;
  approach_axis?: number[];
  direction?: string;
  label?: string;
  position?: number[];
  text?: string;
  color?: string;
  size?: number;
}

export interface GuideDetail {
  steps: GuideStepDetail[];
  media: string[];
  master_notes: string[];
  missions_done: string[];
  variants: Record<string, GuideVariantStep[]>;
  annotations: GuideAnnotation[];
  review: {
    score: number;
    iteration: number;
    findings: { severity: string; text: string; mission: string }[];
  };
  parts: GuidePartInfo[];
  instances: number;
  joints: number;
  instance_list: GuideInstance[];
  /** frame the instance transforms are expressed in — "z_up" (CAD route,
   *  mm Z-up world; viewers must rotate -90degX into the Y-up display
   *  frame) or "y_up" (blender mode, already glTF frame). */
  world_frame?: "z_up" | "y_up";
}

export interface GuideStepPatch {
  title?: string;
  text?: string;
  display_text?: string;
  safety_hint?: string;
  media_image?: string;
}

export interface GuideRewriteResult {
  ok: boolean;
  audience: string;
  variant: string;
  rewritten: number;
  steps: GuideStepDetail[];
}

export interface GuideVariantResult {
  ok: boolean;
  variant: string;
  applied: number;
  steps: GuideStepDetail[];
}

export interface GuideTranslateResult {
  ok: boolean;
  /** child version carrying the translated guide */
  version_id: string;
  part_id: string;
  /** per-language guide entity id the child published as (guide-<pid>-<lang>) */
  guide_id: string | null;
  language: string;
  variant: string;
  applied: number;
}
