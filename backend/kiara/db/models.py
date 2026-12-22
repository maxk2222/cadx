"""SQLModel database models. JSON columns via sqlalchemy.JSON."""

from __future__ import annotations

import enum
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field, field_validator
from sqlalchemy import JSON, Column, UniqueConstraint, event, inspect
from sqlmodel import Field as SField
from sqlmodel import SQLModel


def utcnow() -> datetime:
    return datetime.now(UTC)


class AssetKind(enum.StrEnum):
    image = "image"
    generated_image = "generated_image"
    reference_step = "reference_step"
    reference_stl = "reference_stl"
    reference_dxf = "reference_dxf"
    pdf = "pdf"  # instruction manual (anleitungsbuilder)
    cad_glb = "cad_glb"  # GLB/glTF CAD part (anleitungsbuilder)
    note = "note"  # markdown masternode written by the guide agent/user


# Kinds that can serve as image inputs (LLM context, mesh source images).
IMAGE_ASSET_KINDS = (AssetKind.image, AssetKind.generated_image)


class VersionKind(enum.StrEnum):
    generate = "generate"
    edit = "edit"
    params = "params"
    optimize = "optimize"
    refine = "refine"  # post-TopOpt feature finishing child version
    mesh_edit = "mesh_edit"  # visual mesh-level edit (GUI ops stack)
    organic = "organic"  # procedural pseudo-topology organic restyle
    code = "code"  # externally-supplied build123d code, persisted+executed (MCP)
    meshgen = "meshgen"  # direct image->mesh generation via the sidecar (MCP)
    guide = "guide"  # anleitungsbuilder run container (guide artifacts attach here)


class VersionStatus(enum.StrEnum):
    queued = "queued"
    running = "running"
    waiting_for_input = "waiting_for_input"
    succeeded = "succeeded"
    needs_review = "needs_review"
    failed = "failed"
    cancelled = "cancelled"


class JobType(enum.StrEnum):
    generate = "generate"
    edit = "edit"
    params = "params"
    reexport = "reexport"
    resume = "resume"
    optimize = "optimize"
    resample = "resample"  # density threshold re-extract — no new SIMP run
    refine = "refine"  # post-TopOpt feature finishing (exact bores/threads)
    mesh_edit = "mesh_edit"  # GUI ops stack -> tessellated child version
    fem = "fem"  # standalone FEM check on the same version
    organic = "organic"  # procedural pseudo-topology organic restyle (no FEM)
    code = "code"  # execute externally-supplied build123d code — no LLM (MCP)
    meshgen = "meshgen"  # image->mesh generation via sidecar — no LLM (MCP)
    guide = "guide"  # anleitungsbuilder pipeline run (agent/guide_runner.py)


class JobStatus(enum.StrEnum):
    queued = "queued"
    running = "running"
    waiting_for_input = "waiting_for_input"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"


class ArtifactKind(enum.StrEnum):
    step = "step"
    stl = "stl"
    three_mf = "3mf"
    glb = "glb"
    dxf = "dxf"
    svg = "svg"
    render = "render"
    contact_sheet = "contact_sheet"
    thumbnail = "thumbnail"
    mesh_raw = "mesh_raw"
    fem = "fem"  # FEM stress/deformation renders + reports
    unity_guide = "unity_guide"  # anleitungsbuilder unity_guide.json export


ProcessType = Literal["fdm", "sla", "cnc3", "cnc2d"]

GenMode = Literal["auto", "cad", "mesh", "hybrid", "topopt"]


class ProjectSettings(BaseModel):
    """Per-project overrides; every field optional, falls back to env defaults."""

    units: str = "mm"
    process: ProcessType = "fdm"
    material: str = ""
    clarification_mode: Literal["assume", "ask"] | None = None
    # evaluator runs (evalkit) — never park on waiting_for_input; blocking
    # questions resolve via their declared default_assumption
    eval_mode: bool = False
    max_iterations: int | None = None
    max_repairs: int | None = None
    pass_score: int | None = None
    dim_tolerance_pct: float | None = None
    dim_tolerance_mm: float | None = None
    build_volume: list[float] = Field(default_factory=lambda: [256.0, 256.0, 256.0])
    min_wall_mm: float = 0.8
    nozzle_mm: float = 0.4
    tool_radius_mm: float = 1.5
    thread_compensation_mm: float = 0.0
    include_fasteners: bool = False
    gen_mode: GenMode = "auto"
    mesh_model: str = ""
    # provider backend overrides (None -> runtime default); RunOptions carries
    # the same keys so per-run options merge over these project defaults.
    # "client" = the paired kiara-edge client; stored "sidecar" rows migrate
    # on read via the field alias/validators below
    model_provider: Literal["external", "client"] | None = Field(
        default=None, validation_alias=AliasChoices("model_provider", "llm_backend")
    )
    mesh_backend: Literal["client", "tripo"] | None = None
    image_backend: Literal["client", "openai"] | None = None
    image_model: str | None = None  # empty/None -> runtime default
    image_edit_model: str | None = None
    mesh_steps: int | None = None
    mesh_guidance: float | None = None
    mesh_resolution: int | None = None
    mesh_seed: int | None = None
    # FEM / topology optimization overrides
    fem: bool = False  # run FEM structural analysis (fill spec.load_cases)
    fem_note: str = ""  # loads/fixtures description from the options panel
    fem_material: str = ""  # material table key: pla|petg|abs|asa|pa|pc|resin|aluminum|steel
    fem_voxel_mm: float | None = None
    topopt: bool = False  # apply topology optimization after base generation
    topopt_volfrac: float | None = None
    topopt_iterations: int | None = None

    @field_validator("model_provider", "mesh_backend", "image_backend", mode="before")
    @classmethod
    def _migrate_sidecar_value(cls, value):
        # rows written before the client-consolidation carry the old lane
        # name — same unit, new term
        return "client" if value == "sidecar" else value


EVAL_PROJECT_PREFIX = "eval:"


def project_meta_is_eval(name: Any, settings: Any) -> bool:
    """True when a project belongs to the evalkit benchmark namespace —
    either settings-stamped (evalkit's runner writes eval_mode into every
    project it spawns) or carrying the eval: name prefix (same contract,
    covers rows from before the stamp existed). Eval projects are hidden
    from the project list by default and never publish into the production
    AR store."""
    if isinstance(settings, dict) and settings.get("eval_mode"):
        return True
    return str(name or "").strip().lower().startswith(EVAL_PROJECT_PREFIX)


class User(SQLModel, table=True):
    """Login identity — roles are deliberately coarse (admin/user): admins
    manage users/settings/system, users do everything project-shaped. All
    data is shared across users (multi-user v1 decision)."""

    id: uuid.UUID = SField(default_factory=uuid.uuid4, primary_key=True)
    username: str = SField(unique=True, index=True)
    password_hash: str = ""
    role: str = "user"  # "admin" | "user"
    disabled: bool = False
    # per-user ui preference (ws-a.1) — "" = none recorded; the browser
    # localStorage stays the pre-login layer, this syncs across devices
    # once authenticated
    ui_mode: str = ""
    created_at: datetime = SField(default_factory=utcnow)


class AuthSession(SQLModel, table=True):
    """Server-side session — revocable (unlike signed cookies), which a
    disable/role-change must be able to kill. The cookie carries the raw
    token; only its sha256 lives here."""

    id: uuid.UUID = SField(default_factory=uuid.uuid4, primary_key=True)
    token_hash: str = SField(unique=True, index=True)
    user_id: uuid.UUID = SField(foreign_key="user.id", index=True)
    created_at: datetime = SField(default_factory=utcnow)
    expires_at: datetime


class SyncDevice(SQLModel, table=True):
    """A paired AR headset — the device half of the pairing flow.

    The headset generates its own device_id and high-entropy device token
    locally and registers once; an admin approves in the web UI, and from
    that moment the device token is a sync credential alongside the shared
    KIARA_SYNC_TOKEN. Only the token's sha256 lives here. `status` is the
    trust decision: pending → approved/rejected; a re-pairing with a
    CHANGED token always returns the device to pending, because silent
    token replacement would be the one hijack vector the flow otherwise
    closes. Rejected rows stay so the decision is auditable and revisable.
    """

    id: uuid.UUID = SField(default_factory=uuid.uuid4, primary_key=True)
    device_id: str = SField(unique=True, index=True)
    name: str = ""
    token_hash: str = ""
    status: str = "pending"  # "pending" | "approved" | "rejected"
    created_at: datetime = SField(default_factory=utcnow)
    decided_at: datetime | None = None
    last_seen_at: datetime | None = None


class EdgeDevice(SQLModel, table=True):
    """A paired kiara-edge workstation — the trust half of edge auto-connect.

    Same trust rules as SyncDevice (the headset pairing), because the threat
    model is identical: the edge generates its own edge_id and high-entropy
    token locally and registers pending; an admin approves in the web UI, and
    from that moment the edge token is a link credential alongside the shared
    KIARA_EDGE_TOKEN deployment token — per-edge revocable, which the shared
    token can never be. A re-registration with a CHANGED token always returns
    the row to pending (silent token replacement is the one hijack vector of
    the design). `machine_caps` caches the last announced hello payload
    (gpu/vram/ram/capabilities) so the settings UI can show what the
    workstation offers even while it is disconnected — untrusted display
    data, never an authorization input.
    """

    id: uuid.UUID = SField(default_factory=uuid.uuid4, primary_key=True)
    edge_id: str = SField(unique=True, index=True)
    name: str = ""
    token_hash: str = SField(index=True)
    status: str = "pending"  # "pending" | "approved" | "rejected"
    machine_caps: dict = SField(default_factory=dict, sa_column=Column(JSON))
    created_at: datetime = SField(default_factory=utcnow)
    decided_at: datetime | None = None
    last_seen_at: datetime | None = None


class Project(SQLModel, table=True):
    id: uuid.UUID = SField(default_factory=uuid.uuid4, primary_key=True)
    name: str
    description: str = ""
    settings: dict[str, Any] = SField(default_factory=dict, sa_column=Column(JSON))
    created_at: datetime = SField(default_factory=utcnow)
    updated_at: datetime = SField(default_factory=utcnow)


class Part(SQLModel, table=True):
    """A named part inside a project — owns one or more root version trees.

    Every Version belongs to exactly one part; children inherit their
    parent's part. Roots spawned without an explicit part auto-create one
    (see kiara/parts.py + spawn_version_job). `number` is per-project
    sequential (P1, P2 …) like Version.number is globally sequential."""

    __table_args__ = (UniqueConstraint("project_id", "number", name="uq_part_project_number"),)

    id: uuid.UUID = SField(default_factory=uuid.uuid4, primary_key=True)
    project_id: uuid.UUID = SField(foreign_key="project.id", index=True)
    number: int
    name: str = ""
    created_at: datetime = SField(default_factory=utcnow)
    updated_at: datetime = SField(default_factory=utcnow)


class Asset(SQLModel, table=True):
    id: uuid.UUID = SField(default_factory=uuid.uuid4, primary_key=True)
    project_id: uuid.UUID = SField(foreign_key="project.id", index=True)
    kind: AssetKind
    filename: str
    path: str  # relative to DATA_DIR
    mime: str = ""
    width: int | None = None
    height: int | None = None
    caption: str = ""
    derived_from: uuid.UUID | None = None  # source asset for edited copies
    gen_params: dict[str, Any] | None = SField(
        default=None, sa_column=Column(JSON)
    )  # provenance for generated_image assets
    created_at: datetime = SField(default_factory=utcnow)


class Version(SQLModel, table=True):
    id: uuid.UUID = SField(default_factory=uuid.uuid4, primary_key=True)
    project_id: uuid.UUID = SField(foreign_key="project.id", index=True)
    part_id: uuid.UUID = SField(foreign_key="part.id", index=True)
    parent_id: uuid.UUID | None = SField(default=None, foreign_key="version.id")
    number: int
    kind: VersionKind
    prompt: str = ""
    name: str = ""  # optional user-assigned label
    gen_mode: str = "auto"  # requested: auto | cad | mesh | hybrid | topopt
    resolved_mode: str | None = None  # effective: cad | mesh | hybrid | topopt
    options: dict[str, Any] = SField(default_factory=dict, sa_column=Column(JSON))
    asset_ids: list[str] = SField(default_factory=list, sa_column=Column(JSON))
    library_part_ids: list[str] = SField(default_factory=list, sa_column=Column(JSON))
    status: VersionStatus = VersionStatus.queued
    spec: dict[str, Any] | None = SField(default=None, sa_column=Column(JSON))
    plan: dict[str, Any] | None = SField(default=None, sa_column=Column(JSON))
    code: str | None = None
    params: dict[str, Any] | None = SField(default=None, sa_column=Column(JSON))
    params_schema: list[dict[str, Any]] | None = SField(default=None, sa_column=Column(JSON))
    analysis: dict[str, Any] | None = SField(default=None, sa_column=Column(JSON))
    critique: dict[str, Any] | None = SField(default=None, sa_column=Column(JSON))
    dfm: dict[str, Any] | None = SField(default=None, sa_column=Column(JSON))
    bom: list[dict[str, Any]] | None = SField(default=None, sa_column=Column(JSON))
    issues: list[dict[str, Any]] | None = SField(default=None, sa_column=Column(JSON))
    mesh: dict[str, Any] | None = SField(default=None, sa_column=Column(JSON))
    fem: dict[str, Any] | None = SField(default=None, sa_column=Column(JSON))
    iterations: int = 0
    score: int | None = None
    usage: dict[str, Any] = SField(default_factory=dict, sa_column=Column(JSON))
    error: str | None = None
    accepted_at: datetime | None = None  # user-verified master version (max one per part)
    # guide runs only: manual "passed" mark — a needs_review run the user
    # verified as shippable. AR visibility requires status==succeeded OR
    # this flag, on the accepted source version.
    guide_passed_at: datetime | None = None
    created_at: datetime = SField(default_factory=utcnow)


class Artifact(SQLModel, table=True):
    id: uuid.UUID = SField(default_factory=uuid.uuid4, primary_key=True)
    version_id: uuid.UUID = SField(foreign_key="version.id", index=True)
    kind: ArtifactKind
    view: str | None = None
    path: str  # relative to DATA_DIR
    size: int = 0
    meta: dict[str, Any] = SField(default_factory=dict, sa_column=Column(JSON))
    created_at: datetime = SField(default_factory=utcnow)


class Job(SQLModel, table=True):
    id: uuid.UUID = SField(default_factory=uuid.uuid4, primary_key=True)
    version_id: uuid.UUID = SField(foreign_key="version.id", index=True)
    type: JobType
    status: JobStatus = JobStatus.queued
    step: str | None = None
    iteration: int = 0
    progress: float = 0.0
    log: str = ""
    questions: list[dict[str, Any]] | None = SField(default=None, sa_column=Column(JSON))
    resume_state: dict[str, Any] | None = SField(default=None, sa_column=Column(JSON))
    cancel_requested: bool = False
    finish_requested: bool = False
    live: dict[str, Any] | None = SField(
        default=None, sa_column=Column(JSON)
    )  # structured live state: max_iterations, scores, step timings, tokens
    payload: dict[str, Any] | None = SField(
        default=None, sa_column=Column(JSON)
    )  # verbatim arq envelope {"func","args"} — the queue sweeper replays it
    started_at: datetime | None = None
    finished_at: datetime | None = None
    created_at: datetime = SField(default_factory=utcnow)


class AgentTrace(SQLModel, table=True):
    id: uuid.UUID = SField(default_factory=uuid.uuid4, primary_key=True)
    job_id: uuid.UUID = SField(foreign_key="job.id", index=True)
    step: str
    iteration: int = 0
    model: str = ""
    messages: list[dict[str, Any]] = SField(default_factory=list, sa_column=Column(JSON))
    response: str = ""
    parsed: dict[str, Any] | None = SField(default=None, sa_column=Column(JSON))
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    created_at: datetime = SField(default_factory=utcnow)


class AppSetting(SQLModel, table=True):
    key: str = SField(primary_key=True)
    value: dict[str, Any] = SField(default_factory=dict, sa_column=Column(JSON))


class ChatRole(enum.StrEnum):
    user = "user"
    assistant = "assistant"
    system = "system"


class Chat(SQLModel, table=True):
    """A chat thread optionally bound to a project — the conversational
    agent front-end. Unbound chats can only talk and use catalog/library
    tools until the agent (or the UI) binds them to a project.

    `llm_messages` is the persisted, sanitised OpenAI-format conversation
    (no system prompt — rebuilt per turn; image parts stored as
    {"type": "asset_ref", "asset_id": ...} markers, rehydrated on load).
    """

    id: uuid.UUID = SField(default_factory=uuid.uuid4, primary_key=True)
    project_id: uuid.UUID | None = SField(default=None, foreign_key="project.id", index=True)
    title: str = ""
    llm_messages: list[dict[str, Any]] = SField(default_factory=list, sa_column=Column(JSON))
    turn_running: bool = False  # atomic turn claim (UPDATE ... WHERE NOT turn_running)
    cancel_requested: bool = False
    usage: dict[str, Any] = SField(default_factory=dict, sa_column=Column(JSON))
    created_at: datetime = SField(default_factory=utcnow)
    updated_at: datetime = SField(default_factory=utcnow)


class ChatMessage(SQLModel, table=True):
    """Rendered chat view: user/assistant/system rows. `meta` carries the
    tool-call log, spawned version/job ids and the streaming flag; `pending`
    marks user messages not yet consumed by a turn."""

    id: uuid.UUID = SField(default_factory=uuid.uuid4, primary_key=True)
    chat_id: uuid.UUID = SField(foreign_key="chat.id", index=True)
    role: ChatRole
    content: str = ""
    asset_ids: list[str] = SField(default_factory=list, sa_column=Column(JSON))
    meta: dict[str, Any] = SField(default_factory=dict, sa_column=Column(JSON))
    pending: bool = False
    created_at: datetime = SField(default_factory=utcnow)


class Guide(SQLModel, table=True):
    """AR-guide document entity (KIARA web-suite GuideSchema parity).

    `doc` holds the normalized guide JSON verbatim — the same dict shape the
    suite writes to instruction.json — and stays the single source of truth.
    The scalar columns are denormalized mirrors for listing, locking
    (`SELECT … FOR UPDATE`) and the project↔guide publish coupling only; every
    writer goes through `kiara/guides/mutation.py` which re-derives them from
    `doc` on each write.
    """

    __tablename__ = "guide"

    id: uuid.UUID = SField(default_factory=uuid.uuid4, primary_key=True)
    guide_id: str = SField(index=True, unique=True)
    database_id: str = SField(default="", index=True)
    title: str = ""
    doc: dict[str, Any] = SField(default_factory=dict, sa_column=Column(JSON))
    version: int = 1
    base_version: int | None = None
    content_hash: str | None = None
    format_version: int | None = None
    # publish coupling: one AR guide per project (1:1), pointing at the guide
    # run whose output was last published
    project_id: uuid.UUID | None = SField(default=None, foreign_key="project.id", index=True)
    source_version_id: uuid.UUID | None = None
    source_file_id: str | None = None
    created_at: datetime = SField(default_factory=utcnow)
    updated_at: datetime = SField(default_factory=utcnow)


class LibraryPart(SQLModel, table=True):
    """Project-independent reusable part: an uploaded STEP/STL body or a
    saved parametric code template from a successful version."""

    id: uuid.UUID = SField(default_factory=uuid.uuid4, primary_key=True)
    name: str
    kind: str = "step"  # step | stl | template
    filename: str = ""
    path: str = ""  # relative to DATA_DIR (file parts only)
    code: str | None = None  # build123d source (template parts only)
    params: dict[str, Any] | None = SField(default=None, sa_column=Column(JSON))
    caption: str = ""
    source_version_id: uuid.UUID | None = None
    created_at: datetime = SField(default_factory=utcnow)


# --------------------------------------------------------------------------- #
# job lifecycle publishing — ONE chokepoint for every Job create/status change #
# (spawn, worker transitions, cancel endpoint, MCP — current and future).     #
# Fires inside the flush; the sync publish is ~0.3ms and failure-suppressed,  #
# so a redis outage never breaks a commit and a rolled-back row can at worst  #
# cost the client one extra refetch.                                          #
# --------------------------------------------------------------------------- #


def _job_lifecycle(job: Job) -> None:
    from kiara.events import publish_lifecycle_sync

    publish_lifecycle_sync(
        job_id=str(job.id),
        version_id=str(job.version_id),
        status=job.status.value if isinstance(job.status, JobStatus) else str(job.status),
        job_type=job.type.value if isinstance(job.type, JobType) else str(job.type),
    )


@event.listens_for(Job, "after_insert")
def _job_after_insert(mapper: Any, connection: Any, job: Job) -> None:
    _job_lifecycle(job)


_TERMINAL_JOB = {JobStatus.succeeded, JobStatus.failed, JobStatus.cancelled}


def _close_live_step(connection: Any, job: Job) -> None:
    """Fold live.step into step_history when the job goes terminal.

    emit() only retires a step when the NEXT one arrives — without this the
    last step stays 'running' in the persisted live snapshot and every step
    display computes `now - step_started_ts` forever. Runs after_update on
    the flush's own connection so the extra write shares the transaction."""
    live = job.live
    if not isinstance(live, dict) or not live.get("step"):
        return
    new = dict(live)
    dt = 0.0
    if ts := new.get("step_started_ts"):
        try:
            t0 = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
            if t0.tzinfo is None:
                t0 = t0.replace(tzinfo=UTC)
            end = job.finished_at or datetime.now(UTC)
            if end.tzinfo is None:
                end = end.replace(tzinfo=UTC)
            dt = max(0.0, (end - t0).total_seconds())
        except (TypeError, ValueError):
            pass
    hist = new.setdefault("step_history", [])
    hist.append({"step": new["step"], "it": job.iteration or 0, "dt_s": round(dt, 1)})
    del hist[:-40]
    for k in ("step", "step_started_ts", "sub_progress", "sub_label"):
        new.pop(k, None)
    connection.execute(Job.__table__.update().where(Job.__table__.c.id == job.id).values(live=new))


@event.listens_for(Job, "after_update")
def _job_after_update(mapper: Any, connection: Any, job: Job) -> None:
    # only real status transitions are lifecycle — progress/log/step writes on
    # the same row are per-job stream material, not global-list changes
    if inspect(job).attrs.status.history.has_changes():
        _job_lifecycle(job)
        if job.status in _TERMINAL_JOB:
            _close_live_step(connection, job)
