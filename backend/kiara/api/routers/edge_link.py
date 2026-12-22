"""reverse-connect edge links — the WS-D3 server half, plus edge auto-connect.

A GPU workstation running kiara-edge connects OUTBOUND to this websocket
(`wss://backend/api/sidecar/link`) instead of the backend reaching in —
no open port, no API key, no firewall rule on the workstation.

Two link credentials pass, either alone sufficient — exactly the headset
pairing model transplanted onto edges:

- any APPROVED per-edge token from the pairing flow (kiara/edge_devices.py):
  the edge generates its own id+token, registers pending, an admin approves
  in Settings → Edges, and the edge links with zero manual secret copying;
- the shared deployment token (KIARA_EDGE_TOKEN env, or the server-generated
  provisioned token persisted encrypted like the MCP token) — the
  bootstrap/emergency credential, and the only credential the reverse view
  accepts: edge tokens belong to edges, never to clients.

When neither a deployment token exists nor any edge is approved, the feature
is closed entirely (opt-in surface, not default-open) — pairing registration
itself stays open regardless, since it is how edges earn their credential.

Design decisions:
- URL-shaped integration: the reverse view `/api/edge/v1/...` is a
  perfectly ordinary OpenAI-compatible base url, so the existing LLM
  client machinery (caps probing, admission learning, usage calibration)
  works unchanged — llm_base_url just points at the loopback api.
- JSON-only framing: control + base64 bodies in text frames. Image
  generation already transports b64_json payloads, so nothing in the
  contract needs a binary channel; uniformity beats marginal efficiency.
- The live-connection registry is in-memory: edges are live connections,
  not database state. The PAIRING trust state (EdgeDevice rows) is
  database-backed because it must survive restarts.
- Auto-integration: when the first approved edge connects and the runtime
  config is untouched-factory (mesh_base_url unset; llm still on the
  OpenAI default with no key), the backend points mesh_base_url and the
  llm sidecar routing at the tunnel surface — never over an existing
  operator configuration. Zero-config is the point of the edge scenario;
  config-stomping would be the trust violation.
"""

from __future__ import annotations

import asyncio
import base64
import time
import uuid
from dataclasses import dataclass, field

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.websockets import WebSocketState

from kiara import edge_devices
from kiara.api.deps import get_session
from kiara.auth import require_admin
from kiara.db.models import EdgeDevice
from kiara.db.session import session_scope

log = structlog.get_logger(__name__)
router = APIRouter()

# long enough for real generations, short enough that a dead edge cannot
# park a caller forever — the edge itself enforces its own upstream bounds
REQUEST_TIMEOUT_S = 600.0


@dataclass
class EdgeConnection:
    """one live tunnel: request/response correlation over a websocket.

    Streaming is first-class: response chunks arrive as they are produced
    and feed an asyncio queue per request, so SSE token streaming works
    end-to-end through the tunnel instead of buffering whole completions.
    """

    ws: WebSocket
    name: str
    caps: dict = field(default_factory=dict)
    connected_at: float = field(default_factory=time.time)
    machine: dict = field(default_factory=dict)
    # the cryptographically bound pairing identity — set exactly when the
    # websocket authenticated with a per-edge token (the deployment-token
    # bootstrap path stays unbound by construction)
    edge_id: str = ""
    pending: dict[str, asyncio.Queue] = field(default_factory=dict)
    meta: dict[str, dict] = field(default_factory=dict)  # id -> {status, headers}
    write_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def send_json(self, payload: dict) -> None:
        async with self.write_lock:
            await self.ws.send_json(payload)

    async def request(
        self,
        method: str,
        path: str,
        body: bytes,
        headers: dict[str, str],
    ) -> tuple[int, dict, asyncio.Queue]:
        """register + send; returns (request-id queue seed) — the caller
        drains the queue for chunks. response metadata lands in self.meta
        before the first chunk."""
        rid = uuid.uuid4().hex[:16]
        q: asyncio.Queue = asyncio.Queue()
        self.pending[rid] = q
        await self.send_json(
            {
                "type": "request",
                "id": rid,
                "method": method,
                "path": path,
                "headers": headers,
                "body_b64": base64.b64encode(body).decode() if body else "",
            }
        )
        return rid, q

    def finish(self, rid: str) -> None:
        self.pending.pop(rid, None)
        self.meta.pop(rid, None)


class EdgeRegistry:
    def __init__(self) -> None:
        self._edges: dict[str, EdgeConnection] = {}

    def register(self, edge: EdgeConnection) -> str:
        # same-name reconnect replaces the stale entry — the workstation
        # rebooted or its network flapped; the live socket is the truth
        self._edges[edge.name] = edge
        return edge.name

    def drop(self, name: str, edge: EdgeConnection) -> None:
        # only drop if it is still the same object — a fast reconnect must
        # not be unregistered by the old socket's teardown
        if self._edges.get(name) is edge:
            self._edges.pop(name, None)

    def get(self, name: str) -> EdgeConnection | None:
        return self._edges.get(name)

    def default(self) -> EdgeConnection | None:
        # single-edge deployments need no name juggling: the reverse view
        # routes to the only connected edge. multiple edges: first
        # registered wins until named routing lands with the settings UI
        return next(iter(self._edges.values()), None)

    def list(self) -> list[dict]:
        return [
            {
                "name": e.name,
                "connected_at": e.connected_at,
                "caps": e.caps,
                "machine": e.machine,
                "edge_id": e.edge_id,
            }
            for e in self._edges.values()
        ]

    def live(self) -> list[EdgeConnection]:
        return list(self._edges.values())


registry = EdgeRegistry()


def _link_token() -> str:
    import os

    return (os.environ.get("KIARA_EDGE_TOKEN") or "").strip()


# ── server-side reverse/bootstrap token (MCP-pattern) ─────────────────────────
# The reverse view and the bootstrap link path share one deployment credential:
# explicit KIARA_EDGE_TOKEN env wins; otherwise a server-generated token is
# persisted encrypted in AppSetting (admin-visible, stable across restarts —
# clients must not reconfigure on every boot). Resolved lazily and cached in
# the process: once generated it never changes underneath us.
_provisioned_token_cache: str | None = None
_token_lock = asyncio.Lock()


async def ensure_edge_token(db) -> str:
    """generate+persist the server edge token when env is unset and none is
    stored yet — returns "" when env wins or one already exists (nothing to
    do). Mirrors auth.ensure_mcp_token, minus the login-enforcement coupling:
    the edge surface needs its credential independent of user count because
    machine clients never log in."""
    import os
    import secrets as _secrets

    from sqlmodel import select as _select

    from kiara.db.models import AppSetting
    from kiara.secrets_crypto import encrypt_secret

    if os.environ.get("KIARA_EDGE_TOKEN"):
        return ""
    existing = await provisioned_edge_token(db)
    if existing:
        return ""
    token = _secrets.token_urlsafe(32)
    row = (
        await db.execute(_select(AppSetting).where(AppSetting.key == "edge_link_token"))
    ).scalar_one_or_none()
    if row is None:
        db.add(AppSetting(key="edge_link_token", value={"token": encrypt_secret(token)}))
    else:
        row.value = {**dict(row.value or {}), "token": encrypt_secret(token)}
    await db.commit()
    global _provisioned_token_cache
    _provisioned_token_cache = token
    log.warning(
        "edge.token_generated",
        note="KIARA_EDGE_TOKEN unset — generated token persisted; "
        "visible to admins in settings for client configuration",
    )
    return token


async def provisioned_edge_token(db) -> str:
    """the stored auto-generated token, if any — stable across restarts."""
    from sqlmodel import select as _select

    from kiara.db.models import AppSetting
    from kiara.secrets_crypto import decrypt_secret

    row = (
        await db.execute(_select(AppSetting).where(AppSetting.key == "edge_link_token"))
    ).scalar_one_or_none()
    if row is None or not isinstance(row.value, dict):
        return ""
    try:
        return decrypt_secret(str(row.value.get("token") or "")) or ""
    except Exception:
        return ""


async def _server_token() -> str:
    """the effective deployment credential: env wins, provisioned fallback.
    Empty means NO deployment credential exists — the link surface may still
    be open through approved per-edge tokens."""
    global _provisioned_token_cache
    env = _link_token()
    if env:
        return env
    if _provisioned_token_cache is not None:
        return _provisioned_token_cache
    async with _token_lock:
        if _provisioned_token_cache is None:
            try:
                async with session_scope() as db:
                    _provisioned_token_cache = await provisioned_edge_token(db)
            except Exception as exc:
                # same additive-feature reasoning as _ws_authenticate: a db
                # outage reads as "no provisioned token" — but unlike a real
                # empty row it is NOT cached, so recovery needs no restart
                log.warning("edge.token_db_unavailable", error=str(exc)[:200])
                return ""
    return _provisioned_token_cache or ""


def _reset_token_cache() -> None:
    """test hook — token state must not leak across test cases."""
    global _provisioned_token_cache
    _provisioned_token_cache = None


async def _ws_authenticate(offered: str) -> tuple[str, EdgeDevice | None]:
    """websocket link auth. Returns (verdict, edge_row) with verdict in
    {"paired", "deployment", "rejected", "closed"}: paired binds the
    cryptographically proven edge row; deployment is the unbound bootstrap
    path; closed means the feature has no credential at all yet.

    db-outage semantics mirror the sync_auth philosophy: the pairing feature
    is additive, so a database failure must not harden into a stricter
    lockout than the pre-pairing surface ever had — pairing verification
    reads as unavailable (edge tokens fail closed), while the
    database-independent deployment path keeps working exactly as before."""
    import hmac

    server_token = await _server_token()
    paired: EdgeDevice | None = None
    any_approved = False
    db_ok = True
    try:
        async with session_scope() as db:
            paired = await edge_devices.edge_by_token(db, offered)
            if paired is None and not server_token:
                any_approved = await edge_devices.any_approved_edge(db)
    except Exception as exc:
        db_ok = False
        log.warning("edge.auth_db_unavailable", error=str(exc)[:200])
    if paired is not None:
        return "paired", paired
    if server_token and hmac.compare_digest(offered, server_token):
        return "deployment", None
    if not server_token and db_ok and not any_approved:
        return "closed", None
    return "rejected", None


async def _maybe_auto_integrate() -> None:
    """zero-config adoption: when an approved edge connects and the runtime
    config is untouched-factory, point the mesh/llm routing at the tunnel
    surface. NEVER over an existing operator configuration — an empty
    mesh_base_url or the factory-default OpenAI llm target is the only
    state this may change, because in that state adoption is strictly
    additive (nothing worked before)."""
    from pydantic import SecretStr

    from kiara.runtime_config import load_runtime_settings, save_runtime_settings

    api_internal = "http://api:8000" if _runs_in_container() else "http://127.0.0.1:8000"
    async with session_scope() as db:
        settings = await load_runtime_settings(db)
        changed: list[str] = []
        if not settings.mesh_base_url.strip():
            server_token = await _server_token() or await ensure_edge_token(db)
            if not server_token:
                return  # no credential to wire — stay honest rather than half-configure
            settings.mesh_base_url = f"{api_internal}/api/edge"
            settings.mesh_api_key = SecretStr(server_token)
            changed.append("mesh_base_url")
        llm_untouched = (
            settings.model_provider == "external"
            and settings.llm_base_url.strip().rstrip("/") == "https://api.openai.com/v1"
            and not settings.llm_api_key.get_secret_value()
        )
        # the llm flip is only sound when the mesh surface IS the edge tunnel —
        # with an operator-configured foreign mesh server, flipping llm to
        # client would silently route generation somewhere the operator never
        # intended. mesh pointing at /api/edge is the precise adoption signal.
        if llm_untouched and settings.mesh_base_url.strip().endswith("/api/edge"):
            # the client llm provider routes through mesh_base_url — with the
            # tunnel wired above this adopts the edge for llm too, strictly
            # because the factory state could not run any local model anyway
            settings.model_provider = "client"
            changed.append("model_provider")
        if changed:
            await save_runtime_settings(db, settings)
            # save_runtime_settings deliberately does not commit (the settings
            # endpoint owns its transaction boundary) — here the integration IS
            # the unit of work, so the commit is ours
            await db.commit()
            log.warning(
                "edge.auto_integrated",
                changed=changed,
                note="runtime config untouched-factory — pointed at the edge tunnel; "
                "visible and overridable in settings",
            )


def _runs_in_container() -> bool:
    from pathlib import Path

    return Path("/.dockerenv").exists()


async def _dispatch_frame(edge: EdgeConnection, msg: dict) -> None:
    """one frame from the edge, routed to the waiting request queue.
    lenient by contract: unknown types are ignored — the tunnel evolves
    forward (machine heartbeats, capability refreshes) and an old server
    must never kill a new edge's session over an unrecognized frame."""
    mtype = msg.get("type")
    rid = str(msg.get("id") or "")
    q = edge.pending.get(rid)
    if mtype == "response_start":
        edge.meta[rid] = {
            "status": int(msg.get("status") or 502),
            "headers": dict(msg.get("headers") or {}),
        }
        if q is not None:
            await q.put(("start", None))
    elif mtype == "chunk" and q is not None:
        data = base64.b64decode(msg.get("data_b64") or b"")
        await q.put(("chunk", data))
    elif mtype in ("response_end", "error") and q is not None:
        await q.put(("end", msg.get("message") if mtype == "error" else None))
    elif mtype == "machine":
        edge.machine = dict(msg.get("machine") or {})


# canonical path is /api/edge/link; the pre-consolidation /api/sidecar/link
# stays registered so already-deployed edges (EDGE_LINK_URL baked into their
# unit files) keep connecting until they re-pair or update
@router.websocket("/api/edge/link")
@router.websocket("/api/sidecar/link")
async def sidecar_link(ws: WebSocket) -> None:
    """the tunnel endpoint. Auth model: an approved per-edge pairing token
    binds the connection to its EdgeDevice row cryptographically; the
    deployment token is the unbound bootstrap path. With neither a
    deployment credential nor any approved edge the feature is closed
    entirely (opt-in surface, not default-open)."""
    offered = ws.query_params.get("token") or ""
    verdict, edge_row = await _ws_authenticate(offered)
    if verdict == "closed":
        await ws.close(
            code=4003, reason="edge links disabled — no token configured, no edge approved"
        )
        return
    if verdict == "rejected":
        await ws.close(code=4001, reason="invalid link token")
        return
    await ws.accept()
    hello: dict = {}
    try:
        hello = await asyncio.wait_for(ws.receive_json(), timeout=10)
    except Exception:
        await ws.close(code=4002, reason="no hello")
        return
    name = str(hello.get("name") or "edge").strip() or "edge"
    edge = EdgeConnection(
        ws=ws,
        name=name,
        caps=dict(hello.get("caps") or {}),
        machine=dict(hello.get("machine") or {}),
        edge_id=edge_row.edge_id if edge_row is not None else "",
    )
    registry.register(edge)
    log.info(
        "edge.connected",
        name=name,
        caps=edge.caps,
        auth=verdict,
        edge_id=edge.edge_id or None,
    )
    if edge_row is not None:
        # the hello refreshes what the settings UI shows — display data only,
        # and the first connected approved edge may auto-integrate the
        # untouched-factory runtime config (never over operator settings)
        try:
            async with session_scope() as db:
                row = await db.get(EdgeDevice, edge_row.id)
                if row is not None:
                    await edge_devices.note_machine_caps(
                        db,
                        row,
                        machine={
                            **dict(hello.get("machine") or {}),
                            "caps": dict(hello.get("caps") or {}),
                        },
                        name=name,
                    )
        except Exception as exc:
            log.warning("edge.caps_persist_failed", name=name, error=str(exc)[:200])
        try:
            await _maybe_auto_integrate()
        except Exception as exc:
            log.warning("edge.auto_integrate_failed", name=name, error=str(exc)[:200])
    try:
        while True:
            await _dispatch_frame(edge, await ws.receive_json())
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.warning("edge.loop_error", name=name, error=str(exc))
    finally:
        registry.drop(name, edge)
        # fail every parked request — a hanging queue consumer is worse
        # than an honest disconnect error. two halfs of the same truth:
        # the end frame unblocks queue consumers mid-stream, clearing
        # pending flips the pre-start waiters onto their 502 path —
        # without the clear they would spin the full 60s deadline on a
        # dead edge, which is exactly the hang this block exists to
        # prevent
        for q in list(edge.pending.values()):
            await q.put(("end", "edge disconnected"))
        edge.pending.clear()
        log.info("edge.disconnected", name=name)
        if ws.client_state == WebSocketState.CONNECTED:
            import contextlib

            with contextlib.suppress(Exception):
                await ws.close()


@router.api_route(
    "/api/edge/v1/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE"],
)
async def edge_reverse(path: str, request: Request) -> Response:
    return await _reverse_impl(path, request, edge_name=None)


@router.api_route(
    "/api/edge/{edge_name}/v1/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE"],
)
async def edge_reverse_named(edge_name: str, path: str, request: Request) -> Response:
    """multi-edge routing: each connected edge is addressable by the name
    it announced in its hello. the unnamed form keeps first-registered
    semantics so single-edge deployments need no name juggling — and
    both shapes are ordinary base urls, so the settings ui can hand the
    operator a per-edge llm_base_url verbatim."""
    return await _reverse_impl(path, request, edge_name=edge_name)


async def _reverse_impl(path: str, request: Request, edge_name: str | None) -> Response:
    """the OpenAI-compatible reverse view of the connected edge. Point
    llm_base_url at `/api/edge` with llm_api_key = the edge token and the
    entire existing client machinery talks through the tunnel unchanged —
    capability probing, usage calibration and admission-error learning
    included, since status codes and bodies pass through verbatim.

    Auth mirrors mesh-server semantics exactly: bearer-or-401 whenever
    the deployment has a token (env or provisioned — without either, and
    with no approved edge, the feature is closed wholesale). Per-edge
    pairing tokens are NOT accepted here: they belong to edges, never to
    clients. The workers already send the configured key as bearer, so
    no client change is needed."""
    import hmac

    server_token = await _server_token()
    auth = (request.headers.get("authorization") or "").removeprefix("Bearer ").strip()
    if not server_token:
        async with session_scope() as db:
            if not await edge_devices.any_approved_edge(db):
                raise HTTPException(
                    404, "edge links disabled — no token configured, no edge approved"
                )
        # paired edges exist but the reverse view needs its own credential —
        # generate it on first use so auto-integration has something to wire
        async with session_scope() as db:
            server_token = await ensure_edge_token(db)
    if not server_token or not hmac.compare_digest(auth, server_token):
        raise HTTPException(401, "edge token required")
    if edge_name is not None:
        edge = registry.get(edge_name)
        if edge is None:
            # 404 not 503: the deployment HAS edges (or not), but THIS
            # name is simply not among the connected ones — a typo'd or
            # disconnected name is a client error, not a service gap
            raise HTTPException(404, f"edge '{edge_name}' not connected")
    else:
        edge = registry.default()
        if edge is None:
            raise HTTPException(503, "no edge connected")
    body = await request.body()
    headers = {"content-type": request.headers.get("content-type", "application/json")}
    return await _tunnel_forward(edge, request.method, f"/v1/{path}", body, headers)


async def _tunnel_forward(
    edge: EdgeConnection, method: str, tunnel_path: str, body: bytes, headers: dict
) -> Response:
    rid, q = await edge.request(method, tunnel_path, body, headers)

    async def gen():
        try:
            while True:
                try:
                    kind, data = await asyncio.wait_for(q.get(), timeout=REQUEST_TIMEOUT_S)
                except TimeoutError:
                    break
                if kind == "start":
                    continue
                if kind == "end":
                    break
                if data:
                    yield data
        finally:
            edge.finish(rid)

    # await the start frame before committing the response line — the
    # full request budget, not a smaller constant: a cold edge answers
    # response_start only after auto-load, and a 27B GGUF load is
    # legitimately minutes. disconnect is still fast — the pending-clear
    # in the teardown path flips this loop onto the 502 branch
    # immediately rather than after any deadline
    deadline = time.monotonic() + REQUEST_TIMEOUT_S
    while rid not in edge.meta:
        if time.monotonic() > deadline or rid not in edge.pending:
            edge.finish(rid)
            raise HTTPException(502, "edge did not accept the request")
        await asyncio.sleep(0.01)
    meta = edge.meta.get(rid, {"status": 502, "headers": {}})
    content_type = meta["headers"].get("content-type", "application/json")
    return StreamingResponse(gen(), status_code=meta["status"], media_type=content_type)


@router.api_route(
    "/api/edges/admin/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE"],
)
async def edge_admin_default(
    path: str, request: Request, _admin=Depends(require_admin)
) -> Response:
    return await _edge_admin_impl(path, request, edge_name=None)


@router.api_route(
    "/api/edges/{edge_name}/admin/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE"],
)
async def edge_admin_named(
    edge_name: str, path: str, request: Request, _admin=Depends(require_admin)
) -> Response:
    """admin-proxied management surface — maps to the edge's /internal/*
    routes over the tunnel (the edge grants tunnel-originated internal
    traffic its child credential; a public-port client can never reach
    them). Auth is the admin session, not the edge token: the settings UI
    never holds a tunnel credential. This is how the Clients page
    installs/configures the managed runtime and reads residents/logs."""
    return await _edge_admin_impl(path, request, edge_name=edge_name)


async def _edge_admin_impl(path: str, request: Request, edge_name: str | None) -> Response:
    if edge_name is not None:
        edge = registry.get(edge_name)
        if edge is None:
            raise HTTPException(404, f"edge '{edge_name}' not connected")
    else:
        edge = registry.default()
        if edge is None:
            raise HTTPException(503, "no edge connected")
    body = await request.body()
    headers = {"content-type": request.headers.get("content-type", "application/json")}
    return await _tunnel_forward(edge, request.method, f"/internal/admin/{path}", body, headers)


@router.get("/api/edges")
async def list_edges(_admin=Depends(require_admin)) -> list[dict]:
    """connected edges for the settings UI — names, capabilities, machine
    telemetry as announced in the hello/heartbeat. admin-only: the
    topology itself is infrastructure metadata."""
    return registry.list()


# ── Edge pairing (auto-connect) ───────────────────────────────────────────────
# Both endpoints are open BY CONSTRUCTION (chicken-and-egg: pairing is how an
# edge earns its credential). They are safe open because they create nothing
# but admin-reviewable pending rows, and status answers are self-authenticated
# — a wrong id+token pair reads exactly like a nonexistent one. Same trust
# shape as the AR headset pairing (kiara/sync_devices.py).


class EdgePairRequest(BaseModel):
    edgeId: str
    name: str = ""
    token: str
    machine: dict = {}


class EdgePairResponse(BaseModel):
    status: str


class EdgePairStatusResponse(BaseModel):
    status: str


@router.post("/api/edges/register", response_model=EdgePairResponse, status_code=200)
async def edge_register(body: EdgePairRequest, db: AsyncSession = Depends(get_session)):
    """Register or refresh an edge pairing request. Always 200-with-status or
    4xx for malformed input — never anything that would let a caller tell
    other edges apart."""
    row, result = await edge_devices.register_edge(
        db, edge_id=body.edgeId, name=body.name, token=body.token, machine=body.machine
    )
    if row is None:
        if result == "pending_cap":
            raise HTTPException(503, "too many pending edges — ask the admin to review")
        raise HTTPException(422, "invalid edgeId or token")
    return EdgePairResponse(status=result)


@router.get("/api/edges/pair/{edge_id}/status", response_model=EdgePairStatusResponse)
async def edge_pair_status(edge_id: str, request: Request, db: AsyncSession = Depends(get_session)):
    """The edge's own status, self-authed by its token in the bearer header."""
    auth = request.headers.get("authorization", "").strip()
    token = auth[len("Bearer ") :].strip() if auth.startswith("Bearer ") else ""
    result = await edge_devices.edge_status(db, edge_id=edge_id, token=token)
    if result is None:
        raise HTTPException(404, "not found")
    return EdgePairStatusResponse(status=result)


# ── Edge administration ───────────────────────────────────────────────────────
# Approval is THE trust anchor of the pairing flow — admin-only over the login
# surface, never reachable from the open pairing endpoints. Note: revoking an
# edge does not drop its live socket (a websocket cannot be re-authed mid-
# stream), but every reconnect fails — same semantics as the headset flow.


@router.get("/api/edges/devices")
async def list_edge_devices(
    _admin=Depends(require_admin), db: AsyncSession = Depends(get_session)
) -> list[dict]:
    """every edge that ever registered, merged with its live-connection state
    — the management view for Settings → Edges."""
    rows = await edge_devices.list_edges(db)
    live = registry.live()
    live_names = {e.name for e in live}
    live_ids = {e.edge_id for e in live if e.edge_id}
    out = []
    for row in rows:
        connected = row.edge_id in live_ids or row.name in live_names
        out.append(edge_devices.edge_out(row, connected=connected))
    return out


@router.post("/api/edges/devices/{edge_id}/decision")
async def decide_edge_device(
    edge_id: str,
    body: dict,
    _admin=Depends(require_admin),
    db: AsyncSession = Depends(get_session),
) -> dict:
    decision = str((body or {}).get("decision") or "")
    try:
        row = await edge_devices.decide_edge(db, edge_id=edge_id, decision=decision)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if row is None:
        raise HTTPException(404, "edge not found")
    # a fresh approval may be the moment integration can happen — the edge is
    # usually already polling/connecting, so try the zero-config wiring now
    if decision == "approved":
        try:
            await _maybe_auto_integrate()
        except Exception as exc:
            log.warning("edge.auto_integrate_failed", edge_id=edge_id, error=str(exc)[:200])
    return edge_devices.edge_out(row)


@router.delete("/api/edges/devices/{edge_id}")
async def delete_edge_device(
    edge_id: str,
    _admin=Depends(require_admin),
    db: AsyncSession = Depends(get_session),
) -> dict:
    removed = await edge_devices.delete_edge(db, edge_id=edge_id)
    if not removed:
        raise HTTPException(404, "edge not found")
    return {"deleted": True, "edgeId": edge_id}
