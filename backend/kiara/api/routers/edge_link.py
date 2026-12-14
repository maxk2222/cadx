"""reverse-connect edge links — the WS-D3 server half.

A GPU workstation running kiara-edge connects OUTBOUND to this websocket
(`wss://backend/api/sidecar/link`) instead of the backend reaching in —
no open port, no API key, no firewall rule on the workstation. The edge
authenticates once with the deployment's link token (KIARA_EDGE_TOKEN);
after that the backend drives the edge's OpenAI-compatible surface
through the tunnel.

Design decisions:
- URL-shaped integration: the reverse view `/api/edge/v1/...` is a
  perfectly ordinary OpenAI-compatible base url, so the existing LLM
  client machinery (caps probing, admission learning, usage calibration)
  works unchanged — llm_base_url just points at the loopback api.
- JSON-only framing: control + base64 bodies in text frames. Image
  generation already transports b64_json payloads, so nothing in the
  contract needs a binary channel; uniformity beats marginal efficiency.
- The registry is in-memory: edges are live connections, not database
  state. A restart re-announces what is actually there.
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
from starlette.websockets import WebSocketState

from kiara.auth import require_admin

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
            }
            for e in self._edges.values()
        ]


registry = EdgeRegistry()


def _link_token() -> str:
    import os

    return (os.environ.get("KIARA_EDGE_TOKEN") or "").strip()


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


@router.websocket("/api/sidecar/link")
async def sidecar_link(ws: WebSocket) -> None:
    """the tunnel endpoint. Auth model: the link token is a deployment
    secret handed to whoever operates the workstation — like the mesh api
    key, but transport-inverted. When KIARA_EDGE_TOKEN is unset the
    feature is closed entirely (opt-in surface, not default-open)."""
    token = _link_token()
    if not token:
        await ws.close(code=4003, reason="edge links disabled — KIARA_EDGE_TOKEN unset")
        return
    offered = ws.query_params.get("token") or ""
    import hmac

    if not hmac.compare_digest(offered, token):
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
    )
    registry.register(edge)
    log.info("edge.connected", name=name, caps=edge.caps)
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
    the deployment has a token (and without KIARA_EDGE_TOKEN the feature
    is closed wholesale — edges cannot even link). The workers already
    send the configured key as bearer, so no client change is needed."""
    token = _link_token()
    if not token:
        raise HTTPException(404, "edge links disabled — KIARA_EDGE_TOKEN unset")
    import hmac

    auth = (request.headers.get("authorization") or "").removeprefix("Bearer ").strip()
    if not hmac.compare_digest(auth, token):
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
    rid, q = await edge.request(request.method, f"/v1/{path}", body, headers)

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


@router.get("/api/edges")
async def list_edges(_admin=Depends(require_admin)) -> list[dict]:
    """connected edges for the settings UI — names, capabilities, machine
    telemetry as announced in the hello/heartbeat. admin-only: the
    topology itself is infrastructure metadata."""
    return registry.list()
