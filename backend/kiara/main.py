"""FastAPI application entry point."""

from __future__ import annotations

import contextlib
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from kiara.api.routers import (
    app_updates,
    assets,
    catalog,
    chat,
    editor,
    files,
    guide,
    guides,
    health,
    images,
    jobs,
    library,
    mesh,
    parts,
    projects,
    settings,
    sse,
    stats,
    sync,
    sync_assets,
    system,
    versions,
)
from kiara.api.routers import auth as auth_router
from kiara.api.routers.edge_link import router as edge_link_router
from kiara.auth import require_admin, require_user
from kiara.config import get_settings
from kiara.logging import configure_logging, get_logger
from kiara.mcpserver.http import MCPDispatchMiddleware, mcp_asgi_app
from kiara.sync_auth import SyncAuthMiddleware

log = get_logger(__name__)

FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"


async def _bootstrap_runtime_config() -> None:
    """Seed the DB runtime row once (MESH_BASE_URL/MESH_MODEL env seed)."""
    from kiara.db.session import session_scope
    from kiara.runtime_config import ensure_runtime_seeded

    try:
        async with session_scope() as db:
            if await ensure_runtime_seeded(db):
                log.info("runtime_config.seeded")
            await db.commit()
    except Exception as e:  # never block startup on config bootstrap
        log.warning("runtime_config.bootstrap_failed", error=str(e)[:300])


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    s = get_settings()
    s.data_path.mkdir(parents=True, exist_ok=True)
    log.info("kiara.start", data_dir=s.data_dir)
    await _bootstrap_runtime_config()
    # first-start admin bootstrap: only when the user table is empty —
    # KIARA_ADMIN_PASSWORD wins, otherwise the documented appliance default
    # (README quickstart) with a loud change-me warning. Login enforcement
    # activates as soon as any user exists.
    with contextlib.suppress(Exception):
        import os

        from kiara.auth import ensure_bootstrap_admin
        from kiara.db.session import session_scope

        # explicit off-switch: test harnesses and scratch evals must not
        # silently gain an admin account mid-run (default password would
        # flip enforcement on and 401 everything)
        bootstrap_on = os.environ.get("KIARA_AUTH_BOOTSTRAP", "on").lower() not in (
            "off",
            "0",
            "false",
        )
        admin_pw = (
            os.environ.get("KIARA_ADMIN_PASSWORD", "") or "kiara-admin" if bootstrap_on else ""
        )
        async with session_scope() as db:
            created = await ensure_bootstrap_admin(db, admin_pw)
        if created is not None:
            using_default = not os.environ.get("KIARA_ADMIN_PASSWORD")
            log.warning(
                "auth.bootstrap_admin_created",
                username="admin",
                default_password=using_default,
                note="change the password immediately"
                if using_default
                else "password taken from KIARA_ADMIN_PASSWORD",
            )
        # mcp token harmonization: with login enforced, the MCP endpoint must
        # not stay default-open. env token wins; otherwise reuse the stored
        # provisioned one or generate+persist it — then inject into the
        # process-cached settings (the middleware resolves per request).
        async with session_scope() as db:
            from kiara.auth import ensure_mcp_token, provisioned_mcp_token

            fresh = await ensure_mcp_token(db)
            if fresh is not None:
                log.warning(
                    "mcp.token_generated",
                    note="KIARA_MCP_TOKEN unset — generated token persisted; "
                    "visible to admins in settings for client configuration",
                )
            token = fresh or await provisioned_mcp_token(db)
        if token:
            s.mcp_token = token
    # Guide-sync recovery sweeps (web-suite parity): drop stale upload attempts
    # left by a crash mid-upload and clear orphaned store staging dirs. Both are
    # bounded, idempotent and run off the event loop.
    from fastapi.concurrency import run_in_threadpool

    from kiara.guides import attempts
    from kiara.guides.asset_store import sweep_asset_store

    await run_in_threadpool(attempts.expire_attempts)
    await run_in_threadpool(sweep_asset_store)
    # the MCP session manager's task group lives for the app's lifetime —
    # /mcp requests fail until it is running
    from kiara.mcpserver.http import mcp_lifespan

    async with mcp_lifespan(app):
        yield
    from kiara.api.deps import close_pool

    await close_pool()


app = FastAPI(title="KIARA", version="0.1.0", lifespan=lifespan)


# ---------- global error envelope ----------
# Unhandled exceptions must never leak internals (LLM keys, tracebacks with
# file paths/env) to clients — log the full context server-side with a
# correlation id, return a stable JSON body.
@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
    import secrets

    from fastapi.responses import JSONResponse

    err_id = secrets.token_hex(6)
    # NOTE: never log exc.args blobs blindly — LLM payloads can carry keys.
    # type + bounded str(exc) only; secrets never leave this process.
    log.error(
        "api.unhandled",
        err_id=err_id,
        method=request.method,
        path=request.url.path,
        error=str(exc)[:500],
        exc_type=type(exc).__name__,
        exc_info=exc,
    )
    return JSONResponse(
        {"detail": f"internal error — reference {err_id}", "error_id": err_id},
        status_code=500,
    )


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# authz matrix (multi-user v1 — data is shared, roles gate actions):
# user-facing work routers need any login; settings/system carry machine
# configuration + secrets-adjacent state and are admin-only. The AR sync
# surface (sync/sync_assets/app_updates/instructions) and health stay
# public: the glasses are native LAN clients without a browser session.
for r in (
    projects.router,
    assets.router,
    versions.router,
    jobs.router,
    parts.router,
    files.router,
    catalog.router,
    editor.router,
    library.router,
    mesh.router,
    images.router,
    sse.router,
    stats.router,
    chat.router,
    guide.router,
):
    app.include_router(r, prefix="/api", dependencies=[Depends(require_user)])
for r in (settings.router, system.router):
    app.include_router(r, prefix="/api", dependencies=[Depends(require_admin)])
app.include_router(health.router, prefix="/api")


# Headset-sync surface (KIARA Web Suite parity): bare route paths mounted at
# both /sync and /api/sync; sync_assets/app_updates carry their own full
# paths; instructions CRUD is dual-mounted like the suite.
app.include_router(sync.router, prefix="/sync")
app.include_router(sync.router, prefix="/api/sync")
app.include_router(sync_assets.router)
app.include_router(app_updates.router)
# /instructions is the web-facing management surface over the same guide
# store — the glasses never call it (their pull path is /sync with its own
# visibility gate), so it belongs behind login like every other web
# surface. Delete stays admin-only at the endpoint level.
app.include_router(guides.router, prefix="/instructions", dependencies=[Depends(require_user)])
app.include_router(guides.router, prefix="/api/instructions", dependencies=[Depends(require_user)])
# suite parity: the settings surface is dual-mounted bare + /api
# (the router carries its own /settings prefix — mount it unprefixed here)
app.include_router(settings.router, dependencies=[Depends(require_admin)])

# auth endpoints are public by definition (login must be reachable logged-out)
app.include_router(auth_router.router, prefix="/api")
# edge reverse-connect: per-endpoint auth (link token / bearer / admin) —
# the websocket transport cannot ride browser session enforcement, and
# the reverse view follows mesh-server bearer semantics instead
app.include_router(edge_link_router)


# MCP server (Streamable HTTP) — ASGI dispatch instead of Mount (a Mount
# 307-redirects bare /mcp; MCP clients need POST /mcp to answer directly).
# Added after CORS so it wraps outermost and never falls through to the
# SPA StaticFiles mount.
app.add_middleware(MCPDispatchMiddleware, prefix="/mcp", subapp=mcp_asgi_app())
# optional bearer gate over the whole AR sync surface — active only when
# KIARA_SYNC_TOKEN is set (empty = the documented open LAN trust model)
app.add_middleware(SyncAuthMiddleware)


# Serve the built frontend (SPA fallback) when frontend/dist exists.
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
