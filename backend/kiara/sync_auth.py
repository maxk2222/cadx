"""optional bearer gate for the AR sync surface — see Settings.sync_token.

Enforced only when KIARA_SYNC_TOKEN is configured: empty means the
documented LAN trust model (open), matching how the mesh-server treats a
missing MESH_API_KEY on loopback. Pure ASGI middleware so it covers every
mounted sync prefix uniformly (/sync, /api/sync, sync_assets routes) —
a router dependency would have to be repeated at each include site and
could drift apart."""

from __future__ import annotations

import json

from starlette.types import ASGIApp, Receive, Scope, Send

from kiara.config import get_settings

# probe + update-check endpoints stay open so headsets can still discover
# the server and refuse cleanly — they carry no store content
_EXEMPT_PREFIXES = ("/sync/health", "/api/sync/health", "/api/app/")


def _is_sync_path(path: str) -> bool:
    return path.startswith(("/sync", "/api/sync")) or path.startswith("/api/app/")


async def _reject(send: Send) -> None:
    body = json.dumps({"detail": "sync token required"}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 401,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class SyncAuthMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self._app(scope, receive, send)
            return
        token = (get_settings().sync_token or "").strip()
        if not token:
            await self._app(scope, receive, send)
            return
        path = str(scope.get("path") or "")
        if not _is_sync_path(path) or any(path.startswith(p) for p in _EXEMPT_PREFIXES):
            await self._app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        auth = headers.get(b"authorization", b"").decode("latin-1").strip()
        if auth != f"Bearer {token}":
            await _reject(send)
            return
        await self._app(scope, receive, send)
