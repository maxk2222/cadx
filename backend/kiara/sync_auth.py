"""optional bearer gate for the AR sync surface — see Settings.sync_token.

Two credential kinds pass, either alone sufficient:

- the shared KIARA_SYNC_TOKEN (operator-set, the bootstrap/emergency credential);
- any APPROVED device token from the pairing flow (`kiara/sync_devices.py`).

Enforcement is active when at least one of the two exists: a configured shared
token, or ANY device row — whatever its status. Neither means the documented
LAN trust model (open), matching how the mesh-server treats a missing
MESH_API_KEY on loopback. The "any row" rule is the security-critical part:
arming on approved-only would let anyone who learns a device id force the
surface back OPEN by re-registering that device with a different token (the
token change returns it to pending, no approved rows remain, gate drops).
Arming on rows instead of approvals closes that hole at one cheap price —
a pending registration already locks out unpaired devices, which is the
correct enrollment semantic anyway (pairing IS the ceremony). Deleting every
device row is the deliberate full reset back to open.

Pure ASGI middleware so it covers every mounted sync prefix uniformly
(/sync, /api/sync, sync_assets routes) — a router dependency would have to be
repeated at each include site and could drift apart.

Device-token lookup cost: the approved-hash set is cached in-process (TTL,
plus explicit invalidation on every admin decision), so steady-state requests
never touch the database here. A cache that cannot load (database down) reads
as EMPTY — the pairing feature is additive and a database outage must not
harden into a stricter lockout than the pre-pairing surface ever had.
"""

from __future__ import annotations

import json
import time

import structlog
from starlette.types import ASGIApp, Receive, Scope, Send

from kiara.config import get_settings

log = structlog.get_logger()

# probe + update-check endpoints stay open so headsets can still discover
# the server and refuse cleanly — they carry no store content. The pairing
# paths are open by construction (chicken-and-egg: pairing is HOW a device
# earns its credential) and self-protecting — registration creates nothing
# but an admin-reviewable pending row, and status answers are self-authed.
_EXEMPT_PREFIXES = ("/sync/health", "/api/sync/health", "/api/app/")
_EXEMPT_PAIRING = ("/sync/pair", "/api/sync/pair")

_CACHE_TTL_S = 5.0


def _is_sync_path(path: str) -> bool:
    return path.startswith(("/sync", "/api/sync")) or path.startswith("/api/app/")


def _is_exempt(path: str) -> bool:
    if any(path.startswith(p) for p in _EXEMPT_PREFIXES):
        return True
    # boundary-aware: /sync/pair and what hangs below it, never /sync/pairing-foo
    return any(path == p or path.startswith(p + "/") for p in _EXEMPT_PAIRING)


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


class _ApprovedDeviceCache:
    """Process-local snapshot of approved device token hashes."""

    def __init__(self) -> None:
        self._hashes: set[str] | None = None
        self._row_count = 0
        self._loaded_at = 0.0

    async def get(self) -> tuple[set[str], int]:
        """(approved token hashes, device row count) — the count arms enforcement."""
        now = time.monotonic()
        if self._hashes is not None and now - self._loaded_at < _CACHE_TTL_S:
            return self._hashes, self._row_count
        try:
            from kiara.db.session import session_scope
            from kiara.sync_devices import approved_token_hashes, device_row_count

            async with session_scope() as db:
                self._hashes = await approved_token_hashes(db)
                self._row_count = await device_row_count(db)
        except Exception as exc:  # see the module docstring — additive must not harden
            log.warning("sync_auth.device_cache_load_failed", error=str(exc))
            if self._hashes is None:
                self._hashes = set()
                self._row_count = 0
        self._loaded_at = now
        return self._hashes, self._row_count

    def invalidate(self) -> None:
        self._hashes = None
        self._row_count = 0


approved_device_cache = _ApprovedDeviceCache()


def _bearer_token(headers: dict[bytes, bytes]) -> str:
    auth = headers.get(b"authorization", b"").decode("latin-1").strip()
    return auth[len("Bearer "):].strip() if auth.startswith("Bearer ") else ""


class SyncAuthMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self._app(scope, receive, send)
            return
        path = str(scope.get("path") or "")
        if not _is_sync_path(path) or _is_exempt(path):
            await self._app(scope, receive, send)
            return

        shared_token = (get_settings().sync_token or "").strip()
        headers = dict(scope.get("headers") or [])
        presented = _bearer_token(headers)

        if shared_token and presented == shared_token:
            await self._app(scope, receive, send)
            return

        device_hashes, device_rows = await approved_device_cache.get()
        if not shared_token and device_rows == 0:
            # open LAN trust model — nothing configured, pairing never used
            await self._app(scope, receive, send)
            return
        if presented:
            from kiara.sync_devices import hash_device_token

            if hash_device_token(presented) in device_hashes:
                await self._app(scope, receive, send)
                return
        await _reject(send)
