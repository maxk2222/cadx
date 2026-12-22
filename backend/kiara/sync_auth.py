"""optional bearer gate for the AR sync surface — see Settings.sync_token.

Two credential kinds pass, either alone sufficient:

- the shared KIARA_SYNC_TOKEN (operator-set, the bootstrap/emergency credential);
- any APPROVED device token from the pairing flow (`kiara/sync_devices.py`).

Enforcement is active when at least one of the two exists: a configured shared
token, or at least one APPROVED device row. Neither means the documented LAN
trust model (open), matching how the mesh-server treats a missing MESH_API_KEY
on loopback. The arming rule carries the central invariant of the design:

    ONLY AN ADMIN DECISION EVER CHANGES WHO HAS ACCESS.

Registrations are unauthenticated writes by construction (pairing is how the
credential is earned) and must therefore be inert: arming on row existence
would let any LAN peer slam the surface shut for the whole fleet by junk-
registering one device — denial of service at zero cost — and the first
proactive headset enrollment would hard-lock every not-yet-upgraded headset
mid-rollout. Arming on approvals instead means a pending pile, however large,
changes nothing until a human reviews it. Deleting every approved row is the
deliberate full reset back to open.

The accepted tradeoff, honestly: a token-change re-registration re-pends a
device (kiara/sync_devices.py — anti-hijack), so an attacker who learns EVERY
approved device id could in principle re-pend them all and reopen the surface.
That attacker profile is hollow inside the LAN trust model — anyone positioned
to sniff device ids reads plaintext bearer tokens off the same wire and needs
no reopen at all — and ids are unguessable uuids otherwise. Defense in depth
stays (re-pend), but it is not worth a fleet-locking arming rule.

Pure ASGI middleware so it covers every mounted sync prefix uniformly
(/sync, /api/sync, sync_assets routes) — a router dependency would have to be
repeated at each include site and could drift apart.

Device-token lookup cost: the approved-hash set is cached in-process (TTL,
plus explicit invalidation on every admin decision), so steady-state requests
never touch the database here. A cache that cannot load (database down) keeps
its last good snapshot — and reads as EMPTY before the first successful load,
because the pairing feature is additive and a database outage must not harden
into a stricter lockout than the pre-pairing surface ever had.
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
    """Process-local snapshot of approved device token hashes — its non-emptiness
    IS the enforcement arming signal (see the module docstring's invariant)."""

    def __init__(self) -> None:
        self._hashes: set[str] | None = None
        self._loaded_at = 0.0

    async def get(self) -> set[str]:
        now = time.monotonic()
        if self._hashes is not None and now - self._loaded_at < _CACHE_TTL_S:
            return self._hashes
        try:
            from kiara.db.session import session_scope
            from kiara.sync_devices import approved_token_hashes

            async with session_scope() as db:
                self._hashes = await approved_token_hashes(db)
        except Exception as exc:  # see the module docstring — additive must not harden
            log.warning("sync_auth.device_cache_load_failed", error=str(exc))
            if self._hashes is None:
                self._hashes = set()
        self._loaded_at = now
        return self._hashes

    def invalidate(self) -> None:
        self._hashes = None


approved_device_cache = _ApprovedDeviceCache()


def _bearer_token(headers: dict[bytes, bytes]) -> str:
    auth = headers.get(b"authorization", b"").decode("latin-1").strip()
    return auth[len("Bearer ") :].strip() if auth.startswith("Bearer ") else ""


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

        device_hashes = await approved_device_cache.get()
        if not shared_token and not device_hashes:
            # open LAN trust model — nothing configured, no device approved yet.
            # Two deliberate properties here: pending rows play no part (only an
            # admin decision ever changes who has access — module docstring), and
            # even a garbage bearer token passes, because open must mean exactly
            # what it meant before pairing existed (legacy headsets carry stale
            # typed tokens whose validity the open surface never checked).
            await self._app(scope, receive, send)
            return
        if presented:
            from kiara.sync_devices import hash_device_token

            if hash_device_token(presented) in device_hashes:
                await self._app(scope, receive, send)
                return
        await _reject(send)
