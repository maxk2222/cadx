"""the optional KIARA_SYNC_TOKEN gate over the AR sync surface — empty
keeps the documented open LAN trust model; set means bearer-or-401 on
every sync path with only the probe/update endpoints exempt."""

from kiara.config import get_settings
from kiara.sync_auth import SyncAuthMiddleware


def _make_mw():
    async def ok_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    return SyncAuthMiddleware(ok_app)


async def _call(mw, path: str, auth: str = "") -> int:
    sent = []

    async def send(m):
        sent.append(m)

    async def receive():
        return {"type": "http.request", "body": b""}

    headers = [(b"authorization", auth.encode())] if auth else []
    await mw({"type": "http", "path": path, "headers": headers}, receive, send)
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


async def test_open_when_unset():
    settings = get_settings()
    original = settings.sync_token
    settings.sync_token = ""
    try:
        mw = _make_mw()
        assert await _call(mw, "/api/sync/guide") == 200
        assert await _call(mw, "/sync/guide") == 200
    finally:
        settings.sync_token = original


async def test_enforced_when_set():
    settings = get_settings()
    original = settings.sync_token
    settings.sync_token = "test-sync-token"
    try:
        mw = _make_mw()
        # mutation + read paths both gated, both prefixes
        assert await _call(mw, "/api/sync/guide") == 401
        assert await _call(mw, "/sync/guide") == 401
        assert await _call(mw, "/api/sync/assets/g1") == 401
        # wrong token rejected, right token passes
        assert await _call(mw, "/api/sync/guide", "Bearer wrong") == 401
        assert await _call(mw, "/api/sync/guide", "Bearer test-sync-token") == 200
        # probe + app-update surface exempt for discovery
        assert await _call(mw, "/sync/health") == 200
        assert await _call(mw, "/api/sync/health") == 200
        assert await _call(mw, "/api/app/latest") == 200
        # non-sync paths untouched by the gate
        assert await _call(mw, "/api/projects") == 200
    finally:
        settings.sync_token = original
