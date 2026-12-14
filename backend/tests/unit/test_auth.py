"""auth: login flow, role enforcement matrix, session revocation."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient
from sqlmodel import select

from kiara.db.session import create_all, session_scope


async def _mkuser(username: str, password: str, role: str = "user") -> None:
    from kiara.auth import hash_password
    from kiara.db.models import User

    async with session_scope() as db:
        db.add(User(username=username, password_hash=hash_password(password), role=role))
        await db.commit()


@pytest.fixture
async def client():
    await create_all()
    # the test-session sqlite file is shared across tests in this module —
    # user rows are username-unique, so each test starts from a clean
    # auth surface (project rows from other tests are irrelevant here)
    from kiara.db.models import AuthSession, User

    async with session_scope() as db:
        for row in (await db.execute(select(AuthSession))).scalars().all():
            await db.delete(row)
        for row in (await db.execute(select(User))).scalars().all():
            await db.delete(row)
        await db.commit()
    from kiara.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def test_open_mode_when_no_users(client):
    """empty user table = enforcement inactive — first-boot/dev behavior."""
    r = await client.get("/api/projects")
    assert r.status_code == 200
    state = (await client.get("/api/auth/state")).json()
    assert state["users_exist"] is False


async def test_login_flow_and_enforcement(client):
    await _mkuser("admin", "admin-password", "admin")
    # enforcement active now: unauthenticated is rejected
    assert (await client.get("/api/projects")).status_code == 401
    # bad credentials are a uniform 401
    assert (
        await client.post("/api/auth/login", json={"username": "admin", "password": "wrong"})
    ).status_code == 401
    # good login sets the cookie and /me resolves
    r = await client.post("/api/auth/login", json={"username": "admin", "password": "admin-password"})
    assert r.status_code == 200
    assert r.json()["role"] == "admin"
    me = await client.get("/api/auth/me")
    assert me.status_code == 200 and me.json()["username"] == "admin"
    # authenticated work endpoints open up
    assert (await client.get("/api/projects")).status_code == 200
    # logout revokes
    await client.post("/api/auth/logout")
    assert (await client.get("/api/auth/me")).status_code == 401


async def test_role_matrix(client):
    await _mkuser("admin", "admin-password", "admin")
    await _mkuser("worker", "worker-password", "user")
    await client.post("/api/auth/login", json={"username": "worker", "password": "worker-password"})
    # user role: project endpoints yes, settings/system no
    assert (await client.get("/api/projects")).status_code == 200
    assert (await client.get("/api/settings")).status_code == 403
    assert (await client.get("/api/auth/users")).status_code == 403
    # admin: everything
    await client.post("/api/auth/logout")
    await client.post("/api/auth/login", json={"username": "admin", "password": "admin-password"})
    assert (await client.get("/api/settings")).status_code == 200
    assert (await client.get("/api/auth/users")).status_code == 200


async def test_admin_user_management_and_revocation(client):
    await _mkuser("admin", "admin-password", "admin")
    await client.post("/api/auth/login", json={"username": "admin", "password": "admin-password"})
    r = await client.post(
        "/api/auth/users", json={"username": "temp", "password": "temp-password", "role": "user"}
    )
    assert r.status_code == 200
    uid = r.json()["id"]
    # temp logs in, admin disables them — sessions die immediately
    c2 = AsyncClient(transport=ASGITransport(app=client._transport.app), base_url="http://test")
    assert (
        await c2.post("/api/auth/login", json={"username": "temp", "password": "temp-password"})
    ).status_code == 200
    assert (await c2.get("/api/projects")).status_code == 200
    r = await client.patch(f"/api/auth/users/{uid}", json={"disabled": True})
    assert r.status_code == 200
    assert (await c2.get("/api/projects")).status_code == 401
    # admins cannot disable themselves
    me = await client.get("/api/auth/me")
    assert (
        await client.patch(f"/api/auth/users/{me.json()['id']}", json={"disabled": True})
    ).status_code == 422
    await c2.aclose()


async def test_sync_surface_stays_public(client):
    """the glasses are native LAN clients — sync + health must not 401."""
    await _mkuser("admin", "admin-password", "admin")
    assert (await client.get("/api/sync/health")).status_code in (200, 503)
    assert (await client.get("/api/health")).status_code == 200


async def test_mcp_token_provisioning(monkeypatch):
    """users exist + no KIARA_MCP_TOKEN env → lifespan provisioning creates
    a persistent token: stored encrypted, stable across re-provision, and
    the MCP middleware accepts it while rejecting anonymous callers."""
    import os

    monkeypatch.delenv("KIARA_MCP_TOKEN", raising=False)
    await create_all()
    from kiara.auth import ensure_mcp_token, hash_password, provisioned_mcp_token
    from kiara.db.models import AuthSession, User

    # shared session-scoped sqlite — start from a clean auth surface like
    # the client fixture does, including any provisioned mcp token row
    from kiara.db.models import AppSetting

    async with session_scope() as db:
        for row in (await db.execute(select(AuthSession))).scalars().all():
            await db.delete(row)
        for row in (await db.execute(select(User))).scalars().all():
            await db.delete(row)
        for row in (await db.execute(select(AppSetting).where(AppSetting.key == "mcp_token"))).scalars().all():
            await db.delete(row)
        db.add(User(username="admin", password_hash=hash_password("admin-password"), role="admin"))
        await db.commit()
    # first provisioning generates
    async with session_scope() as db:
        token = await ensure_mcp_token(db)
    assert token and len(token) > 20
    # second provisioning is a no-op (stability across restarts)
    async with session_scope() as db:
        assert await ensure_mcp_token(db) is None
        assert await provisioned_mcp_token(db) == token
    # the middleware honors the injected settings token
    from kiara.config import get_settings

    get_settings().mcp_token = token
    try:
        from kiara.mcpserver.http import MCPAuthMiddleware

        async def ok_app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"{}"})

        mw = MCPAuthMiddleware(ok_app, "")
        sent = []

        async def send(m):
            sent.append(m)

        async def receive():
            return {"type": "http.request", "body": b""}

        # anonymous → 401
        await mw({"type": "http", "headers": []}, receive, send)
        assert any(m.get("status") == 401 for m in sent if m["type"] == "http.response.start")
        # with the provisioned token → passes through
        sent.clear()
        await mw(
            {"type": "http", "headers": [(b"authorization", f"Bearer {token}".encode())]},
            receive,
            send,
        )
        assert any(m.get("status") == 200 for m in sent if m["type"] == "http.response.start")
    finally:
        get_settings().mcp_token = ""


async def test_instructions_surface_requires_login(client):
    """the guide-store management surface is web-facing (the glasses pull
    through /sync) — with users present it must enforce login like every
    other web API, and deletion is admin-only."""
    r = await client.get("/api/instructions")
    assert r.status_code == 200  # open mode — no users yet

    r = await client.post(
        "/api/auth/users",
        json={"username": "admin", "password": "admin-password", "role": "admin"},
    )
    assert r.status_code in (200, 201)

    # anonymous callers are now rejected — read included
    assert (await client.get("/api/instructions")).status_code == 401

    # a non-admin may list but not delete
    await client.post(
        "/api/auth/login", json={"username": "admin", "password": "admin-password"}
    )
    await client.post(
        "/api/auth/users", json={"username": "worker", "password": "worker-password", "role": "user"}
    )
    await client.post("/api/auth/logout")
    await client.post(
        "/api/auth/login", json={"username": "worker", "password": "worker-password"}
    )
    assert (await client.get("/api/instructions")).status_code == 200
    assert (await client.delete("/api/instructions/nonexistent-guide")).status_code in (401, 403)

    # admin reaches the delete handler (404 for the unknown guide, not 401/403)
    await client.post("/api/auth/logout")
    await client.post(
        "/api/auth/login", json={"username": "admin", "password": "admin-password"}
    )
    assert (await client.delete("/api/instructions/nonexistent-guide")).status_code == 404


async def test_ui_mode_preference_roundtrip(client):
    """per-user ui_mode (ws-a.1): empty by default, enum-validated,
    follows the user in /auth/me."""
    await _mkuser("admin", "pw", role="admin")
    r = await client.post("/api/auth/login", json={"username": "admin", "password": "pw"})
    assert r.status_code == 200

    me = (await client.get("/api/auth/me")).json()
    assert me["ui_mode"] == ""

    # invalid values are rejected, never silently stored
    r = await client.patch("/api/auth/me/ui-mode", json={"ui_mode": "expert"})
    assert r.status_code == 422

    r = await client.patch("/api/auth/me/ui-mode", json={"ui_mode": "basic"})
    assert r.status_code == 200
    assert r.json()["ui_mode"] == "basic"

    me = (await client.get("/api/auth/me")).json()
    assert me["ui_mode"] == "basic"

    # clearing returns the browser to its own default
    r = await client.patch("/api/auth/me/ui-mode", json={"ui_mode": ""})
    assert r.json()["ui_mode"] == ""

    # logged-out callers get nothing — it is a per-user preference,
    # not a public surface
    await client.post("/api/auth/logout")
    r = await client.patch("/api/auth/me/ui-mode", json={"ui_mode": "basic"})
    assert r.status_code == 401
