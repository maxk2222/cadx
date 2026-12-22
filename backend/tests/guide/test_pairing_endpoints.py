"""F-026 pairing over real HTTP — the exact requests the headset and the
web UI will make, through the full app including the middleware.

The business rules are covered in tests/unit/test_sync_device_pairing.py;
this file proves the wire surface: routes exist, bodies parse, the admin
decision endpoint drives the cache invalidation that opens the gate —
no client-side cache invalidation needed on the real path.
"""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

from kiara import sync_devices
from kiara.db.session import session_scope
from kiara.sync_auth import approved_device_cache


@pytest.fixture(scope="module", autouse=True)
def _db():
    import asyncio

    from kiara.db.session import create_all

    asyncio.run(create_all())
    yield


@pytest.fixture(autouse=True)
def _clean():
    import asyncio

    async def wipe():
        approved_device_cache.invalidate()
        async with session_scope() as db:
            for row in await sync_devices.list_devices(db):
                await db.delete(row)
            await db.commit()

    asyncio.run(wipe())
    yield
    asyncio.run(wipe())


def _client():
    from kiara.main import app

    # no `with` — the app's MCP session manager is not re-enterable (see the
    # pipeline-store tests); none of these routes touch lifespan state
    return TestClient(app)


def test_pairing_flow_over_http():
    client = _client()
    device_id = str(uuid.uuid4())
    token = "ab" * 32

    # 1. register — open endpoint even though /api/sync is otherwise gated-shaped
    r = client.post(
        "/api/sync/pair",
        json={"deviceId": device_id, "name": "ML2-Labor", "token": token},
    )
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "pending"

    # 2. status poll — self-authed; wrong token is indistinguishable from unknown
    r = client.get(f"/api/sync/pair/{device_id}/status")
    assert r.status_code == 404, "no token at all must not reveal anything"
    r = client.get(
        f"/api/sync/pair/{device_id}/status", headers={"Authorization": "Bearer wrong-wrong-wrong"}
    )
    assert r.status_code == 404
    r = client.get(
        f"/api/sync/pair/{device_id}/status", headers={"Authorization": f"Bearer {token}"}
    )
    assert r.status_code == 200 and r.json()["status"] == "pending"

    # 3. THE ENROLLMENT INVARIANT over the wire: the pending row arms NOTHING —
    #    the surface stays exactly as open as before the registration, for the
    #    device itself and for tokenless others alike. Only an admin decision
    #    ever changes access; junk registrations are inert noise. (401 would be
    #    the gate; anything else means the request passed it — 422 here is the
    #    validation layer, which sits behind the gate and proves passage.)
    r = client.post(
        "/api/sync/guides_from_db", json={}, headers={"Authorization": f"Bearer {token}"}
    )
    assert r.status_code != 401, f"pending rows must not arm the surface: {r.status_code}"
    r = client.post("/api/sync/guides_from_db", json={})
    assert r.status_code != 401, (
        f"tokenless traffic is undisturbed while nothing is approved: {r.status_code}"
    )

    # 4. admin sees the device and approves — open-mode auth (empty user table)
    r = client.get("/api/system/sync-devices")
    assert r.status_code == 200, r.text
    rows = [row for row in r.json() if row["deviceId"] == device_id]
    assert rows and rows[0]["status"] == "pending"
    assert "tokenHash" not in rows[0] and "token_hash" not in rows[0], (
        "hashes never leave the server"
    )

    r = client.post(f"/api/system/sync-devices/{device_id}/decision", json={"decision": "approved"})
    assert r.status_code == 200 and r.json()["status"] == "approved"

    # 5. the approval is the moment the gate arms — for everyone else. The device
    #    token itself passes — note: NO manual cache invalidation here, because
    #    the admin endpoint invalidates it itself; that is the whole point
    r = client.post(
        "/api/sync/guides_from_db", json={}, headers={"Authorization": f"Bearer {token}"}
    )
    assert r.status_code != 401, f"approved must pass: {r.status_code}"
    r = client.post("/api/sync/guides_from_db", json={})
    assert r.status_code == 401, (
        f"tokenless is locked out from the first approval on: {r.status_code}"
    )

    # 6. revocation over the same surface
    r = client.delete(f"/api/system/sync-devices/{device_id}")
    assert r.status_code == 200
    r = client.post(
        "/api/sync/guides_from_db", json={}, headers={"Authorization": f"Bearer {token}"}
    )
    # with the row gone the surface is the open LAN again — the documented reset —
    # so 401 is wrong here too, but for the opposite reason
    assert r.status_code != 401


def test_pair_rejects_malformed_input():
    client = _client()
    r = client.post("/api/sync/pair", json={"deviceId": "nope", "name": "x", "token": "ab" * 32})
    assert r.status_code == 422
    r = client.post(
        "/api/sync/pair", json={"deviceId": str(uuid.uuid4()), "name": "x", "token": "short"}
    )
    assert r.status_code == 422


def test_decision_rejects_unknown_decision_and_device():
    client = _client()
    r = client.post(
        "/api/system/sync-devices/does-not-exist/decision", json={"decision": "approved"}
    )
    assert r.status_code in (404, 422), r.status_code
    device_id = str(uuid.uuid4())
    client.post("/api/sync/pair", json={"deviceId": device_id, "name": "x", "token": "cd" * 32})
    r = client.post(f"/api/system/sync-devices/{device_id}/decision", json={"decision": "maybe"})
    assert r.status_code == 422
