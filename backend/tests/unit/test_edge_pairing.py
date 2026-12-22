"""Edge auto-connect pairing — the trust rules end to end.

Mirrors test_sync_device_pairing.py deliberately: same threat model, same
rules, transplanted onto kiara-edge workstations:
- registration creates a pending edge; status is self-authed (wrong token
  reads exactly like a nonexistent edge — nothing enumerable);
- approval turns the edge token into a LINK credential — the websocket
  accepts it and binds the edge identity cryptographically;
- rejection/revocation withdraws link access; a token CHANGE on a known
  edge always returns it to pending (the one non-negotiable rule);
- edge tokens never pass the reverse view — they belong to edges, not clients;
- the deployment token keeps working as the unbound bootstrap path;
- auto-integration wires untouched-factory config and never stomps operator
  configuration.
"""

from __future__ import annotations

import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import kiara.api.routers.edge_link as el
from kiara import edge_devices
from kiara.db.session import create_all, session_scope


@pytest.fixture(scope="module", autouse=True)
def _db():
    import asyncio

    asyncio.run(create_all())
    yield


@pytest.fixture(autouse=True)
async def _clean():
    """Every test starts with an empty edge table, no provisioned token and
    no leftover connections."""
    el._reset_token_cache()
    async with session_scope() as db:
        for row in await edge_devices.list_edges(db):
            await db.delete(row)
        from sqlmodel import select as _select

        from kiara.db.models import AppSetting

        for key in ("edge_link_token", "runtime"):
            row = (
                await db.execute(_select(AppSetting).where(AppSetting.key == key))
            ).scalar_one_or_none()
            if row is not None:
                await db.delete(row)
        await db.commit()
    yield
    el._reset_token_cache()
    el.registry._edges.clear()


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.delenv("KIARA_EDGE_TOKEN", raising=False)
    app = FastAPI()

    async def _admin():
        return {"role": "admin"}

    app.include_router(el.router)
    from kiara.auth import require_admin

    app.dependency_overrides[require_admin] = _admin
    return TestClient(app)


def _register(client: TestClient, edge_id: str, token: str, name: str = "rig"):
    return client.post(
        "/api/edges/register",
        json={"edgeId": edge_id, "name": name, "token": token, "machine": {"device": "cuda"}},
    )


async def _approve(edge_id: str):
    async with session_scope() as db:
        await edge_devices.decide_edge(db, edge_id=edge_id, decision="approved")


# ── registration + status trust rules ─────────────────────────────────────────


def test_register_creates_pending(client):
    eid = str(uuid.uuid4())
    r = _register(client, eid, "tok" * 8)
    assert r.status_code == 200
    assert r.json()["status"] == "pending"


def test_register_invalid_inputs_rejected(client):
    r = client.post("/api/edges/register", json={"edgeId": "not-a-uuid", "token": "tok" * 8})
    assert r.status_code == 422
    r = client.post("/api/edges/register", json={"edgeId": str(uuid.uuid4()), "token": "short"})
    assert r.status_code == 422


def test_status_self_authed_wrong_token_invisible(client):
    eid = str(uuid.uuid4())
    _register(client, eid, "tok" * 8)
    r = client.get(f"/api/edges/pair/{eid}/status", headers={"authorization": "Bearer wrong"})
    assert r.status_code == 404
    r = client.get(f"/api/edges/pair/{eid}/status")
    assert r.status_code == 404
    r = client.get(
        f"/api/edges/pair/{eid}/status", headers={"authorization": f"Bearer {'tok' * 8}"}
    )
    assert r.status_code == 200
    assert r.json()["status"] == "pending"


def test_token_change_repends(client):
    eid = str(uuid.uuid4())
    _register(client, eid, "tok" * 8)
    import asyncio

    asyncio.run(_approve(eid))
    # same token re-registration keeps approval; changed token re-pends
    r = _register(client, eid, "tok" * 8)
    assert r.json()["status"] == "approved"
    r = _register(client, eid, "rotated" * 4)
    assert r.json()["status"] == "pending"


# ── link auth: the approval is what opens the tunnel ──────────────────────────


def test_link_closed_with_no_credentials(client):
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/api/sidecar/link?token=x"):
        pass


def test_unapproved_edge_token_rejected(client):
    eid = str(uuid.uuid4())
    _register(client, eid, "tok" * 8)
    from starlette.websockets import WebSocketDisconnect

    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(f"/api/sidecar/link?token={'tok' * 8}"),
    ):
        pass


def test_approved_edge_token_connects_and_binds(client):
    eid = str(uuid.uuid4())
    token = "tok" * 8
    _register(client, eid, token)
    import asyncio

    asyncio.run(_approve(eid))
    with client.websocket_connect(f"/api/sidecar/link?token={token}") as ws:
        ws.send_json(
            {"type": "hello", "name": "rig", "caps": {"llm": True}, "machine": {"device": "cuda"}}
        )
        # the connection lives — the bound edge_id is on the registry entry
        import time

        time.sleep(0.1)
        live = el.registry.live()
        assert len(live) == 1
        assert live[0].edge_id == eid
        assert live[0].name == "rig"


def test_revoked_edge_token_rejected_again(client):
    eid = str(uuid.uuid4())
    token = "tok" * 8
    _register(client, eid, token)
    import asyncio

    asyncio.run(_approve(eid))

    async def _reject():
        async with session_scope() as db:
            await edge_devices.decide_edge(db, edge_id=eid, decision="rejected")

    asyncio.run(_reject())
    from starlette.websockets import WebSocketDisconnect

    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(f"/api/sidecar/link?token={token}"),
    ):
        pass


def test_deployment_token_bootstrap_unbound(client, monkeypatch):
    monkeypatch.setenv("KIARA_EDGE_TOKEN", "deployment-secret")
    el._reset_token_cache()
    with client.websocket_connect("/api/sidecar/link?token=deployment-secret") as ws:
        ws.send_json({"type": "hello", "name": "bootstrap"})
        import time

        time.sleep(0.1)
        live = el.registry.live()
        assert live[0].edge_id == ""  # bootstrap path stays unbound


# ── reverse view: edge tokens never pass ──────────────────────────────────────


def test_reverse_view_rejects_edge_token(client):
    eid = str(uuid.uuid4())
    token = "tok" * 8
    _register(client, eid, token)
    import asyncio

    asyncio.run(_approve(eid))
    r = client.get("/api/edge/v1/models", headers={"authorization": f"Bearer {token}"})
    assert r.status_code == 401


# ── admin surface ─────────────────────────────────────────────────────────────


def test_admin_list_and_decision(client):
    eid = str(uuid.uuid4())
    _register(client, eid, "tok" * 8, name="werkstatt")
    rows = client.get("/api/edges/devices").json()
    assert len(rows) == 1
    assert rows[0]["edgeId"] == eid
    assert rows[0]["status"] == "pending"
    assert rows[0]["machine"]["device"] == "cuda"
    assert rows[0]["connected"] is False
    r = client.post(f"/api/edges/devices/{eid}/decision", json={"decision": "approved"})
    assert r.status_code == 200
    assert r.json()["status"] == "approved"
    r = client.post(f"/api/edges/devices/{eid}/decision", json={"decision": "bogus"})
    assert r.status_code == 422
    r = client.delete(f"/api/edges/devices/{eid}")
    assert r.status_code == 200
    assert client.get("/api/edges/devices").json() == []


def test_token_hash_never_leaves_server(client):
    eid = str(uuid.uuid4())
    _register(client, eid, "tok" * 8)
    rows = client.get("/api/edges/devices").json()
    assert "token" not in str(rows).lower() or "token_hash" not in rows[0]


# ── auto-integration ──────────────────────────────────────────────────────────


def test_auto_integrate_wires_factory_config(client):
    """first approved edge decision with untouched-factory runtime config:
    mesh_base_url points at the tunnel, model_provider flips to client."""
    import asyncio

    eid = str(uuid.uuid4())
    _register(client, eid, "tok" * 8)

    async def _go():
        async with session_scope() as db:
            await edge_devices.decide_edge(db, edge_id=eid, decision="approved")
            await el._maybe_auto_integrate()
            from kiara.runtime_config import load_runtime_settings

            return await load_runtime_settings(db)

    settings = asyncio.run(_go())
    assert settings.mesh_base_url.endswith("/api/edge")
    assert settings.mesh_api_key.get_secret_value()  # provisioned token wired
    assert settings.model_provider == "client"


def test_auto_integrate_never_stomps_operator_config(client):
    import asyncio

    eid = str(uuid.uuid4())
    _register(client, eid, "tok" * 8)

    async def _go():
        from pydantic import SecretStr

        from kiara.runtime_config import RuntimeSettings, save_runtime_settings

        async with session_scope() as db:
            # operator already configured their own mesh server
            existing = RuntimeSettings(
                mesh_base_url="http://gpu-host:8765", mesh_api_key=SecretStr("mine")
            )
            await save_runtime_settings(db, existing)
            await edge_devices.decide_edge(db, edge_id=eid, decision="approved")
            await el._maybe_auto_integrate()
            from kiara.runtime_config import load_runtime_settings

            return await load_runtime_settings(db)

    settings = asyncio.run(_go())
    assert settings.mesh_base_url == "http://gpu-host:8765"
    assert settings.mesh_api_key.get_secret_value() == "mine"
    # llm was ALSO already-configured-looking? no — but mesh was, and the
    # llm flip depends on mesh pointing at the tunnel, which it does not
    assert settings.model_provider == "external"


# ── admin management proxy (/api/edges/{name}/admin/* → edge /internal/*) ─────


def test_admin_proxy_no_edge_is_503(client):
    r = client.get("/api/edges/admin/status")
    assert r.status_code == 503


def test_admin_proxy_unknown_name_is_404(client):
    eid = str(uuid.uuid4())
    token = "tok" * 8
    _register(client, eid, token)
    import asyncio

    asyncio.run(_approve(eid))
    with client.websocket_connect(f"/api/sidecar/link?token={token}") as ws:
        ws.send_json({"type": "hello", "name": "rig", "caps": {}, "machine": {}})
        import time

        time.sleep(0.1)
        r = client.get("/api/edges/no-such-edge/admin/status")
        assert r.status_code == 404
        ws.close()


def test_admin_proxy_forwards_internal_path(client):
    """the roundtrip contract: admin http -> tunnel -> edge answers. a fake
    EdgeConnection sits in the registry and echoes the recorded tunnel call —
    asserts the path is rewritten to /internal/* (the edge grants
    tunnel-originated internal traffic its child credential, so the path
    shape IS the security boundary) and body/status flow back verbatim."""

    calls: list[tuple] = []

    class FakeEdge(el.EdgeConnection):
        def __init__(self):
            super().__init__(ws=None, name="rig")

        async def request(self, method, path, body, headers):
            calls.append((method, path, body))
            rid, q = await super().request(method, path, body, headers)
            self.meta[rid] = {"status": 200, "headers": {"content-type": "application/json"}}
            await q.put(("chunk", b'{"mode":"full","up":true}'))
            await q.put(("end", b""))
            return rid, q

        async def send_json(self, payload):
            pass

    edge = FakeEdge()
    el.registry.register(edge)
    try:
        r = client.get("/api/edges/rig/admin/status")
        assert r.status_code == 200
        assert r.json()["mode"] == "full"
        assert calls == [("GET", "/internal/admin/status", b"")]

        r2 = client.put(
            "/api/edges/admin/config",
            json={"llm_ctx": 8192},
            headers={"content-type": "application/json"},
        )
        assert r2.status_code == 200
        assert calls[1][0] == "PUT"
        assert calls[1][1] == "/internal/admin/config"
        assert b"8192" in calls[1][2]
    finally:
        el.registry._edges.clear()
