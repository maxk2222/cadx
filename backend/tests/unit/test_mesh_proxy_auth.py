"""mesh management proxy — upstream auth handling.

Guards the production outage of 2026-12-15: the proxy never sent the
configured mesh bearer key, the LAN-authed sidecar answered 401, and the
passthrough delivered that as a client-facing 401 — which the frontend
treats as session loss. Every user was thrown out at the first queue poll.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
from fastapi import HTTPException

from kiara.api.routers import mesh as mesh_router
from kiara.runtime_config import RuntimeSettings


class _FakeResp:
    def __init__(self, status: int, payload: dict | None = None):
        self.status_code = status
        self._payload = payload or {}
        self.content = b"x"

    def json(self):
        return self._payload


class _FakeClient:
    """Captures the outgoing request; replays a canned response."""

    def __init__(self, capture: dict, resp: _FakeResp):
        self._capture = capture
        self._resp = resp

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def request(self, method, url, json=None, headers=None):
        self._capture["method"] = method
        self._capture["url"] = url
        self._capture["headers"] = headers or {}
        return self._resp


def _settings() -> RuntimeSettings:
    s = RuntimeSettings()
    object.__setattr__(s, "mesh_base_url", "http://mesh:8765")
    from pydantic import SecretStr

    object.__setattr__(s, "mesh_api_key", SecretStr("test-mesh-key"))
    return s


@pytest.mark.asyncio
async def test_proxy_sends_bearer_key(monkeypatch):
    capture: dict = {}
    resp = _FakeResp(200, {"queued": 0})

    async def _fake_settings(db):
        return _settings()

    monkeypatch.setattr(mesh_router, "load_runtime_settings", _fake_settings)
    monkeypatch.setattr(
        mesh_router.httpx, "AsyncClient", lambda timeout: _FakeClient(capture, resp)
    )

    out = await mesh_router._proxy(None, "GET", "/v1/queue")
    assert out == {"queued": 0}
    assert capture["headers"].get("Authorization") == "Bearer test-mesh-key"


@pytest.mark.asyncio
async def test_upstream_401_never_becomes_client_facing_401(monkeypatch):
    """A mesh-side auth rejection is a server-internal misconfiguration —
    surfacing it as 401 destroys valid browser sessions downstream."""
    capture: dict = {}
    resp = _FakeResp(401, {"error": {"message": "unauthorized"}})

    async def _fake_settings(db):
        return _settings()

    monkeypatch.setattr(mesh_router, "load_runtime_settings", _fake_settings)
    monkeypatch.setattr(
        mesh_router.httpx, "AsyncClient", lambda timeout: _FakeClient(capture, resp)
    )

    with pytest.raises(HTTPException) as exc:
        await mesh_router._proxy(None, "GET", "/v1/queue")
    assert exc.value.status_code == 502
    assert exc.value.status_code != 401
    assert "credentials" in str(exc.value.detail)
