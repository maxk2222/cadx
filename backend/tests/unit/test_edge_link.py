"""reverse-connect edge links (WS-D3a) — the server half of the tunnel.

The tests run a REAL websocket roundtrip: the fake edge is a client of
the same TestServer the reverse view is exercised against, so framing,
correlation and streaming are verified as a protocol, not as mocks.
"""

from __future__ import annotations

import asyncio
import base64
import json
import threading

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import kiara.api.routers.edge_link as el


@pytest.fixture()
def app_and_token(monkeypatch):
    monkeypatch.setenv("KIARA_EDGE_TOKEN", "test-edge-token")
    app = FastAPI()

    async def _admin():
        return {"role": "admin"}

    app.include_router(el.router)
    # the listing's admin gate is orthogonal to the tunnel — override
    # rather than stand up a user table for it
    from kiara.auth import require_admin

    app.dependency_overrides[require_admin] = _admin
    client = TestClient(app)
    yield app, client, "test-edge-token"
    el.registry._edges.clear()


def _connect_edge(client: TestClient, token: str, name: str = "testrig"):
    return client.websocket_connect(f"/api/sidecar/link?token={token}")


def test_link_closed_without_env(monkeypatch):
    monkeypatch.delenv("KIARA_EDGE_TOKEN", raising=False)
    app = FastAPI()
    app.include_router(el.router)
    client = TestClient(app)
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect), client.websocket_connect(
        "/api/sidecar/link?token=x"
    ):
        pass


def test_wrong_token_rejected(app_and_token):
    _, client, _ = app_and_token
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect), client.websocket_connect(
        "/api/sidecar/link?token=wrong"
    ):
        pass


def test_reverse_view_bearer_enforced(app_and_token):
    _, client, _ = app_and_token
    r = client.get("/api/edge/v1/models")
    assert r.status_code == 401
    r = client.get("/api/edge/v1/models", headers={"authorization": "Bearer wrong"})
    assert r.status_code == 401


def test_reverse_view_no_edge_503(app_and_token):
    _, client, token = app_and_token
    r = client.get("/api/edge/v1/models", headers={"authorization": f"Bearer {token}"})
    assert r.status_code == 503


def test_edge_registers_and_lists(app_and_token):
    _, client, token = app_and_token
    with _connect_edge(client, token) as ws:
        ws.send_json(
            {
                "type": "hello",
                "name": "testrig",
                "caps": {"llm": True, "embeddings": True},
                "machine": {"device": "cuda", "vram_free_mb": 20000},
            }
        )
        # registration is async on the server side — poll the listing
        deadline = 100
        edges = []
        for _ in range(deadline):
            edges = client.get("/api/edges").json()
            if edges:
                break
        assert edges, "edge never registered"
        e = edges[0]
        assert e["name"] == "testrig"
        assert e["caps"]["llm"] is True
        assert e["machine"]["device"] == "cuda"


async def _wait_started(server) -> None:
    for _ in range(100):
        if server.started:
            return
        await asyncio.sleep(0.05)


@pytest.fixture()
async def live(monkeypatch):
    """uvicorn on an ephemeral port in a thread — the real asgi server,
    so websocket semantics are production-true rather than TestClient's
    rendezvous memory streams (which wedge under cross-thread driving)."""
    import socket

    import uvicorn
    from fastapi import FastAPI

    monkeypatch.setenv("KIARA_EDGE_TOKEN", "test-edge-token")
    app = FastAPI()
    app.include_router(el.router)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    await _wait_started(server)
    assert server.started, "uvicorn never came up"
    yield port
    server.should_exit = True
    el.registry._edges.clear()


async def test_end_to_end_reverse_roundtrip(live):
    """the full tunnel over real sockets: reverse-view http request →
    websocket frame → fake edge (real websockets client) → chunked
    streaming response back through the same socket. This is the exact
    wire protocol the rust edge implements."""
    import httpx
    import websockets

    url = f"ws://127.0.0.1:{live}/api/sidecar/link?token=test-edge-token"
    async with websockets.connect(url) as ws:
        await ws.send(
            json.dumps({"type": "hello", "name": "testrig", "caps": {"llm": True}, "machine": {}})
        )

        async def fake_edge():
            while True:
                raw = await ws.recv()
                msg = json.loads(raw)
                if msg.get("type") != "request":
                    continue
                rid = msg["id"]
                payload = json.loads(base64.b64decode(msg.get("body_b64") or "") or b"{}")
                assert payload["model"] == "testmodel", payload
                await ws.send(
                    json.dumps(
                        {
                            "type": "response_start",
                            "id": rid,
                            "status": 200,
                            "headers": {"content-type": "text/event-stream"},
                        }
                    )
                )
                for tok in ["data: chunk-one\n\n", "data: chunk-two\n\n", "data: [DONE]\n\n"]:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "chunk",
                                "id": rid,
                                "data_b64": base64.b64encode(tok.encode()).decode(),
                            }
                        )
                    )
                await ws.send(json.dumps({"type": "response_end", "id": rid}))

        edge_task = asyncio.create_task(fake_edge())
        try:
            async with httpx.AsyncClient() as http:
                r = await http.post(
                    f"http://127.0.0.1:{live}/api/edge/v1/chat/completions",
                    headers={"authorization": "Bearer test-edge-token"},
                    json={"model": "testmodel", "messages": []},
                    timeout=30,
                )
            assert r.status_code == 200
            assert "chunk-one" in r.text
            assert "chunk-two" in r.text
            assert "[DONE]" in r.text
        finally:
            edge_task.cancel()


async def test_edge_disconnect_fails_parked_request(live):
    """a dropped edge must never park a caller — the reverse view gets
    an honest failure instead of hanging forever."""
    import httpx
    import websockets

    url = f"ws://127.0.0.1:{live}/api/sidecar/link?token=test-edge-token"
    async with websockets.connect(url) as ws:
        await ws.send(json.dumps({"type": "hello", "name": "droprig", "caps": {}, "machine": {}}))
        await asyncio.sleep(0.2)

        async def issue():
            async with httpx.AsyncClient() as http:
                return await http.post(
                    f"http://127.0.0.1:{live}/api/edge/v1/chat/completions",
                    headers={"authorization": "Bearer test-edge-token"},
                    json={"model": "x"},
                    timeout=20,
                )

        task = asyncio.create_task(issue())
        await asyncio.sleep(0.5)
        # hard-close the tunnel mid-request
        await ws.close()
        r = await asyncio.wait_for(task, timeout=15)
        # honest failure, never a hang: 502 before start or a truncated
        # 200 stream — both explicit, neither parks the caller forever
        assert r.status_code in (200, 502, 504)
