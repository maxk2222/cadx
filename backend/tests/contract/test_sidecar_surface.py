"""Golden contract pins for the sidecar surface (docs/sidecar-contract.md).

Runs the python mesh-server in fake mode in-process and pins the exact
response shapes kiara depends on. The Rust kiara-edge server must satisfy
the same pins — that is the whole point of freezing the contract here
rather than in prose alone."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.anyio


@pytest.fixture
async def client(monkeypatch, tmp_path):
    import os
    import sys

    monkeypatch.setenv("MESH_FAKE", "1")
    monkeypatch.setenv("MESH_HOST", "127.0.0.1")
    monkeypatch.delenv("MESH_API_KEY", raising=False)
    # mesh_server is a sibling top-level package, not part of backend/
    root = next(p for p in sys.path if p.endswith("3d_model_agent")) if any(
        p.endswith("3d_model_agent") for p in sys.path
    ) else None
    import pathlib

    repo = pathlib.Path(__file__).resolve().parents[3]
    if str(repo / "mesh_server") not in sys.path:
        sys.path.insert(0, str(repo / "mesh_server"))
    for mod in list(sys.modules):
        if mod.startswith("meshserver"):
            del sys.modules[mod]
    from httpx import ASGITransport, AsyncClient

    from meshserver.app import create_app

    app = create_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def test_health_shape(client):
    r = await client.get("/v1/health")
    assert r.status_code == 200
    d = r.json()
    assert d["ok"] is True and isinstance(d["device"], str)
    assert isinstance(d["models"], list) and d["models"], "health embeds the catalog"
    # machine telemetry keys exist (nullable on fake, but present)
    for k in ("mem_free_mb", "mem_total_mb", "vram_free_mb", "vram_total_mb"):
        assert k in d


async def test_models_dual_shape(client):
    r = await client.get("/v1/models")
    assert r.status_code == 200
    d = r.json()
    assert isinstance(d.get("models"), list) and d["models"]
    assert isinstance(d.get("data"), list), "OpenAI listing shape must coexist"
    assert "machine" in d and "device" in d["machine"]
    m = d["models"][0]
    for k in ("id", "kind", "backend"):
        assert k in m, f"model entry missing {k}"


async def test_chat_unknown_model_is_404(client):
    """unknown model ids are a hard 404 — never a fabricated completion
    routed to some default (contract §9: no silent degradation)."""
    r = await client.post(
        "/v1/chat/completions",
        json={"model": "no-such-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 404


@pytest.mark.skipif(
    not __import__("os").environ.get("SIDECAR_LIVE_URL"),
    reason="live-shape test — set SIDECAR_LIVE_URL to a running sidecar (python or rust)",
)
async def test_chat_completion_openai_shape_live():
    """the full completion shape needs a real llm upstream — the fake mode
    has no llm adapter. against a live server this pins the OpenAI shape
    kiara's estimator and streaming parser depend on. runs against python
    AND rust edge unchanged — that is the golden property."""
    import httpx

    base = __import__("os").environ["SIDECAR_LIVE_URL"].rstrip("/")
    key = __import__("os").environ.get("SIDECAR_LIVE_KEY", "")
    async with httpx.AsyncClient(
        base_url=base,
        headers={"Authorization": f"Bearer {key}"} if key else {},
        timeout=120,
    ) as c:
        models = (await c.get("/v1/models")).json()
        llm = next(
            (m for m in models.get("data", []) if m.get("id") and m["id"] != "fake"), None
        )
        assert llm, "no llm model served"
        r = await c.post(
            "/v1/chat/completions",
            json={
                "model": llm["id"],
                "messages": [{"role": "user", "content": "say ok"}],
                "max_tokens": 8,
                "reasoning_effort": "low",
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        assert r.status_code == 200, r.text[:300]
        d = r.json()
        assert d["object"] == "chat.completion"
        assert d["choices"][0]["message"]["role"] == "assistant"
        # usage is contractual — kiara calibrates prompt estimation on it
        assert "usage" in d and "prompt_tokens" in d["usage"]


async def test_unknown_fields_not_rejected_at_validation(client):
    """extra_body dialect fields (reasoning_effort/chat_template_kwargs)
    must not be stripped by request validation — the failure mode here is
    the model-404 (no upstream in fake mode), never a 422."""
    r = await client.post(
        "/v1/chat/completions",
        json={
            "model": "no-such-model",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "xhigh",
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "xhigh"},
        },
    )
    assert r.status_code == 404, f"validation must not reject dialect fields: {r.status_code}"
