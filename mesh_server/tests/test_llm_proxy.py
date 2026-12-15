"""llm_proxy: model routing, served-model rewrite, SSE passthrough, errors.

The "upstream LLM server" is a stdlib HTTP stub on a real loopback port;
the registry is a hand-rolled stub exposing select_llm/get/_classes.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request

from meshserver.config import ServerConfig
from meshserver.llm_proxy import chat_completions, llm_models


class _UpstreamHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        if body.get("explode"):
            data = json.dumps({"error": {"message": "upstream exploded"}}).encode()
            self._reply(500, data, "application/json")
            return
        if body.get("stream"):
            if body.get("think"):
                # a thinking-model upstream that NEVER splits reasoning
                # server-side — tags arrive raw, one mid-tag split across
                # chunk boundaries on purpose
                data = (
                    b'data: {"id":"c1","model":"m","choices":[{"index":0,'
                    b'"delta":{"content":"<thi"}}]}\n\n'
                    b'data: {"id":"c1","model":"m","choices":[{"index":0,'
                    b'"delta":{"content":"nk>secret plan</think>answer"}}]}\n\n'
                    b'data: {"id":"c1","model":"m","choices":[{"index":0,'
                    b'"delta":{"finish_reason":"stop"}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
            else:
                data = (
                    b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
            self._reply(200, data, "text/event-stream")
            return
        msg_content = "ok"
        if body.get("think"):
            msg_content = "<think>secret plan</think>answer"
        data = json.dumps(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "echo_model": body.get("model"),
                "echo_max_tokens": body.get("max_tokens"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": msg_content},
                        "finish_reason": "stop",
                    }
                ],
            }
        ).encode()
        self._reply(200, data, "application/json")

    def _reply(self, code: int, data: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture()
def upstream():
    srv = HTTPServer(("127.0.0.1", 0), _UpstreamHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()
    srv.server_close()


class _Adapter:
    """Stub for the managed-server adapter instance — mirrors the llama.cpp
    surface the proxy needs (per-request share + served id)."""

    def __init__(self, url: str) -> None:
        from meshserver.adapters.llm_gguf import LlamaCppAdapter

        self._url = url
        self.loaded = True
        # the proxy reads these off type(adapter) — the shared-pool
        # division is adapter semantics, so the stub exposes the real one
        type(self).per_request_ctx = LlamaCppAdapter.per_request_ctx
        type(self).context_len = 262144

    def base_url(self) -> str:
        return self._url

    def served_model_id(self) -> str:
        return "served-xyz"


class _Reg:
    """Minimal registry stub — select_llm/get/is_loading/_classes."""

    def __init__(self, adapter: _Adapter | None = None, boom: str = "") -> None:
        from meshserver.adapters.llm_gguf import LlamaCppAdapter

        self._adapter = adapter
        self._boom = boom
        self._loading = False
        self._cls = type(
            "FakeLlmCls",
            (),
            {
                "id": "my-llm",
                "kind": "llm",
                "supports_vision": True,
                "supports_tools": True,
                # the stub models a llama.cpp backend — the shared-pool
                # division belongs to the adapter, so tests exercise the
                # real per_request_ctx code path
                "per_request_ctx": LlamaCppAdapter.per_request_ctx,
            },
        )
        self._classes = [self._cls]

    def select_llm(self, model: str):
        return self._cls if model == "my-llm" else None

    def get(self, cls):
        if self._boom:
            raise RuntimeError(self._boom)
        return self._adapter

    def is_loading(self, model_id: str) -> bool:  # noqa: ARG002
        return self._loading


class _BareReg:
    """Registry without the llm wiring — select_llm absent by design."""

    _classes: list = []


def _app(reg: Any) -> FastAPI:
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return await chat_completions(reg, request.app.state.cfg, await request.json())

    @app.get("/v1/llm-models")
    async def models():
        return await llm_models(reg)

    app.state.cfg = ServerConfig(llm_load_timeout_s=5)
    return app


def _client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://t"
    )


async def test_passthrough_rewrites_model(upstream):
    reg = _Reg(_Adapter(upstream))
    async with _client(_app(reg)) as c:
        r = await c.post(
            "/v1/chat/completions",
            json={"model": "my-llm", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert r.status_code == 200
    body = r.json()
    assert body["echo_model"] == "served-xyz"  # rewritten to the served id
    assert body["choices"][0]["message"]["content"] == "ok"


async def test_unknown_model_404(upstream):
    reg = _Reg(_Adapter(upstream))
    async with _client(_app(reg)) as c:
        r = await c.post("/v1/chat/completions", json={"model": "nope", "messages": []})
    assert r.status_code == 404
    assert "unknown llm model" in r.json()["error"]["message"]


async def test_streaming_passthrough(upstream):
    reg = _Reg(_Adapter(upstream))
    async with _client(_app(reg)) as c:
        r = await c.post(
            "/v1/chat/completions",
            json={"model": "my-llm", "stream": True, "messages": []},
        )
    assert r.status_code == 200
    assert "text/event-stream" in r.headers["content-type"]
    assert "data: [DONE]" in r.text
    assert '"content":"hi"' in r.text


async def test_upstream_error_status_propagates(upstream):
    """A non-2xx upstream response is relayed with its own status code."""
    reg = _Reg(_Adapter(upstream))
    async with _client(_app(reg)) as c:
        r = await c.post(
            "/v1/chat/completions",
            json={"model": "my-llm", "explode": True, "messages": []},
        )
    assert r.status_code == 500
    assert "exploded" in r.json()["error"]["message"]


async def test_upstream_stream_error_status_propagates(upstream):
    """Upstream errors in a stream arrive as an SSE error chunk inside the
    committed 200 response — post-commit failures can't be HTTP statuses
    (OpenAI mid-stream error convention)."""
    reg = _Reg(_Adapter(upstream))
    async with _client(_app(reg)) as c:
        r = await c.post(
            "/v1/chat/completions",
            json={"model": "my-llm", "explode": True, "stream": True, "messages": []},
        )
    assert r.status_code == 200
    assert "text/event-stream" in r.headers["content-type"]
    assert '"error"' in r.text and "exploded" in r.text
    assert "data: [DONE]" in r.text


async def test_load_failed_503(upstream):
    reg = _Reg(_Adapter(upstream), boom="weights missing")
    async with _client(_app(reg)) as c:
        r = await c.post(
            "/v1/chat/completions", json={"model": "my-llm", "messages": []}
        )
    assert r.status_code == 503
    assert "weights missing" in r.json()["error"]["message"]
    assert "loading" not in r.json()["error"]


async def test_load_failed_503_with_loading_flag(upstream):
    reg = _Reg(_Adapter(upstream), boom="still warming up")
    reg._loading = True
    async with _client(_app(reg)) as c:
        r = await c.post(
            "/v1/chat/completions", json={"model": "my-llm", "messages": []}
        )
    assert r.status_code == 503
    assert r.json()["error"]["loading"] is True


class _Manager:
    """JobManager stand-in: admission always passes, loading markers are
    observable — a foreign 'model#task' key must surface as loading:true."""

    def __init__(self, loading: dict | None = None) -> None:
        self.llm_loading: dict = dict(loading or {})
        self.llm_in_flight: dict = {}
        self.llm_waiting = 0

    def admit_resolved(self, resolved: str) -> bool:  # noqa: ARG002
        return True


async def test_load_failed_503_foreign_load_marks_loading(upstream):
    reg = _Reg(_Adapter(upstream), boom="weights missing")
    mgr = _Manager(loading={"my-llm#other-task": 1.0})
    resp = await chat_completions(
        reg,
        ServerConfig(llm_load_timeout_s=5),
        {"model": "my-llm", "messages": []},
        manager=mgr,
    )
    assert resp.status_code == 503
    assert resp.body and b'"loading":true' in resp.body.replace(b" ", b"")


async def test_admission_timeout_503(upstream, tmp_path):
    """admit_resolved never grants → bounded wait → 503 + retry hint."""
    mgr = _Manager()
    mgr.admit_resolved = lambda _id: False  # type: ignore[method-assign]
    # tmp model_dir keeps a real server_config.json overlay from
    # overriding the short test timeout with the operator's values
    cfg = ServerConfig(llm_queue_wait_s=0.2, llm_load_timeout_s=5, model_dir=tmp_path)
    resp = await chat_completions(
        _Reg(_Adapter(upstream)),
        cfg,
        {"model": "my-llm", "messages": []},
        manager=mgr,
    )
    assert resp.status_code == 503
    assert b"retry_after_s" in resp.body


async def test_no_select_llm_503():
    async with _client(_app(_BareReg())) as c:
        r = await c.post("/v1/chat/completions", json={"model": "x", "messages": []})
    assert r.status_code == 503
    assert "not enabled" in r.json()["error"]["message"]


async def test_llm_models_listing(upstream):
    reg = _Reg(_Adapter(upstream))
    async with _client(_app(reg)) as c:
        r = await c.get("/v1/llm-models")
    assert r.status_code == 200
    data = r.json()["data"]
    # "omni" is the auto-pick discovery alias row, listed first
    assert data[0]["id"] == "omni"
    assert data[0]["alias"] is True
    assert data[1]["id"] == "my-llm"
    assert data[1]["object"] == "model"
    assert data[1]["supports_vision"] is True


def test_upstream_stub_direct(upstream):
    """Sanity: the stub server itself answers OpenAI-shaped requests."""
    r = httpx.post(
        f"{upstream}/chat/completions",
        json={"model": "anything", "messages": []},
        timeout=5,
    )
    assert r.status_code == 200
    assert r.json()["echo_model"] == "anything"


async def test_llm_models_split_registry_attrs(upstream):
    """Regression: the real Registry keeps llm classes in ``_llm_classes``
    (separate from ``_classes`` = mesh+image adapters) — the listing must
    read the dedicated attribute."""

    class SplitReg(_Reg):
        def __init__(self, adapter):
            super().__init__(adapter)
            mesh_cls = type("FakeMeshCls", (), {"id": "triposr", "kind": "mesh"})
            self._classes = [mesh_cls]
            self._llm_classes = [self._cls]

    reg = SplitReg(_Adapter(upstream))
    async with _client(_app(reg)) as c:
        r = await c.get("/v1/llm-models")
    assert r.status_code == 200
    data = r.json()["data"]
    assert [m["id"] for m in data] == ["omni", "my-llm"]


async def test_llm_models_ctx_overlay_wins(upstream):
    """The runtime overlay (PUT /v1/config llm_ctx=…) must beat both the
    env value and the catalog max in the served listing — KIARA budgets
    prompts from exactly this number."""
    from types import SimpleNamespace

    reg = _Reg(_Adapter(upstream))
    reg.cfg = SimpleNamespace(effective=lambda key: 262144 if key == "llm_ctx" else 0)
    async with _client(_app(reg)) as c:
        r = await c.get("/v1/llm-models")
    assert r.status_code == 200
    assert r.json()["data"][1]["context_len"] == 262144  # [0] is the omni alias

    reg.cfg = None  # no cfg → falls back to the class catalog value
    async with _client(_app(reg)) as c:
        r = await c.get("/v1/llm-models")
    assert r.json()["data"][1]["context_len"] is None


async def test_unbounded_request_gets_share_cap(upstream):
    """A request without max_tokens would decode until pool-full and starve
    sibling slots — the proxy clamps it to the per-request KV share."""
    from types import SimpleNamespace

    reg = _Reg(_Adapter(upstream))
    app = _app(reg)
    app.state.cfg = SimpleNamespace(
        effective=lambda key: {"llm_ctx": 131072, "llm_parallel": 4}.get(key, 0)
    )
    async with _client(app) as c:
        r = await c.post(
            "/v1/chat/completions", json={"model": "my-llm", "messages": []}
        )
    assert r.status_code == 200
    assert r.json()["echo_max_tokens"] == 32768

    async with _client(app) as c:
        r = await c.post(
            "/v1/chat/completions",
            json={"model": "my-llm", "messages": [], "max_tokens": 64},
        )
    assert r.json()["echo_max_tokens"] == 64  # explicit cap wins


async def test_llm_models_reports_per_request_ctx(upstream):
    """llama.cpp --parallel N shares/slices ONE ctx pool — the served
    context_len must be the per-request guarantee (ctx//parallel or the
    explicit kv_per_slot cap), not the pool total. Advertising the pool let
    concurrent requests each plan for 65536 and collide into decode-time
    500s (~2×33k > 65536 pool)."""
    from types import SimpleNamespace

    reg = _Reg(_Adapter(upstream))
    cfg = {"llm_ctx": 65536, "llm_parallel": 2}
    reg.cfg = SimpleNamespace(effective=lambda key: cfg.get(key, 0))
    async with _client(_app(reg)) as c:
        r = await c.get("/v1/llm-models")
    data = r.json()["data"]
    assert data[1]["context_len"] == 32768
    assert data[1]["max_model_len"] == 32768
    assert data[0]["context_len"] == 32768  # omni alias mirrors the guarantee

    # an explicit per-slot slice caps a sequence harder than the fair share
    cfg["llm_kv_per_slot"] = 24576
    async with _client(_app(reg)) as c:
        r = await c.get("/v1/llm-models")
    assert r.json()["data"][1]["context_len"] == 24576

    # parallel=1 → the whole pool is the per-request window again
    cfg = {"llm_ctx": 65536, "llm_parallel": 1}
    reg.cfg = SimpleNamespace(effective=lambda key: cfg.get(key, 0))
    async with _client(_app(reg)) as c:
        r = await c.get("/v1/llm-models")
    assert r.json()["data"][1]["context_len"] == 65536


# ── reasoning wire format (think-tag → reasoning_content) ────────────────


async def test_stream_think_tags_become_reasoning_content(upstream):
    """Raw <think>…</think> in streamed content — even mid-tag-split —
    must arrive as delta.reasoning_content (OpenAI wire format), never
    as visible content text."""
    reg = _Reg(_Adapter(upstream))
    async with _client(_app(reg)) as c:
        r = await c.post(
            "/v1/chat/completions",
            json={"model": "my-llm", "stream": True, "think": True, "messages": []},
        )
    assert r.status_code == 200
    events = [e for e in r.text.split("\n\n") if e.startswith("data: {")]
    deltas = [
        json.loads(e[5:])["choices"][0]["delta"] for e in events if '"delta"' in e
    ]
    reasoning = "".join(d.get("reasoning_content", "") for d in deltas)
    content = "".join(d.get("content", "") for d in deltas)
    assert reasoning == "secret plan"
    assert content == "answer"
    assert "<think>" not in r.text and "</think>" not in r.text
    assert "data: [DONE]" in r.text


async def test_stream_passthrough_without_think_tags(upstream):
    """Chunks with no think tags survive byte-identical."""
    reg = _Reg(_Adapter(upstream))
    async with _client(_app(reg)) as c:
        r = await c.post(
            "/v1/chat/completions",
            json={"model": "my-llm", "stream": True, "messages": []},
        )
    assert '"content":"hi"' in r.text


async def test_nonstream_think_tags_become_reasoning_content(upstream):
    reg = _Reg(_Adapter(upstream))
    async with _client(_app(reg)) as c:
        r = await c.post(
            "/v1/chat/completions",
            json={"model": "my-llm", "think": True, "messages": []},
        )
    assert r.status_code == 200
    msg = r.json()["choices"][0]["message"]
    assert msg["reasoning_content"] == "secret plan"
    assert msg["content"] == "answer"


async def test_reasoning_parse_off_is_verbatim(upstream):
    """llm_reasoning_parse=0 → byte-verbatim relay, tags and all."""
    reg = _Reg(_Adapter(upstream))
    app = _app(reg)
    app.state.cfg.llm_reasoning_parse = False
    async with _client(app) as c:
        r = await c.post(
            "/v1/chat/completions",
            json={"model": "my-llm", "stream": True, "think": True, "messages": []},
        )
    assert "<thi" in r.text  # raw tag stream passed through untouched


def test_split_reasoning_text_blocks():
    from meshserver.llm_proxy import split_reasoning_text

    assert split_reasoning_text("<think>a</think>out") == ("a", "out")
    assert split_reasoning_text("<think>a</think>x<think>b</think>y") == ("ab", "xy")
    assert split_reasoning_text("no tags") == (None, "no tags")
    assert split_reasoning_text("<think>unterminated") == ("unterminated", "")


def test_reasoning_stream_partial_tag_across_chunks():
    """A tag split across arbitrary byte boundaries still parses — the
    held-back partial prefix joins the next chunk."""
    from meshserver.llm_proxy import _ReasoningStream

    rs = _ReasoningStream()
    # feed the tag as <t | hin | k> via single-content chunk events
    outs = []
    for frag in ("<t", "hin", "k>r</think>v"):
        ev = f'data: {{"choices":[{{"delta":{{"content":"{frag}"}}}}]}}'.encode()
        outs += rs.feed_event(ev)
    text = b"".join(outs).decode()
    reasoning = "".join(
        json.loads(l[5:])["choices"][0]["delta"].get("reasoning_content", "")
        for l in text.split("\n\n")
        if l.startswith("data: {")
    )
    content = "".join(
        json.loads(l[5:])["choices"][0]["delta"].get("content", "")
        for l in text.split("\n\n")
        if l.startswith("data: {")
    )
    assert reasoning == "r"
    assert content == "v"


def test_split_reasoning_text_implicit_open():
    """template pre-opened think block (qwen3.x hybrid): output starts
    mid-reasoning, only the closing tag ever appears."""
    from meshserver.llm_proxy import split_reasoning_text

    assert split_reasoning_text("let me think</think>the answer") == (
        "let me think",
        "the answer",
    )
    # empty reasoning (model skipped thinking) → no reasoning at all
    assert split_reasoning_text("</think>plain") == (None, "plain")
    # no tags at all → untouched, never a false positive
    assert split_reasoning_text("plain content") == (None, "plain content")


def test_split_reasoning_truncated_inside_implicit_reasoning():
    """The production leak: output truncated by max_tokens/context entirely
    inside an implicit-open reasoning block carries NO tag at all — without
    the implicit hint it is indistinguishable from content and the CoT
    leaks verbatim. With implicit_open=True the missing close tag is
    structural proof: the template pre-opened the block, so content can
    only ever follow a closing tag — none present means nothing but
    reasoning exists."""
    from meshserver.llm_proxy import split_reasoning_text

    cot = "I need to compute the flange width, first the bolt circle"
    # without the hint: unchanged legacy behavior (honest — undecidable)
    assert split_reasoning_text(cot) == (None, cot)
    # with the hint: everything is reasoning, content honestly empty
    assert split_reasoning_text(cot, implicit_open=True) == (cot, "")
    # close tag present → normal implicit-open handling, flag changes nothing
    assert split_reasoning_text("think</think>answer", implicit_open=True) == (
        "think",
        "answer",
    )
    # empty/whitespace output stays untouched even with the flag
    assert split_reasoning_text("  ", implicit_open=True) == (None, "")


def test_transform_reasoning_json_truncated_implicit():
    """End shape on the wire: reasoning_content carries the CoT, content is
    empty — never the other way round."""
    from meshserver.llm_proxy import transform_reasoning_json

    obj = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "step one: analyse the load path"},
                "finish_reason": "length",
            }
        ]
    }
    assert transform_reasoning_json(obj, implicit_open=True) is True
    msg = obj["choices"][0]["message"]
    assert msg["reasoning_content"] == "step one: analyse the load path"
    assert msg["content"] == ""

    # non-implicit adapter, same payload: nothing is rewritten — a tagless
    # completion is genuine content there
    obj2 = {
        "choices": [
            {"message": {"role": "assistant", "content": "plain answer"}, "finish_reason": "stop"}
        ]
    }
    assert transform_reasoning_json(obj2, implicit_open=False) is False
    assert obj2["choices"][0]["message"]["content"] == "plain answer"
    assert "reasoning_content" not in obj2["choices"][0]["message"]


def test_reasoning_stream_implicit_open():
    """implicit-open streams route position-0 text into reasoning_content
    and flip to visible content at the lone closing tag."""
    from meshserver.llm_proxy import _ReasoningStream

    rs = _ReasoningStream(implicit_open=True)
    outs = []
    for frag in ("thinking here", "</think>", "visible answer"):
        ev = f'data: {{"choices":[{{"delta":{{"content":{json.dumps(frag)}}}}}]}}'.encode()
        outs += rs.feed_event(ev)
    text = b"".join(outs).decode()
    reasoning = "".join(
        json.loads(l[5:])["choices"][0]["delta"].get("reasoning_content", "")
        for l in text.split("\n\n")
        if l.startswith("data: {")
    )
    visible = "".join(
        json.loads(l[5:])["choices"][0]["delta"].get("content", "")
        for l in text.split("\n\n")
        if l.startswith("data: {")
    )
    assert reasoning == "thinking here"
    assert visible == "visible answer"


def test_reasoning_stream_explicit_still_default():
    """without implicit_open the machine stays explicit-only — position-0
    text is visible content until an opening tag arrives (no regression
    for non-thinking models and llama.cpp server-side splits)."""
    from meshserver.llm_proxy import _ReasoningStream

    rs = _ReasoningStream()
    ev = b'data: {"choices":[{"delta":{"content":"plain"}}]}'
    out = b"".join(rs.feed_event(ev)).decode()
    assert '"content":"plain"' in out or '"content": "plain"' in out.replace("  ", " ")
    assert "reasoning_content" not in out
