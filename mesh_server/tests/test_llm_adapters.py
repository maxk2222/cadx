"""LlmAdapter lifecycle: subprocess spawn, readiness polling, group kill,
served_model_id, and the make_*_adapter class factories.

The "server" is a tiny stdlib HTTP stub — no mlx_lm / llama.cpp needed.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from meshserver.adapters.llm_base import LlmAdapter, free_port
from meshserver.adapters.llm_gguf import LlamaCppAdapter, make_gguf_adapter
from meshserver.adapters.llm_mlx import (
    MlxLmAdapter,
    _resolve_python,
    make_mlx_adapter,
)
from meshserver.config import ServerConfig

_STUB = textwrap.dedent(
    """
    import json, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps(
                {"object": "list", "data": [{"id": "stub-served-id", "object": "model"}]}
            ).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
    """
)


class _StubLlm(LlmAdapter):
    id = "stub-llm"
    name = "Stub LLM"
    device = "cpu"
    backend = "stub"

    def server_argv(self, port: int) -> list[str]:
        import sys

        return [sys.executable, "-c", _STUB, str(port)]


class _NeverReady(LlmAdapter):
    id = "never-llm"

    def server_argv(self, port: int) -> list[str]:  # noqa: ARG002
        import sys

        return [sys.executable, "-c", "import time; time.sleep(60)"]


class _EarlyExit(LlmAdapter):
    id = "early-llm"

    def server_argv(self, port: int) -> list[str]:  # noqa: ARG002
        import sys

        return [sys.executable, "-c", "import sys; sys.exit(3)"]


def _cfg(tmp_path: Path, timeout: int = 15) -> ServerConfig:
    return ServerConfig(
        job_dir=tmp_path, model_dir=tmp_path / "models", llm_load_timeout_s=timeout
    )


def test_free_port_is_bindable():
    import socket

    port = free_port()
    assert isinstance(port, int) and port > 0
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))


def test_load_spawns_and_reports_ready(tmp_path):
    inst = _StubLlm(_cfg(tmp_path))
    try:
        inst.load()
        assert inst.loaded
        assert inst.port is not None
        assert inst.base_url() == f"http://127.0.0.1:{inst.port}/v1"
        # captured from the stub's GET /v1/models body during readiness
        assert inst.served_model_id() == "stub-served-id"
        assert (tmp_path / "llm-stub-llm.log").is_file()
    finally:
        inst.unload()
    assert not inst.loaded


def test_unload_kills_process_group(tmp_path):
    inst = _StubLlm(_cfg(tmp_path))
    inst.load()
    proc = inst._proc
    assert proc is not None and proc.poll() is None
    inst.unload()
    assert proc.poll() is not None  # dead — SIGTERM or SIGKILL
    assert inst.port is None
    with pytest.raises(RuntimeError):
        inst.base_url()


def test_load_readiness_timeout(tmp_path):
    inst = _NeverReady(_cfg(tmp_path, timeout=1))
    with pytest.raises(TimeoutError):
        inst.load()
    # timed-out child must be cleaned up, not left sleeping for 60s
    assert not inst.loaded


def test_load_early_exit(tmp_path):
    inst = _EarlyExit(_cfg(tmp_path))
    with pytest.raises(RuntimeError, match="exited early"):
        inst.load()


def test_served_model_id_fallback():
    inst = _StubLlm(ServerConfig())
    inst.hf_repo = "org/model"
    assert inst.served_model_id() == "org/model"
    inst.hf_repo = ""
    assert inst.served_model_id() == "stub-llm"


# -- factories ---------------------------------------------------------------- #


def test_make_mlx_adapter_class_attrs():
    cls = make_mlx_adapter(
        "mlx-community/Qwen3-8B-4bit",
        id="qwen3-mlx",
        name="Qwen3",
        vision=True,
        tools=False,
        ctx=8192,
        est_mb=5000,
    )
    assert issubclass(cls, MlxLmAdapter)
    assert cls.kind == "llm"
    assert cls.backend == "mlx-lm"
    assert cls.device == "mlx"
    assert cls.id == "qwen3-mlx"
    assert cls.hf_repo == "mlx-community/Qwen3-8B-4bit"
    assert cls.supports_vision is True
    assert cls.supports_tools is False
    assert cls.context_len == 8192
    assert cls.est_mem_mb == 5000


def test_make_gguf_adapter_class_attrs():
    cls = make_gguf_adapter(
        "org/repo",
        ["model-Q4_K_M.gguf"],
        mmproj="mmproj.gguf",
        id="g1",
        vision=False,
    )
    assert issubclass(cls, LlamaCppAdapter)
    assert cls.kind == "llm"
    assert cls.backend == "llama.cpp"
    assert cls.gguf_files == ["model-Q4_K_M.gguf"]
    assert cls.gguf_mmproj == "mmproj.gguf"
    assert cls.supports_vision is True  # implied by mmproj


def test_mlx_downloaded_probe(monkeypatch, tmp_path):
    """downloaded() requires config AND weight files — a cancelled
    snapshot_download leaves config.json cached without safetensors."""
    import meshserver.adapters.llm_mlx as mlx_mod

    snap = tmp_path / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    cls = make_mlx_adapter("org/ok", id="x")
    monkeypatch.setattr(
        "huggingface_hub.try_to_load_from_cache",
        lambda repo, fn, **kw: "/cache/x" if repo == "org/ok" else None,
    )
    monkeypatch.setattr(mlx_mod, "hf_repo_cache_dir", lambda repo: tmp_path)
    # config present but weights missing → not downloaded
    assert cls.downloaded(ServerConfig()) is False
    (snap / "model.safetensors").write_bytes(b"w")
    assert cls.downloaded(ServerConfig()) is True
    cls2 = make_mlx_adapter("org/missing", id="y")
    assert cls2.downloaded(ServerConfig()) is False


def test_gguf_downloaded_and_argv(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.llama_server_bin = "/bin/echo"
    cfg.llm_ctx = 4096
    cls = make_gguf_adapter("org/r", ["m.gguf"], mmproj="v.gguf", id="g", ctx=8192)
    gdir = Path(cfg.model_dir) / "gguf"
    assert cls.downloaded(cfg) is False
    gdir.mkdir(parents=True)
    (gdir / "m.gguf").write_bytes(b"weights")
    assert cls.downloaded(cfg) is False  # mmproj still missing
    (gdir / "v.gguf").write_bytes(b"proj")
    assert cls.downloaded(cfg) is True
    assert cls.available(cfg) is True  # llama_server_bin resolves

    inst = cls(cfg)
    argv = inst.server_argv(9999)
    assert argv[0] == "/bin/echo"
    assert "-m" in argv and str(gdir / "m.gguf") in argv
    assert "--ctx-size" in argv and "4096" in argv  # cfg.llm_ctx wins over ctx attr
    assert "--jinja" in argv
    assert "--mmproj" in argv and str(gdir / "v.gguf") in argv


def _fake_llama_server(tmp_path, help_text: str):
    """Ein ausführbares Skript, dessen --help die übergebenen flags meldet."""
    import os

    binpath = tmp_path / "llama-server-fake"
    binpath.write_text(f"#!/bin/sh\ncat <<'EOF'\n{help_text}\nEOF\n")
    os.chmod(binpath, 0o755)
    return str(binpath)


def test_gguf_embeddings_spawned_when_probed(tmp_path):
    """--embeddings/--pooling müssen ins argv, wenn das binary sie anbietet —
    sonst ist die /v1/embeddings-Fläche tot (relay auf einen server, der
    das feature nie angeschaltet bekam)."""
    cfg = _cfg(tmp_path)
    cfg.llama_server_bin = _fake_llama_server(
        tmp_path, "usage: llama-server --embeddings --pooling {none,last,mean} --ctx-size"
    )
    cfg.llm_ctx = 4096
    cls = make_gguf_adapter("org/r", ["m.gguf"], id="g")
    gdir = Path(cfg.model_dir) / "gguf"
    gdir.mkdir(parents=True)
    (gdir / "m.gguf").write_bytes(b"weights")
    inst = cls(cfg)
    argv = inst.server_argv(9999)
    assert "--embeddings" in argv
    assert "--pooling" in argv
    assert argv[argv.index("--pooling") + 1] == "last"


def test_gguf_no_embeddings_when_unprobed(tmp_path):
    """Ehrliches Fehlen: binaries ohne --pooling-Support bekommen kein
    halbes embeddings (pooling 'none' waere nicht OAI-kompatibel)."""
    cfg = _cfg(tmp_path)
    cfg.llama_server_bin = _fake_llama_server(
        tmp_path, "usage: llama-server --embeddings --ctx-size"
    )
    cfg.llm_ctx = 4096
    cls = make_gguf_adapter("org/r", ["m.gguf"], id="g")
    gdir = Path(cfg.model_dir) / "gguf"
    gdir.mkdir(parents=True)
    (gdir / "m.gguf").write_bytes(b"weights")
    inst = cls(cfg)
    argv = inst.server_argv(9999)
    assert "--embeddings" not in argv
    assert "--pooling" not in argv


def test_gguf_available_falls_back_to_path(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setenv("LLAMA_SERVER_BIN", "")  # dataclass already built — set attr
    cfg.llama_server_bin = ""
    cls = make_gguf_adapter("org/r", ["m.gguf"], id="g")
    # PATH lookup happens via shutil.which — patch it to claim a binary exists
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/llama-server")
    assert cls.available(cfg) is True


def test_gguf_unavailable_without_files(tmp_path):
    bare = type("Bare", (LlamaCppAdapter,), {"id": "bare"})
    assert bare.available(_cfg(tmp_path)) is False


def test_mlx_argv(tmp_path):
    cls = make_mlx_adapter("org/m", id="m1")
    inst = cls(_cfg(tmp_path))
    argv = inst.server_argv(7777)
    assert argv[1:3] == ["-m", "mlx_lm.server"]
    assert "org/m" in argv and "7777" in argv


def test_make_mlx_adapter_required_module():
    """vision adapters are served by mlx_vlm.server (mlx_lm strips image
    parts for the qwen3_5 family); text adapters stay on mlx_lm."""
    vision = make_mlx_adapter("org/x", id="v", vision=True)
    assert vision.required_module == "mlx_vlm"
    text = make_mlx_adapter("org/x", id="t", vision=False)
    assert text.required_module == "mlx_lm"
    assert MlxLmAdapter.required_module == "mlx_lm"


def test_mlx_argv_vision_module(tmp_path):
    cls = make_mlx_adapter("org/m", id="mv", vision=True)
    argv = cls(_cfg(tmp_path)).server_argv(7777)
    assert argv[1:3] == ["-m", "mlx_vlm.server"]
    assert "org/m" in argv and "7777" in argv


def test_resolve_python_cfg_override(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.llm_python = "/custom/llm/python"
    assert _resolve_python(cfg) == "/custom/llm/python"


def test_resolve_python_venv_llm(tmp_path, monkeypatch):
    import meshserver.adapters.llm_mlx as llm_mlx

    venv_py = tmp_path / ".venv-llm" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.touch()
    monkeypatch.setattr(llm_mlx, "_llm_venv_python", lambda: venv_py)
    assert _resolve_python(_cfg(tmp_path)) == str(venv_py)


def test_resolve_python_falls_back_to_sys(tmp_path, monkeypatch):
    import meshserver.adapters.llm_mlx as llm_mlx

    monkeypatch.setattr(
        llm_mlx, "_llm_venv_python", lambda: tmp_path / "absent" / "bin" / "python"
    )
    assert _resolve_python(_cfg(tmp_path)) == sys.executable


def test_module_importable_probes_and_caches(monkeypatch):
    import meshserver.adapters.llm_mlx as llm_mlx

    calls: list[list[str]] = []

    class _Ok:
        returncode = 0

    def fake_run(cmd: list[str], **kw: Any) -> Any:
        calls.append(cmd)
        return _Ok()

    from meshserver.adapters import llm_base

    # the subprocess call lives in llm_base._module_importable — patch it at
    # its real home, not through the module-object alias an import happened
    # to create in llm_mlx's namespace
    monkeypatch.setattr(llm_base.subprocess, "run", fake_run)
    llm_base._MODULE_IMPORT_CACHE.clear()
    assert llm_mlx._module_importable("/py", "mlx_lm") is True
    assert llm_mlx._module_importable("/py", "mlx_lm") is True
    assert len(calls) == 1  # second call served from the cache
    assert calls[0][:2] == ["/py", "-c"] and "import mlx_lm" in calls[0][2]

    class _Bad:
        returncode = 1

    monkeypatch.setattr(llm_base.subprocess, "run", lambda cmd, **kw: _Bad())
    llm_base._MODULE_IMPORT_CACHE.clear()
    assert llm_mlx._module_importable("/py2", "mlx_vlm") is False
    llm_base._MODULE_IMPORT_CACHE.clear()


def test_mlx_available_darwin_probe_ok(tmp_path, monkeypatch):
    import meshserver.adapters.llm_mlx as llm_mlx

    monkeypatch.setattr(llm_mlx.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(llm_mlx.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(llm_mlx, "_module_importable", lambda py, mod: True)
    cls = make_mlx_adapter("org/m", id="av")
    assert cls.available(_cfg(tmp_path)) is True


def test_mlx_available_darwin_probe_fails(tmp_path, monkeypatch):
    import meshserver.adapters.llm_mlx as llm_mlx

    monkeypatch.setattr(llm_mlx.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(llm_mlx.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(llm_mlx, "_module_importable", lambda py, mod: False)
    cls = make_mlx_adapter("org/m", id="av2", vision=True)
    assert cls.available(_cfg(tmp_path)) is False
    err = cls.available_error or ""
    assert "install_llm.sh" in err or "mlx_vlm" in err


def test_mlx_available_non_darwin(tmp_path, monkeypatch):
    import meshserver.adapters.llm_mlx as llm_mlx

    monkeypatch.setattr(llm_mlx.platform, "system", lambda: "Linux")
    monkeypatch.setattr(llm_mlx.platform, "machine", lambda: "x86_64")
    # the import probe must not even run off Apple Silicon
    monkeypatch.setattr(
        llm_mlx,
        "_module_importable",
        lambda py, mod: pytest.fail("probe ran on non-darwin"),
    )
    cls = make_mlx_adapter("org/m", id="av3")
    assert cls.available(_cfg(tmp_path)) is False
    assert "Apple Silicon" in (cls.available_error or "")


def test_llm_kind_marked(tmp_path):
    """registry.models() reads kind off the class — llm adapters report 'llm'."""
    from meshserver.adapters.llm_mlx import MlxLmAdapter as M

    assert M.kind == "llm"
    assert LlamaCppAdapter.kind == "llm"


def test_downloaded_no_repo(tmp_path):
    bare = make_gguf_adapter("org/r", ["f.gguf"], id="b")
    assert bare.downloaded(_cfg(tmp_path)) is False
    norepo = make_mlx_adapter("", id="n")
    assert norepo.downloaded(_cfg(tmp_path)) is False


def test_unload_idempotent(tmp_path: Any):
    inst = _StubLlm(_cfg(tmp_path))
    inst.unload()  # never loaded — must not raise
    assert not inst.loaded



def test_orphan_guard_platform_behavior(monkeypatch):
    """linux arms PR_SET_PDEATHSIG (SIGKILL on parent death), other platforms
    stay inert — never a spawn-blocking failure either way."""
    from meshserver.adapters import llm_base

    monkeypatch.setattr("sys.platform", "darwin")
    assert llm_base._orphan_guard_preexec() is None
    monkeypatch.setattr("sys.platform", "linux")
    fn = llm_base._orphan_guard_preexec()
    assert callable(fn)
    fn()  # must not raise even if libc invocation differs in a test env


def test_autoload_config_env_and_overlay(monkeypatch):
    """MESH_LLM_AUTOLOAD seeds the field; the overlay can carry it
    persistently so a reboot prewarms without operator intervention."""
    from meshserver.config import ServerConfig

    monkeypatch.setenv("MESH_LLM_AUTOLOAD", "daisyrose-27b-nvfp4")
    cfg = ServerConfig()
    assert cfg.llm_autoload == "daisyrose-27b-nvfp4"
    monkeypatch.delenv("MESH_LLM_AUTOLOAD")
    assert ServerConfig().llm_autoload == ""


# ── transient-retry on memory-contention child death (restart race) ─────────

# child script: first N invocations die with a torch-style OOM line in the
# log, then the real http stub serves. the invocation count persists in a
# state file because every attempt is a fresh process.
_FLAKY = (
    _STUB.split("class H")[0]
    + """
import os

state = os.environ.get("FLAKY_STATE", "")
count = 0
if state:
    try:
        count = int(open(state).read().strip() or "0")
    except Exception:
        count = 0
    with open(state, "w") as fh:
        fh.write(str(count + 1))

failures = int(os.environ.get("FLAKY_FAILURES", "1"))
oom = os.environ.get("FLAKY_OOM", "1") == "1"
if count < failures:
    if oom:
        print("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB", file=sys.stderr)
    else:
        print("some genuinely broken config error", file=sys.stderr)
    sys.exit(3)


class H"""
    + _STUB.split("class H", 1)[1]
)


class _FlakyLlm(LlmAdapter):
    id = "flaky-llm"

    def server_argv(self, port: int) -> list[str]:
        import sys

        return [sys.executable, "-c", _FLAKY, str(port)]


def _flaky_env(monkeypatch, tmp_path, failures: int, oom: bool = True) -> Path:
    state = tmp_path / "flaky-state.txt"
    monkeypatch.setenv("FLAKY_STATE", str(state))
    monkeypatch.setenv("FLAKY_FAILURES", str(failures))
    monkeypatch.setenv("FLAKY_OOM", "1" if oom else "0")
    return state


def _no_sleep(monkeypatch):
    monkeypatch.setattr("meshserver.adapters.llm_base.time.sleep", lambda s: None)


def test_transient_oom_retried_and_recovers(tmp_path, monkeypatch):
    """First spawn dies with the memory signature, second serves — exactly
    the restart-race shape. The load must succeed WITHOUT the caller ever
    seeing the transient failure."""
    _flaky_env(monkeypatch, tmp_path, failures=1)
    _no_sleep(monkeypatch)
    inst = _FlakyLlm(_cfg(tmp_path, timeout=15))
    try:
        inst.load()
        assert inst.loaded
    finally:
        inst.unload()


def test_genuine_failure_never_retried(tmp_path, monkeypatch):
    """Same early-exit shape but a non-memory log line — the backoff must
    never delay an honest failure: exactly one spawn attempt, then raise."""
    state = _flaky_env(monkeypatch, tmp_path, failures=99, oom=False)
    _no_sleep(monkeypatch)
    inst = _FlakyLlm(_cfg(tmp_path, timeout=15))
    with pytest.raises(RuntimeError, match="exited early"):
        inst.load()
    assert int(state.read_text().strip()) == 1  # one attempt, zero retries


def test_transient_retries_bounded(tmp_path, monkeypatch):
    """Persistent contention exhausts the retry budget and raises — the
    escalation path (badlist, caller retry) still sees the failure."""
    state = _flaky_env(monkeypatch, tmp_path, failures=99, oom=True)
    _no_sleep(monkeypatch)
    inst = _FlakyLlm(_cfg(tmp_path, timeout=15))
    with pytest.raises(RuntimeError, match="exited early"):
        inst.load()
    # default budget: 2 retries + the initial attempt
    assert int(state.read_text().strip()) == 3


def test_retry_disabled_by_config(tmp_path, monkeypatch):
    state = _flaky_env(monkeypatch, tmp_path, failures=99, oom=True)
    _no_sleep(monkeypatch)
    cfg = _cfg(tmp_path, timeout=15)
    cfg.llm_load_transient_retries = 0
    inst = _FlakyLlm(cfg)
    with pytest.raises(RuntimeError, match="exited early"):
        inst.load()
    assert int(state.read_text().strip()) == 1
