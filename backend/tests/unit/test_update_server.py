"""update_server.py daemon: auth, spawn serialization, state/log proxying.

The daemon resolves its repo root from its own path (ROOT = parent of the
scripts/ dir containing it), so tests copy the script into a tmp layout with a
stub update.sh — no git or docker needed.
"""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVER_SRC = REPO_ROOT / "scripts" / "update_server.py"
TOKEN = "test-token-abc"

STUB = """#!/usr/bin/env bash
mkdir -p run logs
echo '{"state":"running","phase":"deps"}' > run/update-state.json
echo "stub: $*" > run/stub-args.txt
sleep 0.4
echo '{"state":"done","phase":"done","new_sha":"abc123"}' > run/update-state.json
"""


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture()
def daemon(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(SERVER_SRC, scripts / "update_server.py")
    stub = scripts / "update.sh"
    stub.write_text(STUB)
    stub.chmod(0o755)
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, str(scripts / "update_server.py")],
        cwd=tmp_path,
        env={
            "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
            "UPDATE_HOST": "127.0.0.1",
            "UPDATE_PORT": str(port),
            "KIARA_UPDATE_TOKEN": TOKEN,
        },
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            urllib.request.urlopen(f"{base}/v1/health", timeout=1)
            break
        except Exception:
            time.sleep(0.1)
    else:
        proc.kill()
        pytest.fail("daemon did not start")
    yield base
    proc.terminate()
    proc.wait(timeout=5)


def _req(base: str, method: str, path: str, body: dict | None = None, auth=True):
    req = urllib.request.Request(
        f"{base}{path}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    if auth:
        req.add_header("Authorization", f"Bearer {TOKEN}")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_auth_and_health(daemon):
    code, _ = _req(daemon, "GET", "/v1/health", auth=False)
    assert code == 200
    code, _ = _req(daemon, "GET", "/v1/version", auth=False)
    assert code == 401
    code, d = _req(daemon, "GET", "/v1/version")
    assert code == 200 and "sha" in d


def test_update_lifecycle_and_409(daemon):
    code, d = _req(daemon, "POST", "/v1/update", {})
    assert code == 202 and d["started"] is True
    # second run while the stub is still sleeping -> conflict
    code, d = _req(daemon, "POST", "/v1/update", {})
    assert code == 409
    code, d = _req(daemon, "GET", "/v1/update/status")
    assert d["state"] in ("running", "done")
    # wait for the stub to finish and report done
    for _ in range(50):
        code, d = _req(daemon, "GET", "/v1/update/status")
        if d["state"] == "done":
            break
        time.sleep(0.1)
    assert d["state"] == "done" and d["new_sha"] == "abc123"


def test_ref_validation_and_rollback_confirm(daemon):
    code, _ = _req(daemon, "POST", "/v1/update", {"ref": "bad ref; rm -rf"})
    assert code == 400
    code, _ = _req(daemon, "POST", "/v1/update/rollback", {})
    assert code == 400
    code, _ = _req(daemon, "POST", "/v1/update/rollback", {"confirm": True})
    assert code == 202


def test_check_endpoint(daemon):
    code, _ = _req(daemon, "GET", "/v1/update/check")
    assert code == 200  # no cache file yet -> stale placeholder + refresh spawn
    code, _ = _req(daemon, "POST", "/v1/update/check", {"ref": "main"})
    assert code in (202, 409)  # 409 is fine when the GET already spawned a check


# ── VRAM-release ordering before mesh-server respawn (restart race) ─────────


def _load_update_server(monkeypatch, tmp_path):
    """Import scripts/update_server.py as a module with a stubbed-out ROOT
    layout — the script resolves paths at import time but starts nothing
    unless main() is called."""
    import importlib.util

    src = Path(__file__).resolve().parents[3] / "scripts" / "update_server.py"
    spec = importlib.util.spec_from_file_location("kiara_update_server_mod", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_vram_used_mb_parses_fullest_card(monkeypatch, tmp_path):
    mod = _load_update_server(monkeypatch, tmp_path)

    class _Ok:
        returncode = 0
        stdout = "512\n18320\n"

    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **kw: _Ok())
    assert mod._vram_used_mb() == 18320.0


def test_vram_used_mb_none_without_driver(monkeypatch, tmp_path):
    mod = _load_update_server(monkeypatch, tmp_path)

    def _boom(*a, **kw):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(mod.subprocess, "run", _boom)
    assert mod._vram_used_mb() is None


def test_vram_wait_skips_when_clean(monkeypatch, tmp_path):
    mod = _load_update_server(monkeypatch, tmp_path)
    monkeypatch.setattr(mod, "_vram_used_mb", lambda: 300.0)
    sleeps = []
    monkeypatch.setattr(mod.time, "sleep", lambda s: sleeps.append(s))
    mod._wait_vram_released()
    assert sleeps == []  # already drained — zero cost on the respawn path


def test_vram_wait_blocks_until_drained(monkeypatch, tmp_path):
    mod = _load_update_server(monkeypatch, tmp_path)
    readings = iter([29000.0, 29000.0, 12000.0, 400.0])
    monkeypatch.setattr(mod, "_vram_used_mb", lambda: next(readings))
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    notes = []
    monkeypatch.setattr(mod, "_wd_note", lambda a, d: notes.append((a, d)))
    mod._wait_vram_released()
    assert any(a == "vram-drain-wait" for a, _ in notes)


def test_vram_wait_timeout_respawns_anyway(monkeypatch, tmp_path):
    mod = _load_update_server(monkeypatch, tmp_path)
    monkeypatch.setattr(mod, "VRAM_WAIT_MAX_S", 3.0)
    monkeypatch.setattr(mod, "_vram_used_mb", lambda: 29000.0)  # never drains
    # real monotonic clock but instant sleep — the deadline logic drives
    # termination, and wall-clock cost stays millisecond-scale because the
    # loop only iterates when time actually advances... so simulate time
    # advancing inside the fake sleep instead.
    clock = {"t": 1000.0}
    monkeypatch.setattr(mod.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(mod.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + s))
    notes = []
    monkeypatch.setattr(mod, "_wd_note", lambda a, d: notes.append((a, d)))
    mod._wait_vram_released()
    assert any(a == "vram-drain-timeout" for a, _ in notes)


# ── fast-path respawn for structurally dead pids ─────────────────────────────


def _mesh_test_harness(mod, monkeypatch, state):
    """Wire every side effect of _supervise_mesh to recording stubs; returns
    the recorded actions list."""
    actions = []
    monkeypatch.setattr(mod, "_mesh_state", lambda: state)
    monkeypatch.setattr(mod, "_mesh_respawn", lambda env: actions.append("respawn"))
    monkeypatch.setattr(mod, "_sweep_llm_orphans", lambda env: actions.append("sweep"))
    monkeypatch.setattr(mod, "_wait_vram_released", lambda: actions.append("vram-wait"))
    monkeypatch.setattr(mod, "_wd_flap_ok", lambda key: True)
    monkeypatch.setattr(mod.os, "kill", lambda pid, sig: actions.append(f"kill-{sig}"))
    mod._wd_fail_counts.clear()
    return actions


def _state(alive, healthy, supervised=True):
    return {
        "supervised": supervised,
        "pid": 1234,
        "alive": alive,
        "healthy": healthy,
        "port": "8765",
        "env": {},
    }


def test_dead_pid_respawns_immediately(monkeypatch, tmp_path):
    """No hysteresis for structural death — the 3-fail counting exists for
    the wedged-but-alive reading, not for a process that is simply gone."""
    mod = _load_update_server(monkeypatch, tmp_path)
    actions = _mesh_test_harness(mod, monkeypatch, _state(alive=False, healthy=False))
    mod._supervise_mesh()
    assert "respawn" in actions
    assert actions.index("sweep") < actions.index("respawn")
    assert actions.index("vram-wait") < actions.index("respawn")
    assert actions.index("sweep") < actions.index("vram-wait")


def test_wedged_but_alive_keeps_hysteresis(monkeypatch, tmp_path):
    """Alive-but-unhealthy is a reading that can race a busy server — the
    full MESH_HEALTH_FAILS counting still applies before any kill."""
    mod = _load_update_server(monkeypatch, tmp_path)
    actions = _mesh_test_harness(mod, monkeypatch, _state(alive=True, healthy=False))
    for _ in range(mod.MESH_HEALTH_FAILS - 1):
        mod._supervise_mesh()
    assert actions == []
    mod._supervise_mesh()
    assert "respawn" in actions


def test_startup_grace_suppresses_fast_path(monkeypatch, tmp_path):
    """A negative counter means we JUST respawned — a crashlooping fresh
    server must not ride the fast path into a tight respawn loop."""
    mod = _load_update_server(monkeypatch, tmp_path)
    actions = _mesh_test_harness(mod, monkeypatch, _state(alive=False, healthy=False))
    mod._wd_fail_counts["mesh-server"] = -2
    mod._supervise_mesh()
    assert "respawn" not in actions
    assert mod._wd_fail_counts["mesh-server"] == -1


def test_healthy_resets_counter(monkeypatch, tmp_path):
    mod = _load_update_server(monkeypatch, tmp_path)
    actions = _mesh_test_harness(mod, monkeypatch, _state(alive=True, healthy=True))
    mod._wd_fail_counts["mesh-server"] = 2
    mod._supervise_mesh()
    assert mod._wd_fail_counts["mesh-server"] == 0
    assert actions == []
