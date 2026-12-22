"""Edge-managed runtime: gen_only surface + gpu-lease lifecycle.

The wire contract with the kiara-edge client (implemented in Rust there):
    POST /internal/gpu/lease  {id, model, ram_mb, vram_mb, ttl_s}
        -> 200 {lease_id} | 503 {error:{retry_after_s}}
    DELETE /internal/gpu/lease/{id} -> 204
    GET /internal/gpu/status -> {vram_total_mb, vram_free_mb, ...}
    POST /internal/evict (edge -> runtime, edge_token auth)

Tests stub EdgeClient in place — no HTTP, no GPU.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable

from PIL import Image

from meshserver.adapters.image_base import ImageAdapter, ImageGenOpts, ImageGenResult
from meshserver.config import ServerConfig
from meshserver.edge_client import EdgeLeaseRefused, EdgeUnavailableError
from meshserver.jobs import JobManager, MeshJob
from meshserver.registry import Registry
from meshserver.schemas import GenParams, ImageGenParams


class OkImgAdapter(ImageAdapter):
    id = "ok-img"
    name = "OK image"
    device = "cpu"
    backend = "test"
    est_mem_mb = 512
    vram_need_mb = 1024

    @classmethod
    def available(cls, cfg) -> bool:
        return True

    def __init__(self, cfg=None) -> None:
        self.cfg = cfg
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def generate(
        self,
        opts: ImageGenOpts,
        progress: Callable[[float, str], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> ImageGenResult:
        return ImageGenResult(
            images=[Image.new("RGB", (32, 32))],
            model=self.id,
            backend="test",
            seed=opts.seed,
        )


class _FakeEdge:
    """In-memory stand-in for the edge's /internal/gpu/* surface."""

    def __init__(self, *, vram_free: float = 32000.0, refuse: bool = False) -> None:
        self.vram_free = vram_free
        self.refuse = refuse
        self.leases: dict[str, dict] = {}
        self.closed = False

    def gpu_status(self) -> dict:
        committed = sum(l["vram_mb"] for l in self.leases.values())
        return {
            "vram_total_mb": 32607.0,
            "vram_free_mb": self.vram_free - committed,
            "committed_vram_mb": committed,
            "leases": list(self.leases),
        }

    def acquire(self, entry_id, *, model, ram_mb, vram_mb, ttl_s) -> str:
        if self.refuse:
            raise EdgeLeaseRefused("insufficient")
        self.leases[entry_id] = {
            "model": model,
            "ram_mb": ram_mb,
            "vram_mb": vram_mb,
            "ttl_s": ttl_s,
        }
        return entry_id

    def release(self, lease_id: str) -> None:
        self.leases.pop(lease_id, None)

    def close(self) -> None:
        self.closed = True


def _manager(
    tmp_path, *, edge: _FakeEdge | None = None, gen_only: bool = True, **cfg_kw
):
    cfg = ServerConfig(
        fake=False,
        job_dir=tmp_path / "jobs",
        gen_only=gen_only,
        edge_url="http://127.0.0.1:9999" if edge is not None else "",
        edge_token="tok" if edge is not None else "",
        jobs_subprocess=True,
        **cfg_kw,
    )
    cfg.job_dir.mkdir(parents=True, exist_ok=True)
    reg = Registry(cfg)
    reg._classes = [OkImgAdapter]
    mgr = JobManager(cfg, reg)
    if edge is not None:
        mgr._edge = edge
    return mgr, reg


def test_gen_only_hides_llm_catalog(tmp_path):
    cfg = ServerConfig(fake=False, job_dir=tmp_path / "jobs", gen_only=True)
    reg = Registry(cfg)
    # gen_only -> llm family catalog is empty by construction
    assert reg._llm_classes == []


def test_vram_free_consults_edge_status(tmp_path):
    mgr, _ = _manager(tmp_path, edge=_FakeEdge(vram_free=10000.0))
    assert mgr._vram_free_effective(set()) == 10000.0


def test_vram_free_refuses_when_edge_unreachable(tmp_path):
    class DeadEdge(_FakeEdge):
        def gpu_status(self):
            raise EdgeUnavailableError("connection refused")

        def acquire(self, entry_id, *, model, ram_mb, vram_mb, ttl_s):
            raise EdgeUnavailableError("connection refused")

    mgr, _ = _manager(tmp_path, edge=DeadEdge())
    assert mgr._vram_free_effective(set()) == -1.0
    # admission defers to the lease gate — which refuses honestly on an
    # unreachable edge (the job requeues "waiting for memory")
    assert mgr._lease_acquire("job:x", "ok-img", ttl_s=60) is False


def test_admit_resolved_passes_with_edge_budget(tmp_path):
    mgr, _ = _manager(tmp_path, edge=_FakeEdge(vram_free=32000.0))
    assert mgr.admit_resolved("ok-img") is True


def test_job_lease_lifecycle_cold_dispatch(tmp_path, monkeypatch):
    """Lease is acquired at dispatch and released at job end (cold path)."""
    edge = _FakeEdge()
    mgr, _ = _manager(tmp_path, edge=edge, warm_workers=False)

    class _StubProc:
        pid = 2**30  # implausible — killpg must never reach a real group

        def __init__(self) -> None:
            self.returncode = None

        async def wait(self):
            return self.returncode

        def kill(self):
            self.returncode = -9

    async def _spawn(*a, **k):
        return _StubProc()

    async def _watch(proc, job, work):
        (work / "img_0.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (work / "result.json").write_text(
            json.dumps({"model": "ok-img", "backend": "test", "seed": 1})
        )
        # the lease must be held while the child runs
        assert f"job:{job.id}" in edge.leases
        proc.returncode = 0
        return None, 10.0

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _spawn)
    mgr._watch_gen_proc = _watch

    async def go():
        job = await mgr.submit_image(ImageGenParams(model="ok-img", prompt="x"))
        job.resolved_model = "ok-img"
        await mgr._run_job_proc(job)
        return mgr.jobs[job.id]

    job = asyncio.run(go())
    assert job.status == "succeeded"
    assert edge.leases == {}  # released at job end


def test_job_requeues_on_lease_refusal(tmp_path):
    edge = _FakeEdge(refuse=True)
    mgr, _ = _manager(tmp_path, edge=edge)

    async def go():
        job = await mgr.submit_image(ImageGenParams(model="ok-img", prompt="x"))
        job.resolved_model = "ok-img"
        mgr._queue.remove(job.id)  # mirror _pick_next taking it
        await mgr._run_job_proc(job)
        return job

    job = asyncio.run(go())
    assert job.status == "queued"
    assert job.message == "waiting for memory"
    assert job.id in mgr._queue  # back at the front for the next round


def test_warm_spawn_takes_lifetime_lease(tmp_path, monkeypatch):
    edge = _FakeEdge()
    mgr, _ = _manager(tmp_path, edge=edge)

    class _Reader:
        """'ready' once, then EOF so the reader task terminates."""

        def __init__(self) -> None:
            self._sent = False

        async def readline(self):
            if self._sent:
                return b""
            self._sent = True
            await asyncio.sleep(0.01)
            return b"ready\n"

    class _WarmProc:
        pid = 2**30

        def __init__(self):
            self.returncode = None
            self.stdin = None
            self.stdout = _Reader()

        async def wait(self):
            return 0

    async def _spawn(*a, **k):
        return _WarmProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _spawn)
    job = MeshJob("j1", GenParams(model="ok-img"), [])
    job.resolved_model = "ok-img"

    async def go():
        warm = await mgr._spawn_warm(job)
        assert warm is not None
        assert "warm:ok-img" in edge.leases
        # mark the child exited so _drop_warm skips the killpg path
        warm.proc.returncode = 0
        await mgr._drop_warm(warm)

    asyncio.run(go())
    assert edge.leases == {}


def test_evict_endpoint_drops_idle_and_auth(tmp_path):
    """POST /internal/evict requires the edge token (not client keys) and
    drops idle warm workers + in-process residents."""
    from fastapi.testclient import TestClient

    from meshserver.app import create_app

    cfg = ServerConfig(
        fake=False,
        job_dir=tmp_path / "jobs",
        gen_only=True,
        edge_token="edge-secret",
        api_keys=("client-key",),
    )
    app = create_app(cfg)
    with TestClient(app) as c:
        # no auth -> 401
        assert c.post("/internal/evict").status_code == 401
        # client api key must NOT reach the control plane
        r = c.post("/internal/evict", headers={"authorization": "Bearer client-key"})
        assert r.status_code == 401
        # the edge token works
        r = c.post("/internal/evict", headers={"authorization": "Bearer edge-secret"})
        assert r.status_code == 200
        assert r.json() == {"dropped_warm": [], "unloaded": []}


def test_gen_only_blocks_llm_routes(tmp_path):
    from fastapi.testclient import TestClient

    from meshserver.app import create_app

    cfg = ServerConfig(fake=False, job_dir=tmp_path / "jobs", gen_only=True)
    app = create_app(cfg)
    with TestClient(app) as c:
        r = c.post(
            "/v1/chat/completions",
            json={"model": "x", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 404
        assert "gen-only" in r.json()["error"]["message"]
        r = c.post("/v1/embeddings", json={"model": "x", "input": "y"})
        assert r.status_code == 404
        r = c.post("/v1/models/register", json={"repo": "a/b"})
        assert r.status_code == 404


def test_unmanaged_mode_keeps_local_probe(tmp_path, monkeypatch):
    """edge_url unset -> the legacy local free_vram probe still runs."""
    mgr, _ = _manager(tmp_path, edge=None)
    assert mgr._edge is None
    monkeypatch.setattr("meshserver.jobs.free_vram_mb", lambda: 25000.0)
    monkeypatch.setattr("meshserver.jobs.total_vram_mb", lambda: 32607.0)
    val = mgr._vram_free_effective(set())
    assert val is not None and val <= 25000.0
