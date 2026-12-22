"""Catalog suitability filtering: platform affinity + memory fit.

The settings model list must only offer what THIS host can actually run —
an mlx adapter on a cuda box is clutter, a 70 GB model on a 32 GB card is
a broken promise. Both axes are static facts (declared affinity, hardware
capacity), never the momentary deps situation — download buttons exist
precisely for suitable-but-not-yet-installed models.

Tests use synthetic adapter classes so they are independent of the host
platform's built-in catalog and of any machine-local download state.
"""

from __future__ import annotations

import pytest

from meshserver.adapters.base import MeshAdapter
from meshserver.config import ServerConfig
from meshserver.registry import Registry, host_capabilities


def _adapter(
    id: str,
    platforms: tuple[str, ...] | None,
    est_mb: int | None,
    kind: str = "mesh",
    vram_need_mb: int | None = None,
) -> type:
    """Minimal synthetic adapter class carrying exactly the filter inputs."""
    attrs = {
        "id": id,
        "name": id,
        "device": "cpu",
        "backend": "test",
        "kind": kind,
        "platforms": platforms,
        "est_mem_mb": est_mb,
        "license_note": "",
        "available": classmethod(lambda cls, cfg: False),
        "generate": lambda self, images, opts, progress=None: None,
    }
    if vram_need_mb is not None:
        attrs["vram_need_mb"] = classmethod(lambda cls, cfg, v=vram_need_mb: v)
    return type(f"A_{id}", (MeshAdapter,), attrs)


@pytest.fixture()
def registry(tmp_path):
    cfg = ServerConfig(fake=False, model_dir=tmp_path, job_dir=tmp_path / "jobs")
    reg = Registry(cfg)
    reg._classes = [
        _adapter("mlx-only-mesh", ("mlx",), 10000),
        _adapter("mps-rocm-mesh", ("mps", "rocm"), 10000),
        _adapter("cuda-only-mesh", ("cuda",), 20000),
        _adapter("cuda-rocm-mesh", ("cuda", "rocm"), 10000),
        _adapter("omni-mesh", ("mps", "cuda", "rocm"), 14000),
        _adapter("universal-mesh", None, 5000),
        _adapter("huge-cuda-mesh", ("cuda",), 44000),
        _adapter("no-est-mesh", ("cuda",), None),
        # offload-tier shape: 44 GB RAM footprint but only 12 GB resident
        # VRAM peak — trellis2's real profile; must not be judged by the
        # RAM number alone
        _adapter("offload-mesh", ("cuda",), 44000, vram_need_mb=12000),
    ]
    reg._llm_classes = [
        _adapter("small-univ-llm", None, 6000, kind="llm"),
        _adapter("big-univ-llm", None, 22000, kind="llm"),
        _adapter("huge-univ-llm", None, 70000, kind="llm"),
        _adapter("mlx-llm", ("mlx",), 16000, kind="llm"),
    ]
    return reg


def _ids(models) -> set[str]:
    return {m.id for m in models}


def _set_host(monkeypatch, reg: Registry, device: str, mem_mb, vram_mb):
    monkeypatch.setattr(reg, "device", device)
    monkeypatch.setattr(
        "meshserver.memory.host_memory_totals", lambda: (mem_mb, vram_mb)
    )


@pytest.fixture()
def linux_host(monkeypatch):
    """Non-darwin platform facts — the structural arm64-mac rule must not
    fire inside cuda/rocm/cpu matrix tests running on a developer mac."""
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")


# -- host capability matrix ------------------------------------------------ #


def test_cuda_host_capabilities(linux_host):
    assert host_capabilities("cuda") == frozenset({"cuda", "cpu"})


def test_rocm_host_never_gets_nvidia_cuda(linux_host):
    caps = host_capabilities("rocm")
    assert "cuda" not in caps
    assert "rocm" in caps and "cpu" in caps


def test_darwin_arm64_is_structural_not_framework_dependent(monkeypatch):
    """An arm64 mac can run mlx/mps models even when neither mlx nor torch
    is importable in the server venv yet — the frameworks are installable,
    which is the entire point of a download catalog."""
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    # the detected device label doesn't matter — structural facts win
    assert host_capabilities("cpu") == frozenset({"mlx", "mps", "cpu"})
    assert host_capabilities("mlx") == frozenset({"mlx", "mps", "cpu"})


def test_cpu_host_is_cpu_only(linux_host):
    assert host_capabilities("cpu") == frozenset({"cpu"})


# -- platform filtering ------------------------------------------------------ #


def test_cuda_host_hides_apple_only(monkeypatch, registry, linux_host):
    _set_host(monkeypatch, registry, "cuda", mem_mb=64000, vram_mb=32768)
    ids = _ids(registry.models())
    assert "mlx-only-mesh" not in ids
    assert "mps-rocm-mesh" not in ids  # ROCm cuda-namespace is not NVIDIA
    assert "mlx-llm" not in ids
    assert "cuda-only-mesh" in ids
    assert "cuda-rocm-mesh" in ids
    assert "omni-mesh" in ids
    assert "universal-mesh" in ids
    assert "small-univ-llm" in ids


def test_rocm_host_matrix(monkeypatch, registry, linux_host):
    _set_host(monkeypatch, registry, "rocm", mem_mb=64000, vram_mb=32768)
    ids = _ids(registry.models())
    assert "cuda-only-mesh" not in ids  # NVIDIA silicon only
    assert "cuda-rocm-mesh" in ids  # torch cuda-namespace covers ROCm
    assert "mps-rocm-mesh" in ids
    assert "mlx-only-mesh" not in ids


def test_darwin_host_matrix(monkeypatch, registry):
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    _set_host(monkeypatch, registry, "mlx", mem_mb=128000, vram_mb=None)
    ids = _ids(registry.models())
    assert "cuda-only-mesh" not in ids
    assert "cuda-rocm-mesh" not in ids  # no cuda silicon on a mac — rocm≠mac
    assert "mlx-only-mesh" in ids
    assert "mps-rocm-mesh" in ids
    assert "omni-mesh" in ids
    assert "mlx-llm" in ids


def test_cpu_host_matrix(monkeypatch, registry, linux_host):
    _set_host(monkeypatch, registry, "cpu", mem_mb=64000, vram_mb=None)
    ids = _ids(registry.models())
    assert "cuda-only-mesh" not in ids
    assert "mlx-only-mesh" not in ids
    assert "omni-mesh" not in ids
    assert "universal-mesh" in ids
    assert "small-univ-llm" in ids


# -- memory-fit filtering ---------------------------------------------------- #


def test_oversized_hidden_on_small_vram(monkeypatch, registry, linux_host):
    _set_host(monkeypatch, registry, "cuda", mem_mb=64000, vram_mb=32768)
    ids = _ids(registry.models())
    assert "huge-cuda-mesh" not in ids  # 44 GB > 32 GB card
    assert "huge-univ-llm" not in ids  # 70 GB fits neither vram nor ram
    assert "cuda-only-mesh" in ids  # 20 GB fits
    assert "big-univ-llm" in ids  # 22 GB fits vram


def test_oversized_visible_on_big_hardware(monkeypatch, registry, linux_host):
    _set_host(monkeypatch, registry, "cuda", mem_mb=256000, vram_mb=80000)
    ids = _ids(registry.models())
    assert "huge-cuda-mesh" in ids
    assert "huge-univ-llm" in ids


def test_universal_model_uses_best_available_budget(monkeypatch, registry, linux_host):
    """llama.cpp-style universal models run on vram OR ram — too big for
    the card but fitting host memory must stay visible (slow, but real)."""
    _set_host(monkeypatch, registry, "cuda", mem_mb=64000, vram_mb=8192)
    ids = _ids(registry.models())
    assert "big-univ-llm" in ids  # 22 GB > 8 GB vram but < 64 GB ram
    assert "cuda-only-mesh" not in ids  # strict vram budget — no ram escape


def test_unknown_telemetry_keeps_visible(monkeypatch, registry, linux_host):
    """No probes, no judgement — hiding on missing data would be guesswork."""
    _set_host(monkeypatch, registry, "cuda", mem_mb=None, vram_mb=None)
    ids = _ids(registry.models())
    assert "cuda-only-mesh" in ids
    assert "huge-cuda-mesh" in ids


def test_no_estimate_keeps_visible(monkeypatch, registry, linux_host):
    _set_host(monkeypatch, registry, "cuda", mem_mb=64000, vram_mb=32768)
    ids = _ids(registry.models())
    assert "no-est-mesh" in ids


# -- management escape -------------------------------------------------------- #


def test_loaded_unsuitable_model_stays_visible(monkeypatch, registry, linux_host):
    """What already occupies disk/memory must remain operable —
    hidden-and-undeletable is the worst of both worlds."""
    _set_host(monkeypatch, registry, "cuda", mem_mb=64000, vram_mb=8192)
    cls = next(c for c in registry._classes if c.id == "huge-cuda-mesh")
    inst = cls(registry.cfg)
    inst._loaded = True
    registry._instances[cls.id] = inst
    ids = _ids(registry.models())
    assert "huge-cuda-mesh" in ids  # only because it is loaded


# -- per-tier resource fit ----------------------------------------------------- #


def test_offload_adapter_judged_by_vram_need_not_rss(monkeypatch, registry, linux_host):
    """est_mem_mb is the RAM footprint (offloaded weights park in host
    memory); the VRAM gate is vram_need_mb. A 44 GB-RSS adapter needing
    12 GB VRAM fits a 32 GB card — comparing RAM against VRAM was the
    original wrong-resource bug."""
    _set_host(monkeypatch, registry, "cuda", mem_mb=64000, vram_mb=32768)
    ids = _ids(registry.models())
    assert "offload-mesh" in ids
    row = next(m for m in registry.models() if m.id == "offload-mesh")
    assert row.fits_machine is True
    assert row.vram_need_mb == 12000


def test_offload_adapter_ram_side_still_gates(monkeypatch, registry, linux_host):
    """Offload needs BOTH resources — a 44 GB-RSS worker cannot run on a
    16 GB-RAM host however small the VRAM peak."""
    _set_host(monkeypatch, registry, "cuda", mem_mb=16000, vram_mb=32768)
    ids = _ids(registry.models())
    assert "offload-mesh" not in ids


def test_offload_adapter_vram_too_small_still_hidden(monkeypatch, registry, linux_host):
    _set_host(monkeypatch, registry, "cuda", mem_mb=64000, vram_mb=8192)
    ids = _ids(registry.models())
    assert "offload-mesh" not in ids  # 12 GB need > 8 GB card
    assert "universal-mesh" in ids  # cpu-tier ram escape still applies


# -- real-catalog invariants ---------------------------------------------------- #


def test_real_catalog_adapters_declare_sane_affinity():
    """The curated catalog must not silently regress to undeclared/universal
    affinity on platform-bound adapters — a missing declaration reintroduces
    the exact clutter this filter exists to remove."""
    from meshserver.adapters.hunyuan3d21_mlx import Hunyuan3D21MlxAdapter
    from meshserver.adapters.step1x_3d import Step1X3DAdapter
    from meshserver.adapters.trellis2_cuda import Trellis2Adapter

    assert Hunyuan3D21MlxAdapter.platforms == ("mlx",)
    assert Trellis2Adapter.platforms == ("cuda",)
    assert Step1X3DAdapter.platforms == ("cuda",)


# -- nvidia-smi vram probe fallback ----------------------------------------- #


def test_nvidia_smi_parser_happy_path(monkeypatch):
    import subprocess as sp

    from meshserver import memory as mem_mod

    class FakeProc:
        returncode = 0
        stdout = "28414, 32607\n"

    monkeypatch.setattr(sp, "run", lambda *a, **kw: FakeProc())
    free, total = mem_mod._vram_info_nvidia_smi()
    assert total == 32607
    assert free == 32607 - 28414


def test_nvidia_smi_parser_failure_is_none(monkeypatch):
    import subprocess as sp

    from meshserver import memory as mem_mod

    class FakeProc:
        returncode = 9
        stdout = ""

    monkeypatch.setattr(sp, "run", lambda *a, **kw: FakeProc())
    assert mem_mod._vram_info_nvidia_smi() is None

    def boom(*a, **kw):
        raise FileNotFoundError("no nvidia-smi")

    monkeypatch.setattr(sp, "run", boom)
    assert mem_mod._vram_info_nvidia_smi() is None


# ── OpenAI discovery shape (data[]) must honour the same filter ─────────────


def _llm_adapter(id: str, platforms: tuple[str, ...] | None, est_mb: int) -> type:
    """Duck-typed llm class with the attrs llm_models/openai_models read."""
    attrs = {
        "id": id,
        "name": id,
        "device": "cpu",
        "backend": "test",
        "kind": "llm",
        "platforms": platforms,
        "est_mem_mb": est_mb,
        "license_note": "",
        "context_len": 8192,
        "supports_vision": False,
        "supports_tools": True,
        "available": classmethod(lambda cls, cfg: False),
        "generate": lambda self, images, opts, progress=None: None,
        "per_request_ctx": classmethod(lambda cls, cfg, served: served),
    }
    return type(f"L_{id}", (MeshAdapter,), attrs)


@pytest.mark.anyio()
async def test_openai_data_shape_skips_filtered_models(monkeypatch, registry, linux_host):
    """data[] is the serving surface: a model the catalog filter hides —
    wrong platform or too big — must be undiscoverable there too, in both
    the llm entries and the image entries."""
    from meshserver.llm_proxy import llm_models
    from meshserver.openai_compat import openai_models

    _set_host(monkeypatch, registry, "cuda", 64000.0, 32000.0)
    monkeypatch.setattr("meshserver.registry.platform.system", lambda: "Linux")
    registry._llm_classes = [
        _llm_adapter("univ-llm", None, 6000),
        _llm_adapter("mlx-llm", ("mlx",), 8000),
        _llm_adapter("huge-llm", None, 90000),
    ]
    # both image adapters report available — even a DOWNLOADED wrong-platform
    # model must stay out of the serving discovery: the management catalog's
    # escape hatch exists so the admin can see and delete it, never so a
    # client can invoke it
    img_cuda = _adapter("cuda-img", ("cuda",), 8000, kind="image")
    img_cuda.available = classmethod(lambda cls, cfg: True)
    img_mlx = _adapter("mlx-img", ("mlx",), 8000, kind="image")
    img_mlx.available = classmethod(lambda cls, cfg: True)
    registry._classes = [img_cuda, img_mlx]

    llm_data = (await llm_models(registry))["data"]
    llm_ids = {e["id"] for e in llm_data}
    assert "univ-llm" in llm_ids
    assert "mlx-llm" not in llm_ids  # wrong platform
    assert "huge-llm" not in llm_ids  # exceeds every budget

    data = (await openai_models(registry))["data"]
    img_ids = {e["id"] for e in data if not e.get("alias")}
    assert "cuda-img" in img_ids
    assert "mlx-img" not in img_ids


@pytest.mark.anyio()
async def test_openai_data_shape_without_catalog_lists_everything(monkeypatch):
    """No models() method on the registry is NO filter authority — legacy
    doubles and minimal registries must not go silent."""

    class BareReg:
        pass

    reg = BareReg()
    reg._llm_classes = [_llm_adapter("duck-llm", ("mlx",), 8000)]
    reg._classes = []
    reg.cfg = None

    from meshserver.llm_proxy import llm_models

    ids = {e["id"] for e in (await llm_models(reg))["data"]}
    assert "duck-llm" in ids


@pytest.mark.anyio()
async def test_fake_adapters_never_servable(monkeypatch, registry, linux_host):
    """Test fixtures carry no platforms restriction, so the affinity filter
    alone would wave them through — but a fake is unservable BY DEFINITION
    in production, in the management catalog and the discovery alike."""
    from meshserver.openai_compat import openai_models

    _set_host(monkeypatch, registry, "cuda", 64000.0, 32000.0)
    monkeypatch.setattr("meshserver.registry.platform.system", lambda: "Linux")
    fake_img = _adapter("fake-image", None, 100, kind="image")
    fake_img.available = classmethod(lambda cls, cfg: True)
    registry._classes = [fake_img]
    registry._llm_classes = []
    registry.cfg.fake = False

    assert registry.catalog_suitable(fake_img) is False
    ids = {e["id"] for e in (await openai_models(registry))["data"]}
    assert "fake-image" not in ids
