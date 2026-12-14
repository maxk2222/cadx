"""machine_fit — model-catalog filtering by host memory capacity."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kiara.agent.mesh_client import MeshHealth, MeshModelInfo
from kiara.api.routers.mesh import machine_fit


def _h(**kw) -> MeshHealth:
    return MeshHealth(ok=True, device=kw.pop("device", "cuda"), **kw)


def _m(est) -> MeshModelInfo:
    return MeshModelInfo(id="m", kind="llm", est_mem_mb=est)


def test_fits_within_total_vram():
    ok, why = machine_fit(_m(18_000), _h(vram_total_mb=32_000, mem_total_mb=64_000))
    assert ok is True and why is None


def test_rejects_oversized_model_with_reason():
    ok, why = machine_fit(_m(40_000), _h(vram_total_mb=32_000))
    assert ok is False and "VRAM" in (why or "") and "40 GB" in why


def test_vram_takes_precedence_over_ram_on_cuda_hosts():
    # 50 GB model fits the 64 GB RAM but not the 24 GB card — the card rules
    ok, _why = machine_fit(_m(50_000), _h(vram_total_mb=24_000, mem_total_mb=64_000))
    assert ok is False


def test_ram_budget_when_no_vram_telemetry():
    ok, _ = machine_fit(_m(12_000), _h(device="mlx", mem_total_mb=32_000))
    assert ok is True
    ok, why = machine_fit(_m(40_000), _h(device="mlx", mem_total_mb=32_000))
    assert ok is False and "RAM" in (why or "")


def test_unknown_without_estimate_or_telemetry():
    assert machine_fit(_m(None), _h(vram_total_mb=32_000)) == (None, None)
    assert machine_fit(_m(10_000), _h()) == (None, None)
