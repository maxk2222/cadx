"""Microsoft TRELLIS.2-4B (CUDA) — geometry only (shape stage, no PBR bake).

Install (on a CUDA box, >=24 GB VRAM recommended):
    git clone -b main https://github.com/microsoft/TRELLIS.2.git --recursive
    . TRELLIS.2/setup.sh --new-env --basic --flash-attn --cumesh --o-voxel --flexgemm
    huggingface-cli download microsoft/TRELLIS.2-4B

License: MIT. NVIDIA CUDA only — flash-attn/CuMesh/spconv/o-voxel have no
viable ROCm build; on HIP torch (`torch.version.hip` set) this adapter stays
unavailable and the registry falls back to TripoSG.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any

from PIL import Image

from meshserver.adapters.base import (
    AdapterGenResult,
    GenOpts,
    MeshAdapter,
    hard_unload,
    missing,
)
from meshserver.adapters.hunyuan3d21_mlx import _to_trimesh
from meshserver.torch_util import is_rocm


def _cuda_ok() -> bool:
    try:
        import torch

        # torch.cuda.is_available() is also True on ROCm — require a real
        # NVIDIA build (no HIP) since all TRELLIS.2 extensions are CUDA-only
        return bool(torch.cuda.is_available()) and not is_rocm()
    except Exception:
        return False


_REMBG_ENV = "MESH_TRELLIS_REMBG"  # operator override for the rembg repo id
_REMBG_OPEN = "ZhengPeng7/BiRefNet"  # public equivalent of gated briaai/RMBG-2.0


def _ungate_rembg() -> None:
    """Upstream pipeline.json pins the gated briaai/RMBG-2.0 for background
    removal — without a licence the whole adapter 403s at load. Route the
    BiRefNet class through the public ZhengPeng7/BiRefNet (or MESH_TRELLIS_REMBG
    outright) by shadowing the attribute before from_pretrained resolves it."""
    from trellis2.pipelines import rembg

    orig = rembg.BiRefNet
    if getattr(orig, "_ungated", False):
        return
    override = os.environ.get(_REMBG_ENV, "").strip()

    def _open(*args: Any, **kwargs: Any) -> Any:
        name = str(kwargs.get("model_name") or "")
        if override or name.startswith("briaai/"):
            kwargs = dict(kwargs, model_name=override or _REMBG_OPEN)
        return orig(*args, **kwargs)

    _open._ungated = True  # type: ignore[attr-defined]
    rembg.BiRefNet = _open


class Trellis2Adapter(MeshAdapter):
    id = "trellis2"
    name = "TRELLIS.2-4B (CUDA, shape only)"
    device = "cuda"
    platforms = ("cuda",)
    backend = "trellis2"
    supports_multiview = False
    max_images = 1
    license_note = "MIT"
    # measured on a 62 GB host: the low_vram pipeline keeps fp16 weights +
    # conditioning models host-side and peaked at ~37 GB RSS — the RSS
    # watcher kills at max(job_max_rss_mb, est*1.3), so the estimate must
    # cover the real footprint or the job dies at ~86%
    est_mem_mb = 32000
    # ...but only ~10.4 GB ever lands on the card (weights stay on the host
    # between stages in low_vram) — without a separate vram_need_mb the VRAM
    # admission would demand the full 32 GB and refuse on a 32 GB card
    vram_need_mb = 12000

    @classmethod
    def available(cls, cfg: Any) -> bool:
        try:
            from trellis2.pipelines import Trellis2ImageTo3DPipeline  # noqa: F401
        except Exception:
            return False
        return _cuda_ok()

    def load(self) -> None:
        try:
            import torch
            from trellis2.pipelines import Trellis2ImageTo3DPipeline
        except Exception as e:  # pragma: no cover
            missing(type(self), str(e))
        _ungate_rembg()
        self._pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
        self._pipe.cuda()
        self._torch = torch
        self._loaded = True

    def unload(self) -> None:
        self._pipe = None
        with contextlib.suppress(Exception):
            self._torch.cuda.empty_cache()
        hard_unload()
        self._loaded = False

    def generate(
        self,
        images: list[Image.Image],
        opts: GenOpts,
        progress=None,
        cancelled=None,
    ) -> AdapterGenResult:
        if not self._loaded:
            self.load()
        if progress:
            progress(0.05, "running TRELLIS.2 (CUDA)")
        with self._torch.no_grad():
            # pipeline.run returns [mesh] — the SparseMesh exposes
            # vertices/faces (plus PBR attrs we deliberately drop: geometry only)
            res = self._pipe.run(images[0])
        out = res[0] if isinstance(res, (list, tuple)) else res
        mesh = _to_trimesh(out)
        if progress:
            progress(0.9, "mesh extracted")
        return AdapterGenResult(
            mesh=mesh,
            model=self.id,
            backend=self.backend,
            seed=opts.seed,
            resolution=opts.resolution,
        )
