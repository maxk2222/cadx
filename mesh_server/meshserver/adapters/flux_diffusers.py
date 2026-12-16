"""FLUX.1-schnell text-to-image via diffusers (CUDA, ROCm).

Install:
    pip install 'meshserver[image-torch]'
Weights are pulled from HF on first load (black-forest-labs/FLUX.1-schnell,
Apache-2.0, ungated — no HF token required).

Memory ladder (config cuda_offload): 'none' keeps all ~34 GB resident
(transformer ~24 + T5-XXL ~9.4 + CLIP/VAE, bf16); 'model' moves each
pipeline stage between RAM and VRAM (peak = transformer, ~26 GB);
'sequential' streams per-module (~8 GB, slowest). 'auto' resolves the
fastest tier that fits the card's total VRAM (see image_base.resolve_offload).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

from PIL import Image

from meshserver.adapters.base import hard_unload, missing
from meshserver.adapters.image_base import (
    ImageAdapter,
    ImageGenOpts,
    ImageGenResult,
    bnb_quant_config,
    offload_peak_mb,
    quant_tiers,
    resolve_offload,
)
from meshserver.torch_util import TorchDevice


def _cuda_ok() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class FluxSchnellAdapter(ImageAdapter):
    id = "flux-schnell"
    name = "FLUX.1-schnell (diffusers)"
    device = TorchDevice("cuda")  # reports rocm on HIP builds
    platforms = ("cuda", "rocm")
    backend = "diffusers"
    license_note = "Apache-2.0 (FLUX.1-schnell)"
    default_size = 768
    max_count = 4
    max_side = 1024
    supports_edit: ClassVar[bool] = True  # img2img via FluxImg2ImgPipeline.from_pipe
    # worker RSS: offloaded weights stay resident in host RAM (~34 GB bf16)
    est_mem_mb = 34000
    # VRAM peaks per offload tier — admission + auto-resolution; bnb8
    # quantization shrinks transformer 24→12 GB and T5 9.4→5 GB so 'none'
    # becomes honest on 32 GB cards
    _OFFLOAD_MB: ClassVar[dict[str, int]] = {
        "none": 34000,
        "model": 26000,
        "sequential": 8000,
    }
    _OFFLOAD_MB_Q: ClassVar[dict[str, int]] = {
        "none": 19000,
        "model": 16000,
        "sequential": 8000,
    }

    @classmethod
    def vram_need_mb(cls, cfg: Any) -> int:
        from meshserver.memory import total_vram_mb

        return offload_peak_mb(
            cfg, total_vram_mb(), quant_tiers(cfg, cls._OFFLOAD_MB, cls._OFFLOAD_MB_Q)
        )

    @classmethod
    def available(cls, cfg: Any) -> bool:
        try:
            from diffusers import FluxPipeline  # noqa: F401
        except Exception:
            return False
        return _cuda_ok()

    def load(self) -> None:
        try:
            import torch
            from diffusers import FluxPipeline
        except Exception as e:  # pragma: no cover
            missing(type(self), str(e))
        self._torch = torch
        quant = bnb_quant_config(self.cfg)
        kw: dict[str, Any] = {
            "torch_dtype": torch.bfloat16,
            "cache_dir": str(self.cfg.model_dir),
        }
        if quant is not None:
            # component-level quantization: transformer + T5 via bnb —
            # VAE/CLIP stay bf16 (decode fidelity lives there)
            from diffusers import FluxTransformer2DModel
            from transformers import T5EncoderModel

            transformer = FluxTransformer2DModel.from_pretrained(
                "black-forest-labs/FLUX.1-schnell",
                subfolder="transformer",
                quantization_config=quant,
                **kw,
            )
            text_encoder_2 = T5EncoderModel.from_pretrained(
                "black-forest-labs/FLUX.1-schnell",
                subfolder="text_encoder_2",
                quantization_config=quant,
                **kw,
            )
            pipe = FluxPipeline.from_pretrained(
                "black-forest-labs/FLUX.1-schnell",
                transformer=transformer,
                text_encoder_2=text_encoder_2,
                **kw,
            )
        else:
            pipe = FluxPipeline.from_pretrained(
                "black-forest-labs/FLUX.1-schnell", **kw
            )
        offload = resolve_offload(
            self.cfg,
            torch.cuda.get_device_properties(0).total_memory / 1e6,
            quant_tiers(self.cfg, self._OFFLOAD_MB, self._OFFLOAD_MB_Q),
        )
        if offload == "model":
            pipe.enable_model_cpu_offload()
        elif offload == "sequential":
            pipe.enable_sequential_cpu_offload()
        else:
            pipe = pipe.to("cuda")
        self._pipe = pipe
        self._loaded = True

    def _edit_pipe(self) -> Any:
        """img2img pipeline sharing the txt2img weights (no extra VRAM)."""
        if getattr(self, "_pipe_edit", None) is None:
            from diffusers import FluxImg2ImgPipeline

            # from_pipe defaults torch_dtype to float32 — without an explicit
            # dtype it upcasts VAE/CLIP and the fp32 VAE encoder then crashes
            # on the bf16 image tensor (quantized modules can't convert anyway)
            self._pipe_edit = FluxImg2ImgPipeline.from_pipe(
                self._pipe, torch_dtype=self._torch.bfloat16
            )
        return self._pipe_edit

    def unload(self) -> None:
        self._pipe = None
        self._pipe_edit = None
        self._loaded = False
        hard_unload()

    def generate(
        self,
        opts: ImageGenOpts,
        progress: Callable[[float, str], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> ImageGenResult:
        if not self._loaded:
            self.load()
        torch = self._torch
        images = []
        for i in range(max(1, opts.count)):
            if cancelled is not None and cancelled():
                break
            seed = opts.seed + i * 1000
            gen = torch.Generator(device="cuda").manual_seed(seed)
            if progress:
                progress(0.1 + 0.8 * i / max(1, opts.count), f"FLUX.1-schnell image {i + 1}")
            if opts.image_path is not None:
                out = self._edit_pipe()(
                    prompt=opts.prompt,
                    negative_prompt=opts.negative or None,
                    image=Image.open(opts.image_path).convert("RGB"),
                    # schnell's distilled sigma schedule keeps the init image
                    # dominant far into the range — a recolor needs ~0.9+
                    strength=min(max(opts.image_strength or 0.9, 0.05), 0.99),
                    num_inference_steps=opts.steps or 8,
                    guidance_scale=opts.guidance if opts.guidance is not None else 0.0,
                    generator=gen,
                )
            else:
                out = self._pipe(
                    prompt=opts.prompt,
                    negative_prompt=opts.negative or None,
                    num_inference_steps=opts.steps or 4,
                    guidance_scale=opts.guidance if opts.guidance is not None else 0.0,
                    width=opts.width,
                    height=opts.height,
                    generator=gen,
                )
            images.append(out.images[0])
        return ImageGenResult(
            images=images,
            model=self.id,
            backend=self.backend,
            seed=opts.seed,
            steps=opts.steps or 4,
            guidance=opts.guidance,
        )
