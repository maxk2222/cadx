"""LLM adapter for vLLM: `vllm serve` subprocess (OpenAI-compatible).

Third LLM backend next to llama.cpp (GGUF) and mlx-lm — serves safetensors
checkpoints (BF16/FP8/NVFP4 incl. ModelOpt/compressed-tensors) on CUDA.
NVFP4 runs a real FP4 kernel on Blackwell (sm_120), not an emulation.

Server resolution order:
    1. cfg.vllm_bin (explicit vllm CLI path — install_llm_vllm.sh points it
       at mesh_server/.venv-vllm/bin/vllm)
    2. vllm / vllm.exe on PATH
    3. python -m vllm.entrypoints.openai.api_server when vllm is importable
       in the shared env (different argv shape: --model flag, no 'serve')

Weights are HF snapshots via ``snapshot_download`` — ``downloaded()``
probes the local cache only (config.json + a real safetensors file, same
honesty level as the mlx path).

Tool calls NEED the server-side parser flags (--enable-auto-tool-choice
--tool-call-parser …) or the model emits raw text; reasoning needs NO
--reasoning-parser — the proxy splits <think> tags into reasoning_content
itself (and skipping the flag sidesteps the sm_120+NVFP4 init segfault,
vllm#66423).
"""

from __future__ import annotations

import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Any

from meshserver.adapters.llm_base import (
    _HELP_TEXT_CACHE,
    DownloadProgressFn,
    LlmAdapter,
    _accepts_kwarg,
    _CacheGrowthWatcher,
    _module_importable,
    _server_flags,
    dir_size_bytes,
    hf_repo_cache_dir,
    progress_tqdm,
)
from meshserver.logging import get_logger

log = get_logger(__name__)

# tool-call parser preference order — first name found in `vllm serve
# --help` wins; qwen3_xml is what the Qwen3.8 field reports settled on
_TOOL_PARSERS = ("qwen3_xml", "qwen3_coder", "hermes")

# vLLM kv-cache dtypes we pass through verbatim — llama quant names
# (q4_0/q8_0) are NOT valid here and must never be mapped silently
_KV_DTYPES = {"fp8", "fp8_e4m3", "fp8_e5m2", "fp8_inc", "int8"}


def _vget(cfg: Any, name: str, default: Any = None) -> Any:
    """cfg value via the runtime-mutable overlay when present."""
    eff = getattr(cfg, "effective", None)
    if callable(eff):
        try:
            return eff(name)
        except Exception:
            return default
    return getattr(cfg, name, default)


class VllmAdapter(LlmAdapter):
    """vLLM `serve` subprocess serving one HF safetensors repo."""

    device = "cuda"
    platforms = ("cuda",)
    backend = "vllm"
    # factory-set knobs
    quant: str = ""  # checkpoint quant label ("nvfp4", "fp8", …)
    gpu_util: float = 0.0  # 0 → cfg.vllm_gpu_util
    mamba_align: bool = False  # hybrid linear-attention arch → --mamba-cache-mode align
    mtp: bool = False  # MTP draft head in checkpoint → speculative-config
    tool_parser: bool = True  # emit --enable-auto-tool-choice when probed

    # -- server resolution -------------------------------------------------- #

    @classmethod
    def _resolve_server(cls, cfg: Any) -> tuple[list[str], str] | None:
        """(argv prefix incl. subcommand, flavor) — 'serve' is the `vllm
        serve` CLI (model positional), 'module' is api_server (--model)."""
        if bin_ := str(getattr(cfg, "vllm_bin", "") or ""):
            # which() accepts absolute paths too — verifies it exists+execs
            resolved = shutil.which(bin_)
            if resolved is None:
                log.warning("llm.vllm.bin_missing", path=bin_)
                return None
            return ([resolved, "serve"], "serve")
        for name in ("vllm", "vllm.exe"):
            if p := shutil.which(name):
                return ([p, "serve"], "serve")
        # shared-env fallback — subprocess probe: importing vllm HERE would
        # drag torch + a CUDA context into the meshserver process just to
        # answer 'is it installed'
        if _module_importable(sys.executable, "vllm"):
            return (
                [sys.executable, "-m", "vllm.entrypoints.openai.api_server"],
                "module",
            )
        return None

    @classmethod
    def available(cls, cfg: Any) -> bool:
        # resolve-only: probing `vllm serve --help` imports the whole torch
        # stack (30-60s cold) — running that inside the health/models
        # snapshot path could stall a watchdog into a restart loop. The
        # flag probe stays lazy at server_argv (spawn) time where a
        # bounded wait is expected.
        if cls._resolve_server(cfg) is None:
            cls.available_error = (
                "vllm backend not installed — run "
                "mesh_server/scripts/install_llm_vllm.sh (dedicated "
                ".venv-vllm) or set MESH_LLM_VLLM_BIN"
            )
            return False
        return True

    # -- weights ------------------------------------------------------------ #

    @classmethod
    def downloaded(cls, cfg: Any) -> bool:
        """Repo present in the HF cache — config AND a real weights file;
        same partial-download guard as the mlx path."""
        if not cls.hf_repo:
            return False
        try:
            from huggingface_hub import try_to_load_from_cache

            if not isinstance(try_to_load_from_cache(cls.hf_repo, "config.json"), str):
                return False
            snapshots = hf_repo_cache_dir(cls.hf_repo) / "snapshots"
            return any(
                any(snapshots.rglob(ext)) for ext in ("*.safetensors", "*.pt", "*.bin")
            )
        except Exception:
            return False

    @classmethod
    def download_weights(
        cls,
        cfg: Any,
        progress_cb: DownloadProgressFn | None = None,
        cancel_flag: threading.Event | None = None,
    ) -> int:
        from huggingface_hub import snapshot_download

        kwargs: dict[str, Any] = {}
        watcher: _CacheGrowthWatcher | None = None
        if _accepts_kwarg(snapshot_download, "tqdm_class"):
            tcls = progress_tqdm(progress_cb, cancel_flag, cls.hf_repo)
            if tcls is not None:
                kwargs["tqdm_class"] = tcls
        elif progress_cb is not None:
            watcher = _CacheGrowthWatcher(cls.hf_repo, progress_cb)
            watcher.start()
        before = dir_size_bytes(hf_repo_cache_dir(cls.hf_repo))
        try:
            snapshot_download(cls.hf_repo, **kwargs)
        finally:
            if watcher is not None:
                watcher.stop()
        return max(0, dir_size_bytes(hf_repo_cache_dir(cls.hf_repo)) - before)

    # -- memory ledger -------------------------------------------------------- #

    @classmethod
    def admission_mem_mb(cls, cfg: Any) -> float:
        """Host-RAM admission: weights transit through RAM at load; the KV
        pool lives exclusively inside the VRAM reservation — never add
        ctx×bpt here (vLLM pre-allocates KV on the GPU only)."""
        return float(cls.est_mem_mb or 0)

    @classmethod
    def vram_need_mb(cls, cfg: Any) -> float:
        """VRAM peak: vLLM pre-allocates gpu-memory-utilization × total
        (weights + KV pool + CUDA graphs), so the honest need is exactly
        that reservation — not weights+ctx arithmetic."""
        util = float(cls.gpu_util or _vget(cfg, "vllm_gpu_util", 0.9) or 0.9)
        from meshserver.memory import total_vram_mb

        total = total_vram_mb()
        if total:
            return util * total
        # probeless fallback: weights + fp8 KV at the effective ctx
        ctx = int(_vget(cfg, "vllm_max_len", 0) or _vget(cfg, "llm_ctx", 0) or cls.context_len or 0)
        kv_bpt = int(getattr(cls, "kv_bytes_per_token", 0) or 0)
        return float(cls.est_mem_mb or 0) + ctx * kv_bpt * 0.5 / 1e6

    @classmethod
    def per_request_ctx(cls, cfg: Any, served: int) -> int:
        """vllm_max_len wins — it IS the served --max-model-len (a real
        per-request bound), independent of the shared llm_ctx knob."""
        return int(_vget(cfg, "vllm_max_len", 0) or 0) or served

    # -- server ------------------------------------------------------------- #

    def server_env(self) -> dict[str, str]:
        env = {
            "VLLM_LOGGING_LEVEL": "WARNING",
            # expandable segments cut reserved-but-unallocated fragmentation —
            # NVFP4 weights + mamba state + graphs pack tighter, and a failed
            # first engine attempt leaves less stale reservation behind
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
        # flashinfer JIT-compiles kernels not covered by the cubin cache
        # (e.g. xqa decode) at engine warmup — that needs ninja + nvcc on the
        # CHILD's PATH. The dedicated venv's bin dir carries pip-installed
        # ninja; CUDA_HOME lets nvcc live outside PATH's usual suspects.
        prepend: list[str] = []
        resolved = self._resolve_server(self.cfg)
        if resolved is not None:
            prepend.append(str(Path(resolved[0][0]).parent))
        cuda_home = os.environ.get("CUDA_HOME", "")
        if not cuda_home and Path("/usr/local/cuda/bin/nvcc").exists():
            cuda_home = "/usr/local/cuda"
        if cuda_home:
            env["CUDA_HOME"] = cuda_home
            prepend.append(str(Path(cuda_home) / "bin"))
        if prepend:
            env["PATH"] = (
                os.pathsep.join(prepend) + os.pathsep + os.environ.get("PATH", "")
            )
        return env

    def server_argv(self, port: int) -> list[str]:
        resolved = self._resolve_server(self.cfg)
        if resolved is None:
            raise RuntimeError(
                f"llm '{self.id}': no vllm binary — run install_llm_vllm.sh "
                "or set MESH_LLM_VLLM_BIN"
            )
        prefix, flavor = resolved

        def get(name: str, d: Any = None) -> Any:
            return _vget(self.cfg, name, d)

        ctx = int(get("vllm_max_len", 0) or get("llm_ctx", 0) or self.context_len or 16384)
        seqs = int(get("llm_parallel", 1) or 1)
        util = float(self.gpu_util or get("vllm_gpu_util", 0.9) or 0.9)
        argv = prefix + (
            [self.hf_repo] if flavor == "serve" else ["--model", self.hf_repo]
        )
        argv += [
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            # deterministic served id — the proxy rewrites request model
            # fields to whatever the inner server lists in /v1/models
            "--served-model-name",
            self.hf_repo or self.id,
            "--max-model-len",
            str(ctx),
            "--gpu-memory-utilization",
            str(util),
        ]
        # vLLM ≥0.34: `serve --help` prints only a config-group summary —
        # the real flags live behind --help=all. Older builds (and the
        # api_server module flavor) dump everything under --help.
        probe = [["--help=all"], ["--help"]] if flavor == "serve" else [["--help"]]
        flags = _server_flags(prefix, probe) or set()
        help_text = _HELP_TEXT_CACHE.get(" ".join(prefix), "")
        # parallel bound only when the operator explicitly slices — vLLM's
        # own default (1024, KV-bounded with preemption) is the honest
        # baseline; emitting 1 would serialize every request
        if seqs > 1 and "--max-num-seqs" in flags:
            argv += ["--max-num-seqs", str(seqs)]
        # hybrid linear-attention archs (Qwen3.8: 48/64 linear layers) —
        # without 'align' vLLM's mamba cache silently falls back to a
        # weaker mode
        if self.mamba_align and "--mamba-cache-mode" in flags:
            argv += ["--mamba-cache-mode", "align"]
        if "--enable-prefix-caching" in flags:
            argv += ["--enable-prefix-caching"]
        kv_dtype = str(get("vllm_kv_dtype", "") or "").strip()
        if not kv_dtype and self.quant == "nvfp4":
            # NVFP4 checkpoints ship k/v scales — fp8 KV is the intended
            # deployment dtype (also ~2x KV capacity vs bf16)
            kv_dtype = "fp8"
        if kv_dtype:
            if kv_dtype in _KV_DTYPES and "--kv-cache-dtype" in flags:
                argv += ["--kv-cache-dtype", kv_dtype]
            elif kv_dtype not in _KV_DTYPES:
                log.warning(
                    "llm.vllm.kv_dtype_invalid",
                    model=self.id,
                    dtype=kv_dtype,
                    hint="vllm accepts fp8*/int8 — llama quant names do not apply",
                )
        # tool calls need the server-side parser or the model emits raw
        # text — probed against --help, first known parser name wins
        if self.tool_parser and "--enable-auto-tool-choice" in flags:
            parser = next((p for p in _TOOL_PARSERS if p in help_text), "")
            if parser:
                argv += ["--enable-auto-tool-choice", "--tool-call-parser", parser]
            else:
                log.warning(
                    "llm.vllm.no_tool_parser",
                    model=self.id,
                    hint="no known tool-call parser in --help — tool calls "
                    "will arrive as raw text",
                )
        # MTP speculative decode — free draft-head speedup on Qwen3.8
        if self.mtp and "--speculative-config" in flags:
            argv += [
                "--speculative-config",
                '{"method":"mtp","num_speculative_tokens":3}',
            ]
        if get("vllm_enforce_eager", False) and "--enforce-eager" in flags:
            argv += ["--enforce-eager"]
        # explicit --quantization only when configured — checkpoints carry
        # quantization_config and auto-detect (some community builds need it)
        if (q := str(get("vllm_quantization", "") or "").strip()) and (
            "--quantization" in flags
        ):
            argv += ["--quantization", q]
        # deliberately NOT emitted: --reasoning-parser (the proxy splits
        # <think> tags itself — plus the sm_120+NVFP4 init segfault,
        # vllm#66423), --chat-template (repo template applies),
        # --attention-backend (env/config concern, auto-detect fine)
        return argv


def make_vllm_adapter(
    repo: str,
    *,
    id: str,
    name: str = "",
    vision: bool = False,
    tools: bool = True,
    ctx: int = 16384,
    est_mb: int | None = None,
    custom: bool = False,
    quant: str = "",
    gpu_util: float = 0.0,
    mamba_align: bool = False,
    mtp: bool = False,
    kv_bytes_per_token: int = 0,
    audio: bool = False,
    implicit_think_open: bool = False,
) -> type[LlmAdapter]:
    """Factory: an adapter class serving `repo` (safetensors) via vLLM."""
    return type(
        f"Vllm_{id.replace('-', '_')}",
        (VllmAdapter,),
        {
            "id": id,
            "name": name or repo,
            "hf_repo": repo,
            "supports_vision": bool(vision),
            "supports_audio": bool(audio),
            "supports_tools": bool(tools),
            "implicit_think_open": bool(implicit_think_open),
            "context_len": int(ctx),
            "est_mem_mb": est_mb,
            "custom": bool(custom),
            "quant": quant,
            "gpu_util": float(gpu_util),
            "mamba_align": bool(mamba_align),
            "mtp": bool(mtp),
            "kv_bytes_per_token": int(kv_bytes_per_token),
        },
    )
