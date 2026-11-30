"""vLLM adapter: argv mapping, flag probing, memory ledger, per-request ctx."""

from __future__ import annotations

import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from meshserver.adapters import llm_vllm
from meshserver.adapters.llm_vllm import VllmAdapter, make_vllm_adapter

_FAKE_HELP = """
usage: vllm serve [model_tag] [options]
  --max-model-len --max-num-seqs --gpu-memory-utilization
  --served-model-name --kv-cache-dtype --quantization
  --enable-auto-tool-choice --tool-call-parser {qwen3_xml,qwen3_coder,hermes}
  --enable-prefix-caching --disable-prefix-caching
  --mamba-cache-mode {align,all}
  --speculative-config --enforce-eager --reasoning-parser {qwen3,deepseek_r1}
"""


def _fake_vllm(tmp_path: Path) -> str:
    """A `vllm` stub binary that answers `--help` with a fixed flag set."""
    bin_ = tmp_path / "vllm"
    bin_.write_text(f"#!/bin/sh\necho '{_FAKE_HELP}'\n")
    bin_.chmod(bin_.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(bin_)


def _cfg(tmp_path: Path, **over) -> SimpleNamespace:
    vals = {
        "vllm_bin": _fake_vllm(tmp_path),
        "llm_ctx": 131072,
        "llm_parallel": 4,
        "vllm_gpu_util": 0.72,
        "vllm_enforce_eager": False,
        "vllm_kv_dtype": "",
        "vllm_quantization": "",
        "vllm_max_len": 0,
    }
    vals.update(over)
    return SimpleNamespace(
        effective=lambda k: vals.get(k),
        model_dir=str(tmp_path),
        job_dir=str(tmp_path),
        **{k: v for k, v in vals.items() if k != "effective"},
    )


@pytest.fixture(autouse=True)
def _clear_probe_cache():
    llm_vllm._HELP_TEXT_CACHE.clear()
    from meshserver.adapters.llm_base import _HELP_CACHE

    _HELP_CACHE.clear()
    yield
    llm_vllm._HELP_TEXT_CACHE.clear()
    _HELP_CACHE.clear()


def _adapter(tmp_path: Path, **factory_kw) -> VllmAdapter:
    kw = {
        "ctx": 262144,
        "est_mb": 16000,
        "quant": "nvfp4",
        "mamba_align": True,
        "mtp": True,
        "kv_bytes_per_token": 262144,
    }
    kw.update(factory_kw)
    cls = make_vllm_adapter("org/Model-NVFP4", id="test-nvfp4", **kw)
    return cls(_cfg(tmp_path))


def test_argv_maps_shared_knobs(tmp_path):
    argv = _adapter(tmp_path).server_argv(49355)
    assert argv[:2] == [str(tmp_path / "vllm"), "serve"]
    s = " ".join(argv)
    assert "org/Model-NVFP4" in argv  # positional model after 'serve'
    assert "--max-model-len 131072" in s  # llm_ctx → per-request bound
    assert "--max-num-seqs 4" in s  # llm_parallel → batching bound
    assert "--gpu-memory-utilization 0.72" in s
    assert "--mamba-cache-mode align" in s  # Qwen3.8 hybrid arch
    assert "--kv-cache-dtype fp8" in s  # nvfp4 → fp8 kv scales
    assert "--enable-auto-tool-choice" in s
    assert "--tool-call-parser qwen3_xml" in s
    assert "--enable-prefix-caching" in s
    assert "mtp" in s  # speculative-config emitted
    # deliberately absent: reasoning-parser (proxy splits <think>, plus
    # the sm_120+nvfp4 segfault), --quantization (auto-detect)
    assert "--reasoning-parser" not in s
    assert "--quantization" not in s
    assert "--enforce-eager" not in s


def test_num_seqs_unset_uses_engine_default(tmp_path):
    # llm_parallel=1 means "unset" — vLLM's own default (1024, KV-bounded)
    # is the honest baseline; emitting 1 would serialize every request
    a = _adapter(tmp_path)
    a.cfg = _cfg(tmp_path, llm_parallel=1)
    assert "--max-num-seqs" not in " ".join(a.server_argv(1))


def test_kv_dtype_explicit_and_invalid(tmp_path):
    a = _adapter(tmp_path)
    a.cfg = _cfg(tmp_path, vllm_kv_dtype="fp8_e5m2")
    assert "--kv-cache-dtype fp8_e5m2" in " ".join(a.server_argv(1))

    a.cfg = _cfg(tmp_path, vllm_kv_dtype="q4_0")  # llama name — not vllm's
    assert "--kv-cache-dtype" not in " ".join(a.server_argv(1))


def test_kv_dtype_default_for_non_nvfp4(tmp_path):
    a = _adapter(tmp_path, quant="")
    assert "--kv-cache-dtype" not in " ".join(a.server_argv(1))


def test_eager_and_quantization_overrides(tmp_path):
    a = _adapter(tmp_path)
    a.cfg = _cfg(tmp_path, vllm_enforce_eager=True, vllm_quantization="modelopt")
    s = " ".join(a.server_argv(1))
    assert "--enforce-eager" in s
    assert "--quantization modelopt" in s


def test_help_all_probe_new_cli(tmp_path):
    # vllm ≥0.34: plain `serve --help` prints only a config-group summary —
    # gated flags must still be found via --help=all
    bin_ = tmp_path / "vllm"
    bin_.write_text(
        "#!/bin/sh\n"
        'if [ "$3" = "--help=all" ]; then\n'
        f"  echo '{_FAKE_HELP}'\n"
        "else\n"
        "  echo 'usage: vllm serve [model_tag] [options] --help=<ConfigGroup>'\n"
        "fi\n"
    )
    bin_.chmod(bin_.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    a = _adapter(tmp_path)
    a.cfg = _cfg(tmp_path, vllm_bin=str(bin_))
    s = " ".join(a.server_argv(1))
    assert "--tool-call-parser qwen3_xml" in s
    assert "--mamba-cache-mode align" in s


def test_help_all_probe_old_cli_fallback(tmp_path):
    # older vllm: --help=all errors into a thin usage line, --help dumps all
    bin_ = tmp_path / "vllm"
    bin_.write_text(
        "#!/bin/sh\n"
        'if [ "$3" = "--help=all" ]; then\n'
        "  echo 'error: unrecognized arguments: --help=all' >&2\n"
        "  exit 2\n"
        "else\n"
        f"  echo '{_FAKE_HELP}'\n"
        "fi\n"
    )
    bin_.chmod(bin_.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    a = _adapter(tmp_path)
    a.cfg = _cfg(tmp_path, vllm_bin=str(bin_))
    s = " ".join(a.server_argv(1))
    assert "--tool-call-parser qwen3_xml" in s


def test_per_request_ctx_unshared(tmp_path):
    cls = make_vllm_adapter("org/m", id="x", ctx=262144)
    # vLLM's --max-model-len IS the per-request bound — never divided by
    # parallel the way llama.cpp's shared pool is
    assert cls.per_request_ctx(_cfg(tmp_path), 131072) == 131072
    # vllm_max_len overrides the shared llm_ctx knob
    cfg = _cfg(tmp_path, vllm_max_len=98304)
    assert cls.per_request_ctx(cfg, 131072) == 98304


def test_vllm_max_len_overrides_llm_ctx(tmp_path):
    a = _adapter(tmp_path)
    a.cfg = _cfg(tmp_path, vllm_max_len=98304)
    s = " ".join(a.server_argv(1))
    assert "--max-model-len 98304" in s


def test_memory_ledger_split(tmp_path, monkeypatch):
    cls = make_vllm_adapter(
        "org/m", id="x", ctx=262144, est_mb=16000, kv_bytes_per_token=262144
    )
    cfg = _cfg(tmp_path)
    # host RAM: weights transit only — kv_bpt must NOT leak in
    assert cls.admission_mem_mb(cfg) == 16000.0
    # VRAM: gpu_util × device total
    monkeypatch.setattr("meshserver.memory.total_vram_mb", lambda: 32768.0)
    assert cls.vram_need_mb(cfg) == pytest.approx(0.72 * 32768.0)
    # probeless fallback: weights + fp8-halved KV at effective ctx
    monkeypatch.setattr("meshserver.memory.total_vram_mb", lambda: None)
    need = cls.vram_need_mb(cfg)
    assert need == pytest.approx(16000 + 131072 * 262144 * 0.5 / 1e6)


def test_server_env_path_and_cuda_home(tmp_path, monkeypatch):
    # flashinfer JIT needs ninja (venv bin) + nvcc (CUDA_HOME/bin) reachable
    a = _adapter(tmp_path)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    env = a.server_env()
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert env["PATH"].split(":")[0] == str(tmp_path)  # vllm-bin dir first
    if Path("/usr/local/cuda/bin/nvcc").exists():
        assert env["CUDA_HOME"] == "/usr/local/cuda"
        assert env["PATH"].split(":")[1] == "/usr/local/cuda/bin"
    monkeypatch.setenv("CUDA_HOME", "/opt/cuda-custom")
    assert a.server_env()["CUDA_HOME"] == "/opt/cuda-custom"


def test_available_reports_missing(tmp_path):
    cls = make_vllm_adapter("org/m", id="x")
    cfg = _cfg(tmp_path, vllm_bin="/nonexistent/vllm")
    assert not cls.available(cfg)
    assert "vllm" in cls.available_error


def test_downloaded_probes_cache(tmp_path, monkeypatch):
    cls = make_vllm_adapter("org/m", id="x")
    monkeypatch.setattr(
        "meshserver.adapters.llm_vllm.hf_repo_cache_dir", lambda repo: tmp_path / "nope"
    )
    assert not cls.downloaded(_cfg(tmp_path))


def test_register_path_builds_adapter():
    from meshserver.llm_models import _entry_to_class

    cls = _entry_to_class(
        {
            "repo": "org/custom-nvfp4",
            "backend": "vllm",
            "name": "custom",
            "vision": True,
            "tools": True,
            "ctx": 131072,
            "quant": "nvfp4",
            "mtp": True,
        }
    )
    assert cls is not None
    assert cls.backend == "vllm"
    assert cls.quant == "nvfp4" and cls.mtp is True
    assert cls.supports_vision and cls.context_len == 131072
