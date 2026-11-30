#!/usr/bin/env bash
# Install the vLLM LLM backend into a dedicated venv + optionally fetch
# weights for a safetensors catalog entry.
# Usage: mesh_server/scripts/install_llm_vllm.sh [--weights <hf/repo>]
#
# Why a dedicated venv: vllm pins its own torch/triton/flashinfer stack —
# installing it into the shared mesh_server/.venv would version-fight the
# mesh/image adapters. The adapter resolves the binary via
# MESH_LLM_VLLM_BIN → vllm on PATH → import probe.
#
# Requirements: linux + NVIDIA GPU (NVFP4 needs sm_120/Blackwell; the script
# warns but does not refuse on other archs), python3.10+, ~40 GB disk for
# the venv + one 27B checkpoint.
#
# Env honoured: VLLM_VENV (default mesh_server/.venv-vllm),
#   VLLM_VERSION (pip spec — default "vllm>=0.17"), HF_TOKEN, DRY.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
source scripts/lib/pkg.sh

: "${VLLM_VENV:=$ROOT/mesh_server/.venv-vllm}"
: "${VLLM_VERSION:=vllm>=0.17}"
: "${DRY:=0}"

WEIGHTS=""
for arg in "$@"; do
  case "$arg" in
    --weights) shift_next=weights ;;
    *) [ "${shift_next:-}" = "weights" ] && WEIGHTS="$arg" && shift_next="" ;;
  esac
done

uname_s="$(uname -s)"
[ "$uname_s" = "Linux" ] || { err "vllm backend targets linux-cuda hosts (got $uname_s)"; exit 1; }

if command -v nvidia-smi >/dev/null 2>&1; then
  CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)"
  info "gpu compute capability: ${CAP:-unknown} (NVFP4 kernels need sm_120)"
else
  info "warn: nvidia-smi missing — vllm will find no CUDA device"
fi

say "creating venv $VLLM_VENV"
if [ "$DRY" != "1" ]; then
  python3 -m venv "$VLLM_VENV"
  "$VLLM_VENV/bin/pip" install -U pip >/dev/null
fi
ok "venv ready"

say "installing $VLLM_VERSION (~5 GB wheel closure: torch/triton/flashinfer)"
if [ "$DRY" != "1" ]; then
  "$VLLM_VENV/bin/pip" install "$VLLM_VERSION" || {
    err "vllm install failed — check python >=3.10 and network"; exit 1; }
  # flashinfer JIT-builds kernels missing from the cubin cache (e.g. xqa
  # decode) — needs ninja; the adapter puts this venv's bin dir on the
  # child's PATH along with CUDA_HOME/bin
  "$VLLM_VENV/bin/pip" install ninja || {
    err "ninja install failed — flashinfer JIT will break"; exit 1; }
fi

BIN="$VLLM_VENV/bin/vllm"
if [ ! -x "$BIN" ]; then
  err "vllm entrypoint missing at $BIN"; exit 1
fi
ok "vllm: $BIN ($("$BIN" --version 2>/dev/null | head -1 || echo version-unknown))"

# flashinfer-cubin ships prebuilt cubins — NVFP4/cutlass kernels need them
# on sm_120 where no nvcc toolchain exists (warning: "FlashInfer kernels
# are disabled … run `vllm download-kernels`")
if [ "$DRY" != "1" ]; then
  "$BIN" download-kernels >/dev/null 2>&1 \
    && ok "flashinfer cubins downloaded" \
    || info "warn: download-kernels failed — NVFP4 kernels may not load"
fi

# probe: the adapter emits only flags present in `vllm serve --help` —
# verify the tool-call parser we need actually exists in this build.
# vllm ≥0.34 prints only a config-group summary under plain --help;
# flags live behind --help=all (older builds dump all under --help).
if [ "$DRY" != "1" ]; then
  HELP="$("$BIN" serve --help=all 2>/dev/null || true)"
  printf '%s' "$HELP" | grep -q -- "--max-model-len" \
    || HELP="$("$BIN" serve --help 2>/dev/null || true)"
  for want in --enable-auto-tool-choice --tool-call-parser --max-num-seqs --mamba-cache-mode --speculative-config; do
    printf '%s' "$HELP" | grep -q -- "$want" \
      && info "  flag ok: $want" \
      || info "  warn: $want not advertised — adapter will skip it"
  done
  printf '%s' "$HELP" | grep -q "qwen3_xml" \
    && info "  tool parser: qwen3_xml present" \
    || info "  warn: qwen3_xml missing — adapter falls back to another parser or raw text"
fi

if [ -n "$WEIGHTS" ]; then
  say "fetching weights $WEIGHTS (resumable HF snapshot)"
  [ "$DRY" = "1" ] || "$VLLM_VENV/bin/python" - "$WEIGHTS" <<'PY'
import sys
from huggingface_hub import snapshot_download
p = snapshot_download(sys.argv[1])
print(f"   ok snapshot: {p}")
PY
fi

info ""
info "wire it up:"
info "  run/mesh-server.env:  MESH_LLM_VLLM_BIN=$BIN"
info "  then restart meshserver — catalog id 'daisyrose-27b-nvfp4' activates"
