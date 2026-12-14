#!/usr/bin/env bash
# Install kiara-edge as a systemd user service on a GPU workstation.
#
# Usage:
#   edge/install_service.sh [--uninstall]
#
# Configuration lives in ~/.kiara-edge.env (or EDGE_ENV_FILE) — create it
# once, the unit reads it at every start:
#
#   EDGE_MODEL_DIR=/home/you/.cache/meshserver/models
#   EDGE_LLAMA_BIN=/usr/local/bin/llama-server
#   EDGE_LINK_URL=ws://backend-host:8000/api/sidecar/link
#   EDGE_LINK_TOKEN=…            # the deployment's KIARA_EDGE_TOKEN
#   EDGE_NAME=my-workstation
#   MESH_PORT=8777               # local surface (optional, default 8765)
#   EDGE_CHILD_PORT=8778         # supervised llm child port
#
# Backends: *.gguf files in EDGE_MODEL_DIR serve via llama.cpp;
# subdirectories in HF checkpoint layout (config.json + *.safetensors)
# serve via vllm — the throughput-default on cuda edges (continuous
# batching, nvfp4 kernels). the vllm lane needs a python venv:
#   python3 -m venv ~/.venv-vllm && ~/.venv-vllm/bin/pip install vllm
#   EDGE_VLLM_BIN=$HOME/.venv-vllm/bin/vllm
# optional vllm knobs: MESH_LLM_VLLM_GPU_UTIL (default 0.90),
# MESH_LLM_VLLM_KV_DTYPE=fp8, MESH_LLM_VLLM_ENFORCE_EAGER=1,
# EDGE_VLLM_EXTRA_ARGS="--trust-remote-code …". the tool-call parser
# auto-probes vllm's registry (qwen3_xml > qwen3_coder > hermes) —
# EDGE_VLLM_TOOL_PARSER only overrides that probe.
#
# Boot persistence without login needs lingering once:
#   loginctl enable-linger "$USER"     # may need sudo depending on polkit
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

UNIT_DIR="$HOME/.config/systemd/user"
UNIT="$UNIT_DIR/kiara-edge.service"
ENV_FILE="${EDGE_ENV_FILE:-$HOME/.kiara-edge.env}"

if [ "${1:-}" = "--uninstall" ]; then
    systemctl --user disable --now kiara-edge.service 2>/dev/null || true
    rm -f "$UNIT"
    systemctl --user daemon-reload 2>/dev/null || true
    echo "kiara-edge service uninstalled"
    exit 0
fi

echo "building kiara-edge (release)…"
cargo build --release

if [ ! -f "$ENV_FILE" ]; then
    cat > "$ENV_FILE" <<'TEMPLATE'
# kiara-edge configuration — fill in before starting the service
EDGE_MODEL_DIR=
EDGE_LLAMA_BIN=/usr/local/bin/llama-server
# vllm lane (safetensors checkpoint dirs in EDGE_MODEL_DIR) — uncomment
# when the venv exists: python3 -m venv ~/.venv-vllm && pip install vllm
#EDGE_VLLM_BIN=$HOME/.venv-vllm/bin/vllm
#EDGE_VLLM_TOOL_PARSER=hermes   # rare override — auto-probed by default
EDGE_LINK_URL=
EDGE_LINK_TOKEN=
EDGE_NAME=
MESH_PORT=8777
EDGE_CHILD_PORT=8778
TEMPLATE
    chmod 600 "$ENV_FILE"
    echo "created $ENV_FILE — EDIT IT before the service can start"
fi

mkdir -p "$UNIT_DIR"
cat > "$UNIT" <<EOF
[Unit]
Description=kiara-edge rust sidecar (reverse-connect llm tunnel)
After=network-online.target
Wants=network-online.target

[Service]
Type=exec
# foreground exec — systemd is the supervisor, no shell-background games.
# env (incl. the link token) comes from the chmod-600 env file, never
# from the unit itself.
EnvironmentFile=$ENV_FILE
ExecStart=$(pwd)/target/release/kiara-edge
Restart=always
RestartSec=10

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable kiara-edge.service
echo
echo "installed: $UNIT"
echo "next steps:"
echo "  1. edit $ENV_FILE"
echo "  2. systemctl --user start kiara-edge.service"
echo "  3. boot persistence: loginctl enable-linger \$USER"
