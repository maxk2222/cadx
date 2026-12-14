# kiara-edge

Rust edge sidecar for GPU workstations — the server-mode drop-in for the
python mesh-server's LLM surface per `docs/sidecar-contract.md`.

## status (ws-d phase d2 foundation)

Implemented + smoke-verified: env-compatible config (MESH_HOST/PORT/API_KEY),
fail-closed non-loopback auth, `/v1/health` + dual-shape `/v1/models` with
machine telemetry (sysinfo + nvidia-smi), model-dir scan, llama-server child
supervision with auto-load swapping, honest 404/503 admission classes,
streaming proxy for `/v1/*` to the child.

Not yet: `/v1/config` get/put, embeddings/images verification against a live
llama.cpp, VRAM-ledger admission, model catalog metadata (est_mem/vision
flags), reverse-connect mode (phase d3), mesh-gen bridge.

## run

```sh
EDGE_MODEL_DIR=/path/to/gguf-models MESH_PORT=8765 \
  MESH_API_KEY=secret ./kiara-edge
```

`llama-server` (llama.cpp) must be in PATH or `EDGE_LLAMA_BIN`.
