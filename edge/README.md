# kiara-edge

Rust edge sidecar for GPU workstations — implements the LLM surface of
`docs/sidecar-contract.md` as a drop-in for the python mesh-server, plus
the reverse-connect tunnel client (ws-d3).

## features

- env-compatible config (`MESH_HOST`/`MESH_PORT`/`MESH_API_KEY`,
  `EDGE_*` overrides), fail-closed auth on non-loopback binds
- `/v1/health` + dual-shape `/v1/models` with machine telemetry
  (sysinfo + nvidia-smi; honest nulls where the platform cannot probe)
- llama-server child supervision: auto-load on first request, swap on
  model change, crash detection with demand-driven respawn, one-shot
  auto-heal retry on connect failure, liveness-honest `loaded` flags
- bounded admission (`llm_max_concurrent`/`queue_wait` runtime-mutable)
  with honest 503 + `retry_after_s`; the admission permit rides the
  response stream, so slots free at stream end or client disconnect
- `GET/PUT /v1/config` runtime overlay (persisted atomically in the
  model dir, `applies: immediate|next_model_load` semantics per contract)
- vision serving: exactly-one `mmproj-*.gguf` in the model dir pairs as
  `--mmproj` at spawn and flips `supports_vision`; zero-or-many means no
  claim rather than a guess
- **reverse-connect link mode**: `EDGE_LINK_URL` set → the edge dials
  OUT to the backend's `/api/sidecar/link` and serves tunnel requests
  through its own loopback surface (admission/auto-load/config exist
  exactly once). reconnect backoff 1s→60s, machine hello, per-request
  tasks multiplexed over one socket without head-of-line blocking

## build

```sh
cargo build --release        # static-ish binary, rustls — no openssl needed
```

## run (server mode)

```sh
EDGE_MODEL_DIR=/path/to/gguf-models MESH_PORT=8765 \
  MESH_API_KEY=secret ./target/release/kiara-edge
```

`llama-server` (llama.cpp) must be in PATH or `EDGE_LLAMA_BIN`. Any
non-loopback bind without `MESH_API_KEY` refuses to start (fail-closed).

## run (reverse-connect mode)

```sh
EDGE_MODEL_DIR=/path/to/gguf-models \
EDGE_LINK_URL=ws://backend-host:8000/api/sidecar/link \
EDGE_LINK_TOKEN=the-deployment-token \
EDGE_NAME=my-workstation \
  ./target/release/kiara-edge
```

The backend then serves this edge at `/api/edge/v1/...` (or the named
form `/api/edge/my-workstation/v1/...`) — an ordinary OpenAI base url
for kiara's `llm_base_url`. The local http surface keeps running in
parallel (local debugging + the tunnel's execution path).

## install as a service (linux)

`install_service.sh` builds the release binary and installs a systemd
user unit with `Restart=always`:

```sh
./install_service.sh            # user systemd, boot persistence needs:
sudo loginctl enable-linger $USER   # …or the user's own loginctl if permitted
```

The unit resolves `EDGE_LINK_TOKEN` at exec time from the env file
passed via `EDGE_ENV_FILE` (default `~/.kiara-edge.env`) — never written
into the unit itself.
