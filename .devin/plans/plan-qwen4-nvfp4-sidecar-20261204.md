# Masterplan: Qwen4-35B-A3B NVFP4 (primitive-ai) in den Mesh-Sidecar

Stand: 2026-12-04 · Basis-Commit: 777e9959 (branch `kiara`)

## Ziel

`primitive-ai/Qwen4-35B-A3B-NVFP4A16-PLE-NVFP4` als LLM-Backend im mesh_server-Katalog —
OpenAI-kompatibel über den bestehenden `/v1/chat/completions`-Pfad, mit Vision,
Tool-Calls, MTP-Speculation und NVFP4-KV-Cache.

## Modell-Fakten (verifiziert auf der Model-Card)

- **Repo**: `primitive-ai/Qwen4-35B-A3B-NVFP4A16-PLE-NVFP4` — 37.91 GB, Apache-2.0
  - "NVFP4A16" = W4A16: routed Experts (256/Layer, 40 Layer) NVFP4-Gewichte, Aktivierungen BF16
  - "PLE-NVFP4" = die 20B-N-gram-Embedding-Tabelle ebenfalls NVFP4-quantisiert
    (Sibling `…-NVFP4A16` ohne Suffix = FP8-Tabelle, größer — nicht das Ziel)
- **Arch**: `qwen4_moe` — 30 Gated-DeltaNet + 10 Sparse-Attention Layer, 256 Experts top-8
  + shared, 4-stream Hyper-Connections, 2B MTP-Kopf, 27-Block Vision-Encoder,
  nativer 1M-ctx
- **Serving-Vertrag** (Card + vLLM-Recipe):
  - `vllm/vllm-openai:qwen4` Docker-Image — **`qwen4_moe` merged erst am 04.12. in
    vLLM-mainline (PR #71659), kein PyPI-Release trägt es** → der bestehende
    `.venv-vllm`-Pfad kann das Modell nicht laden; Docker ist der einzige
    unterstützte Weg (oder Source-Build vom Merge-Commit)
  - Flags: `--trust-remote-code --kv-cache-dtype nvfp4
    --attention-config.indexer_kv_dtype fp8 --reasoning-parser qwen4
    --tool-call-parser qwen4 --enable-auto-tool-choice
    --speculative-config '{"method":"mtp","num_speculative_tokens":3,
    "index_share_for_mtp_iteration":true}'`
  - Env: `VLLM_USE_RUST_FRONTEND=1`; N-gram-Tabelle lebt in Host-RAM (~11.5–20.5 GB)
- **Messwerte** (RTX PRO 6000 96 GB): 157.9 tok/s @1, 1002 tok/s @32, Drift
  +21.0e-3 nats/token vs BF16, Knowledge 92.1 / Tool 81.7 / Abstain 67.5

## Hardware-Voraussetzung — VOR START VERIFIZIEREN (SSH war down)

- Weights **37.9 GB** GPU-resident + NVFP4-KV-Pool + CUDA-Graphs
  → realistisch ≥48 GB VRAM; das Referenzsetup ist eine 96-GB-Karte
- Host-RAM: ~40 GB Transit beim Laden + ~11.5–20.5 GB resident für die
  N-gram-Tabelle → ≥64 GB RAM empfohlen
- `nvidia-smi` auf `139.6.153.140` ausstehend. Ist die Karte nur 32 GB (RTX 5090):
  Checkpoint passt **nicht** — Optionen: (a) `--cpu-offload-gb` per `extra_argv`
  (deutlich langsamer, aber lauffähig), (b) andere GPU, (c) Modell verwerfen.
  NICHT still in den Katalog aufnehmen und dann am Spawn scheitern — der
  `est_mem_mb`-Wert und die VRAM-Prüfung müssen die Realität abbilden.
- NVFP4-Compute braucht sm_120 (Blackwell) für die FP4-Expert-Kernels; auf
  Hopper/Ampere fällt der W4A16-Pfad auf langsamere generische Pfade zurück —
  Card nennt explizit Blackwell. Compute-Capability beim GPU-Check mitloggen.

## Architektur-Entscheidung

Neuer Ausführungs-Flavor **`docker`** im `VllmAdapter` — das Image ist der
einzige vLLM-Build mit `qwen4_moe`, und ein fremdes pip-vllm in `.venv-vllm`
kann das Checkpoint nicht laden. Das bleibt per-Modell (DaisyRose läuft weiter
im venv), nicht als globaler Switch:

```
VllmAdapter.docker_image: str = ""        # z.B. "vllm/vllm-openai:qwen4"
VllmAdapter.trust_remote_code: bool = False
VllmAdapter.reasoning_parser: str = ""    # "qwen4" — Recipe braucht ihn
VllmAdapter.tool_parser_name: str = ""    # Override statt _TOOL_PARSERS-Heuristik
VllmAdapter.mtp_spec: str = ""            # Override für speculative-config JSON
VllmAdapter.extra_argv: tuple = ()        # z.B. --attention-config.indexer_kv_dtype fp8
VllmAdapter.server_env_extra: dict = {}   # z.B. VLLM_USE_RUST_FRONTEND=1
```

## Umsetzung

### P1 — Adapter (`meshserver/adapters/llm_vllm.py`)

1. **Docker-Resolution**: `_resolve_server` liefert dritten Flavor:
   - `cls.docker_image` gesetzt UND `docker` auf PATH UND
     `docker image inspect <image>` ok →
     `prefix = ["docker","run","--rm","--gpus","all","--ipc=host"]`,
     flavor `"docker"`
   - `docker_image` gesetzt aber Image fehlt → `available_error`:
     "docker image vllm/vllm-openai:qwen4 missing —
     `docker pull` oder `install_llm_vllm.sh --docker qwen4`"
   - sonst: bestehende bin/PATH/module-Kette unverändert
   - `docker inspect` ist billig (kein Import-Probe-Problem wie bei venv)
2. **`server_argv` docker-Branch**: Port wird im Container fix auf 8000
   gemappt:
   ```
   docker run --rm --gpus all --ipc=host \
     -p 127.0.0.1:{port}:8000 \
     -v {HF_CACHE}:/root/.cache/huggingface \
     -e VLLM_USE_RUST_FRONTEND=1 -e HF_HUB_OFFLINE=1 \
     -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
     {image} {hf_repo} --host 0.0.0.0 --port 8000 \
     --served-model-name {id} --max-model-len {ctx} --gpu-memory-utilization {util} …
   ```
   - HF-Cache-Pfad aus `hf_repo_cache_dir()`-Wurzel (weights kommen via
     `snapshot_download` in denselben Cache → Container sieht sie offline)
   - `--network` nicht nötig (HF_HUB_OFFLINE + gemounteter Cache); Port-Mapping
     loopback-only wie bei den binären Flavors
   - Prozess-Lebenszyklus: `docker run` Vordergrund + `--rm` → Kill-Cleanup
     wie der bisherige Subprocess-Pfad (LlmAdapter stoppt den Child)
3. **Flag-Probe für docker**: `_server_flags` auf
   `prefix + ["--entrypoint","vllm",image,"serve","--help"]`-Äquivalent —
   das Image-Entrypoint ist bereits `vllm serve`, also Probe über
   `docker run --rm {image} --help` bzw. `--help=all` (kein GPU nötig für
   --help). Fallback: Flags der bekannten qwen4-Recipe unprobed setzen —
   aber Probing bevorzugen (Parity mit bestehendem Verhalten).
4. **Neue Klassen-Attribute** verdrahten:
   - `_KV_DTYPES += {"nvfp4"}` (reale vLLM-Dtype seit PR #71659) —
     `quant == "nvfp4"` darf NICHT mehr implizit fp8 mappen, wenn ein
     Modell explizit nvfp4-KV will → Override-Reihenfolge:
     `vllm_kv_dtype` (cfg) > `cls.kv_dtype` (neu, per Modell) > fp8-Default
   - `tool_parser_name` schlägt `_TOOL_PARSERS`-Heuristik (`"qwen4"` für
     dieses Modell)
   - `reasoning_parser` → `--reasoning-parser qwen4` emittieren (Recipe-
     Pflicht für "split reasoning"; das vllm#66423-Segfault-Argument gilt
     für den alten NVFP4-Pfad — für qwen4 ist der Parser im Image getestet.
     `server_env`/Attribut-Fallback um es abschaltbar zu halten)
   - `mtp_spec` → Recipe-JSON mit `index_share_for_mtp_iteration`
   - `trust_remote_code` → `--trust-remote-code`
   - `extra_argv` verbatim anhängen: `--attention-config.indexer_kv_dtype fp8`
     (+ `--disable-flashinfer-autotune` aus dem offiziellen Recipe, falls
     im Image-Help vorhanden)
   - `server_env_extra` in `server_env()` mergen
5. **Memory-Ledger**: `admission_mem_mb` muss die N-gram-Host-RAM-Tabelle
   einpreisen → `host_ram_extra_mb` Attribut (≈21000) zusätzlich zu est_mb;
   `vram_need_mb` bleibt `util × total` (ehrlich, solange GPU gescannt wird).

### P2 — Katalog-Eintrag (`meshserver/llm_models.py::_builtin_vllm`)

```python
make_vllm_adapter(
    "primitive-ai/Qwen4-35B-A3B-NVFP4A16-PLE-NVFP4",
    id="qwen4-35b-a3b-nvfp4",
    name="Qwen4 35B-A3B NVFP4A16+PLE (vLLM docker, ~38 GB — ≥48 GB VRAM)",
    vision=True, tools=True,
    ctx=1048576,            # nativ 1M — served via vllm_max_len gekappt
    est_mb=52000,           # 38 GB Transit + ~12–20 GB PLE-Tabelle + overhead
    quant="nvfp4",
    gpu_util=0.92,          # Card-Wert
    mtp=True,
    mtp_spec='{"method":"mtp","num_speculative_tokens":3,'
             '"index_share_for_mtp_iteration":true}',
    kv_dtype="nvfp4",       # nativ trainierter KV-Cache — NICHT fp8
    docker_image="vllm/vllm-openai:qwen4",
    trust_remote_code=True,
    reasoning_parser="qwen4",
    tool_parser_name="qwen4",
    extra_argv=("--attention-config.indexer_kv_dtype","fp8"),
    server_env_extra={"VLLM_USE_RUST_FRONTEND":"1"},
    host_ram_extra_mb=21000,
    kv_bytes_per_token=0,   # GDN-State fest + QSA-NVFP4: kein linearer Faktor
)
```
Position in `_builtin_vllm()` **nach** DaisyRose (Auto-Pick-Reihenfolge =
Katalog-Ordnung; Qwen4 ist das schwerere Modell und nur auf ≥48-GB-Karten
admissibel — die VRAM-Gate regelt die Auswahl ohnehin).

### P3 — Registrierung & Schema (nur soweit nötig)

- `RegisterModelRequest`: optionale Felder `docker_image`, `reasoning_parser`,
  `tool_parser_name`, `mtp_spec`, `kv_dtype`, `extra_argv`, `trust_remote_code`
  → `_entry_to_class` reicht sie an `make_vllm_adapter` durch (custom vLLM-
  Einträge bekommen denselben Feature-Satz)
- `config.py` `_MUTABLE_KEYS`: `vllm_docker_image` NICHT nötig (per-Modell-
  Attribut); `vllm_kv_dtype="nvfp4"` funktioniert bereits über den str-Kanal,
  sobald `_KV_DTYPES` erweitert ist

### P4 — Install-Skript (`mesh_server/scripts/install_llm_vllm.sh`)

Neuer Modus `--docker <image>` (statt venv):
- `docker pull vllm/vllm-openai:qwen4`
- Probe: `docker run --rm --entrypoint vllm <image> serve --help=all` →
  Präsenz von `--tool-call-parser qwen4`, `--reasoning-parser qwen4`,
  `--kv-cache-dtype` (mit nvfp4 in den Choices), `--attention-config`,
  `--speculative-config`, `--trust-remote-code` ausgeben
- Hinweis: `run/mesh-server.env` braucht KEIN `MESH_LLM_VLLM_BIN` für diesen
  Flavor — die Auflösung geht über das Adapter-Attribut
- `--weights <repo>` läuft weiterhin über `snapshot_download` (HF-Cache auf
  dem Host, vom Container gemountet)

### P5 — Tests (`tests/test_llm_vllm.py` + `test_llm_models.py`)

- docker-Flavor argv: `-p 127.0.0.1:{port}:8000`, `--host 0.0.0.0`,
  `--port 8000`, HF-Cache-Mount, Env-Durchreichung (`VLLM_USE_RUST_FRONTEND`,
  `HF_HUB_OFFLINE`)
- `kv_dtype "nvfp4"` explizit > impliziter fp8-Default bei `quant="nvfp4"`
- `reasoning_parser`/`tool_parser_name`/`mtp_spec`/`trust_remote_code`/
  `extra_argv` Emission
- `available()`: Image fehlt → klare available_error (docker gemockt)
- Catalog-Eintrag: `llm_adapter_classes` enthält `qwen4-35b-a3b-nvfp4` auf
  Linux; Custom-Register-Roundtrip mit docker_image
- Regressions-Guard: DaisyRose-Entry unverändert (venv-Flavor, kein docker)

### P6 — Verifikation & Deploy

1. `cd mesh_server && uv run pytest tests/ -x -q` + `ruff check`
2. Remote: `docker pull vllm/vllm-openai:qwen4` (Image ~15–20 GB) +
   `snapshot_download` der 37.9-GB-Weights (HF-Cache)
3. Manueller Spawn: `vllm serve` argv aus `server_argv()` gegen das Image —
   Engine-Start, `/v1/models` listet served id
4. Funktional: `POST /v1/chat/completions` Text → Antwort;
   `reasoning_content` gesplittet (Parser-Pfad prüfen); Tool-Call-
   Roundtrip (qwen4-Parser); Bild-Input (Vision)
5. Memory-Ledger: Admission blockt Qwen4 korrekt auf <48-GB-Karten mit
   ehrlicher Fehlermeldung statt OOM-Crash
6. `MESH_LLM_MODELS`-Allowlist-Dokumentation (`docs/mesh-server-api.md`
   Abschnitt LLM-Modelle um den Eintrag + Voraussetzungen ergänzen)

## Risiken / Offene Punkte

- **VRAM-Fit** auf dem Ziel-Host unbekannt (SSH down beim Schreiben) —
  P0-Gate; bei 32 GB: cpu-offload-Variante per extra_argv dokumentiert,
  aber Erwartung: deutlich langsamer
- **vllm/vllm-openai:qwen4** braucht CUDA-13.2-Treiber (Issue im PR:
  `Error 803` bei alten Treibern) → Driver-Version beim GPU-Check prüfen
- Image-Update-Pfad: Tag `qwen4` ist mutierend — im Skript optional
  digest-pin dokumentieren (`image@sha256:…` in `docker_image` ist ein
  gültiger Wert, `image inspect` funktioniert damit)
- `reasoning-parser` bei laufenden Denk-Inhalten: falls der Proxy-Split
  ohnehin greift, Parser-Flag A/B testen — Attribut macht es abschaltbar
- `--network none` NICHT setzen solange Modelldownloads über die HF-ID im
  Container laufen könnten — stattdessen `HF_HUB_OFFLINE=1` und repo_id
  (vLLM löst sie aus dem gemounteten Cache)
