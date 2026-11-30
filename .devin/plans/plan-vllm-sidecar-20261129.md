# Masterplan: vLLM-Backend für den Mesh-Sidecar

Datum: 2026-11-29 (rev. 2 — code-verifiziert) · Branch: `kiara` · Ziel:
safetensors-LLMs (v.a. `RadixArk/DaisyRose-27B-NVFP4`, Qwen3.8-27B-RL-
Finetune) als drittes LLM-Backend neben llama.cpp und MLX.

## 1. Scope

vLLM (`vllm serve`, OpenAI-kompatibel) läuft NVFP4-Checkpoints nativ auf
sm_120 (`FlashInferCutlassNvFp4`-Kernel, verifiziert vLLM ≥0.17; Field-
Reports: 0.27–0.31 stabil). ~14 GB Weights statt 17 GB Q4_K_M, Continuous
Batching, MTP-Draft-Head nutzbar. llama.cpp bleibt unverändert koexistent —
Katalog-Allowlist (`MESH_LLM_MODELS`) + `llm_sidecar_model`-Pin entscheiden.

## 2. Adapter-Architektur — was `LlmAdapter` schon generisch löst

`load()`/`unload()`/`_wait_ready()`/`_probe_ready()`/`base_url()`/
`served_model_id()`/`unload`-killpg/`server_env()`/`ready_paths()` —
alles wiederverwendbar, nichts davon ist llama-spezifisch. vLLM liefert
`/v1/models` + `/health` auf seinem Port; `served_model_id()` greift die
Repo-Id aus der Models-List automatisch.

→ **`adapters/llm_vllm.py` (~260 Zeilen) + `make_vllm_adapter()`-Factory**,
nach dem `llm_gguf.py`-Muster (Flag-Probe via `vllm serve --help`-Parse,
gecacht — unbekannte Flags killen den Spawn sonst).

### Semantik-Mapping (verifiziert)

| Sidecar-Konzept | llama.cpp | vLLM |
|---|---|---|
| Weights | `-m file.gguf` | `vllm serve <hf_repo>` |
| ctx | `--ctx-size N` (Shared-Pool) | `--max-model-len N` (**= Per-Request-Garantie**) |
| Parallelität | `--parallel N` Slots | `--max-num-seqs N` (dyn. Batching) |
| KV-Quant | `--cache-type-* q4_0` | `--kv-cache-dtype fp8` (feinste Stufe) |
| Vision | `--mmproj` | nativ (VLM im Checkpoint) |
| Tool-Calls | `--jinja` | `--enable-auto-tool-choice --tool-call-parser qwen3_xml` **Pflicht** |
| Reasoning | Template-Tags | **KEIN `--reasoning-parser`** — s.u. |
| Prompt-Cache | `--cache-ram` | `--enable-prefix-caching` (V1 default) |
| Speedup | — | `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` (MTP-Head) |
| Qwen3.8-Spezifikum | — | `--mamba-cache-mode align` — 48/64 Layer linear attention; `'all'` fällt still zurück |
| VRAM-Reservierung | weights+ctx×bpt | `--gpu-memory-utilization` pre-alloziiert Pool+Graphs |

## 3. Die drei echten Design-Eingriffe

### 3.1 ctx-Report + Clamp: adapter-aware (`ctx_share_divisor`)

**Fund aus Code-Review**: der edf3486-Clamp läuft in `chat_completions`
**vor** der Modell-Auflösung — er kennt `cls` nicht. Für vLLM wäre
`ctx//parallel` (32768) falsch: `--max-model-len` IST bereits die
Per-Request-Garantie (vLLM preempted statt fester Slice).

**Fix (betrifft bestehenden Code)**:
- `LlmAdapter` bekommt Klassenattribut `ctx_share_divisor: int = 1`
  (llama.cpp-Subklassen: `= llm_parallel`-Lookup via cfg → als Methode
  `per_request_ctx(cfg, served)` statt starrer Zahl sauberer:
  `LlamaCppAdapter.per_request_ctx()` liefert `min(per_slot,served)` bzw.
  `served//parallel`; `VllmAdapter` liefert `served` ungeteilt).
- `llm_proxy._per_request_ctx` → `cls.per_request_ctx(cfg, served)`,
  Aufrufstellen in `llm_models` (hat `cls`) + `chat_completions`.
- **Clamp hinter die Auflösung verschieben**: stream-Pfad nach
  `_resolve_llm_cls` (cls bekannt, `body` mutiert vor `_chat_stream`),
  non-stream nach `_prepare_llm` vor `payload`-Kopie. Helper
  `_ensure_completion_cap(body, cls, cfg)`.

### 3.2 Reasoning: Proxy splittet schon — Segfault umgehen

`llm_proxy` normalisiert Think-Tags bereits selbst
(`split_reasoning_text`/`transform_reasoning_json`, stream+non-stream,
Zeilen 646-684). **`--reasoning-parser` NICHT emittieren** — vLLM liefert
Tags im content, Proxy splittet → identisches Wire-Format, und wir
umgehen komplett den verifizierten **sm_120+NVFP4+reasoning-parser-
Segfault** (vllm#66423). Das vereinfacht den Adapter und eliminiert das
größte bekannte Risiko.

Tools dagegen brauchen den Parser: `--enable-auto-tool-choice
--tool-call-parser qwen3_xml` (Field-Report-Set; `qwen3_coder` als
Probe-Fallback). Nur emittieren wenn in `--help` sichtbar.

### 3.3 Memory-Ledger: zwei Overrides, nicht einer

- `admission_mem_mb()` (Host-RAM): Weights passieren RAM beim Load →
  `est_mem_mb` (~16000) OHNE ctx×bpt — KV lebt ausschließlich im
  VRAM-Pool. → `kv_bytes_per_token` für vLLM-Adapter **nicht** setzen
  (sonst addiert die generische Base-Formel ctx×bpt fälschlich auf RAM);
  kv_budget-Log-Eintrag kommt stattdessen aus `vram_need_mb`.
- `vram_need_mb()`: `gpu_util × total_vram_mb()` (`memory.py` existiert,
  liefert float|None → Fallback `est_mem_mb + ctx×fp8_bpt`).

## 4. Umsetzung — Dateien

### A. `mesh_server/meshserver/adapters/llm_vllm.py` (neu)

```python
class VllmAdapter(LlmAdapter):
    device = "cuda"; backend = "vllm"
    hf_repo, context_len, est_mem_mb  # via Factory
    quant: str = ""                   # "nvfp4" → kv_dtype default fp8
    gpu_util: float = 0.0             # 0 → cfg.vllm_gpu_util
```

- `_resolve_server(cfg)`: `cfg.vllm_bin` → `vllm` auf PATH →
  `python -m vllm.entrypoints.openai.api_server`. `available()` =
  resolve + `vllm serve --help`-Probe gelingt.
- `downloaded()`: **MLX-Muster wiederverwenden** — `try_to_load_from_cache`
  `config.json` + `*.safetensors`-rglob im Snapshot (honest gegen
  partial downloads). Kein index.json-Parsing nötig.
- `download_weights()`: `snapshot_download(repo)` + `_CacheGrowthWatcher`/
  tqdm-Bridge exakt wie `llm_mlx.py` (Code teilen: Watcher nach
  `llm_base.py` verschieben oder importieren).
- `server_argv(port)` — nur probierte Flags:
  ```
  vllm serve <repo> --host 127.0.0.1 --port <p>
    --served-model-name <hf_repo>
    --max-model-len <llm_ctx|ctx>
    --max-num-seqs <llm_parallel>
    --gpu-memory-utilization <vllm_gpu_util|gpu_util>
    --mamba-cache-mode align            # Qwen3.8-hybrid
    --enable-prefix-caching             # wenn probed
    [--quantization modelopt]           # nur wenn Checkpoint config es
                                        # nicht auto-erkennt (IteraCompute
                                        # braucht es, RadixArk prüfen)
    [--attention-backend FLASHINFER]    # Blackwell-Pin
    [--kv-cache-dtype fp8]              # quant=="nvfp4" default;
                                        # cfg-Override nur fp8*-Werte
    [--enable-auto-tool-choice --tool-call-parser <qwen3_xml|qwen3_coder>]
    [--speculative-config '{"method":"mtp","num_speculative_tokens":3}']
    [--enforce-eager]                   # cfg.vllm_enforce_eager
  ```
  Explizit NICHT: `--reasoning-parser` (Segfault-Risiko + Proxy splittet),
  `--chat-template` (Repo-Template greift), `llm_gpu_layers`-Mapping
  (vLLM = full-GPU).
- `vram_need_mb()` = `util × total_vram_mb()` (None→Fallback est+
  ctx×65KB×0.5); `admission_mem_mb()` = `est_mem_mb` pur.
- `per_request_ctx(cfg, served)` = `served` (ungeteilt).

### B. `llm_base.py` — `per_request_ctx(cfg, served)` auf der Base

Default `served` (kein Divisor); `LlamaCppAdapter` übernimmt die
bisherige Logik aus `llm_proxy._per_request_ctx` (per_slot/perallel).
`llm_proxy` importiert nichts Neues — ruft `cls.per_request_ctx`.
Ein Punkt, eine Wahrheit — der `/v1/models`-Report und der Clamp können
nicht mehr auseinanderlaufen.

### C. Katalog/Register (`llm_models.py`, `schemas.py`)

- `_builtin_vllm()`: CUDA-only Eintrag
  `make_vllm_adapter("RadixArk/DaisyRose-27B-NVFP4",
   id="daisyrose-27b-nvfp4", ctx=262144, est_mb=16000,
   vision=True, tools=True, quant="nvfp4")` — in
  `builtin_llm_classes()` nur auf nicht-darwin + `available()`-Gate.
- `_entry_to_class`: `backend=="vllm"` → `make_vllm_adapter` (kein
  `files:` nötig; optionale `quant`/`gpu_util` Keys).
- `RegisterModelRequest.backend`-Doc: `"vllm"` als dritter Wert.
- `llm_models`-Handler: `cls.per_request_ctx(cfg, served)` statt
  `_per_request_ctx`.

### D. `config.py` — neue Felder

| Feld | Env | Default |
|---|---|---|
| `vllm_bin` | `MESH_LLM_VLLM_BIN` | "" |
| `vllm_gpu_util` | `MESH_LLM_VLLM_GPU_UTIL` | 0.72 |
| `vllm_enforce_eager` | `MESH_LLM_VLLM_ENFORCE_EAGER` | false |
| `vllm_mtp` | `MESH_LLM_VLLM_MTP` | true (probed) |
| `vllm_kv_dtype` | `MESH_LLM_VLLM_KV_DTYPE` | "" (auto: fp8 bei nvfp4) |

Reused: `llm_ctx`→max-model-len, `llm_parallel`→max-num-seqs,
`llm_load_timeout_s` (→600 auf Worker), `llm_max_concurrent`.
`llm_kv_cache_type` wird **nicht** gemappt — `q4_0`/`q8_0` sind llama-
Quants; silent fp8-Emission wäre unehrlich. Stattdessen `vllm_kv_dtype`.

### E. `mesh_server/scripts/install_llm_vllm.sh` (neu, ~90 Zeilen)

Eigenes venv `mesh_server/.venv-vllm` (torch/triton/flashinfer nicht ins
main-venv). Pin `vllm>=0.17`, CUDA-12.8+ Wheel; Verify: `vllm serve
--help` → Parser-Liste greppen (qwen3_xml da?), `nvidia-smi` sm_120-Check,
`--weights`-Option = snapshot_download (~14 GB).

## 5. Tests

- `test_llm_vllm.py`: server_argv-Matrix (ctx/num-seqs/util/mamba/dtype/
  tool-parser/eager/mtp — inkl. Flag-Probing-Verhalten), downloaded() vs
  Partial-Snapshot, admission/vram-Overrides, per_request_ctx ungeteilt.
- `test_llm_proxy.py`: vllm-Cls → `/v1/models` meldet served ungeteilt;
  Clamp post-resolution = max_model_len; **Regression**: llama-Cls
  weiterhin //parallel.
- `test_llm_models.py`: register `backend:"vllm"` → Adapter-Klasse;
  Allowlist.
- `test_llm_gguf` (falls Refactor berührt): per_request_ctx-Verhalten
  unverändert.

## 6. Deploy-Sequenz Remote

1. Worker wach → `install_llm_vllm.sh --weights`
2. `run/mesh-server.env`: `MESH_LLM_VLLM_BIN=/…/.venv-vllm/bin/vllm`,
   `MESH_LLM_VLLM_GPU_UTIL=0.72`, `MESH_LLM_LOAD_TIMEOUT_S=600`,
   `MESH_LLM_CTX=131072` (=max-model-len), `MESH_LLM_PARALLEL=4`
   (=max-num-seqs); `MESH_LLM_KV_CACHE_TYPE` entfernen (llama-only)
3. Pull `kiara`, meshserver-Restart (kill -9 + Watchdog)
4. Verifizieren: `/v1/models`→`context_len:131072` ungeteilt;
   `served_model_id` = Repo; Chat-Probe (uncapped→Clamp 131072);
   Tool-Call-Probe (`tool_calls` strukturiert, nicht Rohtext);
   Vision-Probe; Think-Probe (`reasoning_content` getrennt via
   Proxy-Split); nvidia-smi ~23 GB; Co-Residency: triposg/sdxl-
   Admission neben vLLM.
5. `llm_sidecar_model="daisyrose-27b-nvfp4"` in Worker-DB; 1×
   guide_no_pipes Smoke-Eval.
6. Rollback: `llm_sidecar_model` zurück — GGUF bleibt resident-fähig.

## 7. Risiken (aktualisiert)

| Risiko | Stand | Mitigation |
|---|---|---|
| sm_120+NVFP4 Segfault | **eliminiert** — kein `--reasoning-parser` (vllm#66423 betraf genau das) | Proxy-Split bewährt |
| Tool-Parser-Name falsch | `qwen3_xml`+`qwen3_coder` verifiziert | --help-Probe, ohne Match warnen+Flag weglassen (Rohtext-fail wäre sichtbar, nicht still) |
| quantization-Flag nötig? | Checkpoint-abhängig | `model.safetensors.index.json`/config `quantization_config` prüfen → auto-erkannt → Flag weglassen; sonst `modelopt` |
| VRAM-Reservierung vs Co-Residency | util=0.72 → ~23GB | admission-Override + nvtop-Kalibrierung |
| Startup-Latenz | 60–180s | timeout 600 + `_wait_ready` reicht |
| fp8-KV vs q4-KV größer | ~2× KV-Bytes | ctx 131072 bleibt: NVFP4+fp8-KV ≈ 24GiB < util-Budget |

## 8. Aufwand (nach Optimierung)

`llm_vllm.py` ~260 · llm_base `per_request_ctx`-Move ~30 · llm_models
~40 · schemas ~5 · config ~30 · proxy-Clamp-Move ~20 · script ~90 ·
Tests ~180 → **ein Arbeitsblock**, danach Remote-Deploy+Smoke.

## 9. Deploy-Findings (RTX 5090, 2026-11-30 — alle gefixt & verifiziert)

| # | Problem | Fix |
|---|---|---|
| 1 | vLLM 0.34 `serve --help` zeigt nur Config-Group-Summary → Flag-Probe fand nichts (tool-parser/max-num-seqs/mamba/speculative still geskippt) | `_server_flags` probiert alternative Help-Args (`--help=all` → `--help`), erstes Ergebnis >8 Flags gewinnt (9c66081) |
| 2 | flashinfer-JIT kompiliert xqa-decode beim Warmup → `ninja not found` (weder venv-bin noch /usr/local/cuda/bin im Child-PATH) | `server_env()` prepended venv-bin (pip-ninja) + `CUDA_HOME/bin`; install script `pip install ninja` (2e12bcc) |
| 3 | `flashinfer-cubin` fehlte → sm_120-Kernel unbrauchbar | `vllm download-kernels` im Install-Script (sm120f cubins) |
| 4 | util=0.72 → 0 Byte KV-Rest → "No available memory for the cache blocks" | Default 0.90 (d73e777) |
| 5 | **Admission ↔ vLLM-intern kollidieren bei ctx 131072**: admission will util≤0.93 (free−headroom≥util×total), KV-Bedarf will ≥0.95 → kein util erfüllt beides | `MESH_LLM_VLLM_MAX_LEN` per-backend ctx — 98304 deployed, llama behält 131072 (4c6a011) |
| 6 | `--mamba-cache-mode` deprecated in 0.34 ("no effect") | harmlos — `--enable-prefix-caching` abgedeckt; Flag bleibt für ältere Builds probed |

**Verifiziert live**: `/v1/models` ctx=98304 undivided; Chat-Completion
200 (thinking ok); tool_calls strukturiert via qwen3_xml
(finish_reason "tool_calls"); Vision-Probe rotes Bild→"Red";
Worker→Sidecar→vLLM E2E im guide_no_pipes Eval; VRAM resident ~28.5 GB
bei util 0.92. DB: llm_sidecar_model/llm_model_vision/llm_model_code
= daisyrose-27b-nvfp4; run/mesh-server.env: VLLM_BIN, GPU_UTIL=0.92,
MAX_LEN=98304, MODELS=daisyrose+qwen-fallback, LOAD_TIMEOUT=600.
