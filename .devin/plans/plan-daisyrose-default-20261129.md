# Plan: DaisyRose-27B als Sidecar-Default-LLM

Datum: 2026-11-29 · Branch: `kiara` · Ziel-Host: 139.6.153.140 (RTX 5090, 32 GB)

## Ziel

`DaisyRose-27B` (RadixArk, RL-only-Finetune auf Qwen3.8-27B, Apache-2.0) als
Default-LLM des Mesh-Sidecars — ersetzt `unsloth/Qwen3.8-27B-GGUF`.

Motivation: identische Architektur/Tokenizer/Chat-Template/Vision/256K-ctx wie
das aktuelle Modell, aber deutlich bessere Agent-Benchmarks (Terminal Bench 4.1:
12.0 vs 5.6; DeepSWE 46.2 vs 42.2; SWE-Pro 94.7 vs 91.3) — genau die
Long-Horizon-Tool-Loop-Workload von KIARA.

## Kritische Weichenstellung: NVFP4 vs GGUF

`RadixArk/DaisyRose-27B-NVFP4` sind **safetensors-NVFP4-Weights** — Format für
vLLM/TensorRT-LLM, **nicht ladbar durch llama.cpp**. Der Sidecar-LLM-Stack ist
ausschließlich llama.cpp (`LlamaCppAdapter`, `llm_gguf.py`). Damit zwei Wege:

### Weg A — GGUF-Variante (empfohlen, jetzt)

`RadixArk/DaisyRose-27B-GGUF` — official Repo, enthält:
- `DaisyRose-27B-Q4_K_M.gguf` (16.6 GB — gleiche Quantisierungsklasse wie jetzt)
- `DaisyRose-27B-Q4_K_XL/Q5_K_M/Q6_K/Q8_0/Q3_K_XL/Q2_K_XL`
- `mmproj-DaisyRose-27B-BF16.gguf` (0.93 GB — Vision-Projektor)

Identisches Modell (Finetune steckt in den Weights, nicht im Container-Format).
Drop-in: bestehender `make_gguf_adapter`-Pfad, alle Härtungen bleiben
(kv-unified, parallel=4, per-request-ctx-Report, max_tokens-Clamp).

VRAM-Budget unverändert: ~17 GB Weights + 128k-Prefix-Pool @ q4_0 ≈ 28–31 GB.

### Weg B — NVFP4 via vLLM (optionaler Folgeschritt)

Echter NVFP4-Pfad = neuer Backend-Adapter (`LlVllmAdapter`): `vllm serve`
Subprocess (OpenAI-kompatibel, native VLM-Unterstützung ohne mmproj).

Gewinn: FP4 nativ auf sm_120 → ~14 GB Weights, schnelleres Decode, Continuous
Batching statt fester Slots.
Kosten: neues Adapter-Modul + ~5 GB Dep-Tree auf dem Worker, eigener
HF-Snapshot-Downloadpfad, Mapping aller llama-Flags (`--parallel`→
`--max-num-seqs`, `cache-type`→`--kv-cache-dtype`, `kv_per_slot`→
`--max-model-len` + Scheduler), per-request-ctx-Semantik ändert sich
(vLLM shared-KV → max_model_len direkt, keine //parallel-Teilung),
Startup-Latenz Minuten statt Sekunden. **Separates Projekt** — hier nur als
Ausblick dokumentiert.

## Umsetzung Weg A

### 1. Katalog-Eintrag (`mesh_server/meshserver/llm_models.py`)

In `_builtin_gguf()` — **vor** dem Qwen3.8-Eintrag einfügen (Reihenfolge =
Auto-Pick-Priorität bei `select_llm`):

```python
make_gguf_adapter(
    "RadixArk/DaisyRose-27B-GGUF",
    ["DaisyRose-27B-Q4_K_M.gguf"],
    mmproj="mmproj-DaisyRose-27B-BF16.gguf",
    id="daisyrose-27b-gguf",
    name="DaisyRose 27B Q4_K_M (llama.cpp, ~17 GB)",
    ctx=262144,
    est_mb=22000,               # wie Qwen3.8: Weights + KV-Pool + Margin
    kv_bytes_per_token=262144,  # gleiche Hybrid-Arch (16/64 full-attn Layer)
),
```

Arch-Verifikation vor Merge: GGUF-Metadata der Datei (`general.architecture`,
`full_attention_interval`, head dims) gegen Qwen3.8-27B prüfen — Model-Card
sagt identisch, aber `kv_bytes_per_token` muss dem echten Layout entsprechen.

### 2. Install-Script (`mesh_server/scripts/install_llm_cuda.sh`)

Download-Pfad für das neue Repo ergänzen (gleiche Mechanik:
`hf_hub_download` ins `model_dir/gguf/`). Optional: Qwen3.8-Eintrag
behalten (Fallback) oder hinter Flag.

### 3. Default-Pinning

`select_llm`-Semantik: unbekannte id → auto → erster downloaded+probed in
Katalog-Reihenfolge. Zwei verlässliche Pins:

- Remote `run/mesh-server.env`: `MESH_LLM_MODELS` unverändert (Allowlist,
  kein Pin nötig wenn DaisyRose downloaded und vorne steht)
- **Backend-DB**: `llm_sidecar_model = "daisyrose-27b-gguf"` — pinnt BEIDE
  Worker-Rollen (`llm/client.py:1090-1104`) und verhindert Auto-Pick
  zurück auf Qwen3.8 falls beide downloaded bleiben.

### 4. Deploy-Sequenz (Remote)

1. `cd ~/3d_model_agent && git pull` (branch kiara)
2. Weights laden: `hf_hub_download RadixArk/DaisyRose-27B-GGUF
   DaisyRose-27B-Q4_K_M.gguf + mmproj-DaisyRose-27B-BF16.gguf` →
   `~/.cache/meshserver/models/gguf/` (~17.5 GB)
3. meshserver-Restart (Watchdog `mesh-respawn`; SIGTERM wird ignoriert →
   kill -9 + Respawn abwarten)
4. Verifizieren:
   - `/v1/models`: `daisyrose-27b-gguf` mit `context_len=32768`
     (131072/4 — Overlay + env bleiben)
   - Chat-Probe ohne max_tokens → Clamp aktiv
   - **Vision-Probe** (mmproj): 1 Bild-Request → kein Strip/kein 400
   - **Thinking-Dialekt**: `enable_thinking`/`effort=low` Wire-Check —
     gleiche Template-Familie, builtin-Dialekt sollte greifen
   - Tool-Call-Probe: echtes tools-Array → `tool_calls` im Response
5. Worker-Settings: `llm_sidecar_model` setzen; `llm_caps`-Row für die neue
   Modell-id entsteht frisch (est_scale re-learned aus `usage.prompt_tokens`
   — gleicher Tokenizer, Konvergenz schnell)

### 5. Aufräumen

- Alte Weights `Qwen3.8-27B-UD-Q4_K_M.gguf` + `mmproj-BF16.gguf` (~17.5 GB
  Disk): behalten als Fallback oder nach 1 Woche stabiler Nutzung löschen.
- Eval-Smoke: 1× `kiara_guide_no_pipes`-Run als Qualitäts-Sanity-Check
  (nicht die volle 4×4-Kampagne).

### 6. Risiken / Offene Punkte

- **Tool-Calling-Verhalten**: RL auf Agent-Tasks → Tool-Call-Format sollte
  besser sein, aber `assign_media`-Index-Fehlerklasse kann sich ändern —
  Smoke-Eval zeigt's.
- **Thinking-Budget**: DaisyRose denkt evtl. länger (long-horizon RL);
  `llm_thinking=always` + `effort=low` steht — bei Storm-Rückkehr auf
  `auto` oder thinking_max_tokens prüfen.
- **Q4_K_M vs NVFP4-Qualität**: NVFP4 hat feinere Block-Skalierung —
  messbarer Unterschied unwahrscheinlich (beide ~4bpw); falls Weg B
  später realisiert wird, A/B-Eval möglich.
- HF-Repo ist jung (Nov 2026) — GGUF-Datei-Integrität beim Download
  verifizieren (hf_hub prüft xet-Hash automatisch).

## Entscheidung nötig

Weg A (GGUF, drop-in, ~1 Arbeitsschritt) vs. Weg B (NVFP4-vLLM-Adapter,
mehrtägiges Subprojekt, echte FP4-Perf). Empfehlung: A sofort, B als
eigenes Projekt falls FP4-Throughput gewünscht.
