# Open Items Register — KIARA Productization

Dinge, die während der Arbeit aufgefallen, aber nicht (sofort) behoben wurden.
Nicht im Masterplan verortete Querschnittsbefunde + Versäumnisse + externe
Abhängigkeiten. Jeder Eintrag: Status, Kontext, nächster Schritt.
Gepflegt seit 2026-12-14 (Session 5).

Legende: 🔴 sicherheitsrelevant · 🟡 Funktionslücke · 🔵 Polish/Prozess · ⚪ extern/blockiert

## Aktiv

### ~~EDGE_LINK_TOKEN im Edge-Log~~ — ERLEDIGT (Session 5, `28901c72`)
- Query wird aus der geloggten URL gestrippt; auf kiara-dev verifiziert
  (kein token= mehr im connect-log).

### ~~llama-server-Crash-Detection~~ — ERLEDIGT (Session 6, `19af4e72`)
- Stellte sich teilweise als Fehldiagnose heraus: ensure_loaded erkannte
  Crashs bereits per try_wait beim nächsten Request. Die echten Lücken
  waren: loaded_model() meldete Leichen als resident (jetzt liveness-
  honest) und der ensure→request-Fenster-Crash gab spurious 502 (jetzt
  einmaliges auto-heal-retry). Mit kill -9 end-to-end verifiziert.
- killpg bleibt offen, aber niedrig-prio: llama-server ist single-process,
  kill_on_drop deckt den Edge-Shutdown.

### ~~rust-sidecar Branch nie gemergt~~ — ERLEDIGT (Session 6)
- Alle 8 Edge-Commits per Cherry-Pick auf kiara überführt (true-merge war
  riskant: Branch hatte ältere Versionen geteilter Dateien). Crate
  kompiliert auf kiara, gepusht. rust-sidecar kann retired werden.
- Deployment-Tooling: `edge/install_service.sh` (build+unit+env-file).

### ~~kiara-dev Autostart~~ — ERLEDIGT (Session 5)
- `kiara-updater.service` + `kiara-edge.service` als systemd-user-Units
  installiert, beide **active** verifiziert; lingering enabled (boot ohne
  Login). Updater supervisiert mesh-server+compose, edge läuft Type=exec
  im Vordergrund unter systemd-Restart. Token zur Laufzeit aus ~/cadx/.env
  aufgelöst, nie in der Unit.
- **Rest**: Unit-Definition lebt nur auf kiara-dev — edge-deployment-
  Tooling (build+install+unit als Paket) ist noch manuell, siehe
  Branch-Merge-Eintrag. Reboot-Echttest steht aus.

### ~~Golden-Test Live-Variante~~ — ERLEDIGT (Session 5)
- 5/5 grün gegen die echte Rust-Edge auf kiara-dev (qwen3-0.6b-q8, echte
  GPU-Inferenz, ssh-port-forward). Golden-Property bewiesen: dieselbe
  Suite läuft unverändert gegen Python UND Rust. Reproduktion:
  `ssh -L 8779:localhost:8779` + `SIDECAR_LIVE_URL=http://localhost:8779`
  (dedizierte Test-Instanz mit kleinem Model-Dir — das 27B passt nicht
  neben den Python-Sidecar).

### 🔵 vLLM-Backend nicht im Rust-Edge
- Python mesh-server kann vLLM (NVFP4, safetensors); Rust-Edge spricht nur
  llama.cpp/GGUF. Bewusste v0-Entscheidung, aber echte Capability-Lücke für
  CUDA-Workstations.
- **Einordnen**: Roadmap-Entscheidung, kein Bug.

### ~~Named-Edge-Routing~~ — ERLEDIGT (Session 6, `b139c98d`)
- `/api/edge/{name}/v1/...` pro Edge, unknown → 404, unnamed = default.
  Per-Edge-Base-URL im EdgesTab. Live auf kiara-dev verifiziert
  (named-tunnel 200, unknown 404).

### 🔵 i18n ja/zh Content-Fallback
- EdgesTab: russisch vollständig, ja/zh nur native Tab-Labels + englischer
  Content. Ehrlicher Zwischenstand — native Übersetzung im nächsten
  Übersetzungsdurchgang. Grund: Output-Pipeline strippt CJK (siehe unten).

### 🔵 Output-Pipeline strippt Multibyte-CJK/Kyrillisch
- Prozess-Befund: mein Output kanalisiert 3-byte-UTF-8 (CJK) und Kyrillisch
  nicht — Latin-Diakritika überleben. Workaround: Dezimal-Codepoint-
  Konstruktion. Betrifft alle zukünftigen i18n-Arbeiten.
- **Konsequenz**: bei Übersetzungsarbeiten immer Escape-Encoding nutzen
  oder Nutzer um Review bitten.

### ⚪ AR-App Integrationsaufgaben (Unity-Repo)
- Serverseitig fertig + dokumentiert in `docs/ar-app-integration-tasks.md`.
  Offene Punkte dort: Sync-Token-Header-Support, Klärung ob die App
  `/api/instructions` aufruft (würde seit WS-B-Review 401en), Conflict-Copy-UX.
- Blockiert auf Unity-Maintainer.

### ⚪ diskcache CVE — kein Upstream-Fix
- Projekt seit 2023 ungepflegt; Pickle-Exploit erfordert lokalen
  Schreibzugriff. Akzeptiertes LAN-Risiko, dokumentiert im Session-3-Log.
- **Option**: diskcache durch eigenes kleines Cache-Modul ersetzen oder
  Fork patchen — Aufwand/Nutzen bisher nicht gerechtfertigt.

### ⚪ diffusers Dependabot-Alerts
- Auf kiara bereits gepatcht (0.39.0); Dependabot scannt main. Cleart erst
  beim Merge. Merge-Timing ist Nutzerentscheidung.

### ⚪ transformers 5.x Migration
- Eigenes Arbeitspaket mit Hardware-Verifikation, Analyse im Session-3-Log
  (mflux will nativ tf5.5+, mlx-lm-Pin und huggingface_hub-Klemme lösen sich).
  4 der 5 verbleibenden High-Alerts.

### ⚪ Admin-Default-Passwort auf kiara-dev
- `admin/kiara-admin` dokumentierter Default; Nutzer zweimal erinnert
  (Einstellungen → Benutzer). Unklar ob geändert — nicht verifizierbar ohne
  Eingriff.

### 🔵 README Team-Platzhalter
- TH Köln Kontaktpersonen aus AR-README übernommen (Leon Munz, Yannick
  Klein, Manas Raskar); ggf. weitere Mitglieder fehlen. Nutzer ergänzt.

### 🔵 kiara-dev docker-DNS daemon.json
- Uni-Resolver (139.6.1.x) gepinnt, im Heim-LAN unerreichbar → Builds
  brauchen `network: host`-Workaround (im Override dokumentiert). Proper
  Fix braucht sudo auf daemon.json.

### 🔵 macOS mem_free_mb honest-null
- sysinfo `available_memory()` auf macOS unimplementiert (0.33–0.37
  verifiziert). Edge reported korrekt null statt falscher 0; Linux/cuda
  Zielplattformen haben echte Werte. Kein Fix nötig/möglich unsererseits —
  upstream.

## Erledigt (archiviert aus diesem Register)
- ~~Host-nginx besetzt :80 auf kiara-dev~~ — Nutzer hat Dienst entfernt,
  Port-80-Binding restauriert (Session 4).
- ~~MCP default-open~~ — Token-Auto-Provisionierung `621f5e93`.
- ~~/api/instructions öffentlich~~ — hinter Login, Delete admin-only.
- ~~Delete-Guide orphaned media~~ — Kaskade implementiert.
- ~~npm vulnerabilities~~ — 0 vulnerabilities verifiziert.
- ~~filelock (30 Alerts)~~ — 4.3.3.

## mesh-server child-orphans on parent death (found 2026-12-14 session 7)

`pkill meshserver` orphans the llama-server/vllm children — they keep VRAM
pinned (measured: 5170 MiB zombie llama-server blocked the vLLM KV pool
down to 0.26 GiB available). Same bug class as the Rust-edge killpg gap.
Impact: every watchdog respawn after an unclean mesh-server death can
fail model loads. Fix direction: process-group kill or atexit child-reap
in the meshserver adapter supervisor. Reproduced + worked around manually
during the DaisyRose-vLLM production switchover.

## mesh-server cold-start latency after boot (operational, found session 7)

After a host reboot the first LLM request pays the vLLM engine startup
(~25-40 s warm page cache, minutes truly cold — torch import, weights,
CUDA graphs). No prewarming exists: the mesh server loads nothing until
asked. Candidate fix: configurable startup preload (autoload model id in
mesh-server.env, spawned after respawn) so production is warm before the
first user request instead of because of it.

## vllm flag in catalog order vs gpu reality (documentation note)

`vllm_max_len=98304` is validated on the RTX 5090 32 GB: fp16 KV needs
3.89 GiB of the 4.15 GiB post-weight/graphs remainder at 96k — thin
concurrency headroom. fp8 KV would double effective capacity (vLLM
estimates max len 99200 at fp16 already) but DaisyRose ships no kv
scales in hf_quant_config — quality unverified, do not enable blindly;
A/B against fp16 first. gpu_util stays 0.9 — the card drives a desktop
(xorg present) and needs the headroom.

## think-split truncation edge (found 2026-12-14 — **RESOLVED 2026-12-15**, `d9e564d4`)

> Resolution: exactly the 'proper fix' below was implemented — the adapter's
> `implicit_think_open` capability IS threaded into the non-stream split (the
> stream path already had it; the 'unsolvable without model information'
> verdict was wrong, the information existed). Absence of the close tag is
> structural proof under a pre-opened template, not a guess. Live-verified in
> production: max_tokens-truncated DaisyRose answer returns finish_reason=length
> with content '' and reasoning_content carrying the partial CoT.


**Symptom**: `max_tokens` truncating INSIDE the reasoning block of an
implicit-open model (qwen3.x via vllm) leaks the partial CoT into
`content` instead of `reasoning_content`. Reproduced live on kiara-dev
with `max_tokens=8` (content held "The user is asking me…"); with
sufficient budget the split is correct (`content` exact,
`reasoning_content` clean).

**Root cause** (verified in `mesh_server/meshserver/llm_proxy.py`
`split_reasoning_text`): the implicit-open branch requires `</think>`
to be present; truncated output contains NEITHER tag, falls through the
explicit-tag loop, everything lands in visible. The pure function cannot
disambiguate "implicit-open truncated mid-reasoning" from "thinking
disabled, plain answer" — that knowledge is per-request (template
kwargs) + per-adapter (capability class) and is not threaded in.

**Proper fix**: thread adapter transformer-class + request thinking
state into the split decision; when implicit-open applies and no close
tag ever arrived, treat the whole body as reasoning with empty content.
~1-2h with tests. Severity low: only affects responses truncated inside
reasoning, failure is visible not silent-corrupting.

## session-8 resolutions (2026-12-14)

- ~~kaltstartlatenz~~ → mesh-server `llm_autoload` implemented; warmup drives a
  synthetic request through the real production path in the app lifespan.
  Verified live: `autoload.done status 200 elapsed_s 55.6` (kiara-dev).
- ~~child-orphan-reaping mesh-server~~ → pgid state file
  `/tmp/meshserver-jobs/llm-children.json` + watchdog /proc sweep before respawn.
  SIGKILL hard test passed end-to-end: orphan engine group killed, GPU freed,
  respawn+autoload recovered, exact-token compliance restored.
- ~~rust edge vllm~~ → full lane implemented + validated with real vLLM
  (Qwen3-0.6B safetensors on kiara-dev): scan, auto-load spawn argv, tool-parser
  auto-probe (registry versioned!), SSE streaming, usage. Precedence: vllm wins
  on id collision. Production edge on kiara-dev has EDGE_VLLM_BIN active.

## new findings (2026-12-14 session 8)

- ~~kiara-edge journal silent~~ → NOT A BUG: unit sets
  `StandardOutput=append:%h/edge-link.log` — application logs live in that
  file, not the journal. Tunnel connectivity confirmed there.
- **admin login shape**: `admin/admin` against kiara-dev /api/auth/login
  returned 401 — either the password IS changed (then close the long-standing
  item) or the login payload shape differs (verify next session).
- **no mesh unload endpoint**: maintenance windows need the
  stop-updater→stop-mesh→test→restore dance; a `/v1/models/{id}/unload`
  endpoint would make this clean. Small mesh feature.
- **SIGTERM-instant-death orphan residue (edge)**: process-group kill is now
  implemented for all Rust-controlled paths (swap/shutdown/drop), but a raw
  SIGTERM/SIGKILL on the edge itself runs no destructors — vllm grandchildren
  leak VRAM until manual cleanup (observed live: two test-vllm orphans blocked
  the daisyrose production reload). systemd KillMode=control-group (default)
  sweeps the unit cgroup on service stop, so the SYSTEMD production path is
  covered; manual/nohup edge runs are not. If manual runs matter, port the
  mesh-side pgid-state-file + watchdog-sweep pattern. Priority medium-low.
- **`pkill -f` self-kill trap — THIRD occurrence**: any remote command whose
  own cmdline contains the searched pattern kills the ssh shell itself.
  Mitigation that works: regex-trick `grep -E "879[8]"` (the pattern string
  itself doesn't contain the literal). Never use bare port/pattern matches.

## audit session-9 residual items (2026-12-14)

- **contract §8 management surface missing in rust edge** — the llm lifecycle
  endpoints (`/v1/models/{id}/load|unload|weights|download`, `/register`)
  fall through the catch-all to the child (404). kiara uses the tunnel only
  for llm operations so nothing breaks, but the D2 "drop-in replacement"
  formulation overstates completeness. Either implement or amend the
  contract with an explicit rust-edge scope statement. Priority medium-low.
- **docker-compose.override.yml drift on kiara-dev** — comments claim :80
  dropped, but compose sequence-merging makes port removal-by-omission
  impossible AND :80 is in fact bound + serving (nginx conflict apparently
  resolved otherwise). Rewrite the override to reflect reality + resolve
  the host-nginx question properly (sudo item, still open since session 3).
- **fake adapter listed in production mesh** — cosmetic only (selection
  gated on MESH_FAKE correctly); consider filtering fake adapters from
  listings unless cfg.fake. Trivial.
- **vllm-lane embeddings unverified** — vllm serve on generative models
  exposes embeddings version-dependently; the edge caps claim covers what
  the llama lane delivers. If a real embeddings consumer ever appears,
  verify per-lane reality then. No consumer exists today.
- **KIARA_SYNC_TOKEN unset on kiara-dev** — plan question 4 still awaits
  the user decision; the AR app does not send tokens yet (Unity-side
  rollout documented in docs/ar-app-integration-tasks.md).
- **edge-build/ directory on kiara-dev** — stale pre-hardening binary copy
  still exists at ~/edge-build; now unused after the unit fix. Can be
  deleted (kept as evidence for now); install_service.sh should document
  the single-source-of-truth deployment pattern.

## lessons
- **pipefail**: `pytest | tail -1 && git commit` committed auch bei roten tests — tail's exit-code gewinnt. immer PIPESTATUS prüfen oder pipe vermeiden. (2026-12-15, fast ein roter commit durchgerutscht)

## network path to kiara-dev (diagnosed 2026-12-15 — infrastructure, user-level)

**Symptoms that led here**: frontend slow/hanging + users thrown out shortly
after login. Server-side everything was healthy (load 0.14/24 cores, api 3ms,
sessions stable). The real chain:

1. **server has NO working outbound UDP** — tcpdump-proven: packets leave
   correctly sourced, nothing ever returns (tested udp/53 to 1.1.1.1). The
   mac's UDP works fine. → router (192.168.0.1) or ISP drops UDP. This kills
   tailscale direct wireguard connections permanently — everything relays
   through DERP fra (`tailscale netcheck`: `UDP: false`).
2. relayed traffic is TCP-inside-TCP (the meltdown class) — measured 120ms
   median RTT with huge variance (same tiny resource: 0.19s..3.7s) and bulk
   throughput fluctuating 32..536 KB/s.
3. two client-side defects amplified it into the reported symptoms (both
   fixed in `f633f204`+followup): AuthGate logged users out on any transport
   error (retry:false + isError-as-authfailure), and zero cache headers meant
   the 1.35 MB bundle re-downloaded every visit.

**User-level fix options** (none server-side):
- router: look for UDP filtering/"flood protection"/security features;
  some ISP routers intercept udp/53 only (dns) — but netcheck uses
  udp/3478 stun and still fails, so it's broader. ISP CGNAT brokenness is
  also possible. If UDP returns → tailscale goes direct → order-of-magnitude
  improvement.
- even with NAT, port-forwarding udp/41641 to kiara-dev helps direct
  connections — but ONLY if upstream UDP isn't dead.
- mitigations shipped: immutable hashed-asset caching (bundle downloads
  exactly once ever), gzip (~3x smaller), auth retry-with-backoff so single
  dropped packets cost seconds of spinner instead of a false logout.

## guide-pipeline: plan-lint-gate variance (15.12.)

heatpump demo run 1 failed honestly at the plan-lint gate after 2 reopen
cycles (Stückliste name 'rohrbogen dn 22 anschluss 2x aussen' unmatched,
step 15 elbow binding ambiguous across consistent candidates); run 2 with
identical inputs succeeded. the gate works as designed, but the underlying
extraction variance means demo outcomes are nondeterministic. candidate
investigation: why the BOM-name→part matching missed 'rohrbogen dn 22'
despite the elbow_socket candidates existing — domain-general matching,
never fixture-tuned.
