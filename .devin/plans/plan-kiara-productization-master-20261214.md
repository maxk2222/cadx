# Masterplan: KIARA Produktisierung — UI-Modi, Auth, Sidecar-Verteilung, Rust-Client

Erstellt 2026-12-14. Auftragspaket: (1) Basic/Advanced-Layout, (2) AR-Sync
Brille→Backend-Updates, (3) maschinenpassende Modellauswahl + README,
(4) Backend-Auswahl sidecar vs. externe API für Mesh/Image, (5) Login/Multi-User
(admin/user), (6) Rust-Client für ausgelagerten Sidecar (neue Branch),
(7) README-Überarbeitung (Forschungsprojekt, Team, Quickstart, Default-Passwörter).

**User-Entscheide (2026-12-14):** Rust-Client unterstützt **beide** Verbindungsmodi
(reverse-connect outbound + server inbound). Multi-User = **Login + Rollen, Daten
geteilt** (kein Project-Ownership). Alles in einem Plan.

## 0. Ausgangslage (verifiziert)

- Frontend: 10 Pages (Start, Chat, Projects, Project, Version, Edit, Jobs,
  Library, Stats, Settings), React/Vite/TS-strict, TanStack Query, Tailwind,
  `t()`-Pflicht mit 9 Locales (`frontend/src/i18n/`), SettingsPage 1618 Zeilen
  in Sections (provider/agent/mesh/image/fem/hf/system…). **Kein** UI-Modus-
  Mechanismus vorhanden.
- Backend: **keinerlei Auth/User-Modell** — alle Endpunkte offen (paritätisch
  zur alten Suite). Secrets sind Fernet-verschlüsselt (`secrets_crypto.py`),
  mesh_server hat BearerAuth (`MESH_API_KEY`) — das Haupt-API nichts.
- Settings-Infrastruktur ist stark: DB-gestützte `runtime_config.py` mit Typen,
  `PUT /api/settings` partial-safe, Worker liest zur Laufzeit. `mesh_backend:
  Literal["sidecar","tripo"]` und `image_backend: Literal["sidecar","openai"]`
  **existieren bereits** — Requirement 4 ist teilweise Verdrahtungs-/UI-Arbeit,
  keine Neuerfindung.
- mesh_server (Python/FastAPI): Registry mit Adapter-Klassen, `memory.py` mit
  Host-RAM-Ledger + Live-VRAM-Probe, BearerAuth, `/v1/config` runtime-mutable,
  OpenAI-kompatible Oberfläche, Job-Queue mit Admission-Control, LAN-Modus
  (`--lan`, `MESH_API_KEY` Pflicht bei non-loopback).
- AR-Sync: Vertrag vollständig implementiert (CAS push/pull, conflict-copy,
  upload-attempts); seit 2026-12-14 eval-bereinigt + geschützt; Ports 3000/8000
  bedienen den Vertrag auf kiara-dev. **Die Brille kann heute schon Guides
  zurückspielen** — was fehlt ist Verifikation + das Verwaltungs-UI.

## 1. Workstream-Architektur

```
WS-A  UI-Modi (basic/advanced)            — frontend-only, kein Backend-Zwang
WS-B  Auth: Login + Rollen                — tiefste Backend-Änderung, Gate für WS-C/D
WS-C  Modell-&Backend-Auswahl + README    — Settings/Sidecar-Verdrahtung, klein
WS-D  Rust-Sidecar-Client (neue Branch)   — größtes Einzelprojekt, isoliert
WS-E  AR-Sync Verifikation + Store-UI     — baut auf bereinigtem Stand auf
```

Abhängigkeiten: WS-B vor WS-A-Persistenz (Modus pro User) und vor Härtung der
verteilten Sidecar-Topologie (WS-D). WS-C/D unabhängig voneinander. Reihenfolge-
Empfehlung: WS-C (schnelle Wins) → WS-B (Architektur) → WS-A (UX) → WS-E → WS-D
(größtes Risiko, klar abgegrenzt). Phasen innerhalb der Workstreams sind so
geschnitten, dass jede einzeln mergebar ist.

## 2. WS-C — Modellverfügbarkeit + Backend-Auswahl + README-Basics (klein, zuerst)

1. **Modell-Verfügbarkeitsfilter**: Sidecar `/v1/models` meldet bereits Modelle
   mit Metadaten. Neu: Server-seitige `machine`-Sektion in `/v1/models` oder
   `/v1/config` — arch (cuda/rocm/mlx/cpu), VRAM total/frei, RAM frei
   (memory.py hat die Hälfte schon). Backend-Settings-UI: Modell-Dropdowns
   (vision/code/llm_sidecar_model) listen nur Modelle, die (a) der Sidecar
   meldet UND (b) in die freie VRAM passen — mit t()-Hint "nicht verfügbar:
   braucht X GB". Externe-API-Modus: Freitext wie bisher.
2. **Backend-Auswahl verdrahten**: prüfen wie weit `mesh_backend`/`image_backend`
   heute greifen (tripo/openai-Pfade existieren im Worker?) — Lücken schließen,
   SettingsPage-Sektionen mesh/image um klaren Umschalter "lokaler Sidecar ↔
   externe API" mit je eigenem Feldblock (base_url, key, model) ergänzen.
3. **README-Basics**: Default-Systemrequirements dokumentieren (daisyrose-27b
   NVFP4 bzw. qwen3.8-27b: VRAM-Bedarf je Quantisierung, empfohlene GPU-Klasse,
   RAM, Disk) — Grundlage: `docs/mesh-server-api.md` + host_detect.sh Werte.

## 3. WS-B — Login + Rollen, Daten geteilt

Design (kleinstes ehrliches Inkrement, OWASP-sauber):

1. **User-Modell**: `User(id, username unique, password_hash, role[admin|user],
   created_at, disabled)` — Passwort-Hash Argon2id (oder bcrypt falls bereits
   im Dep-Baum; sonst argon2-cffi als neue Dependency, Version ≥7 Tage alt).
2. **Session**: signiertes httpOnly-Cookie (itsdangerous-Starlette-Session-
   Middleware) oder DB-Session-Tabelle mit Expiry; Cookie-Secret aus
   `KIARA_SETTINGS_KEY`-Ableitung, nicht neu. Kein JWT-Zoo nötig (single-host).
3. **Bootstrap**: beim ersten Start ohne User wird ein admin angelegt —
   Passwort aus `.env` (`KIARA_ADMIN_PASSWORD`, default dokumentiert im README,
   mit erzwungenem Hinweis-Banner "bitte ändern" bis geändert). README-Quickstart
   dokumentiert die Default-Credentials explizit (Anforderung 7).
4. **Enforcement**: FastAPI-Dependency `require_user`/`require_admin` als
   Router-Level-Dependencies. Ausnahmen (öffentlich): `/api/sync/*` + `/api/app/*`
   (Brille! nativer Client ohne Cookiesession — eigenes Token-Modell: statischer
   `KIARA_SYNC_TOKEN` aus .env als Bearer, default leer = offen wie bisher,
   dokumentiert), `/api/health`, Login-Endpoint selbst. SSE-/WS-Endpunkte
   explizit durchdenken (Cookie läuft mit, EventSource kann keine Header —
   Cookie ist hier richtig).
5. **Rollen**: admin = Settings/User-Verwaltung/System-Update/Backup;
   user = alles Fachliche (Projekte, Guides, Jobs). `require_admin` auf
   settings/system/users-Routern.
6. **Login-UI**: `/login`-Route, Redirect-Gate im App-Router (TanStack Query
   `GET /api/auth/me`), User-Verwaltung im Settings (admin: User anlegen/
   deaktivieren/Passwort-Reset), eigener Account: Passwort ändern.
7. **Migration**: bestehende Daten bleiben gemeinsam sichtbar (geteilte Daten
   per Entscheid). System-User für arq-Worker intern irrelevant (Worker liest
   DB direkt, keine Auth nötig intern).
8. Tests: Login-Flow, Rollen-Matrix (403/401 je Endpoint-Gruppe), Cookie-
   Attribute, Brillen-Endpunkte ohne Login erreichbar.

## 4. WS-A — Basic/Advanced-Layout

1. **Setting**: `ui_mode: "basic"|"advanced"` — global als Runtime-Setting
   (advanced default), perspektivisch pro User sobald WS-B steht. Switch
   prominent in Settings (basic: als einziges sichtbares Setting oben) +
   kleiner Toggle im Header für advanced.
2. **Basic = Laien-Guide-Erstellung**: StartPage-reduziert (großer "PDF/
   Anleitung hochladen"-Flow), Projektliste simpel, Guide-Fortschritt als
   Schritte-Anzeige, fertige Guides mit AR-/Export-Aktionen. Ausgeblendet in
   basic: JobsPage, LibraryPage, StatsPage, FEM/TopOpt-Panels, CodeView,
   DfmPanel, FeatureEdit, Mesh-Gen/Compare/Anchors, Versionsbaum-Details,
   Experten-Settings. Implementierung: zentraler `useUiMode()`-Hook +
   `mode`-Prop/Conditional an Nav (`App.tsx` RoutedViews) und Panel-Ebenen —
   NICHT Seiten löschen, nur nicht verlinken + Panels kollabieren;
   direkte URL auf Advanced-Page in basic → Hinweis+Redirect.
3. **i18n**: alle neuen Strings in allen 9 Locales (Pflicht, i18nParity-Test
   existiert — nutzt ihn als Gate).
4. E2E-fähig: der Laien-Flow PDF→Guide→AR muss in basic vollständig
   selbst-erklärend sein (Texte aus den Guide-Editor-Texte-Plänen nutzen).

## 5. WS-E — AR-Sync-Verifikation + minimales Store-UI

1. **Verifikationspfad** (P7 aus dem Parity-Plan): Edit an akzeptierter
   Version → contentHash/version++ → Pull aktualisiert — als Integrationstest
   gegen die Sync-Ops, nicht manuell.
2. **Guide-Liste im Web** (basic-tauglich!): neue Guide-Seite oder
   Projekt-Tab: Liste aus `/api/instructions` (Backend: ungefiltert +
   `arVisible`-Badge wie im Dec-1-Plan vorgesehen — Endpoint heute gefiltert,
   kleine Änderung), Titel/Sprache/Version/updatedAt, Löschen (admin),
   CAS-Konflikt-Anzeige. Das ist die Antwort auf "glasses update guides on
   web backend" sichtbar machen: von der Brille gepushte Updates erscheinen
   hier mit Versionshistorie.
3. Kein vollständiger Suite-Editor-Nachbau (Nicht-Ziel bestätigt im
   Parity-Plan) — Anzeige + Verwaltung, nicht Placement-Editing.

## 6. WS-D — Rust-Sidecar-Client (neue Branch `rust-sidecar`)

Größtes Projekt; in Phasen mit klarer Vertragsgrenze. **Der Vertrag ist die
OpenAI-kompatible Surface, die kiara heute nutzt** — der Rust-Client muss sie
bit-gleich bedienen (Server-Modus) bzw. den Job-Transport spiegeln
(Reverse-Modus).

Phase D1 — Vertrag einfrieren (halber Tag, VOR jeder Rust-Zeile):
- `docs/sidecar-contract.md`: exakte Endpunkte/Felder die kiara konsumiert
  (`/v1/chat/completions` inkl. streaming/multimodal-parts/tool-calls/
  reasoning-effort-Dialekt, `/v1/models` dual-shape + `context_len`,
  `/v1/images/generations|edits`, `/v1/config` get/put, `/v1/health`,
  `/v1/queue`?, Bearer-Auth, 503-Admission mit retry_after_s) — aus
  backend/kiara/llm/client.py + mesh-Zugriffen abgeleitet, mit
  Beispiel-Payloads. Golden-Test: pytest-Suite, die den Vertrag gegen den
  Python-Sidecar pinnt (läuft heute gegen fake), damit Rust dagegen
  verifiziert werden kann.

Phase D2 — Rust-Core `kiara-edge` (Cargo-Binary, ein Crate):
- llama.cpp-Binding: NICHT selbst nachbauen — `llama-server` Binary als
  Child-Prozess steuern (wie der Python-Adapter!) mit Auto-Load/Unload,
  KV/parallel-Flags, probing. Das ist der ehrliche 80%-Pfad; vLLM bleibt
  Python-Sidecar-exklusiv (CUDA-NVFP4-Sonderfall).
- Job-Queue: tokio-basiert, Admission wie memory.py (VRAM-Ledger),
  Model-Registry aus server_config.json-äquivalenter YAML/JSON.
- HTTP: axum, SSE-streaming, bearer-auth, OpenAI-Shape.
- Server-Modus = drop-in Ersatz für mesh_server (Port 8765, gleiche Env-
  Namen wo sinnvoll).

Phase D3 — Reverse-Connect-Modus:
- Client verbindet outbound (wss) zum Backend; Backend bekommt dafür einen
  neuen Endpunkt `/api/sidecar/link` (admin-token-registriert). Backend
  proxied LLM/Mesh/Image-Calls durch den Tunnel (Request/Response-Framing,
  Binary-Streams für Images). Vorteil: kein API-Key/Port auf der GPU-Machine,
  NAT-tauglich, "docker run / binary starten und fertig".
- Backend-Seite: Sidecar-Registry (mehrere Edges gleichzeitig, health,
  capabilities), Routing `mesh_backend=edge:<name>` — Settings-UI zeigt
  verbundene Edges.

Phase D4 — Härtung: TLS/Token, Reconnect-Backoff, Backpressure, Tests mit
Golden-Suite aus D1, Install-Skripte (systemd/launchd), Doku.

Begründung Rust: kleine statische Binary für fremde GPU-Workstations,
kein Python-Setup, Prozessaufsicht + Speicherdisziplin. **Keine**
Reimplementierung der Mesh-Gen-Pipeline in Rust — Mesh-Gen bleibt vorerst
Python-Sidecar (Rust-Client kann ihn als Child hosten oder als remote
deklarieren); Rust deckt zuerst LLM + Image ab, Mesh optional via
Python-Child-Bridge.

## 7. README + Doku (Requirement 7)

- Forschungsprojekt-Beschreibung (KIARA-Kontext, SHK/Pfleffi-Linie,
  Paper-Bezug), Mitglieder/Entwickler-Sektion (vom User zu befüllende
  Platzhalter klar markieren!), Quickstart: docker compose up + erste
  Anleitung in 5 Schritten, Default-Credentials-Tabelle (admin-Passwort-
  Herkunft, MESH_API_KEY, update-token) mit "sofort ändern"-Hinweisen,
  Hardware-Matrix (aus WS-C.3), Ports-Topologie-Diagramm inkl. 3000/8000/80,
  Verweis auf docs/* für Vertiefung. EN+DE? — Entscheid: README bleibt EN
  mit deutschem Abstract (Projektkonvention prüfen).

## 8. Subagent-Paketierung (bis zu 3 parallel)

Workstreams sind so geschnitten, dass sie auf getrennten Filesets arbeiten:
- Agent 1: WS-C (settings/mesh_server/docs) — klein, zuerst
- Agent 2: WS-B (backend auth + login UI) — nach WS-C
- Agent 3: WS-A (frontend-only) — parallel zu WS-B möglich, Konfliktfreiheit
  durch File-Trennung (A: components/pages, B: backend + eigene Login-Files)
- WS-D: eigene Branch, sequentiell nach D1-Vertrag, idealerweise ein Agent
  pro Phase
- WS-E: klein, kann ich direkt

Jede Phase endet mit: Tests grün (make test + i18nParity + neue), ruff/
tsc sauber, Commit als maxk2222 ohne Attribution, Update dieses Plans.

## 9. Explizite Nicht-Ziele

- Kein Project-Ownership/Mandanten (User-Entscheid: geteilte Daten)
- Kein Suite-Editor-Nachbau im Web (Parity-Plan-Nicht-Ziel)
- Keine Mesh-Gen-Reimplementierung in Rust (Python-Bridge stattdessen)
- Keine Änderung am AR-Wire-Schema (Brillen-Kompatibilität ist sakrosankt)

## 10. Offene Fragen an den User (nicht blockierend für WS-C/B-Start)

1. Mitglieder/Entwickler-Namen für README + Forschungsprojekt-Blurb
   (Kurztext oder Verweis)?
2. Default-Admin-Passwort: fest dokumentiert (z. B. kiara-admin) oder
   generiert-beim-ersten-Start (sicherer, aber README sagt dann "siehe
   Log/data/.initial-admin")?
3. Rust-Client Zielplattformen: Linux-only oder auch Windows-Workstations
   (beeinflusst Packaging)?
4. Soll die Brillen-Sync-Token-Pflicht (WS-B.4) auf kiara-dev aktiviert
   werden — dann muss die App den Token mitschicken (App-Update nötig?) —
   oder bleibt die Brille im LAN offen wie bisher?

---

## Fortschrittslog (wird je Session aktualisiert)

### 2026-12-14 — Session 1
- **WS-C.1 Backend+Frontend-Kern FERTIG** (Commits `84713ab9`, `5a8eda16`):
  - mesh_server: `/v1/health` + `/v1/models` melden machine (device,
    mem_free/total, vram_free/total via pynvml); 261 mesh-server-Tests grün
  - kiara: `/api/mesh/models` annotiert `runnable`+`unavailable_reason`
    pro Modell (`machine_fit` — VRAM auf cuda/rocm, RAM sonst; honest None);
    5 Unit-Tests; `/api/mesh/health` reicht Machine-Felder durch
  - Settings-UI: LLM-Dropdowns disablen nicht-lauffähige Modelle mit
    Grund inline; i18n `not_runnable` in 9 Locales; Parity 10/10
    (inkl. Fix des pre-existing `asset.delete`-Namespace-Bugs im Wizard)
- **Verifiziert**: Backend-Auswahl mesh/image (sidecar↔extern) existiert
  bereits voll verdrahtet — WS-C.2 reduziert sich auf UI-Polish + Doku
- **Subagents nicht verfügbar** (no API providers) — Implementierung
  erfolgt sequentiell durch Hauptsession

### 2026-12-14 — Session 2
- **WS-C.2 FERTIG** (`fd2b2e43`): machine-summary im ModelsTab, mesh-dropdown
  fit-filter, machine types
- **WS-C.3 FERTIG** (`2d6750bf`): README Hardware-Matrix mit verifizierten
  Modell-Footprints
- **WS-B KERN FERTIG** (`edd090b6`) — Login + Rollen implementiert:
  - User/AuthSession-Tabellen + Alembic-Migration (Chain auf a8c9d0e1f2g3
    rebased — single head)
  - argon2id-Hashing, serverseitige Sessions (sha256-token-store, revozierbar),
    uniform-401, kein User-Enumeration-Leak
  - Enforcement-Matrix: User-Router require_user, settings/system require_admin;
    AR-Sync + health + auth public; Open-Mode bei leerer User-Tabelle
  - Bootstrap: KIARA_ADMIN_PASSWORD oder Default `kiara-admin` (README-doku),
    KIARA_AUTH_BOOTSTRAP=off für Tests; Startup-Warnung bei Default
  - evalkit: lazy-login bei erstem 401 (KIARA_EVAL_USER/_PASSWORD env-chain)
  - Frontend: AuthGate, LoginPage, 401-event → Login-Swap, Logout in Nav,
    UsersTab (admin: create/disable/role; alle: eigenes Passwort), Settings-Nav
    für non-admins versteckt; i18n 9 Locales, Parity 10/10, tsc sauber
  - 5 Auth-Tests grün (open-mode, login-flow, role-matrix, revocation,
    sync-public)
- **Paper-Track VERWORFEN** (User-Entscheidung) — evals/results bleibt
  liegen, keine weitere Auswertung

### 2026-12-15 — Session 3
- **kiara-dev Reboot verifiziert**: GPU zurück (RTX 5090, NVML ok),
  mesh-server läuft mit neuem WS-C-Code — machine-Telemetrie live
  (12.5/34GB VRAM frei, 60GB RAM); deploy abgeschlossen, Auth aktiv
  (admin/kiara-admin verifiziert), sync public, UI auf :3000/:8080
  (host-nginx besetzt :80 — sudo-Aktion offen beim User)
- **WS-A KERN FERTIG** (`1cfda0d4` mit WS-E): useUiMode() localStorage-hook,
  Nav-Filterung (jobs/stats/library advanced-only), RequireAdvanced-Guards,
  Mode-Toggle in Nav + Settings-Card, StepGoal basic=guide-only,
  VersionPage Expert-Tabs in basic versteckt; 183/183 Frontend-Tests grün
- **WS-E FERTIG** (`1cfda0d4`): Verifikations-Integrationstest (web-edit →
  version++/hash → pull aktualisiert — beim ersten Lauf grün, Kette war
  bereits korrekt, jetzt festgepinnt); /api/instructions ungefiltert +
  arVisible-Flag; GuidesPage mit Store-Liste + admin-delete; guides-
  Namespace in 9 Locales, Parity 10/10
- **WS-D D1 FERTIG** (`rust-sidecar`-Branch): docs/sidecar-contract.md
  friert die Consumer-Sicht ein (dual-shape models, reasoning-dialekt,
  usage-Kalibrierung, 503-admission, fail-closed-auth, auto-load-invariant);
  Golden-Tests 4/5 grün (live-variant skippt ohne SIDECAR_LIVE_URL)
- **WS-D D2 ANGEFANGEN**: edge/-Crate (axum+reqwest) — config env-kompatibel,
  machine-telemetrie (sysinfo+nvidia-smi), llama-server-supervisor mit
  auto-load-swap, streaming-proxy; compile-verifikation läuft

### Nächste Schritte (Session 4+)
1. WS-D D2 abschließen: compile + smoke gegen echten llama-server,
   v1/config, images/embeddings-pfade prüfen; dann D3 reverse-connect
2. WS-B/Polish-Rest: autostart auf kiara-dev (mesh-server+watchdog
   überlebten reboot nicht — systemd-user oder host-nginx-deaktivierung
   durch User), host-nginx :80 sudo-Aktion
3. README Gesamtüberarbeitung (Forschungsprojekt, Team, Quickstart,
   Default-Credentials admin/kiara-admin, Hardware-Matrix ist bereits drin)
4. WS-A Vertiefung falls nötig (ProjectPage/ProjectsPage basic-Polish)
5. Gründliches Gesamt-Review aller Arbeitspakete

### 2026-12-14 — Session 3 (Review-Durchgang + Fixes)
**Gründliches Gesamt-Review aller Workstreams — Befunde und Fixes:**

- **WS-B Review — 3 kritische Lücken gefunden + geschlossen:**
  1. `/mcp` default-open (`621f5e93`): KIARA_MCP_TOKEN unset = unauthenticated,
     obwohl Login enforced. Fix: Lifespan provisioniert Token (env wins,
     persistiert encrypted in AppSetting, stabil über Restarts), Middleware
     resolved lazy per-request, admin-sichtbar im Settings-Echo.
  2. `/api/instructions` komplett öffentlich (incl. DELETE + translate=
     LLM-Kosten): Ummountiert hinter require_user, delete hinter require_admin.
     Beleg dass Brillen die Surface nicht nutzen: ihr Pull-Pfad ist /sync
     mit eigenem Visibility-Gate. 7/7 Auth-Tests, 397/397 Guide-Tests grün.
  3. Sync-Mutations-Oberfläche dokumentiert + optionaler `KIARA_SYNC_TOKEN`
     als Migrationspfad (enforced-when-set, health/app-update exempt) —
     Server-Seite fertig, AR-App-Support ist Folgeaufgabe im Unity-Repo.
  - SSE verifiziert im require_user-Verbund; Cookie-Flags deliberat +
    dokumentiert; CORS eng (vite-dev only); README Security-Model-Sektion.
- **WS-E Review — Alt-Suite-Bug gefixt:** delete_guide kaskadiert jetzt den
  kompletten Guide-Baum (media_index + media files) — Suite-Bug "orphaned
  media" geschlossen, Test gepinnt. arVisible-Semantik verifiziert korrekt
  für beide Provenienzen (Headset-Guides ohne Source-Version bleiben sichtbar).
  global_assets-404 bestätigt als intentionale Vertragsentscheidung.
- **WS-A Review — Kernlücke geschlossen** (`1a77698e`): Flow-Seiten reagierten
  gar nicht auf basic. ProjectPage kollabiert jetzt auf Guide-Preview +
  Parts/Versions (CAD-Workbench/Assets/Chat-Button hidden), Chat advanced-only
  in Nav + Routing. ProjectsPage verifiziert inhärent lay-tauglich. 183/183
  Frontend-Tests grün.
- **WS-C Review — keine Befunde:** machine_fit capacity-vs-pressure ist
  dokumentiertes Layering (Admission liegt beim Sidecar), runnable=None
  blockiert im Frontend korrekt nicht, est_mem_mb ist ctx/offload-aware.
- **WS-D Review** (`rust-sidecar` `69e99476`): mem_free_mb:0 root-caused —
  sysinfo available_memory() auf macOS unimplemented (0.33–0.37 verifiziert),
  false-zero ist schlimmer als unknown → honest-null-Guard. Linux/cuda-
  Zielplattformen unbetroffen. Supervisor/Proxy/Vertrag sonst ohne Befund:
  passthrough-body erfüllt Reasoning-Dialekt per Konstruktion, kein
  serverseitiger reasoning-parser (Vertrag §think-tags). Offen unverändert:
  /v1/config, VRAM-Ledger, live-llama-Verifikation, D3 reverse-connect.

**Alle Fixes gepusht; kiara-dev Deploy der Auth-Härtung eingeleitet.**

### 2026-12-14 — Session 3 Zusatz (Vulnerabilities + AR-Doku)
- **npm: 0 vulnerabilities** — audit-fix (cross-spawn critical/high,
  minimatch, react-router, typescript-eslint) + i18next 25→26.3.4
  (gut gereift; 183/183 Tests, Parity, tsc grün)
- **pip: filelock 4.3.3** via uv constraint-dependencies (30 Alerts;
  neueste Version die ≥7 Tage alt ist — 4.5.x war Tage alt),
  opentelemetry-api 1.46.1 beide Locks; mesh-server 261/261 grün
- **diffusers**: auf kiara bereits gepatcht (0.39.0 ≥ 0.38.0) — Dependabot
  scannt main; Alerts clearen beim kiara→main Merge
- **diskcache**: kein upstream Fix existiert (letztes Release 2023,
  ungepflegt). Akzeptiertes Restrisiko: Pickle-Deserialization erfordert
  lokalen Schreibzugriff aufs Cache-Verzeichnis — außerhalb LAN-Threatmodel
- **transformers 5.x Migration — GEPLANT, nicht begonnen** (5 Alerts,
  RCE-Klasse beim Modell-Laden; einer ungepatcht in allen Versionen:
  "downloads custom generation code before trust consent"). Analyse der
  Blocker: pyproject pinnt transformers<5 wegen mlx-lm<0.30 + mflux-tf4-
  Patch + huggingface_hub<1 — die Migration würde diese Verrenkungen
  sogar ABBBAUEN (mflux will nativ tf5.5+, moderne Modelle laufen schon
  in .venv-llm separat). Benötigt: Adapter-Verifikation auf echter
  Hardware (kiara-dev), huggingface_hub v1 Migration, diffusers-Entpinning.
  Eigenes Arbeitspaket — nicht in Restbudget dieser Session machbar.
- **docs/ar-app-integration-tasks.md**: komplette AR-Seiten-Spezifikation
  (Sync-Token-Rollout, Endpoint-Auth-Inventar, CAS-Garantien, Out-of-scope)

### 2026-12-14 — Session 4 (WS-D D2 Live + D3 komplett)
**WS-D D2d FERTIG — Live-Verifikation auf kiara-dev (RTX 5090):**
- Rust-Edge gegen echten llama-server + qwen3-0.6b-q8 GGUF verifiziert:
  echte Completions mit usage, SSE Token-Streaming, Thinking-Dialekt
  (chat_template_kwargs passthrough), auto-load inkl. Overlay-ctx am Spawn
- /v1/config Roundtrip (persistente Overlay, 422 bei unknown/type),
  Admission exakt vertragsgemäß (2×200+2×503 bei Sättigung, retry_after_s)
- mmproj-Pairing implementiert: genau ein Projektor im Model-Dir → --mmproj
  am Spawn + supports_vision in /v1/models; mmproj-*.gguf scannt nicht mehr
  als ladbares Modell (Rust-Commits 47a42a21, b8e47970)

**WS-D D3 KOMPLETT — Reverse-Connect implementiert + produktiv verifiziert:**
- D3a Backend (`kiara`-Branch): kiara/api/routers/edge_link.py —
  Websocket /api/sidecar/link (KIARA_EDGE_TOKEN, unset = Feature komplett
  geschlossen), In-Memory-Registry (same-name reconnect ersetzt stale),
  Reverse-View /api/edge/v1/... als gewöhnliche OpenAI-kompatible Base-URL
  (gesamte Client-Machinery — caps-probing, usage-Kalibrierung, admission-
  learning — unverändert nutzbar), SSE chunk-by-chunk durch Tunnel-Frames,
  /api/edges admin-gelistet. Zwei latente Hänge durch Live-Socket-Tests
  gefunden + an der Wurzel gefixt: pending-clear bei Disconnect (pre-start
  Waiter hingen 60s), pre-start-Deadline auf REQUEST_TIMEOUT_S (cold-load
  großer Modelle ist legitim minutenlang). 7/7 Tests über echtem
  uvicorn+websockets — exakt das Wire-Protokoll des Rust-Clients.
- D3b Rust link-mode: EDGE_LINK_URL/TOKEN/NAME env, outbound-websocket mit
  reconnect-backoff 1s→60s, Loopback-Reuse-Design (Tunnel-Requests laufen
  über die eigene lokale HTTP-Surface → Admission/Auto-Load/Config existieren
  genau einmal), mpsc-Outbox serialisiert Writes ohne head-of-line-Block.
- **E2E auf Produktion verifiziert**: kiara-dev Edge (cuda) → Tunnel →
  docker-Backend: Registry-Listing mit Live-Telemetrie, Bearer-Enforcement,
  echte GPU-Completion "Hi!" durch den Tunnel, SSE-Streaming chunkweise.
- D3c Settings-UI: EdgesTab (live-polling 5s, machine-telemetrie, caps,
  reverse-baseurl-hinweis), tab+edges-keys in 9 Locales (CJK via Escape-
  Encoding — Output-Pipeline strippt Multibyte; ru voll, ja/zh native
  Tab-Labels + englischer Content-Fallback als ehrlicher Zwischenstand).
- compose: KIARA_EDGE_TOKEN passthrough + .env.example dokumentiert.

**Offen für Session 5+:**
1. Named-edge-Routing bei mehreren Edges (v0: first-registered/default)
2. llm_base_url=/api/edge als Settings-Integration testen (client-
   machinery end-to-end statt curl-probes)
3. Autostart kiara-dev: mesh-server+watchdog+edge als systemd-user-units
4. transformers-5.x Migrationspaket (Hardware-verifiziert, siehe S3-Log)
5. kiara→main Merge-Timing (diffusers-Alerts clearen erst dann)

### 2026-12-14 — Session 5 (Tunnel-Integration + Autostart)
**llm_base_url=/api/edge Integration verifiziert + Vertragsabweichung gefixt:**
- Ehrlicher End-to-End-Test mit der echten Client-Machinery (statt curl):
  LLMClient.chat() komplettiert durch den Tunnel, caps-probing resolved
  context_len=40960 durch den Tunnel
- **Vertragsabweichung gefunden**: Rust-Edge trug context_len nur im
  Management-models[] — der Prober liest data[] zuerst (or-shortcircuit).
  Drei-Schichten-Fix: Rust data[] trägt jetzt Capability-Felder (wie die
  Python-Referenz), probe_context merged beide Shapes statt shortcircuit,
  Vertrag §3 entsprechend verschärft. 70/70 capabilities/audit-Tests grün
- Token-in-Log-Leak im Edge gefixt (query-strip, produktiv verifiziert)

**Golden-Test Live-Variante: 5/5 grün** — erstmals gegen die echte Rust-Edge
(ssh-forward, dedizierte Test-Instanz mit 0.6b-Modell). Golden-Property
bewiesen: unverändert gegen Python UND Rust.

**Autostart kiara-dev KOMPLETT:**
- kiara-updater.service + kiara-edge.service systemd-user, beide active;
  lingering enabled (boot ohne login, kein sudo nötig)
- Fallstrick dokumentiert: Type=simple + Hintergrund-Wrapper = Restart-Loop;
  Type=exec mit Vordergrund-exec ist die korrekte Form. Port-Konflikte beim
  Übergang manuell→systemd (alter Prozess blockiert) — kill then restart
- Reboot-Echttest steht noch aus; Tunnel-Probe nach systemd-Übergabe:
  "tunnel-ok" (Modellantwort durch Produktions-Tunnel)

**Offen für Session 6+:**
1. Reboot-Echttest kiara-dev (einmalig, bestätigt die Autostart-Kette)
2. llm_backend produktiv auf edge umschalten = Nutzerentscheidung
   (llm_base_url=http://api:8000/api/edge/v1 + llm_api_key=edge-token in
   Settings — machinery ist dafür verifiziert bereit)
3. Edge-Deployment-Tooling: build+install+unit als Paket statt manuell
4. Named-edge-routing bei mehreren Edges

### 2026-12-14 — Session 6 (Hardening + Routing + Plan-Restschulden)
**Rust-Edge Hardening** (`19af4e72` cherry-picked):
- Crash-Recovery: loaded_model() liveness-honest (Leichen nicht mehr als
  resident gemeldet), einmaliges auto-heal-retry bei ensure→request-
  Fenster-Crash. Mit kill -9 end-to-end verifiziert: loaded=false nach
  Tod, nächster Request heilt zu 200, Zustand konsistent
- Fehldiagnose-Korrektur: ensure_loaded erkannte Crashs bereits per
  try_wait — die echten Lücken waren Observability + das Race-Fenster

**Named-Edge-Routing** (`b139c98d`): /api/edge/{name}/v1/... pro Edge,
unknown→404, unnamed=first-registered-default. Per-Edge-Base-URL im
EdgesTab. Live auf kiara-dev: named-tunnel 200, unknown 404.

**rust-sidecar Branch integriert + retired**: alle 8 Edge-Commits per
Cherry-Pick auf kiara (true-merge riskant — divergente Shared-Files).
Crate kompiliert auf kiara-Branch. edge/README ehrlich aktualisiert,
edge/install_service.sh (build+systemd-user-unit+env-file) schließt die
Deployment-Tooling-Lücke.

**WS-A.1 Plan-Restschuld geschlossen** (`a0701e23`): per-user ui_mode.
Layered: localStorage bleibt pre-login-layer, Server-Präferenz synct
bei Session über Devices. Migration+Endpoint+Frontend, loop-frei per
Konstruktion. 8/8 auth-Tests, 183/183 Frontend-Tests.

**Masterplan-Status danach: alle Workstreams substanziell abgeschlossen.**
Verbleibend ausschließlich: User-Entscheide (Reboot-Timing, Tunnel-
Produktivschaltung, kiara→main Merge, Admin-Passwort) + eigenständige
Großpakete (transformers-5.x, vLLM-Edge) + Unity-seitige AR-Aufgaben.

### 2026-12-14 — Session 7 (Produktivschaltung DaisyRose-vLLM + Reboot-Echttest)
**Produktivschaltung externer Sidecar — ABGESCHLOSSEN**:
- kiara lief bereits auf llm_backend=sidecar + daisyrose-27b-nvfp4 — aber der
  vLLM-Pfad war nie verdrahtet: install_llm_vllm.sh hatte gedruckt statt
  geschrieben, MESH_LLM_VLLM_BIN fehlte in run/mesh-server.env (ehrlicher
  Fehler statt stiller Fallback — korrekt, aber nie gefixt)
- Weights-Download war broken-symlink-ruine (11 MB statt 21 GB, seit Nov)
- vLLM-Start-Kollision exakt wie in AGENTS.md dokumentiert: 131k braucht
  5.19 GiB KV, verfügbar 4.15 (nach Orphan-Cleanup — ein verwaister
  llama-server hielt 5 GB!). vllm_max_len=98304 gesetzt, persistiert im
  Overlay — die in früherer Produktion bewiesene Konfiguration
- **Throughput: ~118 tok/s** (NVFP4+MTP spec-decode) vs ~30-50 llama.cpp-GGUF

**Echter Integrationsbug root-caused + gefixt** (`78bb4b9e`+2): qwen3.x-
Templates öffnen den Think-Block im Prompt — Output startet mid-reasoning,
nur </think> kommt je an. Der Proxy-Splitter wartete vergeblich auf das
Öffnungs-Tag, CoT landete im sichtbaren Content — auf zwei Ebenen: die
Split-Logik selbst UND der Byte-Prefilter davor. Adapter deklarieren jetzt
implicit_think_open, enable_thinking=false escaped korrekt. Verifiziert
live: stream+non-stream, on+off — content "42", reasoning sauber getrennt.

**Reboot-Echttest kiara-dev — BESTANDEN** (letzter offener Masterplan-Punkt):
- Kaltboot bis ssh: ~20 s (NVMe-Workstation)
- t+40s: alle 7 Container oben (restart-policy), updater+edge active (linger),
  ui:80 200, api 200
- t+~90s: mesh-server vom Watchdog respawnt — ohne jedes Zutun
- Erste LLM-Anfrage cold-loadet vLLM+DaisyRose: **47.55 s bis zur Antwort**
  `reboot-chain-ok` — ehrlich gemessene Kaltstartlatenz, dokumentiert im
  Register (Prewarming als Kandidat)
- kiara-edge (rust) ebenfalls active+tunnelnd nach Boot

**Produktionsverifikation durch die echte Kette**: login → chat → worker →
LLMClient (ctx=98304 source=sidecar, thinking-dialect resolved) → mesh-proxy
(think-split) → vLLM → DaisyRose: exakte Instruktionsbefolgung. Vision
(T2), Tool-Calls (T3), 117 tok/s alles live verifiziert.

**MASTERPLAN: alle Workstreams + alle Nachweispflichten erfüllt.** Übrig:
nur User-Entscheide/externe Pakete wie im Register.

## Session 8 (2026-12-14, Fortsetzung) — Follow-up-Paket: Autoload, Orphan-Reaping, Rust-vLLM

### mesh-server autoload/prewarming — DONE, produktiv verifiziert
- `MESH_LLM_AUTOLOAD=daisyrose-27b-nvfp4` in run/mesh-server.env; warmup feuert
  synthetischen Request durch den echten Produktionspfad im lifespan.
- Produktiv gemessen: `meshserver.autoload.done status 200 elapsed_s 55.6` —
  Modell vorgewärmt ohne User-Request. Kaltstartlatenz eliminiert.
- Härtetest-Befund: beim Zusammenfallen von mesh-restart+updater-restart kann
  der erste autoload 503en (VRAM-Timing) — System konvergiert trotzdem, weil
  on-demand-load transparent nachlädt. Nicht kritisch.

### child-orphan-reaping — DONE, end-to-end gehärtet
- Root cause: vllm EngineCore-Prozesse sind Grandchildren (multiprocessing
  spawn → reparenting auf PID 1). pdeathsig auf dem Direkt-Kind erreicht sie
  nicht; killpg beim Parent-Tod sendet niemand.
- Fix: mesh-server schreibt pgid-State-File `/tmp/meshserver-jobs/llm-children.json`;
  `scripts/update_server.py` Watchdog sweeped /proc (linux-only guard) und
  killt verwaiste Gruppen bevor der Respawn startet.
- **SIGKILL-End-to-End-Härtetest auf kiara-dev bestanden**: mesh-parent kill -9 →
  Frontend starb sofort (pdeathsig), Engine-Orphan kurz am Leben → Watchdog
  loggte `llm-orphan-sweep: pgids=[51956]` → Gruppe inkl. Engine weg (nvidia-smi
  zeigte nur noch den neuen Autoload-Engine 56182, keine 55GB-Doppelbelegung) →
  Respawn + Autoload-Warmup → content exakt `orphan-recovery-ok`,
  reasoning_content sauber getrennt.
- Erkenntnis: EngineCore escaped die Prozessgruppe NICHT (reparenting ja,
  setsid nein) — Gruppen-Sweep reicht. Design-Annahme hielt trotzdem.

### Rust-edge vLLM-Lane — DONE, mit echtem vLLM validiert
- Backend-Abstraktion: `*.gguf` flach → llama.cpp; Unterverzeichnisse mit
  config.json+safetensors → vllm. Kollisionspräzedenz: vllm gewinnt (Default).
- Spawn: `vllm serve <dir> --served-model-name <id> --max-model-len <ctx>
  --gpu-memory-utilization <util> [--max-num-seqs][--kv-cache-dtype]
  [--enforce-eager][--enable-auto-tool-choice --tool-call-parser …]`.
- **Parser-Auto-Probing** (7e1eeff4): Registry wird aus `vllm serve --help=all`
  geprobed (Fallback plain --help), Präferenz qwen3_xml > qwen3_coder > hermes —
  gespiegelt vom python-Adapter. EDGE_VLLM_TOOL_PARSER nur noch Override.
  Hintergrund: manuell geratenes `qwen3` ist kein valider Registry-Name und
  crashte den Spawn — ehrlich gemeldet von der Crash-Detection.
- Echttest kiara-dev (Qwen3-0.6B safetensors, sequentielles Maintenance-Fenster
  weil 32GB-Karte neben util-0.9-DaisyRose keinen zweiten vllm trägt):
  auto-load 200 in 19.5s, SSE-Streaming tokenweise, usage-Accounting korrekt,
  resident-Zweitrequest schnell. gguf+sf Lanes koexistieren im selben Scan.
- VRAM-Budget-Lehre: vllm Fixed-Overhead (torch ctx + weights + warmup) ~2.3GB+
  vor jeglichem KV — neben einer util-0.9-Produktionsinstanz passt auf 32GB
  kein zweiter vllm, auch fp8-KV rettet das nicht (asymptotisch).
- kiara-dev Produktions-Edge: EDGE_VLLM_BIN aktiv in ~/.kiara-edge.env —
  dormant-capable (gguf-dir hat aktuell keine checkpoint-subdirs).

### Fallstricke / Betriebswissen
- `pkill -f <pattern>` matcht die eigene SSH-remote-shell, wenn das Pattern im
  remote-Kommando vorkommt — ZWEIMAL passiert. Immer per /proc/environ-pinpoint
  oder pid-file arbeiten, nie broad-pattern in remote shells.
- kiara caps-prober feuert mesh-requests ab → on-demand-load. Bei Maintenance-
  Fenstern zuerst autoload leeren UND updater+mesh stoppen, sonst racet der
  Reload gegen den Test (genau so passiert, daisyrose lud mitten im vllm-
  Profiling und frass die GPU).
- mesh hat KEINEN öffentlichen unload-endpoint — Eviction ist internes LRU.

## Session 9 (2026-12-14) — Gründliches Gesamt-Audit der Plan-Implementierung

Auftragsgemäß vollständige Verifikation aller Workstream-Claims gegen Code-
Realität + Live-Produktion, nicht gegen den Fortschrittslog. Ergebnis: die
substanzielle Implementierung bestätigt sich weitgehend — aber genau die
Art von Befunden, für die man auditiert:

### Gefunden + GEFIXT (alle live in Produktion verifiziert)

1. **Produktiver Edge lief mit stale pre-hardening Binary** (Hauptbefund).
   Die systemd-unit zeigte auf `%h/edge-build/...` (manuelle Kopie aus
   Session 5), gebaut+deployed wurde aber in `~/cadx/edge` — killpg-
   Härtung, vllm-lane, Parser-Probe fehlten alle im laufenden Prozess,
   obwohl Session-8-Verifikation "active + tunnel connected" meldete.
   Lektion: Prozesszustand ≠ Artefakt-Identität — Verifikation muss das
   laufende Binary selbst prüfen (strings/exe-link). Root-cause-Fix: Unit
   zeigt jetzt auf die cadx-Quelle (kein sync-Schritt mehr zum Vergessen),
   EDGE_VLLM_BIN aktiv. Verifiziert: killpg+probe+vllm-env alle =1 im
   laufenden Prozess.
2. **mmproj-Pairing dir-global → komplette llama-lane in Produktion
   kaputt** (`1a64aff9`). "Genau ein Projektor im dir" hängte
   mmproj-BF16.gguf an JEDES Modell inkl. text-only qwen3-0.6b —
   llama-server starb bei jedem Spawn ("failed to load multimodal
   model"). Entstand vermutlich als die Vision-Weights später im dir
   landeten; Tunnel funktionierte in Session 4/5 noch. Fix: per-Modell-
   Pairing — Name-Affinität (dtype-Tokens tragen keine Modell-Evidenz),
   1:1-dir-Fallback, sonst ehrlich nichts. 3 Regressionstests in exakt
   der Produktions-Fehlergestalt. Live: 200 'Audit-tunnel-ok.' durch
   den Tunnel, usage+cache-tokens korrekt.
3. **Embeddings-Overclaim** (`f9d21aea`+followup): caps meldeten
   embeddings:true, llama spawnte ohne --embeddings → 501. Probe+Flag
   + --pooling last (llama-default 'none' ist nicht OAI-kompatibel).
   Live: 200 mit 1024 dims. kiara nutzt embeddings aktuell nirgends —
   theoretische Vertragsfläche, aber Overclaims verletzen die
   Ehrlichkeitsregel.

### Verifiziert bestanden (Auswahl)

- Auth-Matrix live: 401 auf projects/settings/instructions ohne Login,
  200 health/sync-health; argon2id-OWASP, sha256-server-sessions,
  uniform-401, Enforcement sauber am include-Level (24/24 Router
  abgedeckt), mcp-token-provisioning, cookie httponly+samesite=lax
  deliberate. Alembic: 31 Migrationen single-head b9r0s1t2u3v4.
- Mesh-Produktion: daisyrose loaded ctx=98304, autoload-env,
  llm-children.json pgid-registry aktuell. Orphan-sweep validiert vor
  dem Kill (leader + member-cmdline) — kein blind-killpg.
- Tests alle grün: mesh 266+17skip, frontend 183/183, i18n-parity 10/10,
  edge rust 6/6, contract 12+1skip, sync-parity 28/28.
- Think-splitting: stream+nonstream Verdrahtung korrekt (adapter-
  capability + enable_thinking=false-Exklusion).
- Update/watcheog: compose-healing konservativ korrekt (down-stack
  und ExitCode-0 werden nie resurrected).

### Dokumentierte Abweichungen/Restbefunde (in open-items.md)

- contract §8 management-surface (load/unload/weights/download/register)
  im rust-edge nicht implementiert — catch-all proxied zum Child (404).
  Funktional akzeptabel (kiara nutzt Tunnel nur für llm-ops), aber die
  "drop-in-Ersatz"-Formulierung aus D2 stimmt so nicht vollständig.
- docker-compose.override.yml auf kiara-dev: mechanisch unmögliches
  Intent (compose merged port-Sequenzen — Weglassen entfernt kein
  Mapping) + stale Kommentare; host-nginx läuft weiter (sudo-Item).
- fake-adapter im prod-listing: kosmetisch, Selektion korrekt gegatet.
- embeddings vllm-lane unverifiziert (vllm serve generative modelle —
  pooling-Support versionsabhängig); kein Consumer existiert.
- KIARA_SYNC_TOKEN weiterhin unset (User-Entscheidung Plan-Frage 4).
