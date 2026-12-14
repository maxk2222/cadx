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

### 🟡 llama-server-Crash wird nicht erkannt/rust-edge
- Supervisor startet den Child, aber es gibt keinen Health-Loop, der einen
  abgestürzten Child erkennt und neu startet. `kill_on_drop` deckt nur den
  Edge-Shutdown ab; Kommentar im Code verweist auf "killpg hardening pass".
- **Fix**: Child-Watch (try_wait im Supervisor) + respawn mit backoff;
  killpg-Prozessgruppe für unix.

### 🟡 rust-sidecar Branch nie gemergt
- Das `edge/`-Crate lebt nur auf Branch `rust-sidecar`; kiara-dev läuft mit
  manuell kopiertem Build. Kein Merge-Pfad nach kiara/main definiert.
- **Entscheidung nötig**: Crate in Hauptbranch überführen (monorepo) +
  Build/Deploy-Prozess (vorkompiliertes Binary? remote-build-Skript?).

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

### 🔵 Named-Edge-Routing
- Bei mehreren Edges routed die Reverse-View immer zur ersten (default()).
  Settings-UI zeigt alle, aber keine Auswahl. Im Plan (Session-5+-Punkt 1).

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
