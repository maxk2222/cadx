# Optimierungsplan: AR-Brillen-Anbindung cadx/kiara vs. kiara_web_suite (2026-12-11)

Analysegegenstand: `3d_model_agent` @ `kiara` + Deployment auf kiara-dev
(Tailscale `kiara-dev` / 100.96.118.20, LAN `192.168.0.51` u.a.).
Referenz: `kiara_web_suite-Elb_Test_Branch` (Backend uvicorn :8000, Frontend
Next.js :3000, Host-Nginx :80 → `/api/`→:8000, `/`→:3000).
Vorgaben: Brillen-Verhalten wie alte Suite; Übersetzungen = **eigene Guides**
(vom User bestätigt, kein Nested-`translations`-Modell).

## 1. Was heute schon vertragskonform funktioniert (live verifiziert)

- **Wire-Schema identisch**: `kiara/guides/schemas.py` vs. Suite `schemas/guide.py`
  — nur Python-Typing-Syntax unterscheidet sich; `formatVersion=2`, CAS-Felder
  (`version/baseVersion/contentHash`), `steps[].objects[]` kumulativ, extra=allow.
- **Sync-Endpunkte implementiert + dual gemountet** (`/sync` + `/api/sync`):
  health, check_conflict, CAS-POST /guide (428/409, force inert), conflict-copy,
  upload-attempts (create/PUT media/commit/abort), meta, single, guides_from_db,
  DELETE, upload_media, media delete, store, model-changes, app-updates.
- **Live auf kiara-dev**: `/api/sync/health` 200 (5 instructions, 99 media),
  `guides_from_db` liefert GuideSchemaForDB-Docs, CAD-Modelle laden
  (`/api/assets/<guide>/cad_models/Casing.glb` → 200, 1 MB).
- **Erreichbarkeit**: Backend `0.0.0.0:8000` (LAN `192.168.0.51:8000` → 200 —
  dieselbe IP, die die alte next.config hardcodiert hatte), nginx :80 proxied
  `/api/` → api:8000 (→ `:80/api/sync/health` 200).
- **Publish-Pipeline**: 1:1 project↔guide, Publish am Missions-Ende,
  Republish nach Edits (`_republish_if_source`), AR-Sichtbarkeits-Gate
  (accepted + passed), Übersetzungs-Child-Versionen als eigene Guides
  (`guide-<pid>-<lang>`) — gemäß User-Vorgabe.
- **Kein Auth auf Sync** — paritätisch zur Suite (bewusste Nicht-Ziel-Entscheidung).

## 2. Verifizierte Lücken (mit Evidenz)

### L1 — `global_assets` auf kiara-dev leer: Pfeile/Overlays 404 (kritisch)
- Guide-Emission referenziert `/api/sync/global_assets/tools/ArrowStraightLP.fbx`
  (`unity_schema.py:71`); der SHK-Guide enthält **39 Arrow-Objekte** mit dieser URL.
- Auf kiara-dev existiert **kein `/data/global_assets`** — die URL liefert **404**
  (live geprüft). Gleiches gilt für CenterLP/LinkLP/WarningSign etc.
- Parity-Plan v. 20.11. (Phase 2/§C3) forderte das Befüllen aus dem Suite-Repo —
  nie umgesetzt. Suite-Bestand: `uploads/global_assets/{markers,symbols,tools}`
  (ArrowStraightLP/ArrowTurnLP/WarningSign unter **markers/**, Werkzeuge unter tools/).
- **Pfad-Unschärfe**: Suite-v4 emittiert `tools/ArrowStraightLP.fbx`, die Datei liegt
  im Suite-Repo aber unter `markers/` — entweder manuelle Kopie auf dem alten Server
  oder die Unity-App lädt Pfeile gar nicht per URL sondern nutzt Builtin-Prefabs
  (Parity-Risiko 1). **Muss gegen die echte App/den Emulator verifiziert werden** —
  entscheidet, ob L1 sichtbar bricht oder latent ist.

### L2 — Fehlende Global-Assets-/Media-Endpunkte (Editor-/App-Oberfläche)
Live-404 auf kiara-dev, in der Suite vorhanden:
- `GET /sync/global_assets` (Liste, optional `?category=`) — Suite: assets.py:108
- `GET /sync/global_assets/{category}` (Liste je Kategorie) — Suite: assets.py:116
- `POST /sync/upload_global_media` — Suite: assets.py:138
- `DELETE /sync/global_media/{media_id}`
cadx hat stattdessen den neuen `/sync/store`-CRUD (leer auf kiara-dev: `[]`).
Der Suite-Editor (Asset-Bibliothek im Editor-Sidebar) ruft die Listen-Endpunkte
direkt; ob die Brillen-App sie nutzt, ist offen. **Wire-incompatible divergence**.

### L3 — Frontend-Port 3000 fehlt
- Suite-Topologie: Editor auf :3000 (Next.js, proxied `/api/*` → :8000).
- kiara-dev: cadx-nginx publiziert **:80** (`KIARA_HTTP_PORT=80`), auf :3000
  **nichts** (connection refused, live geprüft). Backend :8000 passt.
- Für die Brille irrelevant (spricht nur Backend), aber die Vorgabe
  "frontend 3000 / backend 8000" ist nicht erfüllt — betrifft Operator-
  Bookmarks, Doku, ggf. App-Konfiguration falls sie auf :3000 zeigt.

### L4 — Bare `/sync/*` auf :80 liefert 200 text/html (SPA-Fallback)
`curl :80/sync/health` → 200 HTML statt JSON/404. Client ohne `/api`-Präfix
bekommt eine HTML-Seite mit Erfolgscode — JSON-Parse-Fehler statt klarem 404.
(Suite hatte dasselbe Grundmuster über Next.js; dennoch Härtung sinnvoll:
`/sync` + `/instructions` im nginx mitproxyen oder sauber 404en.)

### L5 — Eval- und Produktiv-Betrieb teilen denselben AR-Store (kritisch für Betrieb)
- **Jeder** erfolgreiche Guide-Run publiziert in den AR-Store
  (`worker_jobs.py:981 publish_run_dir`) — ohne eval_mode-Schutzweiche.
- Aktueller Stand kiara-dev: alle 5 DB-Guides gehören zu `eval:*`-Projekten;
  das Eval-Korpus (121 Läufe am 6.12.) hat sie dutzendfach republiziert.
- Sichtbarkeits-Gate: nur **1 von 5** Guides ist pullbar — der deutsche
  Basis-Guide v8 nicht (source_version weder accepted noch passed,
  weil der letzte Lauf ein Eval war). Effekt: Eval-Läufe können einen
  zuvor akzeptierten Guide von der Brille "nehmen" (kein Retract — aber
  Neu-Pulls und Updates kommen nicht mehr).
- Doku-Schwere: eval-Runs überschreiben den publizierten Inhalt desselben
  guideId — Version-Historie bleibt, das AR-Doc ist aber Eval-Mutation.

### L6 — Nested `translations` im Basis-Doc trotz Eigenständigkeits-Vorgabe
Der Basis-Guide (411 KB!) trägt zusätzlich `translations.en` verschachtelt,
obwohl Übersetzungen eigene Guides sein sollen. Zweite Wahrheitsquelle, die
bei Re-Runs/Retranslation stale werden kann; bläht jeden Pull auf.
(Klären: bewusstes Suite-Kompatiblitäts-Plus aus P4.4 oder Altlast.)

### L7 — Kein AR-Store-UI im cadx-Frontend
Kein Frontend-Code nutzt `/api/instructions` oder `/api/sync` — es gibt keine
Guide-Liste/Store-Sicht/Conflict-Copy-/Media-Verwaltung wie im Suite-Editor.
Editing ist version-scoped pre-publish (GuideEditor in VersionPage) — für den
Generierungs-Workflow ausreichend, aber **nicht** verhaltensgleich mit der
Suite-Editor-Oberfläche. Zusätzlich: `/api/instructions`-Liste filtert aktuell
auf AR-sichtbar (abweichend vom Dec-1-Plan: ungefiltert + arVisible-Badge).

### L8 — CORS nur `localhost:5173`
Für native Brillen-Clients irrelevant; falls je ein Browser-Editor von einer
anderen Origin direkt gegen :8000 soll (z. B. alte Next.js-Suite als Übergang),
blockiert CORS. Suite-Editor-Parität war explizites Nicht-Ziel — Entscheidung
nachbestätigen.

### L9 — App-Releases leer
`/api/app/latest?platform=ml2|quest` → 404 (by design = "kein Update",
Headset startet normal). Kein `data/app_releases`-Bestand, kein publizierter
Release-Prozess auf kiara-dev. Nur relevant wenn OTA-Updates genutzt werden.

### L10 — Offene Vertrags-Fragen aus Parity-Plan (unverifiziert)
- Prefab-Registry: unbekannte `P_*`-Namen — fällt die App generisch zurück?
- 180°-Yaw-Kompensation auf Mesh-Ebene — mit echtem Guide gegen Headset prüfen.
- Konfigurierte Server-URL in der App: unbekannt (kein Discovery-Service) —
  entscheidet welche Ports/Pfade überhaupt zählen.

## 3. Optimierungsplan (priorisiert)

### P1 — global_assets befüllen + Pfadfrage klären (kritisch, klein)
1. Prüfen wie die App Pfeile lädt: Emulator/Headset-Test oder App-Source —
   wird `modelLocation` für `ArrowStraightLP(Clone)`-Objekte gefetcht?
2. `data/global_assets/{markers,symbols,tools}` aus dem Suite-Repo auf
   kiara-dev kopieren; zusätzlich `tools/ArrowStraightLP.fbx`-Kopie ODER
   Emit-Konstante auf `markers/` korrigieren — je nachdem, was die App/der
   Suite-Bestand vorgibt. Verifikation: URL 200 + Headset-Render.
3. Built-ins versionieren: Seed-Verzeichnis ins cadx-Repo (oder eigenes
   Asset-Paket), damit Deployments reproduzierbar sind — nicht manuell.

### P2 — Eval/Produktion entkoppeln (kritisch, mittel)
1. Entscheidung: Evals publizieren nie (`eval_mode`-Guard im Publish-Pfad,
   z. B. `publish_run_dir` skippt bei `version.project.settings.eval_mode`
   bzw. Projektname `eval:*` — ersteres ist sauberer) ODER eigener
   Eval-Stack. Beim Guard: evalkit-Gates prüfen — sie messen Solver-Output,
   nicht den Store, also kein Verlust an Messfläche (verifizieren!).
2. Bestand bereinigen: eval-Guides in der DB sind Testartefakte — nach
   Abschluss der Paper-Evals löschen/archivieren (CAS-DELETE), damit die
   Brillen-Liste produktiv sauber ist.
3. Betriebsregel dokumentieren: jeder Re-Run eines Produktiv-Guides macht
   ihn bis zum Accept unsichtbar; wer re-runnt, muss akzeptieren.
   Optional später: "akzeptierter Stand bleibt publiziert bis Ersatz
   akzeptiert ist" (Publish-Zeiger entkoppeln) — bewusste Produktfrage.

### P3 — Port-Parität herstellen (klein, Infra)
1. App-URL ermitteln (Unity-Projekt oder Build-Config — liegt nicht im
   Workspace; beim Team erfragen). Danach erst entscheiden:
2. `KIARA_HTTP_PORT` auf `3000` (oder Host-Nginx 3000→container) damit
   Editor unter :3000 läuft wie in der Suite; :80 optional zusätzlich.
3. nginx: `/sync/` und `/instructions/` mit an das API proxyen ODER
   sauber 404 statt SPA-HTML-200 (Härtung, vermeidet irreführende Fehler).

### P4 — Wire-Lücken global_assets schließen (mittel)
1. `GET /sync/global_assets[/{category}]` + `POST /sync/upload_global_media`
   + `DELETE /sync/global_media/{id}` als Kompatibilitäts-Schicht über dem
   vorhandenen file_store/media_index nachrüsten (Suite-Semantik 1:1,
   inkl. List-Shape der media_index-Einträge).
2. Klären ob `/sync/store` zusätzlich bestehen bleibt (neues Modell) oder
   intern darauf abgebildet wird — aber die Suite-Pfade müssen bestehen.
3. Contract-Tests: Endpoint-Matrix alt-vs-neu als Testliste, damit keine
   weitere Drift entsteht.

### P5 — Übersetzungs-Modell aufräumen (klein)
1. Klären: nested `translations` im Basis-Doc — falls nur Altlast:
   Emit/Publish so ändern, dass Übersetzungen **nur** als eigene Guides
   erscheinen; bestehende Docs bereinigen (Version++ → Pull aktualisiert).
2. Falls App doch nested nutzt (entgegen der Vorgabe unklar): bewusst
   dokumentieren und Retranslation-Sync sicherstellen.

### P6 — Store-UI / Editor-Parität entscheiden (Produktfrage)
1. Entscheiden ob cadx ein AR-Store-Management braucht (Guide-Liste mit
   AR-Sichtbarkeits-Badge, Löschen, Conflict-Copy, Medien) — minimal wäre
   eine Read-only-Liste aus `/api/instructions` (dann ungefiltert + Badge,
   wie im Dec-1-Plan vorgesehen).
2. Alte Suite-Editor-Parität explizit als Nicht-Ziel bestätigen oder als
   Adapter-Projekt einplanen (dann auch CORS + upload/process-Routen).

### P7 — End-to-End-Verifikation mit der Brille (Abschlussgate)
1. Vom Brillen-Netzsegment: `GET /api/sync/health` auf der produktiven URL.
2. Push/Pull-Schleife: kleine Edit-Änderung an akzeptierter Version →
   contentHash/version++ → Pull liefert Update; Medien (GLB) laden.
3. Visueller Check im Headset: Pfeile, Textfelder, Kontext-Dimming,
   Hero-Previews, Yaw-Orientierung, Sprach-Guide-Auswahl (de/en).
4. Ergebnis + App-URL + Prefab-Verhalten in `docs/ar-sync.md` festhalten
   (Doku fehlt bislang, war Phase-5-Desiderat des Parity-Plans).

## 4. Reihenfolge & Abhängigkeiten

P1+P2 sind die kritischen Betriebsdefekte (Pfeile kaputt/unsicher, Eval-
Vergiftung des Stores). P3 hängt an der App-URL-Frage (Team). P4 ist
Kompatibilitäts-Vervollständigung, P5/P6 Produktentscheide, P7 das
Abschlussgate für alles.

## 5. User-Klarstellungen + Umsetzungsstand (2026-12-14)

**Geklärt durch den User:**
1. Die Brillen-App nimmt eine IP entgegen und **sucht automatisch auf den
   Ports 3000 und 8000** — beide müssen den API-Vertrag bedienen.
2. Pfeile/Overlays sind **Prefab-Builtins** der App — `modelLocation` wird
   für sie nicht gefetcht. L1 entschärft sich dadurch: die 404s sind für
   Pfeile unkritisch; global_assets-Befüllung bleibt nur für künftige
   Werkzeug-/Symbol-Inhalte relevant (Priorität deutlich reduziert).

**Umgesetzt (2026-12-14):**
- **P2 Eval/Prod entkoppelt**:
  - DB + Dateibestand kiara-dev vollständig von Eval-Daten bereinigt
    (pg_dump-Backup in `~/backups/pre-eval-wipe-20261214-123732.sql.gz`;
    4 eval-Projekte, 5 Guides, 58 Versionen/Jobs, 4832 Traces, ~490 MB
    Dateien gelöscht; `evals/results/` = Paper-Evidenz unberührt, 79 MB).
  - `publish_run_dir` publiziert nie mehr für eval-Projekte
    (`project_meta_is_eval`: eval_mode-Settings-Stempel oder `eval:`-Prefix)
    — Commit `4c18e31c`, 396 guide-Tests grün.
  - `GET /api/projects` filtert eval-Projekte default (`include_eval=true`
    für evalkit, das seine durable Projekte weiter findet) — Commit
    `88f93438`, Frontend zeigt Evals nicht mehr.
- **P3 Port-Parität**: `docker-compose.override.yml` auf kiara-dev
  publiziert die frontend-nginx zusätzlich auf **:3000** (neben :80).
  Verifiziert live: `:3000/api/sync/health` 200 auf localhost, LAN
  `192.168.0.51` und Tailscale `100.96.118.20`; `:8000` unverändert direkt.
  Die App findet den Vertrag damit auf beiden Probe-Ports.

**Verbleibend offen:**
- P1 reduziert: global_assets seeden (Werkzeuge/Symbole für künftige
  Inhalte) + fehlende Listen-/Upload-Endpunkte (P4) falls Editor-Kompat
  gewünscht — Prefab-Antwort macht beides nicht mehr kritisch.
- P5 nested translations aufräumen (Produktfrage), P6 Store-UI
  (Produktfrage), P7 End-to-End-Verifikation an der Brille.
- Der Eval-Publish-Guard + Projektfilter werden mit dem laufenden Rebuild
  auf kiara-dev aktiv (Container liefen noch auf Stand vom 6.12.).

## 6. Nebenbefund Eval-Pipeline (kein AR-Thema, aber Systemzustand)


Der Eval-Korpus ist am 6.12. vollständig durchgelaufen (paperv1 42,
paperv2 60+smoke, Ablations noreview/qwen38 je 9): paperv1 11/42 Erfolg,
paperv2 intern deutlich besser (bare/missing_part/no_pipes/text_* je 3/3,
heatpump 9/10), IKEA/abench überwiegend honest-fails, two_pipes 0/3
(trotz Crash-Fix 4ac78fab — Analyse ausstehend), blender 0/3 (erwartet,
kein Blender-MCP). Metrics-Export + Baseline-Save stehen noch aus.
