# Masterplan v2: AR-Anbindung + Übersetzung für cadx KIARA (2026-12-01)

Analyse: `kiara_web_suite-Elb_Test_Branch` (uvicorn :8000 + Next.js :3000 + Host-Nginx :80)
vs. `3d_model_agent` @ `kiara` (Docker-Stack :8080, FastAPI intern :8000).

## 1. Fakten: wie die elbtest-AR-Anbindung funktioniert

- **Kein Discovery-Dienst** — kein mDNS/Zeroconf/Broadcast im Suite-Code. Die Unity-App
  trägt die Server-URL fest konfiguriert und spricht HTTP.
- Verkabelung: Host-Nginx `:80` → `/`→`:3000` (Editor), `/api/`→`:8000` (Backend).
  App erreicht den Backend-Vertrag auf Port 80 unter `/api/...`.
- Sync-Vertrag (`backend/api/routes/sync.py`): `/health`, `check_conflict`, `POST /guide`
  (CAS), `/guide/{id}/conflict-copy`, `/upload_media`, `/guide-upload-attempts`
  (+PUT media +commit +DELETE), `/guide/{id}/meta`, `/guide/{id}`, `guides_from_db`,
  `DELETE /guide/{id}`. Assets/Store/Updates separat.
- `guides_from_db` (Pull-Selektion): unbekannte guideIds → senden; `version` höher →
  senden; kein `version` → `updatedAt`-Fallback. **Pull-only**: kein Retract —
  ein unsichtbar werdender Guide bleibt als stale Kopie auf dem Gerät (Protokoll-Limit,
  nicht behebbar ohne App-Änderung).

## 2. cadx-Stand: der Vertrag ist vollständig gebaut

- `kiara/guides/` (publish, mutation mit CAS 428/409/contentHash, repository →
  `Guide`-Tabelle, sync_ops, attempts, asset_store, translate, upload_errors,
  semantics), Router `sync.py`/`sync_assets.py`/`guides.py`/`app_updates.py`,
  Mounts in `main.py:149-160` (`/sync` + `/api/sync` + `/instructions` + `/api/...`).
- `unity_schema.build_guide_doc` emittiert den vollen Vertrag (kumulative
  `steps[].objects[]`: Textfelder, P_Photograph, Pfeile, Hero-Previews,
  `modelLocation→/api/assets/{id}/cad_models/…` — Route existiert).
- Publish: `worker_jobs.py:981` `publish_run_dir` am Job-Ende; 1:1 project↔guide
  (`guide-<project_id>`), `Guide.source_version_id` = letzter publizierter Run.
- `/sync/health`-Payload ist der 1:1-Port der Suite.
- `translate_unity_guide` schreibt `output/ar_guide_generation/unity_guide_{lang}.json`,
  serviert via `/api/assets/{id}/{path}` — Pfad konform.

## 3. Verifizierte Lücken (Mechanismus-Ebene)

### 3.1 Erreichbarkeit
- cadx lauscht nur `:8080`. App-URL zeigt auf `:80`/`8000`/`3000` (Suite-Ports) →
  "Backend nicht gefunden". `139.6.153.140` = NAT, forwarded nur `:22` — echte
  LAN-IPs: `192.168.123.222`, `192.168.0.51`, `10.90.167.13` (alle `:8080` → 200 ✓).
- Websuite läuft nun wieder — aber mit **eigener** Guide-DB (keine cadx-Guides).

### 3.2 Edits erreichen das AR-Doc nie
- `publish_run_dir` läuft nur am Missions-Ende. Alle Edit-Routen
  (`/versions/{id}/guide/*`: steps, instances, annotations, rewrite, variant,
  notes) regenerieren `unity_guide.json`/`glb`, republishen nicht →
  synchronisiertes Doc friert auf Missions-Stand ein.

### 3.3 Übersetzung — exakte Feld-Lücken (korrigiert gegenüber v1)
- `translate_guide` (Parity-Route, Doc-Ebene): iteriert `isTextField`-Objekte →
  Step-Textfeld, "Teile:"-Feld UND Annotation-Textfelder (kind="text", sind
  `isTextField`) **werden** übersetzt. **Lücken**: `semantic.safetyHint` pro Step,
  Arrow-`text` (Label auf `is3DModel`-Objekt, kein isTextField).
- `apply_rewrite` (cadx-Pfad, GuideState-Ebene): nur `title`/`text`/`display_text`.
  **Lücken**: `safety_hint`, `annotations[].text`+`label`, `sub_steps[].text`,
  und der Emit-seitig hartcodierte `"Teile: "`-Prefix (unity_schema.py:968 —
  gehört zur Emit-Sprache, nicht zur LLM-Übersetzung).
- `variants["_original"]`-Snapshot deckt nur title/text/display_text → bei
  Varianten-Switch gehen safety_hint/annotation-Originale verloren.

### 3.4 Übersetzung synct nicht + keine neue Version
- `/instructions/{id}/translate` schreibt `translations[lang]` `derived_only` →
  `version` unverändert → `guides_from_db` (version-Vergleich) shippt sie nie an
  bereits gesyncte Geräte.
- Rewrite mutiert dieselbe Version in-place → keine neue Version im Tree.
- `Part`-Modell: `spawn_guide` nutzt `part_name="AR-Guide {stem}"` →
  `resolve_part` matcht per Name → **alle Runs eines Manuals teilen eine Part** →
  `set_version_accepted` (clears siblings, max 1/Part) wählt exakt einen Lauf.

## 4. Masterplan v2

### P1 — Erreichbarkeit (Infra, kein Code)
1. Primär: AR-App auf `http://<lan-ip>:8080` (z.B. `192.168.123.222:8080`).
   Verifikation vom Brillen-Segment: `curl http://<ip>:8080/api/sync/health` →
   `{status:"healthy", database:{instructions_count:…}}`.
2. Fallback wenn App-URL fest auf :80: Host-Nginx `location /` → `127.0.0.1:8080`
   (deckt /api/* + /sync/* + /instructions/* ab — der Frontend-Nginx im Container
   proxied intern weiter). **Nur wenn die Websuite nicht mehr parallel gebraucht
   wird** (sie belegt die gleichen Pfade); sonst App-Port wechseln.
3. Remote-Verifikation sobald SSH zurück: `/api/sync/health` + `guides_from_db`
   Testlauf gegen :8080 aus dem Brillen-Segment.

### P2 — AR-Visibility: nur passed + accepted Guides (User-Requirement)
**"Alle passed und accepted Guides aller Projekte mit Guide anzeigen."**

- Neues Feld `Guide.ar_run_status` (String, Alembic-Migration): beim Publish den
  Outcome-Status speichern (`succeeded`/`needs_review`). Alternativ in `doc`
  einbetten — Spalte ist sauberer für den Filter.
- **Sichtbarkeits-Regel** (read-time):
  `ar_visible := Guide.source_version_id → Version.accepted_at IS NOT NULL
                AND ar_run_status == 'succeeded'`
- **Filter-Orte**: `sync_ops.get_guides_to_pull` (`guide_repository.find_all()`
  → sichtbare join-filtern) + `GET /sync/guide/{id}/meta` (404 wenn unsichtbar —
  App behandelt fehlendes Meta sauber). `/api/instructions`-Liste bleibt
  ungefiltert (Editor zeigt alles) + `arVisible`-Feld je Eintrag (UI-Badge).
- **Trigger**:
  1. `set_version_accepted(v, True)` — wenn `v.kind=="guide"`:
     `publish_run_dir` aus **dieser** Version → `source_version_id`=v → sichtbar.
     Akzeptieren wählt damit explizit den AR-sichtbaren Lauf (nicht "der letzte").
  2. `set_version_accepted(v, False)` → unsichtbar.
  3. Missions-Ende-Publish: landet Inhalt; frischer unakzeptierter Run ⇒
     `source_version` unakzeptiert ⇒ unsichtbar bis accepted (strikte Lesart).
  4. Edit auf der akzeptierten Version → Republish, gleiche source_version,
     sichtbar bleibt.
- Protokoll-Limit dokumentieren: Pull-Modell kann ein unsichtbar werdendes Guide
  NICHT vom Gerät löschen (App hält stale Kopie) — bekannt, akzeptiert.
- Eval-Guides (`eval:*`): nie accepted → fluten die Brillen-Liste nicht.

### P3 — Republish nach Edits
- In `routers/guide.py` nach jeder erfolgreichen Mutation: `publish_run_dir` via
  `to_thread` (fail-soft ins Log wie Worker). contentHash→`version`++→Headset
  pullt. Gilt für die akzeptierte (sichtbare) UND unakzeptierte (versteckte)
  Version gleichermaßen — der Filter entscheidet beim Read.

### P4 — Übersetzung vollständig + als neue Version
**Anforderung**: Original-Anleitung bleibt bestehen; ALLE Textfelder des Guides
in der Zielsprache; Übersetzung = neue Version.

1. **`apply_rewrite` erweitern** (rewrite.py): `_RewriteStep` um `safety_hint`,
   `sub_steps[].text`, `annotations[]{text,label}` ergänzen; `guide_rewrite.md`
   Prompt analog; `variants["_original"]`/Rows gleich mitführen.
   `"Teile: "`-Prefix im Emit (`unity_schema.py:968`) über `state.language`
   lokalisieren statt hartcodiert.
2. **`POST /versions/{vid}/guide/translate {language}`** (neu, neben bestehendem
   `rewrite`):
   - Child-`Version` (`kind="guide"`, `parent_id=vid`, neue eigene **Part**
     `AR-Guide {stem} ({lang})` — NICHT dieselbe Part: sonst würde
     `set_version_accepted` Original↔Übersetzung gegeneinander exkludieren).
   - `guide_dir` des Parents kopieren → `apply_rewrite(audience="original",
     language)` auf der Kopie → `state.language=<lang>` → `_regen_unity`/`_regen_glb`.
   - Original-Version unangetastet; Tree zeigt "AR-Guide {stem} ({lang})" als
     eigenes akzeptierbares Blatt.
3. **Publish pro Sprache**: `guide_id_for_project` → `guide-<pid>` (Original) bzw.
   `guide-<pid>-<lang>` (Sprach-Variante). `publish_run_dir` wählt den guideId aus
   `state.language`/`version.options`. Effekt: zwei eigenständige AR-Einträge —
   jedes Feld (inkl. Titel) in der jeweiligen Sprache, kein App-Sprachumschalter
   nötig. Acceptance wirkt pro Sprache unabhängig (P2-Regel pro guideId).
4. **`translations[lang]`-Subtree zusätzlich pflegen** (Suite-Kontrakt):
   beim Publishen der Sprach-Version die übersetzten `steps[].objects` auch als
   `translations[lang]` ins **Basis**-Doc mergen — als versioned Write
   (manueller Translate-Pfad darf `version`++, nur `retranslate`-Autoläufe
   bleiben derived). Damit funktioniert sowohl App-mit-Sprachwahl als auch
   separate Listeneinträge.

### P5 — Tests + Verifikation
- `tests/guide/`: Feldabdeckung (safety_hint/annotations/arrow-label/sub_steps),
  `_original`-Vollständigkeit, Translate-Child-Version (Part separat, Parent
  unangetastet, `guide-<pid>-<lang>`), AR-Visibility (unaccepted→hidden;
  accept→publish+sichtbar mit akzeptiertem Inhalt; un-accept→hidden;
  `guides_from_db`/`meta` filtern), Republish-Hook (Edit→version++→Pull).
- Remote (SSH zurück): `/api/sync/health`, `guides_from_db` mit leerem
  `localGuides` (liefert alle sichtbaren), Push+Pull-Loop gegen :8080.

## Reihenfolge
P1 (sofort, kein Code) → P2+3 (Visibility+Republish — Kern für "Sync klappt")
→ P4 (Übersetzung) → P5 durchgehend. P4.1 ist Vorbedingung von P4.2/3.

## Offene Fragen
- Ist die Server-URL in der AR-App konfigurierbar oder fest verdrahtet?
  (Unity-Client liegt nicht im Workspace — entscheidet P1.1 vs P1.2.)
- Nutzt die Brillen-App `translations[lang]` für Sprachumschaltung? (Suite-
  Kontrakt legt es nahe; P4.3/4 deckt beide Fälle.)
- "passed": `needs_review` als sichtbar markieren oder nur `succeeded`?
  (Plan: nur `succeeded` — [FEHLER]-Runs bleiben unsichtbar.)
- SSH zu 139.6.153.140 war während der Analyse zeitweise down — Remote-Checks
  (Sync-Endpunkte live, `/data/guides`-Beleg) ausstehend.
