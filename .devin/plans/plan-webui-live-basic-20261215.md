# Plan: WebUI Selbst-Aktualisierung + Basic-Modus Statusbar

**Datum**: 2026-12-15 · **Status**: wartet auf Freigabe · **Auslöser**: Demo-Verfolgung erfordert manuelles Neuladen; Basic-Modus zeigt Agent-Details

## IST-Analyse (code-verifiziert)

### Live-Update-Architektur heute
- SSE-Lifecycle-Stream `/jobs/events` → `invalidateJobDependents` kickt versions/projects/jobs bei Transitions (400ms-debounce)
- Per-Query `refetchInterval` (4s) — **konditional**: nur wenn die Daten der Query BEREITS aktiv sind
- Per-Job-SSE `useJobEvents` auf VersionPage (JobLog + live chips)

### Die drei Lücken (warum Neuladen nötig ist)
1. **Bootstrap-Falle**: `refetchInterval: (q) => data.some(active) ? 4000 : false` — lädt die Seite im Leerlauf, startet Polling NIE. Ein extern gestarteter Job (Chat, anderes Gerät, API-Treiber wie die Demo) erscheint nicht.
2. **SSE-Fragilität**: Events sind die einzige Benachrichtigung für externe Spawns — auf der lossy Relay-Strecke (diagnostiziert: Resets/120ms+) bricht EventSource still; verpasste Events holt nichts nach. Polling muss das Rückgrat sein, SSE der Beschleuniger — aktuell umgekehrt.
3. **Inkonsistente Abdeckung**: ProjectsPage pollt nur bei `running_version_id` in bereits geladenen Daten — dieselbe Falle eine Ebene höher.

### Basic-Modus heute
- Infrastruktur existiert (`uiMode.ts`: basic/advanced, localStorage + Server-Sync, Toggle im Header)
- Versteckt aktuell nur: einige Tabs (spec/code/quality), Nav-Einträge, Wizard-Karten
- **JobLog-Stream, Iterations-Chips, Trace/Agent-Details bleiben sichtbar** — genau die "Agent-Aktivität", die der User nicht will

### Verfügbare Daten (Backend, bereits vorhanden)
- `Job`: status, step, iteration, progress (monoton 0..0,95; iterationsbruch wenn Budget bekannt, sonst +0,05-Bumps), started_at, live-dict (step_detail), queue_position/depth
- `stepLabel()` existiert: `jobs:step.*` i18n-keys bereits für JobLog/JobsPage in allen 9 Locales gepflegt

## Zielbild

1. **Kein manuelles Neuladen mehr, nie**: laufende Projekte/Jobs erscheinen und aktualisieren sich selbst — auch wenn sie extern gestartet wurden, auch bei instabilem Netz
2. **Basic-Modus**: eine Statusbar statt Agent-Details — Fortschrittsbalken, verstrichene Zeit, ehrliche Restzeit-Schätzung, aktueller Schritt in Klartext
3. **Advanced-Modus bleibt unverändert vollständig**

## Arbeitspakete

### WS-1: Live-Backbone (polling-first, SSE-beschleunigt)
- Zentrale Policy `lib/liveRefetch.ts`: aktives Intervall solange IRGENDEIN Job global aktiv ist (Quelle: `["jobs","active"]`-Snapshot aus dem SSE + eigene Heartbeat-Query), NICHT abhängig von den Daten der Einzelquery — Bootstrap-Falle eliminiert
- **Idle-Heartbeat** (30s) auf ProjectsPage/ProjectPage/VersionPage: extern gespannte Jobs erscheinen auch wenn SSE jedes Event verliert; aktiv 2,5s statt 4s für die Demo-Experience
- SSE bleibt als Latenzbeschleuniger, ist aber nie mehr einziger Kanal; `document.hidden`-aware Backoff (Browser throttlen ohnehin)
- Umstellung der konditionalen refetchIntervals in ProjectsPage, ProjectPage, VersionPage auf die zentrale Policy
- Tests: liveRefetch-Policy als reine Funktion unit-testbar (aktiv/idle/hidden-Matrix), jobsLiveSync-Tests bleiben grün

### WS-2: `JobStatusBar`-Komponente (Basic)
- Anzeige: Fortschrittsbalken (progress%), verstrichene Zeit tickend (mm:ss), Restzeit-Schätzung, Klartext-Schritt via `stepLabel()` (i18n existiert), ggf. queue_position ("Warteschlange: Platz 2")
- Ersetzt im Basic-Modus auf VersionPage + ProjectPage: JobLog-Stream, Iterations-Chips, Live-Chips, Trace-Panels — vollständig, nicht zusätzlich
- `waiting_for_input`-Fragen bleiben sichtbar (Interaktion ≠ Agent-Rauschen); Cancel-Button bleibt
- Advanced: keine Änderung
- i18n: neue keys in allen 9 Locales (elapsed/remaining/estimating/queue_position)

### WS-3: Ehrliche Restzeit (`lib/jobEta.ts`, rein/testbar)
- ETA nur wenn progress belastbar: monoton, >10%, iterationsbasiert: `eta = elapsed × (1−p)/p`, grob gerundet ("~12 min", nie sekundengenau — falsche Präzision wäre unehrlich)
- Unter 10%/Bumps-only/unbekanntes Budget: ehrlicher Fallback "Schätzung folgt…" statt erfundener Zahl
- Verstrichene Zeit ist exakt (started_at), kein Problem
- Unit-Tests: Monotonie, Kantenfälle (p=0, p=1, rückwärtslaufende progress), Rundung

### WS-4: Verifikation auf kiara-dev (live)
- Mit laufender/neuer Heatpump-Demo: Basic-Modus zeigt Statusbar, kein Neuladen nötig während Job läuft (auch frisch geöffnete Seite im Leerlauf → Job erscheint von selbst)
- Über die Relay-Strecke (reale Netzbedingungen), nicht nur localhost
- vitest + tsc + i18n-Parity grün, Deploy wie gehabt

## Explizit nicht im Scope
- Backend-Änderungen: Datenmodell reicht vollständig (progress/step/timestamps existieren)
- Advanced-Modus-Redesign
- Netzwerk-Infrastruktur (eigenes Thema, dokumentiert)

## Größenordnung
- WS-1 ~halbes Paket Frontend-Politik, WS-2 Hauptteil (Komponente + Einbau + i18n 9 Locales), WS-3 klein+rein, WS-4 Deploy/Verifikation
- Risiko: gering — additive Komponente, Advanced-Pfade unberührt, Polling-Intervals nur zentralisiert nicht neu erfunden

## Offene Fragen an den User
1. Restzeit: ehrlich-unsicher ("Schätzung folgt" bis belastbar) oder lieber ganz weglassen wenn unsicher?
2. Soll Basic der Default für neue/laie Sessions werden (aktuell: advanced default)?

## ENTSCHEIDUNGEN (user, 15.12.) — umgesetzt
1. Restzeit-Schätzung anzeigen: JA — mit Ehrlichkeits-Contract (floor 10%, coarse-rounding)
2. Basic als Default: JA — neue Browser landen in basic, explizite advanced-Wahl bleibt
