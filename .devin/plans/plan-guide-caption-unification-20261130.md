# Masterplan: Anzeige-Parität — Step-Texte UND Pfeile (Editor = Guide = AR)

Stand: 2026-11-30 · Branch `kiara` · Basis: `518305c`

> Übergeordnetes Prinzip: was der Editor in der 3D-Szene zeigt, ist exakt
> das, was der readonly Guide zeigt und was `unity_guide.json` emittiert —
> **ein** Text-/Pfeil-Modell, drei konsistente Oberflächen.

## Befund

Heute gibt es **zwei** getrennte user-facing Texte pro Step, die inhaltlich
dasselbe meinen, aber divergieren:

| Feld | Gerendert in | Beispiel (Heatpump-Guide, Step 1) |
|---|---|---|
| `step.display_text` | StepCard-Eingabefeld, GuideTab-Karte unter der Szene, AR-Banner (`unity_guide.json` step-row) | „Vormontiert: Gehäuse mit 2 Adaptern unten — Dichtungsscheiben prüfen" |
| `annotation` kind=`text` | 3D-Placard an den Teilen | „Vormontiert: 2 Adapter unten links/rechts — nur Dichtungsscheiben prüfen, keine Montage" |

Der Annotator (`guide_annotate.md`) soll `add_text` nur für **Extra-Notizen**
(Warnungen, „beide Seiten", Anzugreihenfolge) nutzen — erzeugt aber teils
Placards, die die Step-Caption semantisch duplizieren. Ergebnis: zwei fast
gleiche, aber unterschiedlich formulierte Texte → Nutzerverwirrung
(„stimmen nicht überein").

## Ziel

**Ein** Text pro Step: `step.display_text` ist DIE Step-Caption und rendert
identisch auf drei Flächen:

1. StepCard/GuideTab-Karte (existiert)
2. AR-Banner im `unity_guide.json` (existiert — step-row `display_text`)
3. **NEU: 3D-Placard in der Szene** — positioniert über die bestehende
   Platzierungsregel (radial ausserhalb der Silhouette, Leader-Lines-frei,
   mit Step-Badge)

Freie `text`-Annotationen bleiben für **zusätzliche** räumliche Notizen
(Warnhinweise, Reihenfolgen) — inhaltlich bewusst verschieden von der Caption.

## Designentscheidung: synthetisches Placard (kein State)

Das Step-Placard ist **keine** gespeicherte Annotation — es wird beim Rendern
aus `step.display_text` + der Platzierungsregel berechnet.

**Warum synthetisch statt gebundener Annotation (`bind="step"`):**
- **Null Migration** — funktioniert sofort rückwirkend für alle existierenden
  Guides (kein state-rewrite, kein create-Zeitpunkt, keine Orphans beim
  Step-Löschen/-Verschieben).
- Caption kann nicht „verloren gehen" (keine Lösch-Gefahr) — sie ist
  inhärent zum Step wie Titel/media.
- Position nicht persistierbar → kein manuelles Drag nötig:
  Re-Anchor ist deterministisch (Step-Union), genau wie Auto-Place.

**Alternative (dokumentiert, nicht gewählt):** `kind=text, bind="step"` als
reale Annotation — käme mit Drag-Persistenz/Löschbarkeit gratis, braucht aber
Erzeugung pro Step (Migration + Pipeline), Lifecycle-Sync bei Step-Deletes
und eine Resolve-Schicht für `text`↔`display_text`. Schwerer, fragiler —
vorerst verworfen; bleibt als Option falls manuelles Drag später Pflicht wird.

### Anker-Regel für die Caption

Union-BBox der Instanzen mit `placed_in_step == step.number` (das, was der
Step selbst platziert) → `anchor = union-top-center` → bestehende
`text_field_pos`-Mathe (Ray-Slab-Exit + `max(40, 0.35×halbdia)` + 60mm Lift).
Step ohne eigene Placements (Vormontage-/Prüfsteps) → Fallback auf die
sichtbare Union (`placed_in_step ≤ step`). Refactor: `text_field_pos` /
`_text_default_pos` akzeptieren expliziten `anchor` statt nur `part_id`.

### Keine Leader-Line für Captions

Caption beschreibt den **Step**, nicht ein Teil — Leader zu einem einzelnen
Part wäre irreführend. Visual: gleicher Placard-Style + kleines `S{n}`-Badge;
kein Leader, kein `part_id`.

## Umsetzung

### Backend (`backend/kiara/`)

1. **`guide/solver.py`** — `text_field_pos` refactoren: `anchor`-Parameter
   (Vec3) statt nur part-Lookup; neuer `step_caption_anchor(state, step)`
   → Union-Top-Center über `placed_in_step == n` (Fallback `≤ n`).
   `world_frame`/Up-Achse unverändert respektieren.
2. **`guide/unity.py`** — Emit zusätzlich pro Step eine Caption-Text-Row:
   `{kind:"text", step, text: display_text or title, position, caption: true,
   part_id: null}` (step-row `display_text` bleibt unverändert für das
   AR-Banner). Position via `step_caption_anchor` + `text_field_pos`.
   `_annotation_texts` bleibt für echte Notiz-Placards.
3. **`api/routers/guide.py`** — kein neuer Endpoint nötig:
   `PATCH /guide/steps/{n}` akzeptiert `display_text` bereits (Edit-Pfad
   für die Caption). Optional: `StepPatch.caption_pos` nur wenn Phase-4-
   Drag gewünscht (s.u.).

### Frontend (`frontend/src/`)

4. **`lib/guidePlacement.ts`** — `stepCaptionPos(step, instances, parts,
   upAxis)` als Mirror der Backend-Mathe (Union der `placed_in_step == n`,
   sonst `≤ n`).
5. **`lib/guideAnnotations.tsx`** — pro sichtbarem Step ein synthetisches
   Caption-Placard rendern (Html-Overlay wie TextPlacard, plus `S{n}`-Badge,
   **ohne** Leader-Line). Klick → Step-Fokus; Doppelklick → Inline-Edit
   → `onEditCaption(step, newText)` → Step-PATCH `display_text`
   (readonly-GuideScene: kein Edit).
6. **`components/version/GuideEditor.tsx`** — `onEditCaption` verdrahten
   (existierender Step-PATCH-Pfad); StepCard „Texte in der 3D-Szene"-Liste:
   gepinnte Caption-Row oben (Icon `Pilcrow`/`Captions`, Input editiert
   `display_text`, kein Delete) + darunter wie bisher die echten Annotationen.
7. **`components/version/GuideTab.tsx`** — readonly: Caption-Placards zeigen
   sich automatisch (Scene-Prop); Karte bleibt wie sie ist.
8. **`lib/types.ts`** — `GuideAnnotationOut.caption?: boolean` nur falls der
   Editor die Emit-Rows konsumiert (prüfen; sonst weglassen).

### Pipeline-Prompt

9. **`agent/prompts/guide_annotate.md`** — schärfen: die Step-Caption rendert
   automatisch aus `display_text`; `add_text` **nur** für Extra-Notizen,
   nie um den Step-Text zu wiederholen. Kein Tool nötig — Caption kommt aus
   `guide_steps` (`display_text` bleibt Pflichtfeld dort).

### i18n

10. `guide_field_display` neu: DE „Schritt-Text (Karte · 3D · AR)",
    EN „Step text (card · 3D · AR)" + 7 weitere Locales.
    `guide_scene_texts` bleibt („Texte in der 3D-Szene" ist jetzt ganz
    wörtlich wahr — Caption + Notizen + Pfeil-Labels).

### Phase 4 (optional, separat entscheidbar)

Manuelles Drag der Caption: `GuideStep.caption_pos: list[float]|None` →
PATCH /steps/{n} + Emit bevorzugt Override + Re-Anchor setzt `null`.
Nur bauen, wenn Auto-Platzierung in der Praxis nicht reicht.

## Workstream B: Pfeil-Parität (Editor zeigt, was der Guide zeigt)

### Befund — drei divergierende Pfeil-Darstellungen

| Oberfläche | Quelle | Anker (Tip) | Achse |
|---|---|---|---|
| Frontend Guide **und** Editor (`AnnArrow`, geteilter Renderer, step-gefiltert `a.step === step`) | `state.annotations` | `a.position` (Port-Evidence) sonst Instanz-Origin | `approach_axis` = Reiserichtung |
| Emit `_joint_arrows` (unity.py:265) | Joints — **immer**, unabhängig von Annotationen | Fixed-Port-Weltpos | `-axis_world` (Normal → Reise) |
| Emit `_annotation_arrows` (unity.py:314) | `state.annotations` | **BBox-Center** — ignoriert `a.position`! | `axis` direkt |

Divergenzen:

1. **REST-Pfeile snappen nie**: `POST /annotations` (`guide.py:762`) +
   PATCH speichern rohes `_DIR_VECS`-Wort bzw. mitgegebenes
   `approach_axis` — **kein** `_joint_arrow_evidence` (Port-Pos +
   gesnappte Reiseachse wie `add_arrow`). Editor-Pfeile hängen damit an
   Instanz-Origin mit grober Achse — sehen anders aus als Pipeline-Pfeile.
2. **Editor `DIR_VEC` invertiert**: `GuideEditor.tsx:991` mappt
   `front:[0,-1,0]`; Backend `_DIR_VECS` `front:[0,1,0]` — Editor-Pfeile
   nach „front" zeigen in beiden Oberflächen falsch (verbatim gespeichert).
3. **AR-Doppelpfeile**: `_joint_arrows` + `_annotation_arrows` werden
   konkateniert → Step+Part mit Joint UND Annotation zeichnet zwei
   überlagernde Pfeile im AR; Frontend zeigt nur den Annotierten.
4. **Emit-Anker ignoriert Port-Evidence**: `_annotation_arrows` ankert am
   BBox-Center statt `a.position` → AR-Tip ≠ Frontend-Tip.

### Umsetzung

1. **`annotate_tools._joint_arrow_evidence`** refactoren: `(state, step_no,
   pid)` statt Session — REST kann es nutzen (keine LLM-Abhängigkeit).
2. **`guide.py` POST/PATCH `kind=arrow`**: dieselbe Evidence-Auflösung wie
   `add_arrow` — `_joint_arrow_evidence` gewinnt, `direction`/explizites
   `approach_axis` nur Fallback. PATCH: bei geändertem `step`/`part_id`
   Evidence neu auflösen, ausser `approach_axis` explizit im Body
   (bewusster User-Override, z.B. Gizmo-Rotation).
3. **Editor `addArrow`**: POST sendet `direction`-Wort + `part_id`,
   **kein** selbstgerechnetes `approach_axis`; die POST-Response-Ann wird
   verbatim übernommen (Anzeige = Guide-Parität). `DIR_VEC` im Frontend
   entfällt damit komplett — inkl. des `front`-Inversions-Bugs.
4. **Emit-Dedupe**: `_joint_arrows` unterdrückt den Auto-Pfeil, wenn eine
   Annotation `kind=arrow` für selbe (`step`, `moving_instance`/`part`)
   existiert — authored gewinnt; sonst Doppelpfeile in AR vs. Einzelpfeil
   im Frontend.
5. **Emit `_annotation_arrows`**: Anker = `a.position` (Port) wenn gesetzt,
   sonst BBox-Center — AR-Tip = Frontend-Tip.
6. Semantik dokumentieren (AGENTS.md-Anleitungsbuilder-Absatz): Annotation-
   `approach_axis` = Reiserichtung (`+axis` im Emit); Joint-
   `approach_axis` = Fix-Port-Normale (`-axis` im Emit) — zwei verschiedene
   Konventionen, nicht verwechseln.

## Workstream C: WYSIWYG — Editor-Scene = Guide-Scene

### Befund — der Editor rendert eine EIGENE Szene mit Editor-Elementen

Der Editor hat einen parallelen Canvas/SceneInner statt der Guide-Szene:

| Element | Guide (readonly) | Editor |
|---|---|---|
| XYZ-Achsen-Linien | — | 3× `<Line>` (Debug) |
| Grid | `AdaptiveGrid` (sized/faded aus scene-bbox) | fixes `infiniteGrid` |
| `GizmoViewport`-Würfel | — | ja (bottom-right) |
| Background | `#0b0d12` | `#181818` |
| Lights | ambient 0.6 · dir [140,220,160]/-[120,80,-140] | ambient 0.55 · [160,240,180]/-[140,90,-150] |
| Kamera-Start | [220,180,260] | [220,200,260] |
| Editor-Features | — | isolate-Ghost (toggle), `AnimatedIn`-Play, Multi-Select-Pivot |

→ Selbst bei identischen Annotations **sieht** die Editor-Szene anders aus
als der Guide — driftet weiter auseinander bei jeder Guide-Verbesserung.

### Umsetzung: geteilte `GuideSceneShell`

Neue `guideSceneShell.tsx` — der Guide-Look als wiederverwendbare Shell:

```
<GuideSceneShell>        ← Canvas-Setup, das der Guide zeigt:
  bg #0b0d12 · ambient 0.6 · dirLights · AdaptiveGrid
  (nach guideSceneShell verlegt, aktuell in GuideScene.tsx)
  · world-frame Wrappers (FRONT_YAW/ZUP_DISPLAY) · CameraFit
  · OrbitControls · webglcontextlost-Handling · frameloop=demand
  {children}             ← surface-spezifischer Inhalt
</GuideSceneShell>
```

- **GuideScene** (readonly) benutzt die Shell mit `Instance`-Liste +
  readonly `Annotations` — bleibt pixelidentisch.
- **GuideEditor** benutzt dieselbe Shell mit seiner `PartObject`-Liste +
  interaktiven `Annotations` — der Editor-Look verschwindet: keine
  Achsen-Linien, kein `GizmoViewport`, kein `infiniteGrid`, keine
  abweichenden Farben/Lights/Kamera.
- `playing` (AnimatedIn-Preview) + `isolate`-Ghosting bleiben als
  **opt-in Editor-Werkzeuge** (default aus → guide-identisch; sie ändern
  die Interaktion, nicht den Guide-Inhalt). Frameloop=`always` nur während
  Play — Shell-Prop `frameloop` dafür.

### Sanktionierte Abweichungen (Editing-Affordances, keine Guide-Elemente)

Alles unsichtbar bis zur Interaktion:
- Selection-Tint + `TransformControls` (nur bei Selektion)
- Hit-Proxy-Meshes (transparent, klickbar)
- Context-Menu (Rechtsklick), Inline-Edit-Input (Doppelklick)
- Play-/Isolate-Toggles (explizit, default aus)

NICHT erlaubt: persistente Debug-Elemente (Achsen, Orientierungswürfel,
abweichende Beleuchtung/Background/Grid, Scene-Only-Overlays).

## Dedup-Bestanddaten

- Existierende Guides zeigen ab Deploy automatisch ihr Caption-Placard —
  ältere LLM-generierte Caption-Klone (z.B. der „Vormontiert"-Placard im
  Heatpump-Guide) bleiben als freie Notiz-Annotation sichtbar. **Kein**
  automatisches Löschen/Fuzzy-Matching — Nutzer entfernt Dopplungen im
  Editor (Delete-Button existiert).
- Evals `kiara_guide_text_endstate`/`textonly`: Gates prüfen — falls sie
  Text-Annotations zählen, bleiben echte Notizen davon unberührt;
  erwartbare Annotation-Counts könnten sinken (keine Caption-Klone mehr).

## Edge Cases

- `display_text` leer → Caption-Placard zeigt `step.title` (kurz; **nicht**
  `step.text` — interne Lang-Doku, ungeeignet als Placard; bewusst anders
  als die Karte `display_text || text`, dokumentieren).
- Step platziert nichts → sichtbare-Union-Fallback.
- `world_frame=y_up` (Blender-Route) → Up-Achse parametrisiert wie bisher.
- Viele Steps: 10 Placards könnten überladen wirken → Caption-Placards
  rendern nur für den **aktuell fokussierten Step** + optional „alle"
  Toggle? — Entscheidung: erstmal **nur aktiver Step** (matcht dem
  Step-Scrub-Modell; Notiz-Annotationen bleiben step-gefiltert wie bisher).

## Tests

- `test_solver`/guide-Tests: `step_caption_anchor` (Union-Mitte, leere
  Step-Placement → `≤n`-Fallback), Emit: Caption-Row vorhanden + Position
  ausserhalb Silhouette (numeric wie bisherige Placement-Tests).
- REST: PATCH step display_text → Emit-Row aktualisiert (`_regen_unity`
  läuft schon).
- Pfeile: REST POST mit `direction` bei vorhandenem Joint → gesnappte
  Achse + Port-Position in der Response (= `add_arrow`-Semantik); Emit-
  Dedupe (Joint-Pfeil weg bei authored Annotation); `_annotation_arrows`
  nutzt `a.position`.
- Live: Heatpump-Guide — Caption-Placard sichtbar + Doppelklick-Edit schreibt
  display_text (Karte + Placard + AR-Row synchron); Editor-Pfeil = Guide-
  Pfeil an gleicher Stelle/Richtung; Editor-Szene = Guide-Szene (Seite-an-
  Seite-Vergleich derselben Step: keine Editor-Elemente sichtbar).

## Reihenfolge

1. `_joint_arrow_evidence`-Refactor + REST POST/PATCH Arrow-Snap (+ Tests)
2. Emit: `_annotation_arrows` `a.position`-Anker + Joint-Dedupe (+ Tests)
3. solver `text_field_pos`-Refactor + `step_caption_anchor` (+ Tests)
4. unity Emit Caption-Row (+ Test)
5. `guideSceneShell.tsx` extrahieren (GuideScene + Editor umstellen,
   Editor-Elemente entfernen) + `guidePlacement.ts` Mirror +
   guideAnnotations Caption-Placard
6. GuideEditor: `addArrow` auf `direction`-Wort + Response-Verbatim,
   Caption-Inline-Edit → Step-PATCH + gepinnte Caption-Row in Liste
7. Prompt-Schärfung + i18n (9 Locales) + AGENTS.md-Konventionen
8. tsc/vite + Tests → Commit → Push → Remote-Deploy (api+worker+frontend)
   → Live-Check Heatpump-Guide → Websuite-Merge
