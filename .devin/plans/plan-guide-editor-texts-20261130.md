# Masterplan: Guide-Editor — Schrittanzeige + In-Scene-Texte

Datum: 2026-11-30 · Branch: `kiara` · Ziel: Schritttexte entwirren,
die in der 3D-Szene gerenderten Texte (Arrow-Labels + Text-Placards)
first-class sichtbar/bearbeitbar machen, Label-Platzierung von den
Teilen weg.

## 1. Befund (code-verifiziert)

### Was der User sieht

`StepCard` (GuideEditor.tsx ~1772) rendert **vier unbeschriftete
Inputs**: `title` ("Titel"), `text` ("Ausführlicher Anleitungstext"),
`display_text` ("Kurzes AR-Label"), `safety_hint` ("Sicherheitshinweis")
— nur Platzhalter, keine Feld-Labels, keine Erklärung welcher Text wo
erscheint. Backend-Semantik (`step_tools.py:31-51`):
`text` = interne Detail-Doku (drives downstream tools), `display_text`
= AR-facing Anweisung ≤140 Zeichen (das, was der Nutzer im Viewer/
AR sieht). Die Verwirrung ist real: zwei "Texte", unklare Rollen.

### Die In-Scene-Texte

Einzige im 3D gerenderte Texte = `state.annotations`
(`guideAnnotations.tsx`): `arrow.label` am Schaftende,
`text.text` als freier Placard. Editieren **funktioniert bereits**
(selAnn-Inspector Zeilen 1290-1343: label/text/color/size +
POST/PATCH/DELETE-REST + `_regen_unity`), aber der Pfad ist fast
unsichtbar:

- Liste existiert nur im **"objects"-Rail-Tab**, step-gefiltert
  (Zeilen 1711-1756) — im "steps"-Tab steht nur ein Count-Badge
  (`➤ N · ▤ N`, Zeilen 1898-1904).
- In 3D selektierbar nur über winzige Hit-Proxys:
  `TextPlacard` = unsichtbare 6mm-Sphere; `AnnArrow`-Label-Div ist
  `pointer-events-none` → Label-Klick selektiert NICHT, nur die
  Pfeil-Meshes.
- Placards können in Geometrie stecken (Generierung:
  `_top_anchor` = bbox-top + **45mm**, `_assembly_top` = +45mm;
  Editor `addText` = +60mm über Instance-Origin) → im Modell
  unsichtbar UND unanklickbar.

### Occlusion

`Html`-Overlays (`zIndexRange={[30,0]}`) rendern immer über dem Canvas —
Placards/Arrow-Labels überdecken Teile unabhängig von Tiefe. Abstand
zum Teil ist klein (45-60mm Standoff; Arrow-Label 68mm unter Tip).

Bonus-Befund: `sub_steps` (GuideSubStep.text etc.) existiert im Type,
wird **nirgends** gerendert — zweite unsichtbare Textebene.

## 2. Design

### A. Schrittanzeige entwirren (StepCard)

Vier Felder bleiben, aber mit echter Semantik-Sicht:

- **Feld-Labels** statt reiner Platzhalter: "Titel", "Detail-Text
  (intern — Kontext für Code/Review, nicht im Guide sichtbar)",
  "Anzeigetext (User-facing, im Guide/AR)", "Sicherheitshinweis".
  Reihenfolge: display_text VOR text (das User-facing zuerst).
- **Szene-Texte-Sektion pro StepCard**: Liste der step-Annotations mit
  Icon (➤/▤) + vollem label/text als **inline editierbare Inputs**
  (mutate → bestehender Diff/PATCH-Pfad) — die "wirklichen 3D-Texte"
  tauchen damit genau da auf, wo der User sie sucht. Klick auf Icon
  selektiert in Szene.
- sub_steps (wenn vorhanden) als readonly-Zeilen darunter — evidenzen
  statt versteckte Daten.

### B. In-Scene-Texte direkt greifbar

- `TextPlacard`: Hit-Proxy 6mm → ~12-15mm **plus** das Html-Div selbst
  bekommt `pointer-events-auto`+`onSelect` (Editor-Mode) — Label-Klick
  selektiert; Doppelklick öffnet Inline-Edit (Input im Div → updateAnn).
- `AnnArrow`-Label: `pointer-events-none` → klickbar wie Placard
  (onSelect, gleiche Inline-Edit-Option).
- Beim Erzeugen/Selektieren: Kamera-Fokus-Option (vorhandener
  `focus`-Mechanismus) auf die Annotation.

### C. Platzierung von den Teilen weg

Neue Regel für **Text-Placards** (Auto-Default + Re-Anchor):

```
anchor  = bbox-top-Center des verankerten Parts (oder Assembly-Top)
radial  = Richtung Assembly-BBox-Center→anchor (XY), Fallback +Y(front)
pos     = anchor + radial × margin_xy  +  z = anchor.z + margin_z
margin_xy ≈ max(40mm, 0.35 × Assembly-Halbdia)   margin_z ≈ 60mm
```

→ Text schwebt **seitlich-außen** neben seinem Teil, nicht drüber.
Leader-Line (drei `Line`) Placard→Anchor macht die Zuordnung sichtbar.

- `annotate_tools._top_anchor/_assembly_top` auf die Regel umstellen
  (Neue Generationen). Editor-`addText` Default ebenso.
- **Re-Anchor für Bestehende**: kein Silent-Rewrite persistenter
  Positionen — je Annotation "↺ re-anchor"-Button (recomputes via
  neuer Regel) + "alle Texte neu platzieren" im Annotations-Header.
- Arrow-Labels: Abstand Tip→Label 68mm → ~90-100mm (SHAFT+HEAD
  Konstanten in guideAnnotations.tsx), bleibt am Schaftende.

### D. (klein) GuideTab readonly

Step-Card zeigt Anzeigetext prominent + Annotation-Liste readonly —
gleiche "was steht wo" Sicht ohne Editor-Modal.

## 3. Implementation

| Datei | Änderung |
|---|---|
| `guideAnnotations.tsx` | Html-Klickbarkeit (+onSelect, Inline-Edit), Hit-Proxy↑, Label-Offset ↑, Leader-Line für Placards |
| `GuideEditor.tsx` StepCard | Feld-Labels+Hinweise, display_text zuerst, Szene-Texte-Liste (inline edit, select-on-click), sub_steps readonly, Re-Anchor-Buttons |
| `annotate_tools.py` | `_top_anchor`/`_assembly_top` → radial-outward-Regel (Solver-Frame Z-up, mm) |
| `GuideEditor.tsx` addText | Default-Position = neue Regel (display→solver frame beachten: `solverToDisplayVec`-Inverse — Achtung Frame!) |
| `GuideTab.tsx` | readonly Scene-Texte im Step-Card |
| `i18n/locales/*/version.json` | neue Keys **in allen 9 Locales** (Pflicht-Regel): guide_field_title/detail/display/safety, guide_scene_texts, guide_ann_reanchor*, guide_sub_steps |
| Tests | `backend/tests/guide/` — neuer Test: `_top_anchor` liefert außerhalb XY-BBox+margin; PATCH label/text unverändert |

**Frame-Falle**: annotation `position` ist Solver-Z-up-mm; Editor-seitig
läuft alles durch die nested tilt+yaw Wrapper — neue Defaults MÜSSEN in
Solver-Koordinaten gerechnet werden (`transform_bbox` liefert das),
nicht in Display-Koordinaten.

## 4. Offene Punkte / Risiken

- Inline-Edit im Html-Div: drei-`Html` + React-Input in WebGL —
  pattern funktioniert (drei rendert DOM), Fokus-Stealing beim
  OrbitDrag beachten (stopPropagation auf dem Div).
- Radial-Offset bei mittig liegenden Teilen (anchor ≈ Assembly-Center)
  → Fallback-Richtung +Y(front) dokumentiert.
- Bestehende version persistierte Positionen bleiben bis Re-Anchor —
  kein Datenverlust-Risiko.
- `display_text`-Semantik bleibt backend-seitig (validate ≤240) —
  UI-Label erklärt sie nur.

## 5. Aufwand

guideAnnotations ~80 · StepCard ~120 · addText/Inspector ~30 ·
annotate_tools ~40 · GuideTab ~20 · i18n 9×~8 Keys · Tests ~50 →
**ein Arbeitsblock**, kein Backend-API-Change nötig.
