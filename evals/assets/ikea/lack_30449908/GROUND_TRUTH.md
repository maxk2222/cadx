# Ground truth — ikea_lack_30449908 (external corpus)

Source: IKEA3DassemblyDataset (Inter IKEA Systems B.V.), manual AA-207276-4
(single sheet, real IKEA manual PDF). Product: LACK side table 55x55, white.

## Teile (9 Instanzen, 3 Typen)
- `table_top` x1 — Tischplatte 550x550x49mm (Anker-Part: liegt auf der Platte)
- `table_leg` x4 — Bein 49x49x400mm
- `115980` x4 — Doppelgewinde-Schraube (Holzschraube beidseitig), ~8x70mm

## Ausgangszustand
Alle Teile lose. Anker = Tischplatte (oder ein Bein; die Montagelogik des
Manuals: Schraube -> Bein -> Platte). Endzustand: Tisch steht auf 4 Beinen.

## Verbindliche Montagelogik (aus AA-207276-4)
1. Schraube 115980 in die Stirnseite (Oben) jedes Beins eindrehen (4x).
2. Bein mit Schraube an die Unterseite der Tischplatte schrauben (4x,
   jeweils eine Ecke).
3. Hinweis-Piktogramm: Tisch soll gerade stehen (kein schraeges Bein).

## Erwartete Joint-Struktur
- 4x screw -> leg (Stirnseite, axial)
- 4x leg -> table_top (Unterseite, Ecken)
- Keine Rim-Ports im Sinn der Rohr-Port-Logik — die Teile haben keine
  modellierten Bohrungen; realistisch sind Spitz-/Auflage-Mates.

## Besonderheiten des Corpus
- Fastener-Typen tragen IKEA-Artikelnummern als Stems (115980).
- Alle Files m->mm skaliert, am BBox-Zentrum rezentriert (siehe
  evals/tools/ikea_corpus.py + manifest.json).
