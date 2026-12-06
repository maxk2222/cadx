# Ground truth — ikea_dalfred_60155602 (external corpus)

Source: IKEA3DassemblyDataset, manual AA-399492-11 (8 pages).
Product: DALFRED bar stool, height-adjustable swivel seat.

## Teile (33 Instanzen, 15 Typen)
- `leg1` x4 — Stahlbeine (~600mm), bilden den Fuss
- `pole_01131297_1241254` x1, `pole_01131297_1241255` x1,
  `pole_01131297_1241255_1241253` x1 — Saeulensegmente (Teleskop/Gasfeder)
- `seat` x1 — Sitzflaeche
- `footrest_ring` x1 — Fussring (~334mm Durchmesser)
- `cone_with_plate` x1 — Konus/Fussplatte
- `circle_down` x1, `circle_upp` x1 — Flansch-/Abdeckscheiben
- `support_pin_1214213` x1 — Tragelement unter dem Sitz
- Fasteners: `100212` x4, `105251` x8, `105298` x4, `107675` x1, `108443` x5

## Ausgangszustand
Alle Teile lose. Anker: cone_with_plate (Fussplatte auf dem Boden) —
vertikale Stapel-Montage von unten nach oben, anders als Moebel-Korpus.

## Montagelogik (aus AA-399492-11)
1. Fussplatte/Konus mit Beinen verschrauben (4 Beine radial, 100212/105251).
2. Fussring auf die Beine stecken.
3. Saeulensegmente in die Mitte der Bein-Sternanordnung einsetzen.
4. Flanschscheiben + Tragelement auf die Saeule.
5. Sitz obenauf, mit 107675/108443 fixieren.

## Erwartete Joint-Struktur
- legs -> cone/base (radial, 4x)
- footrest_ring -> legs (umlaufend)
- pole segments -> base/stack (axial)
- seat -> pole top / support_pin (axial)

## Besonderheiten
- Vertikales Stapel-Regime (Saeule+Sitz), kein Planar-Korpus.
- Source-GLB nutzt Bindestrich-Separatoren (pole-01131297_-1241255);
  uninstanzierte Variant-Chunks werden nicht exportiert (manifest.json).
