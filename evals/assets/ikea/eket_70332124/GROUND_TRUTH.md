# Ground truth — ikea_eket_70332124 (external corpus)

Source: IKEA3DassemblyDataset, manual AA-1914763-5 (20 pages — deckt auch
Wandmontage-Varianten; Korpus-Montage selbst ist kurz).
Product: EKET Wandschrank 35x25x35, weiss.

## Teile (21 Instanzen, 10 Typen)
- `top_panel_35x25` x1, `bottom_panel_35x25` x1 — Deck-/Bodenplatte
- `side_panel_35x25` x2 — linke + rechte Seitenplatte (identisches Mesh,
  zweite Instanz im Source-GLB als `side panel 35x25 (1)`)
- `back_panel_35x25` x1 — Rueckwand (duenn, 2.5mm)
- `139434` x4, `139435` x4 — Cam-Lock-Beschlaege (Exzenter + Stifte)
- `141413` x2, `141414` x2 — Winkel-/Verbindungsbeschlaege
- `152650` x2, `152651` x2 — Aufhaenge-/Deckbeschlaege

## Ausgangszustand
Alle Teile lose. Anker: bottom_panel (oder side_panel). Korpus-Logik:
Boden -> Seiten -> Deckel -> Rueckwand -> Beschlaege.

## Montagelogik (aus AA-1914763-5)
1. Cam-Lock-Stifte in Seitenplatten-Bohrungen einsetzen (139435, 4x).
2. Seitenplatten auf Bodenplatte aufstecken, Exzenter (139434)
   verriegeln (4x).
3. Deckplatte aufsetzen, verriegeln.
4. Rueckwand einschieben / aufstecken.
5. Verbindungs-/Aufhaengebeschlaege montieren (141413/141414/152650/152651).

## Erwartete Joint-Struktur
- side_panels -> bottom_panel (Cam-Lock, senkrecht)
- top_panel -> side_panels (Cam-Lock)
- back_panel -> Korpus (Nut/Auflage)
- fittings -> Panels (Einsteck-/Dreh-Mates)

## Besonderheiten
- Cam-Lock-Regime: keine Schraubachsen sichtbar, Verriegelung per
  Exzenter-Drehung — fuer den Port-Solver der haerteste Fall
  (Erkennung nur ueber Bohrgeometrie).
- Die Source hat 2 Seitenplatten-Instanzen mit identischem Mesh —
  im Export ist side_panel 1 Typ; Instanzen gemaess manifest.json.
