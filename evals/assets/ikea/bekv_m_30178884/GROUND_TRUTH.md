# Ground truth — ikea_bekvaem_30178884 (external corpus)

Source: IKEA3DassemblyDataset, manual AA-444158-9 (folded sheet, 4 physical
pages / 8 numbered). Product: BEKVAM step stool (two levels).

## Teile (21 Instanzen, 10 Typen) — Stueckliste im Manual verifiziert
- `left_side_assembly` x1 — linkes Seitengestell (2 Beine + Zargen vormontiert)
- `right_side_assembly` x1 — rechtes Seitengestell
- `top` x1 — obere Sitz-/Trittflaeche
- `step` x1 — untere Trittstufe
- `top_rail` x2 — obere Seitenzargen
- `front_bottom_rail` x1, `back_bottom_rail` x1 — untere Zargen
- `105215` x8 — Schrauben (Stueckliste: 8x)
- `105111` x3 — Bolzen/Schrauben (Stueckliste: 3x)
- `wood_dowel` (101350) x2 — Holzduebel (Stueckliste: 2x)
- (Werkzeug 121030 im Manual abgebildet, kein Montageteil)

## Ausgangszustand
Alle Teile lose. Anker: eines der Seitengestelle (alternativ top).

## Montagelogik (aus AA-444158-9, Seitenfolge 2-7)
1. Holzduebel in Seitengestell-Bohrungen stecken (2x).
2. Obere Zargen (top_rail) zwischen die Seitengestelle setzen — verschraubt
   (105215, beidseitig je Ecke).
3. Untere Zargen (front/back_bottom_rail) einsetzen + verschrauben (105215).
4. Stufe `step` zwischen die unteren Zargen schieben + verschrauben.
5. Obere Flaeche `top` auflegen + mit Bolzen 105111 fixieren (3x).
6. Restliche 105215-Verschraubungen an allen Zargen-Enden (8x gesamt).

## Erwartete Joint-Struktur
- rails -> side_assemblies (Duebel-/Schraub-Mates an Stirnseiten)
- step -> side_assemblies / rails
- top -> side_assemblies (Auflage + Bolzen)
- fasteners -> jeweilige Hosts

## Besonderheiten
- Subassembly-Struktur: Seitengestelle sind selbst mehrteilige Einheiten
  (im GLB vormontiert als ein Part — die echten Holz-Einzelteile sind im
  Source-GLB als Chunks zusammengefasst, s. manifest.json).
