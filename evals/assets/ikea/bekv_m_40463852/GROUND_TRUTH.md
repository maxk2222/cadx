# Ground truth — ikea_bekvaem_40463852 (external corpus)

Source: IKEA3DassemblyDataset, manual AA-323406-7 (8 pages).
Product: BEKVÄM step stool, two levels — BLACK variant (same furniture as
bekv_m_30178884, different construction: separate top rails, step board on
dowels, no glued inserts).

## Teile (21 Instanzen, 11 Typen) — Stückliste im Manual verifiziert
- `left_side_assembly_blk` x1 — linkes Seitengestell (2 Beine + Zargen vormontiert)
- `right_side_assembly_blk` x1 — rechtes Seitengestell
- `front_bottom_rail_72932_blk` x1 — untere vordere Zarge
- `back_bottom_rail_72933_blk` x1 — untere hintere Zarge
- `top_rail_72934_blk` x1, `top_rail_72935_blk` x1 — obere Zargen (Trittflächen-Träger)
- `step_00169922_blk` x1 — untere Trittstufe (auf Zargen + Dübeln)
- `top_72174_blk` x1 — obere Trittfläche/Deckplatte
- `10044407` x8 — lange Holzschraube (auch als 100086 geführt)
- `105111` x3 — kurze Schraube (Deckplatte von unten)
- `101350` x2 — Holzdübel (Trittstufe)

Nicht-Produkt-Teile im Manual (Tools/Jigs, NICHT im GLB):
`121030` x1 Montagehilfe-Schiene, `100092` x1 Inbusschlüssel —
pipeline sollte sie als context/consumable behandeln oder ignorieren,
nie als kit parts registrieren.

## Ablauf (7 Steps im Manual)
1. Linkes Gestell aufstellen; `front_bottom_rail` + `back_bottom_rail`
   an das Gestell — je 1x `10044407` (2x gesamt)
2. `top_rail_72934` + `top_rail_72935` oben ans Gestell — 2x `10044407`
3. `step_00169922`: 2x `101350` Dübel in die Kanten der Trittstufe
4. Trittstufe auf die unteren Zargen schieben (Dübel zeigen zu den Zargen)
5. Rechtes Gestell an Rails + Trittstufe — 4x `10044407`
6. Hocker auf den Kopf: `top_72174` von unten mit 3x `105111` verschrauben
7. Endmontage: alle 8 Hauptverschraubungen anziehen (8x)

## Erwartete Joint-Struktur
- 2x side_assembly (Seitengestelle) <- rails (front_bottom, back_bottom,
  top_rail_72934, top_rail_72935): je 2x 10044407-Schraube, Stirnseiten
- step_00169922 -> bottom rails: 2x 101350-Duebel auf Zargen aufliegend
- top_72174 -> side_assemblies: 3x 105111 von unten (Deckplatte)
- fasteners (11x 10044407, 3x 105111, 2x 101350) -> jeweilige Hosts
- Zwei-Ebenen-Montage: Gestell -> Zargen -> Gestell (Spiegelbild-
  Sequenz, rechte Seite schliesst den Rahmen)

## Gate-Erwartungen
- `guide_parts.all` muss alle 11 Stücklisten-Typen treffen
  (synonym-Gruppen: `10044407|100086|screw|schraube`,
   `101350|dowel|dübel`, `105111|screw|schraube`,
   `left|right.*side|seitengestell`, `rail|zarge`, `step|tritt`,
   `top|deck`)
- `guide_steps.min` 5 (7 Manual-Steps; Zusammenfassungen zulässig)
- `guide_placed.min` 19 (21 Instanzen minus tolerierte Tools)
- `guide_connected` — Schrauben-Verbindungen verschwinden im Audit
  (fastener-Regel: Schrauben sind an Mutterteilen "connected")
- `guide_mate_quality` — Möbel ohne modellierte Bohrungen: honest stress
