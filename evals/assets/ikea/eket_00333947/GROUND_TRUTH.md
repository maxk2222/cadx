# Ground truth — ikea_eket_00333947 (external corpus)

Source: IKEA3DassemblyDataset, manual AA-1914748-7 (32 PDF pages:
4 warning pages, 1 drill template, 2 BOM pages, ~24 assembly pages incl.
wall-mount variants). Product: EKET cabinet 70x35x35 with TWO drawers —
the most complex corpus case (105 instances, 35 types, sub-assemblies).

## Teile (105 Instanzen, 35 Typen) — Stückliste auf Manual-S. 7/8 verifiziert

Struktur (16 Typen, 10 Instanzen):
- `top_panel_dr_ut_70x35` x1, `bottom_panel_dr_ut_70x35` x1 — Korpus Deck/Boden
- `side_panel_left_dr_ut_70x35` x1, `side_panel_right_dr_ut_70x35` x1
- `back_panel_35x25_dr` x1 — Rückwand
- `drawer_front_small_70x35` x2 — Schubladenfronten
- `drawer_back_cs_652x110x12` x2 — Schubladen-Rückwände
- `drawer_side_cs_l_278_5x110x12` x2 / `drawer_side_r_cs_278_5x110x12` x2
- `drawer_bottom_70x35` x2
- `Drawer_slide_*` x12 — Schienenpaare: Cabinet-L/R, Drawer-L/R, Middle-L/R
  (01721866/01721863/01721864 L, 01721810/01721812/01721809 R, je x2)

Beschläge (19 Typen, 95 Instanzen) — Manual-S.7:
- `110519` x8, `109041` x8, `100349` x8 — Schrauben (Korpus + Schienen)
- `139434` x8 + `139435` x8 — Exzenterverbinder (Gehäuse + Zapfen, Korpus)
- `141413` x2, `141414` x2 — Wandhalterung-Adapter + Füsse/Kappen
- `152650` x2, `152651` x2 — Kippsicherungs-Rosette + -Ring (Wandmontage)
Manual-S.8 (Schubladen-Kleinteile):
- `145572` x4 — Zylinderstifte, `147222` x4 — Clips
- `120161` x2 + `120162` x2 — Schubladenauszug-Mechanismen L/R
- `145568` x2, `145569` x2 — Schienen-Innenteile; `147219` x2, `147221` x2
- `150594` x2 — lange Auszugs-Führungsstangen
- `128918` x8 — kleine Beschläge (im GLB enthalten)

## Ablauf (Phasen — Manual deckt auch Wandmontage-Varianten)
1. Schienen-Innenteile (Drawer_slide_L/R Cabinet+Middle) an die
   Seitenwände-Innenseiten — je 2 Schrauben 100349
2. Korpus: Exzenter 139434 in Seiten/Deck/Boden, Zapfen 139435 —
   Seiten + Boden + Deck + Rückwand zur Box zusammenschieben/verriegeln
3. Kippsicherung 152651+152650 innen oben hinten (S.23, Step 14)
4. Schubladen-Box x2: Front/Back/Sides/Bottom + 150594-Führung +
   145572-Stifte + 147222-Clips + Auszüge 120161/120162
5. Drawer_slide_L/R_Drawer an Schubladen — Schubladen einschieben
6. Füsse/Kappen 141414, Wandmontage-Variante 141413 (alternativ)

## Erwartete Joint-Struktur
- Korpus-Box: side/bottom/top/back-Panels via 139434-Cam-Locks +
  139435-Zapfen (verdeckte Verriegelung, keine Schraubachsen)
- Drawer_slide_L/R_Cabinet/Middle -> Seitenwaende innen: je 2x 100349
- Schubladen-Box x2: front/back/side/bottom + 150594-Fuehrung +
  145572-Stifte + 147222-Clips (Subassembly vor Einschub)
- Drawer_slide_L/R_Drawer -> Schubladen-Seiten: Auszug-Paarung
- Schublade -> Korpus: Schienen-Steckverbindung (beweglich!)
- 152651+152650 Kippsicherung -> Korpus innen oben hinten;
  141414-Fuesse, 141413-Wandhalter (alternativ)
- Schwerster Joint-Typ: bewegliche Schienenpaare (Solver kennt
  statische Mates — Schublade-im-Korpus ist kinematisch, nicht starr)

## Gate-Erwartungen
- `guide_parts.all` (synonym-Gruppen): `panel|platte|seite`,
  `back|rück`, `drawer|schublad`, `slide|schiene|auszug`,
  `139434|139435|cam|exzenter`, `100349|109041|110519|screw|schraub`,
  `145572|pin|stift`, `147222|clip`
- `guide_steps.min` 8 (Korpus + 2x Schublade + Montage)
- `guide_placed.min` 30 (105 Instanzen — LLM fasst Schrauben legitimer-
  weise in Gruppen zusammen; vollständige Einzelplatzierung nicht erwartbar)
- `guide_connected` / `guide_mate_quality` — honest stress: Cam-Locks
  und Schienen-Steckverbindungen ohne saubere Port-Modellierung
