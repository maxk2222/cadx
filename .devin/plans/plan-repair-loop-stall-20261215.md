# Plan: Stall-Detektor für die Review-Repair-Schleife

## Was die Vertiefungsanalyse gegenüber der ersten Runde korrigierte

1. **Das ehrliche Ende existiert bereits**: `publish.py:334` — `failed=True` im Log bedeutet
   `needs_review`, der Guide wurde gepublished (mit [FEHLER]-Flag). KEIN hartes failed.
2. **Der restore-Mechanismus funktionierte durchgehend** (`guide_runner.py:951-961` retry-restore,
   `_restore_floor:833`): die deterministic-valid Assembly war NIE dauerhaft zerstört — die
   review sah in JEDER Iteration denselben gesunden Floor. Deshalb halluzinierte das VLM auch
   denselben Befund dreimal identisch: es beurteilte dreimal denselben Zustand.
3. **Der Floor wird von `run_preassembly` DETERMINISTISCH gebaut** (`guide_runner.py:966-973`) —
   die LLM-Mission veredelt nur. Deshalb war die Assembly überhaupt so gut.
4. **Der reale Schaden ist dreigeteilt**: (a) 3 assembly-Missionen + 2 extra review-Runden
   verbrannt (je bis 80 tool calls, ~30-60 Min), (b) Risiko: ein "erfolgreicher" Umbau in
   valide-aber-schlechtere Geometrie wäre NICHT zurückgerollt worden (restore greift nur bei
   mission-death; best_score nur über review-scores), (c) needs_review auf Phantom-Basis
   verschwendet Menschen-Prüfzeit.
5. **Integritätslücke nebenbei**: `write_review_report` übernimmt agent-geliefertes
   `geometry_ok` (review_1 meldete subjektiv False bei objektiv ok).

## Der Stall ist deterministisch erkennbar — ohne jede Semantik

Zwei unabhängige, messbare Signale trafen im Fixcheck-Lauf zu, in Iteration 2 UND 3:
- **Assembly-Fingerprint identisch**: der beurteilte Zustand war nach dem restore bitgleich
  zur vorherigen Iteration — die Reparatur hat objektiv NICHTS verändert
- **Blocker-Wiederholung**: derselbe Befundstext ("vertikal invertiert") bei unverändertem
  Zustand — plus Score-Stagnation/Regression (4.0 → 4.0 → 3.0)

Jede weitere Iteration mit denselben notes auf denselben Zustand ist EMPIRISCH aussichtslos —
das gilt für halluzinierte Befunde UND für echte-aber-unmögliche (z.B. port-erzwungene
Orientierung). Domänen-generell, kein Fixture-Wissen.

## Fix-Design

### K1 — Assembly-Fingerprint (neue Funktion, assembly_tools oder runner)

Deterministischer Hash über genau das, was die review beurteilt:
`sorted((instance_id, part_id, transform gerundet auf 0.1mm/0.1°) + joints (moving/fixed
instance+port))`. Runden gegen float-noise. Reine Funktion, unit-testbar.

### K2 — Iterations-Historie im durable state (NICHT runner-lokal)

Der guide-job kann crashen/resumen — die Historie muss im GuideState leben:
`state.repair_history: list[{iteration, fingerprint, score, blocker_keys}]` (kompakt,
blocker_keys = normalisierte text-stems). ReviewReport bleibt unverändert das aktuelle verdict.

### K3 — Stall-Erkennung in `_review_verdict` (guide_runner.py:623)

Vor dem Reopen: liegt für die aktuelle Iteration ein Eintrag mit
- identischem fingerprint wie die Vor-Iteration, UND
- blocker-overlap (normalisiert) ≥ 1 mit der Vor-Iteration, UND
- score ≤ Vor-Iteration
vor, dann ist die Reparatur empirisch wirkungslos → **sofort verdict "fail"** (→ needs_review
via best-restore, wie gehabt) statt erneutem destruktivem Reopen. Log `guide.repair_stall`
mit der Evidenz (fingerprint-identität, wiederholte blocker, score-verlauf).

Scope-Präzisierung: der Check greift nur wenn die geflaggten Missionen assembly/build
betreffen (die destruktive Klasse). steps/parts-Reopens haben eigene planlint-cycle-caps
und ändern den beurteilten Zustand auf anderen Ebenen — dort ist Fingerprint-Stagnation
kein Wirkungslosigkeitsbeweis.

### K4 — geometry_ok-Integrität (2 Zeilen + Test)

`write_review_report` (review_tools.py:~185): `geometry_ok` kommt IMMER aus `_audit_evidence`,
nie aus dem Agent-Input. Der Agent darf die Deterministik nicht in die andere Richtung
überstimmen als die bestehende score≥8-Gate schon für die eine abdeckt.

### K5 — repair-notes Scope-Hinweis (klein, prompt-level)

Den repair_notes (guide_runner.py:481) für assembly/build einen Satz voranstellen:
erst gegen Manual+Render VERIFIZIEREN was konkret falsch ist, dann NUR den befundenen scope
reparieren — kein Voll-Reset funktionierender Schritte. Nicht verbindlich, aber die
Demolitions-Orgie war auch ein Prompt-Versagen. Billig, kein Risiko.

## Bewusst NICHT im Fix

- **Evidenz-Hierarchie / visuelle Blocker brauchen Instanz-Adressierbarkeit** (altes Fix B):
  verworfen. Erste Reparatur-Versuche auf visuelle Befunde sind legitim (clean-mate-wrong-part
  ist real); der Schaden entstand durch die WIEDERHOLUNG, nicht den ersten Versuch. Der
  Stall-Detektor begrenzt jeden nicht-konvergierenden Befund auf genau eine Reparatur-Iteration
  — das ist die richtige Kostenstelle. Zahnlosigkeits-Risiko vermieden.
- **Mass-reset-Verbote im Tool**: verworfen als zu schwach/heuristisch. Legitime Voll-Neubauten
  existieren; der Stall-Detektor begrenzt den Schaden ohne legitime Reparaturen zu behindern.
- **VLM-Prompt-Tuning am Manual-Vergleich**: Fixture-Tuning, ausdrücklich gegen die Regeln.
  Die Architektur muss falsche Urteile überlebbar machen — tut sie nach diesem Fix.

## Tests (tests/guide/test_audit_fixes.py — dort liegen die verdict-Tests)

1. Fingerprint: identische Assembly → identisch; eine geänderte Transform → verschieden
2. **Regression Produktionsfall**: iter2 mit identischem fingerprint + wiederholtem blocker +
   stagniertem score → verdict "fail" sofort, KEINE repair-reopens (Negativkontrolle: ohne
   Fix wäre es "repair")
3. Geänderter fingerprint → "repair" wie bisher (kein Fehlalarm bei echter Reparatur)
4. Erste Iteration (leere history) → "repair" unverändert
5. steps-only-blocker bei identischem fingerprint → KEIN stall (scope-precision)
6. geometry_ok: audit ok + agent False → geometry_ok bleibt True
7. Bestehende verdict-Tests bleiben grün (cap-behavior, reopen-logik)

## E2E-Erwartung (Heatpump-Relaunch nach Deploy)

Zwei legitime Ausgänge: ship (VLM liest richtig oder budget erschöpft) — oder needs_review
nach max. 1-2 assembly-Reopens statt 3, ohne wiederholte Voll-Demolitionen, mit
`guide.repair_stall` im Log als Evidenz.
