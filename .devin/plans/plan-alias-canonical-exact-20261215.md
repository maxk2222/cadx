# Plan: canonical exact-tier für Alias/Coverage-Resolution

## Root cause (forensisch belegt, Lauf 1 = 5dc4ce9e)

Manual inkonsistent: Stückliste „Rohrbogen DN 22, …" (spaced), Schritttexte „DN22" (kompakt).
Agent aliaste korrekt, aber mit Schritttext-Schreibweise → `_detected_pid` exact-match auf
`_norm2`-Keys verfehlt um ein Leerzeichen → 2 Reopen-Zyklen sterben → ehrlicher Fail.
Plan-Resolution akzeptierte denselben Alias über `_squash`-Containment (10/10 matched) —
Asymmetrie: „repariert" und „unrepariert" gleichzeitig.

## Design-Entscheidung (nach Inventar aller ~12 Touchpoints)

**ABGELEHNT — Store-Rekeying auf squash-Keys**: `_aliases_store`-Keys werden nicht nur
als Lookup-Keys, sondern auch als TEXT-EVIDENCE genutzt (end-type/category-Regexe in
`_sig_consistent_pids`, Containment-Pässe in `_resolve_name`/`_resolve_context_ref`).
Squash-Keys zerstören Wortgrenzen → Regex/Containment bricht. Blast-Radius unkontrollierbar.

**ABGELEHNT — Digit-Splitting in `_norm2` selbst** („dn22"→„dn 22" an der Quelle):
semantisch in dieser Domäne zwar plausibel, aber `_norm2` ist pipeline-weit im Einsatz
(placement, mating, context tokens) — Verhalten ändert sich überall leicht, schwer reviewbar.

**GEWÄHLT — canonical exact-tier als Read-seitiger Helper**:
exact-Tier = Gleichheit der squash-Kanonform (alnum-only, case/umlaut-gefoldet).
Whitespace/Punctuation sind in Teilnamen keiner Manualsprache semantisch signifikant —
das ist weiterhin eine *exakte Deklaration*, keine Inferenz. Strictness gegen die fuzzy
Cascade (Containment/Tokenset) bleibt voll erhalten: die wird gar nicht angerührt.

- Storage-Format UNVERÄNDERT (surface-form keys) → keine Migration nötig, alte
  states laden wie bisher; Evidence-/Containment-Konsumenten unberührt.
- Ein Helper `_exact_lookup(sess, nrm)` baut `{_squash(k): pid}` über alias-store
  UND `_name_index` (registered names schwanken in derselben Weise — „Adapter DN22,
  Innengewinde/Muffe" ist Produktionsbeleg) und liefert den canonical exact hit.
- `_squash`/`_compact_norm` Duplikation: `_compact_norm` in planlint ist funktional
  dasselbe — keine neue dritte Funktion, Helper nutzt `_squash` aus part_tools.

## Touchpoints (exact-tier only)

1. `planlint.py::_detected_pid` — die tödliche Stelle: alias+name-index über Helper
2. `part_tools.py::_resolve_required_kind` exact-Tier — Konsistenz (Asymmetrie weg)
3. `assembly_tools.py::_resolve_name` — `s._aliases_store.get(n)`/`_name_index(s).get(n)`
4. `assembly_tools.py::_resolve_context_ref` — exact-hit Zeile ~374
5. `assembly_tools.py:1586` — prüfen, ggf. gleiche Behandlung
6. `planlint.py:80-83` close-match — nur Vorschlagslogik, prüfen ob überhaupt exact

NICHT angefasst: containment/tokenset/fuzzy-Pässe, `_sig_consistent_pids` evidence,
`_resolve_context_ref` residual-Matching, Speicherformat, aliases.json.

## Tests

- **Regression (Produktionspaar)**: detected-key `rohrbogen dn 22 anschluss 2x aussen`
  + alias geschrieben als „Rohrbogen DN22 Anschluss 2x außen" → coverage muss clearen;
  Negativkontrolle: ohne Fix rot.
- **Strictness bewahrt**: undeclared name der NUR per containment/tokenset inference
  binden würde → bleibt uncovered/blocker.
- **name-index**: registered part „Rohr DN 22 l = 70 mm" + reference „Rohr DN22 l70"?
  (nur exact-relevante Variante: „Rohr DN22 l = 70 mm") → exact-tier hit.
- Bestand: 50 planlint-Tests + guide/part/assembly-Suiten grün.

## Review-Checkliste (nach Umsetzung)

- jede exact-tier Stelle konsistent behandelt (kein vergessener `.get(n)`)
- kein containment/fuzzy-Pfad versehentlich verschärft oder gelockert
- evidence-Konsumenten (alias_text) unverändert beliefert
- Suiten: test_planlint 50, guide-suite, Negativkontrolle belegt
