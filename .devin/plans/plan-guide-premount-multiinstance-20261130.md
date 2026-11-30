# Plan: Premount multi-instance spawning for never-placed side-qualified target parts

## Evidence (eval run 174240, version 15ae6151, job 17c65416)

- Plan had NO adapter-placement step and NO casing placement: steps 1-2
  `Rohr → "Adapter … links/rechts oben am Gehäuse"`, steps 3-4
  `Bogen → "vormontierter Adapter … links/rechts unten an der Wärmepumpe"`.
  All four targets resolve to `adapter_dn22` (t_pid bound) with four
  DISTINCT side signatures {l,u},{r,u},{l,d},{r,d}.
- `_plan()` emitted exactly ONE anchor (adapter referenced, never placed)
  → `adapter_dn22#1`. Both upper pipes jointed onto it; elbow targets
  resolved to the same instance → all candidates swallowed the placed
  pipes (62-75% enveloped) → dead-pair gates → honest fail.
- `gehause` exists in the catalog but is never referenced → no anchor →
  never placed. `_lint_anchor` exempted it because `_PREMOUNT_MARK`
  appears in steps 3-4 targets.
- `_lint_side_coverage` exempts never-placed side refs on the explicit
  contract "preassembly spawns the premounted copy" — but
  `_spawn_premounts` only implements that for parts whose OWN placements
  already split per-side (`planned_sigs` ≥2) plus a `vormontiert` marker.
  A never-placed part can never satisfy that gate, and `host_pid`
  resolves to the part's own anchor → double skip.

## Design

### A. `_spawn_premounts` — never-placed path (as built)

- `placed_pids`/`placed_step` = parts with a real placement task
  (anchor/premount excluded) + their earliest placement step.
- `_premount_ref_evidence` → (`planned_sigs`, `ref_sigs`, `proven`):
  `ref_sigs[tpid]` = distinct non-empty `_task_side_signature` over
  every non-anchor/premount task's primary target; `proven` = tpids
  carrying a `_PREMOUNT_MARK` somewhere on their refs.
- `spawnable[tpid]` = never-placed, `proven`, ≥2 MAXIMAL ref sigs —
  one physical occurrence per maximal sig (`{l} ⊂ {l,d}` binds the
  finer instance, no separate copy). The marker requirement stayed:
  without it side words on a never-placed host name mount positions
  on the one base (regression test 407 proved the phantom-base risk).
- `_premount_unplaced_gate(tpid, ref, spawnable, spawned)`: spawn iff
  ref ∈ max_sigs and not already spawned.
- Placed path unchanged (marker + planned_sigs ≥2 + uncovered).

### B. Host resolution + host anchor (as built)

- `_premount_host_pid` candidate order: **size outlier first** (the
  device body — R2 fix: a foreign anchor can be a droppable fixture,
  the outlier is the base) → surviving foreign anchors (`ap not in
  dropping`, dropping = spawnable parts' anchors) → self anchor →
  largest unplanned part → fallback. `_available(pid)` gates: anchors
  re-step freely, unplanned parts get a fresh anchor at the spawn
  step, normally-placed parts must exist BEFORE the spawn step.
- `_premount_commit`: emits the task, bumps `_premount_quota`, dedups
  via `spawned`/`planned_sigs`; foreign host → drop tpid's anchor +
  emit host anchor (unplanned) or re-step its existing anchor earlier
  (anchors have no deps).

### C. `_place_tasks` — premount quota bypass

`if not task.get("premount") and _already_satisfied(...)` — the
per-step quota reads required_parts; two distinct-sig premounts in the
same step are two physical occurrences, not a fulfilled quota.

## Review findings (R1–R3, all fixed)

- **R1**: host anchored AFTER the spawn step → anchor re-stepping
  (`host_anchor["step"] = task["step"]`).
- **R2**: two spawnable never-placed parts — the second must not host
  on the first's dropped anchor → `dropping` exclusion in host
  candidates (`spawnable - {host_outlier}`; the outlier's own anchor
  is never dropped).
- **R2**: `_lint_premount_refs`/`_lint_side_coverage` contracts
  verified — never-placed side refs are lint-exempt on the
  "preassembly spawns" contract; marker vocabulary shared via
  `_PREMOUNT_MARK`.
- **R3**: host placed later than the spawn → `_available`/`placed_step`
  gate; outlier-first ordering (a foreign anchor may itself be a
  droppable fixture — observed ventil→adapter mis-host in test).

## Tests (test_preassembly_rules.py)

1. FAIL-shape: adapter anchor + refs {l,u},{r,u} unmarked + {l,d},{r,d}
   marked → 4 adapter premounts onto gehause, adapter anchor dropped,
   gehause anchor emitted, each premount sorted before its ref step.
2. Single-sig never-placed ref → no spawn, anchor kept.
3. Subset sigs {links}+{links,unten} → 1 spawn (maximal only).
4. Host-part refs ("base linke/rechte Seite") → features, no spawn.
5. Same-step distinct sigs → both spawns emitted.
6. `_place_tasks` premount bypass (asyncio.run + monkeypatch).
7. Two spawnable never-placed parts → both host on the outlier, both
   own anchors dropped.

## Out of scope

- Bridge residual (res_mm 389 vs bound 8, step 6) — separate P3 item.
- Steps-extraction prompt (required_parts completeness) — the planner
  fix subsumes it; revisit if eval still fails.
