# Plan: guide pipeline — eval failure root causes + optimization

Evidence: three `kiara_heatpump_guide` eval failures on the live host
(20261130-155539 job `cddd5d9e`/v`dbf10e4a`, -160502 job `15c697d4`/v`7f431cac`,
-161753 job `61610ad1`/v`0e59cd72`), persisted `tool_log_*.jsonl` + worker logs.
Reference success: run 145800 (`cd9d30c6`, passed, score 8.0) — which had the
SAME broken renders but a tolerant reviewer.

## Root causes (in kill order)

### RC-0 render_assembly never works on this host (ALL runs)
Worker runs as root; `guide/` and all subdirs are created via plain
`Path.mkdir(parents=True)` → `root:root 0o755`. The cad-executor runs
`uid=1000 (cad)` → `mkdir(state_dir/"renders")` raises `PermissionError` in
`cad/render.py:418` → `executor.render_assembly` returns `ok:false` →
`assembly_tools.render_assembly` collapses it to
`"nothing placed (or no meshes) yet"` (assembly_tools.py:2334) — the error
also lies: it conflates "render failed" with "empty scene".

`storage._mkdir_shared()` / `storage.ensure()` exists precisely for this
(`backend/kiara/storage.py:153-171` — docstring names this exact Errno-13
scenario); the codegen pipeline uses it (Nov-24 version dirs are
`drwxrwxrwx`), the guide path never did.

Every executor write path is affected:
- `render_assembly` tool → `state_dir/renders/` (all missions: assembly,
  review, annotate — verified 0 successful renders in EVERY guide version)
- `_emit_assembly_artifacts` → `out_dir/renders/` (guide_runner.py:550) —
  shipped guides carry no assembly renders at all
- `extract_ports` → `{step}.guide.glb` into `parts/` (guide_exec.py:356) —
  fails for STEP inputs (eval uploads GLB so it stayed hidden)

### RC-1 review blocker on a phantom (run 2)
`render_assembly` returned "nothing placed" 4× in review_0 → the reviewer
filed a blocker ("renders say nothing placed though list_parts=13") →
`verdict=repair` reopened assembly → the LLM *demolished* a healthy 13/13
scene (`unplace_instance(casing#1, confirm_demolish)`) chasing a rendering
phantom → port grind → budget death → `assembly_snapshot` restored 13/13 —
the durable state was FINE, the job still failed.

### RC-2 find_matching_ports recommends pairs the preview can't solve
`find_matching_ports(adapter → casing)` ranks `rim_4→rim_4`/`rim_4→rim_41`
top (score 0.911, engage 2mm) — `solve_attachment_preview` then pre-rejects
every candidate (`joint_gap_mm=10.7075`, `geometry_ok=false`, identical
across all rotations = structural offset, not probe luck). The next-ranked
`rim_2→rim_0` (0.9, engage 17mm) was never tried. `_dead_pair_gate` fires
"cannot mate — pick a different target_port from alternative_pairs", and
`alternative_pairs` tops out on the SAME dead pair → redirected into the
measured sink (39+38 preview calls across two attempts).

Note: the constant 10.7mm gap appeared AFTER the agent demolished and
free-re-placed `casing#1` — the host instance itself was likely misplaced;
the preview error never says "check the fixed instance's position first".

### RC-3 retry inherits a demolished scene (run 2)
`guide_runner._run_mission` restores `assembly_snapshot` ONLY on final
failure (line 924) — the retry attempt continues on the wrecked state
(unplaced casing, missing adapters). A scoped repair then can't succeed:
`place_instance` hits "mates to 'nothing'" because the required target
isn't placed.

### RC-4 steps-mission dead ends (run 3)
- `update_step(step 12)` → "step 12 not found" — does NOT say
  "use create_step to append" (the reverse hint
  "already exists — use update_step" exists on create_step).
  Agent re-read pages 1–7 ~5× (~30 calls) verifying the missing step.
- `get_page_text` re-reads are not dedup-gated (figure fetches are —
  byte-identical circuit) → free budget burn.
- `_err_class` keys include the offending id ("step 12 not found" ≠
  "page 8 not found") → the error-class gate never fires on
  invalid-id churn.

### RC-5 preassembly bridge failures delegate to a blind LLM (run 1)
`bridge_retry_failed res_mm=488.57 step=10` + `reason=no_solve step=8` →
`preassembly.done failed=2` → LLM must place the leftovers while blind
(RC-0) with dead-end port recs (RC-2).

## Fix plan

### P0 — infrastructure (unblocks everything)

1. **Guide dirs via `storage.ensure()`** — every guide-path mkdir switches
   to `storage.ensure` so each level under data root gets 0o777:
   - `api/routers/guide.py:607` `guide_dir.mkdir` (the top boundary —
     fixing this alone unblocks `renders/` underneath)
   - `guide/state.py:262` `base.mkdir`
   - `guide/part_tools.py:196` `parts_dir`
   - `guide/pdfdoc.py:37,185` `out_dir` (pages/figures)
   - `guide/guide_runner.py:480,493` `out_dir`/`media_dir`
   - `guide/scene.py:80`, `guide/cadmeta.py:71`, `blender_tools.py:187,600`
   - `api/routers/guide.py:62,923`
   - pre-create `state_dir/"renders"` (worker side) so the executor never
     needs mkdir at all
   Test: guide state_dir fixture asserts `(mode & 0o077) == 0o077` for
   guide/, parts/, pages/, output/ on POSIX.

2. **Truthful render errors** — `render_assembly` tool: collect
   `res.get("error")` from failed executor calls; return
   `"render failed: <err>"` when entries existed but rendering failed,
   keep "nothing placed" only when `entries` was empty
   (assembly_tools.py:2299-2336). Same for `_emit_assembly_artifacts`
   warnings (already logs; make it state-visible).

3. **Review prompt**: renders unavailable ≠ placement defect — numeric
   audits (`validate_assembly_geometry`, `validate_assembly_completeness`,
   `check_collisions`) are the placement truth; a render outage is a
   note, never a blocker (review_tools.py / guide_review.md).

### P1 — solver/agent efficiency

4. **Dead-pair exclusion in recommendations** (IMPLEMENTED — the minimum
   variant: `_dead_fixed_ports` resolves `_dead_pair_counts` keys at
   `_DEAD_PAIR_CAP` — NOT at count≥1, a single failed probe only kills
   that one moving_port — and (a) `_add_alternative_pairs` excludes dead
   fixed ports, (b) `find_matching_ports` flags them `dead_end:true` in
   the ranking, (c) `suggested_pair` skips them).
   Also: constant `joint_gap_mm` across every candidate of a pair →
   `fixed_instance_hint` ("the fixed instance may be misplaced — verify
   host placement before re-probing").

5. **Retry restores the floor**: in `_run_mission`, restore
   `assembly_snapshot` BEFORE the retry attempt (not only on final
   failure) so a repair retries from the complete deterministic floor +
   scoped failure notes, not from a half-demolished scene
   (guide_runner.py:914-925).

6. **Assembly mission failure with a complete floor degrades to review**:
   after snapshot restore, if `validate_assembly_completeness` passes
   (all required instances placed), mark the mission done-with-warning
   and continue to the review verdict — the real quality gate —
   instead of killing the job (`_OPTIONAL` currently only covers
   annotate). The floor state for run 2 was 13/13 and shipped-worthy.

7. **`unplace_instance` dependents** (IMPLEMENTED — warn-list variant,
   not a `cascade=` gate: the demolition gate + audit-flag check already
   block un-reasoned teardown). Response now carries
   `stranded_dependents` (instance- AND part-scoped fixed joints, i.e.
   everything `_remove_instance` actually tears down) + a warning naming
   the count and the re-anchor options.

### P2 — mission-loop guards (steps/doc churn)

8. `update_step`/`update_sub_step` "not found" errors append
   "use create_step to append a new step" (mirroring create_step's
   existing reverse hint).

9. `get_page_text` counted re-read escalation (IMPLEMENTED — softer than
   full dedup: text stays in the transcript, so a post-condensation
   mission may legitimately re-read once). 2nd delivery of a page warns
   in `note`, 3rd+ refuses with a `_streak_exempt` guardrail naming the
   mission's ACTUAL write tools (per-mission allowlist — a create_step
   hint in the assembly mission would be an unknown-tool loop).

10. Session-total error nudge (IMPLEMENTED — supersedes `_err_class`
    normalization: `_err_class` already folds digits→'N'; run 3 died on
    DIVERSE classes each under the cap). `_err_total` counts every
    classed failure; at ≥10 the guardrail tail names the spend and tells
    the model to `done_mission` on the state it has.

### P3 — preassembly bridge hardening (follow-up)

11. `bridge_retry_failed` (`residual 488mm` / `no_solve`) — investigate
    the bound-vs-residual mismatch (bound_mm=6.56 accepted, residual
    488mm measured) and add a deterministic fallback (single-end attach
    or env-place + joint tag) instead of delegating blind. Keep honest
    failure if nothing fits — but record it in state so the reviewer can
    weigh it.

### P4 — annotate rerun dedupe

12. Verify a reopened `annotate` mission doesn't double-add annotations
    authored by the earlier attempt (12 rows in run 2's state.json) —
    dedupe on (kind, step, part_id) or prune on reopen.

## Verification

- Unit (IMPLEMENTED, tests/guide/test_failrun_guards.py — 13 tests):
  render_assembly error paths (empty vs executor failure), dead-pair
  flag/skip in find_matching_ports + alternative_pairs, unplace
  stranded-dependents warning, mission-aware step-not-found, page-text
  warn→refuse escalation, _err_total nudge, annotate dedupe,
  _restore_floor complete/incomplete.
- Regression: `pytest tests/guide` 357 green; one pre-existing test
  updated (snapshot test now asserts the degrade path).
- Live (next deploy): `evals kiara_heatpump_guide` — renders succeed
  (files under `guide/renders/`), no phantom render blockers in review
  findings, shipped `output/renders/` populated.
