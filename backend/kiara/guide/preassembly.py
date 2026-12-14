"""Deterministic pre-assembly planner (KIARA GuidePlanner).

Runs between the ``parts`` and ``assembly`` missions — NO LLM involved.
It reads the step plan (sub-step attach actions + required_parts) and
drives the exact same solver tools the assembly agent would use:
port matching → attachment preview → place_instance, with env/free
placement as fallback. The LLM assembly mission then only refines:
fix collisions, re-target ambiguous joints, place whatever the planner
could not resolve.

Deterministic choices, in order:
- one placement task per ``place|attach|insert|fasten|mount`` sub-step;
  steps without placement sub-steps get one task per ``required_parts``
  entry (counted — a part required twice yields two tasks)
- the sub-step's ``target`` resolves to the NEWEST placed instance of
  that part which still offers a compatible free port (assembly chains
  almost always continue from the last-mounted piece)
- port pair = first ranked pair from ``solver.find_matching_ports``;
  placement = first collision-free candidate from ``solve_attachment``
- no ports / no candidates → ``solve_env_preview`` (bbox + step-text
  hint) as the deterministic free-placement fallback
- already-satisfied requirements are skipped → resume-safe
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import structlog

from kiara.guide import solver
from kiara.guide.assembly_tools import (
    _PLACE_ACTIONS,
    _bbox_gap,
    _candidate_burial,
    _host_part_id,
    _name_index,
    _norm2,
    _resolve_name,
    _step_requirements,
    place_instance,
    solve_attachment_preview,
    solve_env_preview,
)
from kiara.guide.session import GuideToolSession
from kiara.guide.tolerances import (
    BRIDGE_AXIS_DOT,
    BURIAL_FRAC_GATE,
    CLOSURE_SLACK_MM,
    LIFT_SHIFT_CLAMP_MM,
    MISS_RESIDUAL_MAX_MM,
    PORT_EXPOSURE_MAX_MM,
    PREMOUNT_HOST_GAP_MM,
    ROUTED_CROSS_PENALTY_MM,
    ROUTED_MIDLINK_AABB,
    ROUTED_PARTNER_OUT_FRAC,
    SHIFT_MEAN_MIN_MM,
    SHIFT_SPREAD_MM,
    SWALLOW_FRAC_GATE,
)

log = structlog.get_logger("guide.preassembly")


def _rp(sess: GuideToolSession, name: str | None, step_no: int) -> str | None:
    """Resolve a manual part name with the parent step's text as context —
    token ties (the two elbow types share rohrbogen/dn/22) break toward
    the part the step text actually names. Shares the canonicalizer's
    binder so a '(Schritt N)' pin outranks the lexical cascade at live
    resolution time too."""
    if not name:
        return None
    from kiara.guide.planlint import _resolve_part

    return _resolve_part(sess, name, step_no)


def _tpart(sess: GuideToolSession, t: dict[str, Any]) -> str | None:
    """Canonical bound part id of a task (planlint.canonicalize_refs) or
    live resolution for tasks authored without binding."""
    return t.get("part_pid") or _rp(sess, t.get("part"), int(t.get("step") or 0))


def _ttgt(sess: GuideToolSession, t: dict[str, Any], key: str = "target") -> str | None:
    """Canonical bound target part id of a task, or live resolution."""
    return t.get(f"{key}_pid") or _resolve_name(sess, t.get(key) or "")


_STEP_REF = re.compile(r"\b(?:schritt|step)\s*(\d+)\b", re.IGNORECASE)


def _ref_step(name: str | None) -> int | None:
    """'das in Schritt 3 montierte Rohr' — manuals reference placed products
    by the step that produced them; provenance is the strongest instance
    discriminator a manual gives."""
    m = _STEP_REF.search(name or "")
    return int(m.group(1)) if m else None


def _kind_pool(sess: GuideToolSession, name: str) -> set[str] | None:
    """Candidate part ids for a reference's kind noun: the resolved pid,
    the tied pids when the name was ambiguous ('Rohrbogen' between two
    elbow kinds), the category pool for compound kind nouns
    ('Anschlussrohr' classifies as pipe → every pipe part), or the
    substring-kind pool when nothing scored."""
    pid = _resolve_name(sess, name or "")
    if pid:
        base: set[str] | None = {pid}
    else:
        amb = getattr(sess, "_ambiguous", {}).get(name or "")
        base = set(amb) if amb else _cat_pool(sess, name)
    # provenance pin: '(aus) Schritt N' narrows the pool to what step N
    # actually produced — 'oberes Rohr aus Schritt 3' is not "any pipe",
    # it is THE pipe step 3 placed (l70); an audit checking the ref's
    # kind pool must see {l70}, not {l70, l500}
    step_no = _ref_step(name)
    if step_no is not None:
        produced = _step_produced_pids(sess, step_no)
        if produced:
            # the provenance pin is authoritative: name resolution can
            # pick the wrong same-kind sibling ('Rohr' → l70 for a
            # Schritt-9 l500 ref) — an empty intersection means the base
            # lied, never that no part qualifies
            if base is None:
                return produced
            return (produced & base) or produced
    return base


def _step_produced_pids(sess: GuideToolSession, step_no: int) -> set[str]:
    """Part ids a step produces — substeps' bound/resolved parts plus
    resolved required_parts (premount/anchor tasks spawn from refs, not
    from required_parts, so substeps alone can under-cover)."""
    st = sess.state.step_by_number(step_no)
    if st is None:
        return set()
    ctx = f"{st.text} {st.title}"
    produced = {
        pid
        for pid in (
            ss.part_pid or _resolve_name(sess, str(ss.part or ""), ctx) for ss in st.sub_steps
        )
        if pid
    }
    produced |= {pid for pid in (_resolve_name(sess, n, ctx) for n in st.required_parts) if pid}
    return produced


def _cat_pool(sess: GuideToolSession, name: str) -> set[str] | None:
    """Category/substring pool — the second half of _kind_pool."""
    from kiara.guide.part_tools import _sig

    cat, _ = _sig(name)
    if cat != "other":
        pool = {p.id for p in sess.state.parts if _sig(f"{p.name} {p.id}")[0] == cat}
        if pool:
            return pool
    n = _norm2(name)
    pool = {p for k, p in _name_index(sess).items() if len(k) >= 3 and n in k}
    return pool or None


def _bridge_pools(
    sess: GuideToolSession, task: dict[str, Any]
) -> tuple[list[Any] | None, list[Any] | None]:
    """target/target2 instance pools for the bridge search. A pool of []
    is a structured MISS — the declared partner doesn't exist (an
    alias-bound target2 to the wrong pipe family once left the solver
    pairing l500↔l500) — flag it so the failure reports WHY instead of
    a bare 'no candidate'."""
    out: list[list[Any] | None] = []
    for key in ("target", "target2"):
        ref = str(task.get(key) or "")
        pool = _ref_instances(sess, ref)
        decl = task.get(f"{key}_pid")
        pinned = _ref_step(ref) is not None
        if decl:
            if pool is None:
                # the canonicalized pid is authoritative — kind pools span
                # sibling parts ('Rohr' matches l70 AND l500); an unbound leg
                # let the search mate the bridge onto the wrong pipe family,
                # which place_instance then correctly rejected as a target
                # mismatch (bridge leg never materialized)
                pool = [i for i in sess.state.assembly.instances if i.part_id == decl]
            elif pinned:
                # …but provenance beats a contradicting binding: a decl
                # that would empty the pinned pool is the wrong pid
                # ('vertikales Rohr' bound to l70 while '(Schritt 9)'
                # means the l500 step 9 placed) — keep the pin pool and
                # flag the clash instead of cross-wiring a leg
                filtered = [i for i in pool if i.part_id == decl]
                if filtered:
                    pool = filtered
                elif pool:
                    task.setdefault("pid_conflicts", []).append(
                        {"key": key, "bound_pid": decl, "ref": ref[:80]}
                    )
            else:
                pool = [i for i in pool if i.part_id == decl]
        if pool == []:
            task["target_miss"] = (
                f"bridge target '{ref[:60]}' names a placed instance but nothing placed matches it"
            )
        out.append(pool)
    return out[0], out[1]


def _ref_instances(sess: GuideToolSession, name: str | None) -> list[Any] | None:
    """Placed-instance pool for a reference that names a placed product.

    Provenance first: '(aus) Schritt N' pins the instances step N placed —
    the kind noun only narrows within that pool (and never overrides it:
    manuals occasionally misname the noun). Without a step pin, the kind
    pool restricts to the matching part ids — never ALL placed instances.
    None when the name carries no usable instance signal; [] when it does
    but nothing placed satisfies it (a MISS, callers must not widen)."""
    insts = list(sess.state.assembly.instances)
    step = _ref_step(name)
    pool_pids = _kind_pool(sess, name or "")
    # a structured ref whose pool comes up EMPTY is a MISS, not "no
    # signal": '(Schritt 1)' when step 1 placed nothing, or a kind pool
    # with no placed instance — returning None read as "no constraint"
    # and the caller fell back to every placed instance (cross-wired an
    # l70 straight onto the casing, skipping its adapter). An empty list
    # is terminal: the referenced thing does not exist.
    if step is not None:
        pool = [i for i in insts if (i.placed_in_step or 0) == step]
        if pool_pids:
            typed = [i for i in pool if i.part_id in pool_pids]
            if typed:
                pool = typed
        return pool
    if pool_pids:
        return [i for i in insts if i.part_id in pool_pids]
    return None


def _dedup_tasks(sess: GuideToolSession, tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop placement tasks that are EXACT duplicates of a sibling in the
    same step: same resolved part, same declared mate(s), same qualifier
    text. LLM step extraction sometimes recreates a step's sub-steps with
    the same intent twice (observed thrash → duplicated place tasks →
    phantom double placements). Two tasks stay distinct when any of those
    dimensions differ — 'linker Adapter' and 'rechter Adapter' in one step
    are genuinely two pieces, not noise. Deduplication is logged into the
    planner evidence, never silent."""
    seen: dict[tuple, dict[str, Any]] = {}
    out: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for t in tasks:
        key = (
            t.get("step"),
            _tpart(sess, t) or str(t.get("part") or "").strip().lower(),
            _ttgt(sess, t) or str(t.get("target") or "").strip().lower(),
            str(t.get("target2") or "").strip().lower(),
            str(t.get("text") or "").strip().lower(),
            bool(t.get("premount")),
        )
        if key in seen:
            dropped.append({"step": t.get("step"), "part": t.get("part")})
            continue
        seen[key] = t
        out.append(t)
    if dropped:
        sess._plan_dedup = dropped
        log.info(
            "guide.plan.dedup", dropped=len(dropped), steps=sorted({d["step"] for d in dropped})
        )
    return out


def _plan(sess: GuideToolSession) -> list[dict[str, Any]]:
    """Ordered placement tasks: {step, substep_idx, part, target}.

    Additionally emits ANCHOR tasks: any registered part that is referenced
    anywhere (sub-step part/target, required_parts — including check steps
    like "Gehäuse sitzt auf Gerät") but never receives a placement task is
    the assembly's base. Without an instance, every target that means one
    of its features (connection stubs, bosses, ports) resolves to nothing
    and the build floats in env-fallback space. Anchors are inserted at the
    earliest referencing step and ordered first there so later tasks can
    attach onto them."""
    tasks: list[dict[str, Any]] = []
    referenced: dict[str, int] = {}  # resolved pid -> earliest step referencing it

    def _ref(name: str | None, step_no: int, *, ctx: bool = False) -> None:
        pid = _rp(sess, name, step_no) if ctx else _resolve_name(sess, name or "")
        if pid and pid not in referenced:
            referenced[pid] = step_no

    for st in sorted(sess.state.steps, key=lambda s: s.number):
        # every mention counts toward anchor detection — even on non-assembly steps
        for ss in st.sub_steps:
            _ref(ss.part_pid or ss.part, st.number, ctx=True)
            _ref(ss.target_pid or ss.target, st.number)
        for name in st.required_parts:
            _ref(name, st.number, ctx=True)
        if st.action_type != "assembly":
            continue
        subs = [(i, ss) for i, ss in enumerate(st.sub_steps) if ss.action in _PLACE_ACTIONS]
        if subs:
            tasks.extend(
                {
                    "step": st.number,
                    "substep_idx": i,
                    "part": ss.part,
                    "target": ss.target,
                    "target2": getattr(ss, "target2", ""),
                    "text": ss.text,
                    "part_pid": ss.part_pid,
                    "target_pid": ss.target_pid,
                    "target2_pid": ss.target2_pid,
                }
                for i, ss in subs
            )
        else:
            for i, name in enumerate(st.required_parts):
                tasks.append({"step": st.number, "substep_idx": i, "part": name, "target": ""})
    tasks = _dedup_tasks(sess, tasks)
    planned = {_tpart(sess, t) for t in tasks}
    anchors = [
        {"step": step_no, "substep_idx": -1, "part": pid, "target": "", "anchor": True}
        for pid, step_no in referenced.items()
        if pid not in planned
    ]
    # anchors first within their step — other tasks may attach onto them
    tasks.extend(anchors)
    tasks.sort(key=lambda t: (t["step"], not t.get("anchor")))
    _infer_bridges(sess, tasks)
    # pre-mounted duplicates: a place-task whose TARGET text carries a
    # side qualifier ("unterer linker Adapter") refers to an instance at
    # THAT side — when the part's own placements all happen later or at
    # other sides, the manual means a pre-mounted piece the steps never
    # place. Spawn a mount task for it onto the earliest referenceable
    # host before the referencing step.
    return _spawn_premounts(sess, tasks)


def _infer_bridges(sess: GuideToolSession, tasks: list[dict[str, Any]]) -> None:
    """Recover omitted ``target2`` from the sub-step text — manuals write
    both mates into one instruction ("Muffe auf das vertikale Rohr, dann
    die freie Muffe auf das obere Rohr") and extraction leaves target2
    empty half the time, silently downgrading bridge steps to single
    mates. Only parts with ≥2 cylinder ports can bridge; a later clause
    must resolve to a DIFFERENT part the plan places no later than this
    step — the physical pairing in ``_try_bridge`` still decides."""
    plan_step: dict[str, int] = {}
    for t in tasks:
        pid = _tpart(sess, t)
        if pid:
            plan_step.setdefault(pid, t["step"])
    for t in tasks:
        if t.get("premount") or t.get("anchor") or str(t.get("target2") or "").strip():
            continue
        pid = _tpart(sess, t)
        part = sess.state.part_by_id(pid) if pid else None
        if part is None or sum(1 for p in part.ports or [] if p.kind == "cylinder") < 2:
            continue
        target_pid = _ttgt(sess, t)
        clauses = re.split(
            r"[,;.]| dann | danach | anschlie\w* | then | and ",
            (t.get("text") or "").lower(),
        )
        for clause in clauses[1:]:
            pid2 = _resolve_name(sess, clause.strip())
            if pid2 and pid2 not in (pid, target_pid) and plan_step.get(pid2, 10**9) <= t["step"]:
                t["target2"] = pid2
                t["target2_inferred"] = True
                break

    _infer_legs(sess, tasks)


def _infer_legs(sess: GuideToolSession, tasks: list[dict[str, Any]]) -> None:
    """Cross-substep legs: text-only extractions split one bridge into two
    placement sub-steps ("Bogen aufs vertikale Rohr" + "freie Muffe aufs
    obere Rohr") — the second sub-step names the SAME part against a
    DIFFERENT target part. Merge it as target2 on the first task and tag
    the second as a leg: if the bridge physically fails the leg still
    places as a genuine second instance (IKEA "dowel into A, dowel into
    B" resolves targets to the SAME host and never reaches this merge)."""
    by_step: dict[int, list[int]] = {}
    for ti, t in enumerate(tasks):
        by_step.setdefault(t["step"], []).append(ti)
    for tis in by_step.values():
        for a_pos, ai in enumerate(tis):
            a = tasks[ai]
            if a.get("premount") or a.get("anchor") or str(a.get("target2") or "").strip():
                continue
            pid_a = _tpart(sess, a)
            part = sess.state.part_by_id(pid_a) if pid_a else None
            if part is None or sum(1 for p in part.ports or [] if p.kind == "cylinder") < 2:
                continue
            tgt_a = _ttgt(sess, a)
            for bi in tis[a_pos + 1 :]:
                b = tasks[bi]
                if b.get("premount") or b.get("anchor") or b.get("_leg_of") is not None:
                    continue
                if _tpart(sess, b) != pid_a:
                    continue
                tgt_b = _ttgt(sess, b)
                if not tgt_b or tgt_b in (pid_a, tgt_a):
                    continue
                a["target2"] = tgt_b
                a["target2_inferred"] = True
                b["_leg_of"] = ai
                break

    for t in tasks:
        _merge_declared_leg(sess, t)


def _merge_declared_leg(sess: GuideToolSession, t: dict[str, Any]) -> None:
    """Leg declarations hiding in NON-placement sub-steps: extractions
    often write one bridge as "insert elbow onto A" + "orient the free
    socket onto B" — the orient/check sub-step names the same part
    against a different target. Merge it into target2 so the solver
    attempts the leg, and persist it onto the placing sub-step so the
    plan-vs-joints audit sees the declared mate (otherwise a dangling
    socket reads as a clean single-mate placement)."""
    if t.get("premount") or t.get("anchor") or str(t.get("target2") or "").strip():
        return
    pid_a = _tpart(sess, t)
    part = sess.state.part_by_id(pid_a) if pid_a else None
    if part is None or sum(1 for p in part.ports or [] if p.kind == "cylinder") < 2:
        return
    st = sess.state.step_by_number(t["step"])
    if st is None:
        return
    tgt_a = _ttgt(sess, t)
    ctx = f"{st.text} {st.title}"
    for j, ss in enumerate(st.sub_steps):
        if j == t["substep_idx"] or ss.action in _PLACE_ACTIONS:
            continue
        if (ss.part_pid or _resolve_name(sess, str(ss.part or ""), ctx)) != pid_a:
            continue
        tgt_b = ss.target_pid or _resolve_name(sess, str(ss.target or ""), ctx)
        if not tgt_b or tgt_b in (pid_a, tgt_a):
            continue
        t["target2"] = tgt_b
        t["target2_inferred"] = True
        if 0 <= t["substep_idx"] < len(st.sub_steps):
            src = st.sub_steps[t["substep_idx"]]
            src.target2 = str(ss.target or tgt_b)
            src.target2_pid = tgt_b
        break


# canonical side keys — inflected surface forms of the same direction
# must collapse ("(links oben)" vs "linken oberen" produced disjoint
# token sets {link,links,oben} vs {link,ober} and phantom premounts)
_SIDE_WORDS = {
    "links": "l",
    "link": "l",
    "left": "l",
    "rechts": "r",
    "recht": "r",
    "right": "r",
    "unten": "d",
    "unter": "d",
    "lower": "d",
    "bottom": "d",
    "oben": "u",
    "ober": "u",
    "upper": "u",
    "top": "u",
}


def _side_words(text: str) -> set[str]:
    # word tokens only — "(links" must match like "links"
    toks = re.findall(r"[a-zäöüß]+", (text or "").lower())
    return {side for w, side in _SIDE_WORDS.items() for tok in toks if tok.startswith(w)}


def _clean_side_text(text: str) -> str:
    """Strip side words that qualify a FEATURE, not an instance location.

    "obere freie Öffnung des linken unteren Rohrbogens" locates the elbow
    left+lower — "obere" describes its port and must stay out
    (intervening adjectives like "freie" don't rescue it). Orientation
    phrases ("Öffnung nach oben") and mount phrases whose possessive tail
    already locates the part are likewise not instance sides. Part-
    INTERNAL features only (end/tip/opening of the referenced piece):
    mount points (anschluss|stutzen|verbindung|bohrung) are NOT in the
    feature list — "am linken unteren Anschluss" locates the connector
    on the host, where the side words ARE the instance discriminator."""
    t = re.sub(
        r"nach\s+(oben|unten|links|rechts|vorne|hinten|oben zeigend)\w*",
        " ",
        (text or "").lower(),
    )
    # Stems (ober\w+/unter\w+/link\w+/recht\w+) cover every German
    # declension — "(unteres Ende)" is neuter and misses any enumerated
    # list. The feature can head a compound ("Anschlussöffnung") — match
    # it as a word-internal stem, not only as a standalone token.
    # umlaut transliterations too: OCR/PDF pipelines emit 'oeffnung',
    # 'flaeche' — an unstripped 'obere Oeffnung' leaks 'u' into the side
    # signature and reads as an up/down contradiction downstream
    _feat = (
        r"(?:ö|oe)ffnung|muffe|lippe|kante|ende|seite|spitze|fl(?:ä|ae)che|"
        r"opening|socket|mouth|lip|edge|end|side|tip|face"
    )
    _feat_tok = rf"\w*(?:{_feat})\w*"
    _side_stem = r"ober\w+|unter\w+|link\w+|recht\w+|upper|lower|top|bottom|left|right"
    t = re.sub(
        rf"\b(?:{_side_stem})(?:\s+\w+){{0,2}}\s+{_feat_tok}",
        " ",
        t,
    )
    # ...unless the mount point BELONGS to an already-located part:
    # "obere Anschlussstelle des linken unteren Rohrbogens" locates the
    # elbow {l,d} — "obere" only selects which of its sockets. Strip the
    # side-qualified mount phrase when the possessive tail still carries
    # the locating side words; "linker Anschluss des Gehäuses" keeps {l}
    # because nothing else locates that connector.
    _mount = r"anschluss\w*|stutzen|verbindung\w*|bohrung\w*|steckplatz\w*|connector"
    _poss = r"(?:des|der|dem|vom|am|an\s+der|of\s+the|of\s+a|on\s+the)"
    _mount_sub = re.compile(
        rf"\b(?:{_side_stem})(?:\s+\w+){{0,2}}\s+\w*(?:{_mount})\w*"
        rf"(?=\s+{_poss}\b[^,;.]*?\b(?:{_side_stem})\b)"
    )
    return _mount_sub.sub(" ", t)


def _task_side_signature(t: dict[str, Any]) -> set[str]:
    """Side words that describe a task's TARGET location: the bare target
    name plus only the first text clause (the one naming it) — later
    clauses describe OTHER parts ("freie Seite auf das obere Rohr").

    A bridge leg (``target2`` set) locates itself — 'freie obere Seite
    des LINKEN vertikalen Rohrs' — while the shared substep text spans
    BOTH ends ('brückt das Rohr (unten) mit dem Kurzrohr (oben)') and
    would merge both legs' side words into each leg's signature."""
    target = _clean_side_text(t.get("target") or "")
    if str(t.get("target2") or "").strip():
        return _side_words(target)
    # 'the clause naming the target' ends at ANY clause boundary: comma,
    # semicolon, or a real sentence end — the observed ';'-joined tail
    # "…einführen; der Rohrbogen verläuft nach links zum Adapter links
    # oben am Gehäuse" describes the BRIDGE's destination, not the
    # target, and leaked 'u' into the ref signature. A '.' only bounds
    # the clause before a capital (ordinals '1. von', decimals,
    # abbreviations keep going).
    first_clause = re.split(r"[,;]|\.(?=\s+[A-ZÄÖÜ])", t.get("text") or "")[0]
    for cut in (" dann ", " anschließ", " und "):
        first_clause = first_clause.split(cut)[0]
    first_clause = _clean_side_text(first_clause)
    return _side_words(f"{target} {first_clause}")


_PREMOUNT_MARK = re.compile(
    r"vormontier\w*|premount\w*|pre[-\s]?mount\w*|preinstall\w*|"
    r"pre[-\s]?install\w*|vorinstallier\w*|bereits\s+(?:vor)?montier\w*|"
    r"already\s+(?:pre[-\s]?)?(?:mounted|installed)|factory[-\s]?(?:mounted|installed)",
    re.IGNORECASE,
)


def _premount_host_pid(
    sess: GuideToolSession,
    tpid: str,
    spawn_step: int,
    anchor_pids: list[str],
    planned_pids: set[str | None],
    placed_step: dict[str, int],
    host_outlier: str | None,
    tasks: list[dict[str, Any]],
    dropping: set[str],
) -> str:
    """Host part for a spawned premount task: the size outlier is the
    device body every fixture mounts on (e.g. the heatpump casing) —
    first choice whenever identifiable. A surviving anchor of a
    DIFFERENT part is the declared base next — a target part can never
    premount onto its own single instance, nor onto another never-
    placed accessory whose anchor is being dropped (its spawned copies
    are fixtures, not bases). Then the part's own anchor: self-hosted
    premounts ring that instance — degraded, but still one instance
    per side.

    Availability: anchors (re-)step freely to the spawn step and
    unplanned parts get a fresh anchor there — both always available.
    A part normally placed at step S only exists for spawns AFTER S."""

    def _vol(p: Any) -> float:
        lo, hi = p.bbox_min or [0, 0, 0], p.bbox_max or [0, 0, 0]
        return float(np.prod([abs(hi[k] - lo[k]) for k in range(3)]))

    anchor_set = set(anchor_pids)

    def _available(pid: str) -> bool:
        if pid in anchor_set or pid not in planned_pids:
            return True
        return placed_step.get(pid, 1 << 30) < spawn_step

    candidates: list[str] = []
    if host_outlier and host_outlier != tpid:
        candidates.append(host_outlier)
    candidates += [ap for ap in anchor_pids if ap != tpid and ap not in dropping]
    if tpid in anchor_set:
        candidates.append(tpid)
    candidates += [
        p.id
        for p in sorted(
            (p for p in sess.state.parts if p.id not in planned_pids and p.id != tpid),
            key=_vol,
            reverse=True,
        )
    ]
    candidates += anchor_pids + ([tasks[0]["part"]] if tasks else [])
    for pid in candidates:
        if pid and _available(pid):
            return pid
    # every candidate is placed too late — degrade to the outlier so the
    # premount still binds the semantically-right host's first instance
    return candidates[0] if candidates else ""


def _premount_ref_evidence(
    sess: GuideToolSession, tasks: list[dict[str, Any]]
) -> tuple[
    dict[str, list[frozenset[str]]],
    dict[str, set[frozenset[str]]],
    set[str],
]:
    """(planned_sigs, ref_sigs, proven) — reference-side evidence.

    The part's own placements can't prove a per-side split when there
    ARE none — for a never-placed target part the signatures on its
    references are the instance count. A premount marker on ANY
    reference to it proves the role "initial-state hardware" — without
    one, side words on a never-placed part locate mount positions or
    features on the single anchored instance."""
    planned_sigs: dict[str, list[frozenset[str]]] = {}
    ref_sigs: dict[str, set[frozenset[str]]] = {}
    proven: set[str] = set()
    for t in tasks:
        pid = _tpart(sess, t)
        if pid:
            planned_sigs.setdefault(pid, []).append(frozenset(_task_side_signature(t)))
        if t.get("anchor") or t.get("premount"):
            continue
        tpid = _ttgt(sess, t)
        if not tpid:
            continue
        if _PREMOUNT_MARK.search(f"{t.get('target') or ''} {t.get('text') or ''}"):
            proven.add(tpid)
        sig = frozenset(_task_side_signature(t))
        if sig:
            ref_sigs.setdefault(tpid, set()).add(sig)
    return planned_sigs, ref_sigs, proven


def _premount_placed_gate(
    tpid: str,
    ref: set[str],
    blob: str,
    planned_sigs: dict[str, list[frozenset[str]]],
) -> bool:
    """Placed part: a side-qualified target alone never proves a
    premounted piece — "linkes Rohr (unteres Ende)" references the SAME
    instance the plan placed, just by its mating end. Only an explicit
    premount marker in the step/target text ("vormontierter Adapter …")
    licenses spawning an extra copy; declared-but-unmarked premounts
    surface via the plan_lint premount-reference blocker instead of
    silently spawning phantom instances (observed: phantom l70/l500
    copies the whole chain then built upon)."""
    if not _PREMOUNT_MARK.search(blob):
        return False
    # only when the part's own placements split into per-side instances
    # does a side-qualified target mean ANOTHER instance — for a
    # single-instance part the side words locate a feature ON it
    if len({s for s in planned_sigs.get(tpid, []) if s}) < 2:
        return False
    return not any(ref <= sig for sig in planned_sigs.get(tpid, []))


def _premount_unplaced_gate(
    tpid: str,
    ref: set[str],
    spawnable: dict[str, set[frozenset[str]]],
    spawned: dict[str, set[frozenset[str]]],
) -> bool:
    """Never-placed target part: initial-state hardware only (fixture on
    the device). Each distinct MAXIMAL signature is a physical
    occurrence — a coarser ref binds the finer instance, so only
    maximal signatures spawn."""
    max_sigs = spawnable.get(tpid)
    if not max_sigs or frozenset(ref) not in max_sigs:
        return False
    return frozenset(ref) not in spawned.get(tpid, set())


def _premount_commit(
    sess: GuideToolSession,
    task: dict[str, Any],
    tpid: str,
    ref: set[str],
    host_pid: str,
    *,
    anchor_tasks: dict[str, dict[str, Any]],
    planned_pids: set[str | None],
    planned_sigs: dict[str, list[frozenset[str]]],
    spawned: dict[str, set[frozenset[str]]],
    extra: list[dict[str, Any]],
    new_anchors: dict[str, int],
    drop_anchors: set[str],
) -> None:
    """Emit the premount task + bookkeeping: quota increment, spawn dedup,
    anchor drop for foreign-hosted tpids, and the host's anchor —
    emitted fresh for unplanned hosts or re-stepped earlier when its
    own anchor sits after this mount (anchors have no dependencies)."""
    quota = getattr(sess, "_premount_quota", None)
    if quota is None:
        quota = sess._premount_quota = {}
    quota[tpid] = quota.get(tpid, 0) + 1
    extra.append(
        {
            "step": task["step"],
            "substep_idx": -1,
            "part": tpid,
            "target": host_pid,
            "target2": "",
            "text": f"{task.get('target') or ''} {task.get('text') or ''}",
            "premount": True,
            # which side-qualified reference spawned this copy — the
            # chain back-solve needs it to pick the matching partner
            "_ref_sides": sorted(ref),
        }
    )
    spawned.setdefault(tpid, set()).add(frozenset(ref))
    planned_sigs.setdefault(tpid, []).append(frozenset(ref))
    if host_pid == tpid:
        return
    drop_anchors.add(tpid)
    host_anchor = anchor_tasks.get(host_pid)
    if host_pid not in planned_pids:
        # the mount point must exist before the premount — the
        # referenced-only host part gets its own anchor first
        new_anchors[host_pid] = min(new_anchors.get(host_pid, task["step"]), task["step"])
    elif host_anchor is not None and host_anchor["step"] > task["step"]:
        host_anchor["step"] = task["step"]


def _spawn_premounts(sess: GuideToolSession, tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Side-qualified targets ("unterer linker Adapter") mean an instance
    at THAT side — when the part's planned placements cover other sides
    only, the manual means a pre-mounted piece the steps never place:
    spawn a mount task for it onto the earliest host part, before the
    referencing step.

    A part that is never placed AT ALL (only ever a side-qualified
    target) is pure initial-state hardware: each distinct maximal side
    signature among its references is a physical occurrence mounted on
    the device — spawn one copy per signature and let the anchor for the
    size-outlier host carry the mount point."""
    from kiara.guide.assembly_tools import _host_part_id

    anchor_pids = [t["part"] for t in tasks if t.get("anchor")]
    planned_pids = {_tpart(sess, t) for t in tasks}
    placed_step: dict[str, int] = {}
    for t in tasks:
        if t.get("anchor") or t.get("premount"):
            continue
        pid = _tpart(sess, t)
        if pid:
            placed_step[pid] = min(placed_step.get(pid, 1 << 30), t["step"])
    placed_pids = set(placed_step)
    host_outlier = _host_part_id(sess)
    planned_sigs, ref_sigs, proven = _premount_ref_evidence(sess, tasks)
    # never-placed parts proven premounted, mapped to their MAXIMAL
    # reference signatures — one physical occurrence each; their anchors
    # are all droppable, so they are not host candidates either
    spawnable = {
        tpid: {s for s in sigs if not any(s < o for o in sigs)}
        for tpid, sigs in ref_sigs.items()
        if tpid in proven and tpid not in placed_pids
    }
    spawnable = {tpid: ms for tpid, ms in spawnable.items() if len(ms) >= 2}

    extra: list[dict[str, Any]] = []
    new_anchors: dict[str, int] = {}
    drop_anchors: set[str] = set()
    spawned: dict[str, set[frozenset[str]]] = {}
    anchor_tasks = {t["part"]: t for t in tasks if t.get("anchor")}
    for task in tasks:
        if task.get("anchor") or task.get("premount"):
            continue
        tpid = _ttgt(sess, task)
        if not tpid or tpid == _tpart(sess, task) or tpid == host_outlier:
            continue
        ref = _task_side_signature(task)
        if not ref:
            continue
        blob = f"{task.get('target') or ''} {task.get('text') or ''}"
        if tpid in placed_pids:
            if not _premount_placed_gate(tpid, ref, blob, planned_sigs):
                continue
        elif not _premount_unplaced_gate(tpid, ref, spawnable, spawned):
            continue
        host_pid = _premount_host_pid(
            sess,
            tpid,
            task["step"],
            anchor_pids,
            planned_pids,
            placed_step,
            host_outlier,
            tasks,
            set(spawnable) - {host_outlier},
        )
        if not host_pid or (host_pid == tpid and tpid not in anchor_pids):
            continue
        _premount_commit(
            sess,
            task,
            tpid,
            ref,
            host_pid,
            anchor_tasks=anchor_tasks,
            planned_pids=planned_pids,
            planned_sigs=planned_sigs,
            spawned=spawned,
            extra=extra,
            new_anchors=new_anchors,
            drop_anchors=drop_anchors,
        )
    for pid, step_no in new_anchors.items():
        extra.append(
            {"step": step_no, "substep_idx": -1, "part": pid, "target": "", "anchor": True}
        )
    if drop_anchors:
        # the spawned per-side instances replace the bare anchor copy —
        # side-matched references bind them, the anchor would only orphan
        tasks = [t for t in tasks if not (t.get("anchor") and t["part"] in drop_anchors)]
    return sorted(
        tasks + extra,
        key=lambda t: (t["step"], not t.get("anchor"), not t.get("premount")),
    )


def _already_satisfied(sess: GuideToolSession, step_no: int, pid: str) -> bool:
    """Does this step already hold all required instances of ``pid``?
    (Instances from EARLIER steps never satisfy a later step's quota —
    each step needs its own physical occurrences.)"""
    reqs = _step_requirements(sess).get(step_no, {})
    need = reqs.get(pid, 1)
    have = sum(
        1 for i in sess.state.assembly.instances if i.placed_in_step == step_no and i.part_id == pid
    )
    return have >= need


def _pick_target_instance(
    sess: GuideToolSession, target_name: str, moving_pid: str = ""
) -> str | None:
    """Resolve a sub-step target label to an instance_id.

    Oldest-first pairing: prefer the EARLIEST placed instance of the
    target part that has not yet received a joint from this moving part
    type. Symmetric manuals (left/right adapter each taking a pipe) then
    pair 1:1 by order instead of every connection piling onto the newest
    instance — which produced star topologies and coincident part heaps.
    Chains still continue correctly because a different moving part type
    is a different pair."""
    insts = _ref_instances(sess, target_name)
    if not insts:
        return None
    # "vormontierter X" binds to the premounted copy, never a kit instance —
    # without this the elbow step mated straight onto the upper adapter
    tl = (target_name or "").lower()
    if any(w in tl for w in ("vormontiert", "premount", "pre-mount", "preinstall", "pre-install")):
        pm = [i for i in insts if getattr(i, "premounted", False)]
        if pm:
            insts = pm
    # side-qualified target ("linker unterer Adapter") — the instance AT
    # that side wins over mere placement order. Positions normalize per
    # axis over the candidates so one large span can't drown the other.
    axes = _dir_axes(target_name)
    if axes and len(insts) > 1:
        origins = {
            iid: np.asarray(_world_pos(i.transform, [0.0, 0.0, 0.0]), dtype=float)
            for i in insts
            for iid in [i.instance_id or i.part_id]
            if i.transform
        }
        if len(origins) > 1:
            lo = np.min(list(origins.values()), axis=0)
            hi = np.max(list(origins.values()), axis=0)
            rng = np.maximum(hi - lo, 1.0)
            mid = (lo + hi) / 2.0
            insts = sorted(
                insts,
                key=lambda i: sum(
                    sg
                    * float(origins.get(i.instance_id or i.part_id, mid)[a] - mid[a])
                    / float(rng[a])
                    for a, sg in axes
                ),
                reverse=True,
            )
    used_types: dict[str, set[str]] = {}
    for j in sess.state.assembly.joints:
        fi = str(j.get("fixed_instance") or "")
        if fi:
            used_types.setdefault(fi, set()).add(str(j.get("moving_part") or ""))

    def _free(inst: Any) -> bool:
        part = sess.state.part_by_id(inst.part_id)
        if not (part and part.ports):
            return True
        return bool(_free_port_names(sess, inst))

    candidates = [i for i in insts if _free(i)]
    for inst in candidates:
        iid = inst.instance_id or inst.part_id
        if moving_pid and moving_pid not in used_types.get(iid, set()):
            return iid
    return (candidates or insts)[-1].instance_id or (candidates or insts)[-1].part_id


def _score_host_ports(
    host: Any, axes: list[tuple[int, float]], feed_perp: int | None
) -> list[tuple[float, Any]]:
    """(score, port) desc — side-word position match; when the chain
    feeds a bridge, ports parallel to the incoming leg are geometrically
    impossible and lose hard."""
    center = [(host.bbox_min[i] + host.bbox_max[i]) / 2 for i in range(3)]
    front_bias = 0.0 if any(a == 1 for a, _ in axes) else 0.3
    scored: list[tuple[float, Any]] = []
    for fp in host.ports:
        if fp.kind != "cylinder":
            continue
        rel = [fp.pos[i] - center[i] for i in range(3)]
        s = sum(sg * rel[a] for a, sg in axes) + front_bias * rel[1]
        if feed_perp is not None:
            s += (
                -400.0 if abs(fp.axis[feed_perp]) > 0.8 else 150.0 * (1.0 - abs(fp.axis[feed_perp]))
            )
        scored.append((s, fp))
    scored.sort(key=lambda sf: -sf[0])
    return scored


def _pick_host_port(host: Any, axes: list[tuple[int, float]], feed_perp: int | None) -> Any | None:
    """Best host port for a task: side-word position match; when the
    chain feeds a bridge, ports parallel to the incoming leg are
    geometrically impossible and lose hard."""
    scored = _score_host_ports(host, axes, feed_perp)
    return scored[0][1] if scored else None


def _chain_height(
    sess: GuideToolSession, tasks: list[dict[str, Any]], prem_idx: int, host_pid: str
) -> float:
    """Height of the ONE chain growing from the premount: follow the task
    graph tip→tip (sibling sides share part ids and stay out); stop at a
    bridge task (it closes the loop, adds no height) or when a task
    re-targets the host."""
    tip = _tpart(sess, tasks[prem_idx])
    chain_pids = [tip] if tip else []
    for t in tasks[prem_idx + 1 :]:
        if t.get("premount"):
            continue
        tp = _ttgt(sess, t)
        if tp == host_pid:
            break  # chain reached back to the host
        if tp != tip:
            continue
        if str(t.get("target2") or "").strip():
            break  # bridge task — the chain terminates here
        pp = _tpart(sess, t)
        if pp:
            chain_pids.append(pp)
            tip = pp
    # physical reach, not bbox sums: the premount root contributes its
    # free port height (fittings carry it mid-body); every later part adds
    # the distance between its chain-in and chain-out ports minus one
    # engagement (a plug seats ~15mm inside the socket, not on its lip)
    h = 0.0
    for i, cpid in enumerate(chain_pids):
        p = sess.state.part_by_id(cpid)
        if p is None:
            continue
        span = float(p.bbox_max[2] - p.bbox_min[2])
        if i == 0:
            h += span / 2.0
            continue
        cyl = [pp for pp in p.ports if pp.kind == "cylinder"]
        if len(cyl) >= 2:
            best = max(
                float(
                    np.linalg.norm(np.asarray(a.pos, dtype=float) - np.asarray(b.pos, dtype=float))
                )
                for x, a in enumerate(cyl)
                for b in cyl[x + 1 :]
            )
            h += max(best - 15.0, span * 0.5)
        else:
            h += span
    return h


_ROT_CUBE: list[np.ndarray] | None = None


def _cube_rotations() -> list[np.ndarray]:
    """The 24 orientation-preserving axis permutations. Identity first so
    argmax keeps the asset frame whenever orientations tie."""
    global _ROT_CUBE
    if _ROT_CUBE is None:
        rots = [np.eye(3)]
        for perm in itertools.permutations(range(3)):
            p = np.zeros((3, 3))
            for i, j in enumerate(perm):
                p[i, j] = 1.0
            for signs in itertools.product((1.0, -1.0), repeat=3):
                r = np.diag(signs) @ p
                if round(float(np.linalg.det(r))) == 1 and not np.allclose(r, np.eye(3)):
                    rots.append(r)
        _ROT_CUBE = rots
    return _ROT_CUBE


def _rotated_bbox(mn: Any, mx: Any, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.eye(4)
    t[0:3, 0:3] = np.asarray(rot, dtype=float).reshape(3, 3)
    return solver.world_bbox(mn, mx, t)


def _world_part_view(inst: Any, part: Any) -> SimpleNamespace:
    """Ports/bbox of a placed instance in WORLD frame — for picking a host
    port by the task's world-space direction words regardless of the
    instance's local frame."""
    tr = inst.transform
    ports = [
        p.model_copy(
            update={
                "pos": _world_pos(tr, p.pos),
                "axis": _world_dir(tr, p.axis),
            }
        )
        for p in part.ports
    ]
    mn, mx = solver.world_bbox(
        part.bbox_min, part.bbox_max, np.asarray(tr, dtype=float).reshape(4, 4)
    )
    return SimpleNamespace(ports=ports, bbox_min=mn, bbox_max=mx)


def _rotated_part_view(part: Any, rot: np.ndarray) -> SimpleNamespace:
    """Part-like view (ports/bbox only) under a rotation — lets
    _pick_host_port & lift math run on the candidate orientation."""
    ports = [
        p.model_copy(
            update={
                "pos": [float(x) for x in rot @ np.asarray(p.pos, dtype=float)],
                "axis": [float(x) for x in rot @ np.asarray(p.axis, dtype=float)],
            }
        )
        for p in part.ports
    ]
    mn, mx = _rotated_bbox(part.bbox_min, part.bbox_max, rot)
    return SimpleNamespace(ports=ports, bbox_min=mn, bbox_max=mx)


def _anchor_orientation(
    sess: GuideToolSession, part: Any, tasks: list[dict[str, Any]]
) -> np.ndarray:
    """Best-scoring host rotation — see ``_anchor_orientations``."""
    scored = _anchor_orientations(sess, part, tasks)
    return scored[0][1] if scored else np.eye(3)


def _anchor_orientations(
    sess: GuideToolSession, part: Any, tasks: list[dict[str, Any]]
) -> list[tuple[float, np.ndarray]]:
    """Every cube rotation scored by how usable the host's ports are for
    the manual's attach tasks — solver pair legality + lateral reach +
    side words. The asset frame is arbitrary — a host port pointing
    straight up/down forces an impossible over-the-top or under-floor
    mate; a host's connection hardware faces the assembly's working side
    (+Y front by frame contract). Returns (score, rot) sorted desc — the
    caller trial-places the top candidates because scores can tie within
    noise and only the measured result is authoritative."""
    host_ports = [p for p in part.ports if p.kind == "cylinder"]
    if not host_ports:
        return [(0.0, np.eye(3))]
    attach: list[tuple[dict[str, Any], Any]] = []
    for t in tasks:
        if t.get("anchor") or t.get("premount"):
            continue
        if _ttgt(sess, t) != part.id:
            continue
        mpid = _tpart(sess, t)
        moving = sess.state.part_by_id(mpid) if mpid else None
        if moving is not None and moving.id != part.id:
            attach.append((t, moving))
        if len(attach) >= 4:
            break
    if not attach:
        return [(0.0, np.eye(3))]
    low_bias = _below_chain(sess, tasks)
    scored: list[tuple[float, np.ndarray]] = []
    for rot in _cube_rotations():
        ports_r = [
            (
                rot @ np.asarray(p.pos, dtype=float),
                rot @ np.asarray(p.axis, dtype=float),
                p,
            )
            for p in host_ports
        ]
        mn_r, mx_r = _rotated_bbox(part.bbox_min, part.bbox_max, rot)
        center = (mn_r + mx_r) / 2.0
        span = float((mx_r - mn_r).max()) or 1.0
        span_z = float(mx_r[2] - mn_r[2]) or 1.0
        exposure = _port_exposures(ports_r, mn_r, mx_r)
        # an opening aimed at the floor is unreachable — no mate can
        # approach through the ground plane the host rests on
        s = -1.0 * sum(1 for _, ax_w, _ in ports_r if float(ax_w[2]) < -0.8)
        win: dict[int, np.ndarray] = {}
        for ti, (t, moving) in enumerate(attach):
            task_best, task_pos = _task_best_port(
                sess, t, moving, ports_r, exposure, span, center, mn_r, span_z, low_bias
            )
            if task_best > -1e18:
                s += task_best
                if task_pos is not None:
                    win[ti] = task_pos
        # sibling consistency: two tasks on the SAME part differing only
        # in side words ("linker"/"rechter Anschluss") must land on ports
        # separated along the DIFFERING side axis — a rotation that stacks
        # a left/right pair vertically is physically wrong even when every
        # per-task score looked fine (casing lying on its side)
        s += _sibling_sep_score(sess, attach, win)
        if np.allclose(rot, np.eye(3)):
            s += 0.01  # keep the asset frame when no orientation wins outright
        scored.append((s, rot))
    scored.sort(key=lambda sr: -sr[0])
    return scored


def _task_best_port(
    sess: GuideToolSession,
    t: dict[str, Any],
    moving: Any,
    ports_r: list[tuple[np.ndarray, np.ndarray, Any]],
    exposure: list[float],
    span: float,
    center: np.ndarray,
    mn_r: np.ndarray,
    span_z: float,
    low_bias: bool,
) -> tuple[float, np.ndarray | None]:
    """Best-scoring host port for one attach task under this rotation."""
    st = sess.state.step_by_number(t["step"])
    hint = f"{t.get('target') or ''} {t.get('text') or ''} {st.title if st else ''}"
    task_best = -1e18
    task_pos: np.ndarray | None = None
    for (pos_w, ax_w, fp), exp in zip(ports_r, exposure, strict=True):
        if exp > PORT_EXPOSURE_MAX_MM:
            continue  # recessed past any fitting's reach — an
            # interior junction, not a mount interface
        cand = _interface_score(
            moving,
            fp,
            pos_w,
            ax_w,
            exp,
            _dir_axes(hint),
            span,
            center,
            pos_w[2],
            mn_r[2],
            span_z,
            low_bias,
        )
        if cand > task_best:
            task_best, task_pos = cand, pos_w
    return task_best, task_pos


def _port_exposures(
    ports_r: list[tuple[np.ndarray, np.ndarray, Any]],
    mn_r: np.ndarray,
    mx_r: np.ndarray,
) -> list[float]:
    """Recession depth of each port below the rotated silhouette along its
    own axis — a mouth 100mm inside the body can't be reached without
    tunneling through the part's other openings."""
    corners_r = np.array(
        [
            [x, y, z]
            for x in (mn_r[0], mx_r[0])
            for y in (mn_r[1], mx_r[1])
            for z in (mn_r[2], mx_r[2])
        ]
    )
    return [
        max(
            float(
                (corners_r @ solver._unit(ax_w)).max() - float(np.dot(pos_w, solver._unit(ax_w)))
            ),
            0.0,
        )
        for pos_w, ax_w, _ in ports_r
    ]


def _sibling_sep_score(
    sess: GuideToolSession,
    attach: list[tuple[dict[str, Any], Any]],
    win: dict[int, np.ndarray],
) -> float:
    """Reward rotations where same-part sibling tasks separate along the
    axis their side words differ in — 'linker/rechter' siblings on X, not
    stacked on Z."""
    bonus = 0.0
    for i in range(len(attach)):
        for j in range(i + 1, len(attach)):
            ta, tb = attach[i][0], attach[j][0]
            pa = _tpart(sess, ta)
            if pa is None or pa != _tpart(sess, tb):
                continue
            sa = _task_side_signature(ta)
            sb = _task_side_signature(tb)
            diff = sa ^ sb
            if not diff or i not in win or j not in win:
                continue
            sep = np.asarray(win[i] - win[j], dtype=float)
            n = float(np.linalg.norm(sep))
            if n < 1e-6:
                continue
            su = sep / n
            for w in diff:
                axes = {
                    "l": (0, -1.0),
                    "r": (0, 1.0),
                    "f": (1, 1.0),
                    "b": (1, -1.0),
                    "u": (2, 1.0),
                    "d": (2, -1.0),
                }.get(w)
                if axes is None:
                    continue
                a, _sg = axes
                # dominant separation along the hinted axis = good;
                # vertical stacking of a horizontal pair = bad
                proj = abs(float(su[a]))
                vert = abs(float(su[2])) if a != 2 else 0.0
                bonus += 0.8 * proj - 0.8 * vert
    return bonus


def _interface_score(
    moving: Any,
    fp: Any,
    pos_w: np.ndarray,
    ax_w: np.ndarray,
    exposure: float,
    axes: list[tuple[int, float]],
    span: float,
    center: np.ndarray,
    pos_z: float,
    mn_z: float,
    span_z: float,
    low_bias: bool,
) -> float:
    """How usable one host port is for an attach task: solver pair fit,
    minus recession, plus lateral reach (front > side > back >> vertical),
    plus the task's side words, plus the low-on-body prior when the chain
    grows from below."""
    fit = max(
        (
            solver._score_pair(mp, fp, include_mismatch=False)
            for mp in moving.ports
            if mp.kind == "cylinder"
        ),
        default=-1.0,
    )
    if fit <= 0.0:
        return -1e18
    fit -= min(exposure / 25.0, 0.55)
    az = abs(float(ax_w[2]))
    reach = 1.0 + 0.5 * float(ax_w[1]) if az < 0.35 else (-1.0 if az > 0.8 else 0.0)
    pos_hint = 0.15 * sum(sg * float(pos_w[a] - center[a]) for a, sg in axes) / span
    low = 0.5 * (1.0 - float(pos_z - mn_z) / span_z) if low_bias else 0.0
    return fit + reach + pos_hint + low


def _below_chain(sess: GuideToolSession, tasks: list[dict[str, Any]]) -> bool:
    """True when the manual mounts hardware BELOW the host (a premount
    chain growing from the floor) — then the host's interfaces belong to
    its lower body region."""
    for t in tasks:
        if not t.get("premount"):
            continue
        st = sess.state.step_by_number(t["step"])
        hint = f"{t.get('target') or ''} {t.get('text') or ''} {st.title if st else ''}"
        if any(sg < 0 for ax, sg in _dir_axes(hint) if ax == 2):
            return True
    return False


def _anchor_lift(
    sess: GuideToolSession, tasks: list[dict[str, Any]], rot: np.ndarray | None = None
) -> float:
    """When the manual mounts hardware BELOW the host (e.g. fittings
    pre-mounted on a device the casing covers), the anchor can't sit on
    the floor — the chain from the floor-level premounts (fitting → elbow
    → pipe) must reach the host's ports. Lift = estimated chain height
    above the premount - the host port's unlifted height."""
    prem_idx = next((i for i, t in enumerate(tasks) if t.get("premount")), None)
    if prem_idx is None:
        return 0.0
    prem = tasks[prem_idx]
    st0 = sess.state.step_by_number(prem["step"])
    hint0 = f"{prem.get('target') or ''} {prem.get('text') or ''} {st0.title if st0 else ''}"
    if not any(sg < 0 for ax, sg in _dir_axes(hint0) if ax == 2):
        return 0.0  # premounts beside/above the host — host stays grounded
    host_pid = _ttgt(sess, prem)
    host = sess.state.part_by_id(host_pid) if host_pid else None
    if host is None:
        return 0.0
    host_view = _rotated_part_view(host, rot) if rot is not None else host
    chain_h = _chain_height(sess, tasks, prem_idx, host_pid)
    if chain_h <= 0:
        return 0.0
    # host port the first host-bound task will actually mate to — the
    # fit/reach interface the anchor orientation was chosen for (side
    # words alone can pick a positionally-matching port the joint can
    # never use)
    port_local_z = 0.0
    low_bias = _below_chain(sess, tasks)
    mn_v = np.asarray(host_view.bbox_min, dtype=float)
    mx_v = np.asarray(host_view.bbox_max, dtype=float)
    center_v = (mn_v + mx_v) / 2.0
    span_v = float((mx_v - mn_v).max()) or 1.0
    span_z = float(mx_v[2] - mn_v[2]) or 1.0
    corners_v = np.array(
        [
            [x, y, z]
            for x in (mn_v[0], mx_v[0])
            for y in (mn_v[1], mx_v[1])
            for z in (mn_v[2], mx_v[2])
        ]
    )
    for t in tasks:
        if _ttgt(sess, t) != host_pid:
            continue
        tpid = _tpart(sess, t)
        moving = sess.state.part_by_id(tpid) if tpid else None
        if moving is None:
            continue
        st = sess.state.step_by_number(t["step"])
        hint = f"{t.get('target') or ''} {t.get('text') or ''} {st.title if st else ''}"
        axes = _dir_axes(hint)
        best_s, best_p = -1e18, None
        for fp in host_view.ports:
            if fp.kind != "cylinder":
                continue
            ax_w = np.asarray(fp.axis, dtype=float)
            pos_w = np.asarray(fp.pos, dtype=float)
            exp = max(
                float(
                    (corners_v @ solver._unit(ax_w)).max()
                    - float(np.dot(pos_w, solver._unit(ax_w)))
                ),
                0.0,
            )
            if exp > PORT_EXPOSURE_MAX_MM:
                continue
            sc = _interface_score(
                moving,
                fp,
                pos_w,
                ax_w,
                exp,
                axes,
                span_v,
                center_v,
                float(pos_w[2]),
                float(mn_v[2]),
                span_z,
                low_bias,
            )
            if sc > best_s:
                best_s, best_p = sc, fp
        if best_p is not None:
            port_local_z = float(best_p.pos[2])
        break
    unlifted_port_z = port_local_z - float(host_view.bbox_min[2])
    return max(0.0, chain_h - unlifted_port_z)


def _host_subgraph(sess: GuideToolSession, anchor_iid: str) -> set[str]:
    """Instances in the anchor's attachment tree — child links follow
    PRIMARY (non-bridge) joints only. A bridge part's primary mate roots
    it in the other chain (the floor run), so it stays out — exactly the
    boundary a lift correction must not cross."""
    children: dict[str, list[str]] = {}
    for j in sess.state.assembly.joints:
        if j.get("bridge"):
            continue
        children.setdefault(str(j.get("fixed_instance") or ""), []).append(
            str(j.get("moving_instance") or "")
        )
    out: set[str] = set()
    frontier = [anchor_iid]
    while frontier:
        iid = frontier.pop()
        if iid in out:
            continue
        out.add(iid)
        frontier.extend(children.get(iid, []))
    return out


def _bridge_joint_resid(
    sess: GuideToolSession,
    j: dict[str, Any],
    parts: dict[str, Any],
    inst: dict[str, Any],
) -> np.ndarray | None:
    """World residual vector (moving socket minus engaged fixed point)
    of one recorded bridge joint; None when it can't be measured."""
    mv = inst.get(str(j.get("moving_instance") or ""))
    fx = inst.get(str(j.get("fixed_instance") or ""))
    if mv is None or fx is None:
        return None
    mp = next((p for p in parts[mv.part_id].ports if p.name == j.get("moving_port")), None)
    tp = next((p for p in parts[fx.part_id].ports if p.name == j.get("fixed_port")), None)
    if mp is None or tp is None:
        return None
    t_m = np.asarray(mv.transform, dtype=float).reshape(4, 4)
    t_f = np.asarray(fx.transform, dtype=float).reshape(4, 4)
    mpw = t_m[0:3, 0:3] @ solver._v(mp.pos) + t_m[0:3, 3]
    fpw = (
        t_f[0:3, 0:3]
        @ (
            solver._v(tp.pos)
            - solver._v(tp.axis)
            * solver._engage_mm(mp, tp, moving_part=parts[mv.part_id], fixed_part=parts[fx.part_id])
        )
        + t_f[0:3, 3]
    )
    return mpw - fpw


def _bridge_closure_shift(
    sess: GuideToolSession, host_set: set[str], tasks: list[dict[str, Any]] | None = None
) -> np.ndarray | None:
    """Offset the anchor subtree needs so the bridge mates close.

    The anchor pose is an estimate — ``_chain_height`` cannot know the
    bridge part's socket-to-socket rise and the host's X/Y came from
    centering — so once placement is done the measured residual is
    authoritative: for every bridge mate exactly one side belongs to the
    anchor subtree, and moving that side by the residual closes the gap
    while every subtree-internal joint stays exact. Bound-REJECTED
    candidates contribute their stored residual vector too — the bound
    gates the joint record, not the measurement.

    Consensus is per-axis: an offset is a systematic placement error only
    where every bridge agrees on it — opposing residuals (mirrored
    parts) cancel that axis instead of producing a guess."""
    parts = {p.id: p for p in sess.state.parts}
    inst = {i.instance_id: i for i in sess.state.assembly.instances}
    shifts: list[np.ndarray] = []
    for j in sess.state.assembly.joints:
        if not j.get("bridge"):
            continue
        resid = _bridge_joint_resid(sess, j, parts, inst)
        if resid is None:
            continue
        in_m = str(j.get("moving_instance") or "") in host_set
        in_f = str(j.get("fixed_instance") or "") in host_set
        if in_f and not in_m:
            shifts.append(resid)
        elif in_m and not in_f:
            shifts.append(-resid)
    for t in tasks or []:
        miss = t.get("bridge_miss")
        if not miss:
            continue
        resid = np.asarray(miss["resid"], dtype=float)
        res_n = float(np.linalg.norm(resid))
        if res_n < 1e-6 or res_n > MISS_RESIDUAL_MAX_MM:
            continue  # absurdly large miss is a pairing error, not a pose error
        i1h = miss.get("i1") in host_set
        i2h = miss.get("i2") in host_set
        if i2h and not i1h:
            shifts.append(resid)
        elif i1h and not i2h:
            shifts.append(-resid)
    if not shifts:
        return None
    out = np.zeros(3)
    any_axis = False
    for ax in range(3):
        vals = [float(s[ax]) for s in shifts]
        if max(vals) - min(vals) > SHIFT_SPREAD_MM:
            continue
        mean = float(np.mean(vals))
        if abs(mean) >= SHIFT_MEAN_MIN_MM:
            out[ax] = mean
            any_axis = True
    return out if any_axis else None


def _lift_correct_for_bridges(
    sess: GuideToolSession,
    anchor_pid: str | None,
    lift: float,
    report: dict[str, Any],
    tasks: list[dict[str, Any]] | None = None,
) -> None:
    """Refine the estimated anchor lift with the measured bridge residual.

    The floor chain (premounts → risers → bridge primaries) is grounded —
    it can't move — so the correction shifts only the anchor subtree
    (host + everything jointed onto it) along the lift axis. Gated on an
    existing lift: it refines an estimate, it never invents one."""
    if not anchor_pid:
        return
    for inst in sess.state.assembly.instances:
        if inst.part_id != anchor_pid:
            continue
        host_set = _host_subgraph(sess, inst.instance_id)
        shift = _bridge_closure_shift(sess, host_set, tasks)
        if shift is None:
            continue
        if lift <= 0.0:
            shift = shift.copy()
            shift[2] = 0.0  # no estimated lift — the host may not float
        shift[2] = float(max(-lift, min(LIFT_SHIFT_CLAMP_MM, shift[2])))
        shift[0] = float(max(-LIFT_SHIFT_CLAMP_MM, min(LIFT_SHIFT_CLAMP_MM, shift[0])))
        shift[1] = float(max(-LIFT_SHIFT_CLAMP_MM, min(LIFT_SHIFT_CLAMP_MM, shift[1])))
        if float(np.linalg.norm(shift)) < 0.5:
            continue
        for i in sess.state.assembly.instances:
            if i.instance_id in host_set and i.transform:
                t = np.asarray(i.transform, dtype=float).reshape(4, 4)
                t[0:3, 3] += shift
                i.transform = [[float(v) for v in row] for row in t.tolist()]
        report["lift_correction_mm"] = [round(float(v), 2) for v in shift]
        log.info(
            "guide.preassembly.lift_correction",
            shift_mm=[round(float(v), 2) for v in shift],
            anchor=inst.instance_id,
        )
        return


async def _retry_bridges(
    sess: GuideToolSession, tasks: list[dict[str, Any]], report: dict[str, Any]
) -> None:
    """Re-solve bridge mates after the lift correction moved the host
    subtree. Tasks whose best candidate failed the residual bound keep
    their measured miss in ``bridge_miss``; once the host side sits at
    the corrected height the same candidate closes inside the bound.

    The fallback attach already placed the part on its primary mate —
    the retry swaps the instance transform surgically (the bridge solve
    keeps the primary mate exact) and rewrites that step's joints from
    the solved pair set. Only leaf instances are touched — a part other
    joints hang on stays as placed."""
    for task in tasks:
        miss = task.pop("bridge_miss", None)
        if not miss:
            continue
        pid = _tpart(sess, task)
        moving = sess.state.part_by_id(pid) if pid else None
        if moving is None:
            continue
        placed = [
            i
            for i in sess.state.assembly.instances
            if i.part_id == pid
            and i.placed_in_step == task["step"]
            and i.substep_idx == task["substep_idx"]
        ]
        if not placed:
            continue
        inst = placed[-1]
        # leaf only — re-transforming a part children hang on orphans them
        if any(
            str(j.get("fixed_instance") or "") == inst.instance_id
            for j in sess.state.assembly.joints
        ):
            continue
        # free the ports this instance already occupies — its primary-mate
        # joint would otherwise mask the very candidate being re-solved
        old_joints = [
            j
            for j in sess.state.assembly.joints
            if str(j.get("moving_instance") or "") == inst.instance_id
            and j.get("step") == task["step"]
        ]
        sess.state.assembly.joints[:] = [
            j
            for j in sess.state.assembly.joints
            if not (
                str(j.get("moving_instance") or "") == inst.instance_id
                and j.get("step") == task["step"]
            )
        ]
        best = _bridge_search(sess, task, pid)
        if best is None or best[1] > _bridge_bound(sess, task, pid, best) or abs(best[7]) < 0.8:
            sess.state.assembly.joints.extend(old_joints)  # keep the honest miss
            reason = "no_solve" if best is None else "residual"
            _bi1 = str(best[3][0].instance_id) if best else miss.get("i1")
            _bi2 = str(best[4][0].instance_id) if best else miss.get("i2")
            _bp2 = str(best[4][1]["fixed_port"]) if best else miss.get("i2_port")
            report.setdefault("bridge_retries", []).append(
                {
                    "step": task["step"],
                    "rejected": reason,
                    "res_mm": round(best[1], 2) if best else round(float(miss.get("res", 0.0)), 2),
                    "bound_mm": round(_bridge_bound(sess, task, pid, best), 2) if best else None,
                    "i1": _bi1,
                    "i2": _bi2,
                    "i2_port": _bp2,
                }
            )
            log.info(
                "guide.preassembly.bridge_retry_failed",
                step=task["step"],
                reason=reason,
                res_mm=round(best[1], 2) if best else None,
                bound_mm=round(_bridge_bound(sess, task, pid, best), 2) if best else None,
                ndot2=round(best[7], 2) if best else None,
            )
            continue
        _key, res, m, (i1, p1), (i2, p2), _rv, flip1, ndot2 = best
        # the surgical re-transform must not buy the closure by burying the
        # bridge inside a third part — re-run the same burial/swallow gates
        # place_instance applies. BOTH legs are mates: leg-2's mouth
        # legitimately overlaps its tip's box — without mate_instances the
        # second engagement reads as burial and every honest retry dies
        bf, bh, sf, _si = _candidate_burial(
            sess,
            moving,
            {
                "transform": m,
                "fixed_instance": i1.instance_id,
                # the instance's own stale box is not a foreign body —
                # without it in mates the retry buries itself (1.0 self-overlap)
                "mate_instances": [
                    i1.instance_id,
                    i2.instance_id,
                    inst.instance_id,
                ],
            },
        )
        if bf > BURIAL_FRAC_GATE or (sf > SWALLOW_FRAC_GATE and moving.id != _host_part_id(sess)):
            sess.state.assembly.joints.extend(old_joints)
            report.setdefault("bridge_retries", []).append(
                {
                    "step": task["step"],
                    "rejected": "burial",
                    "buried_frac": round(bf, 2),
                    "buried_in": bh,
                    "swallow_frac": round(sf, 2),
                }
            )
            log.info(
                "guide.preassembly.bridge_retry_failed",
                step=task["step"],
                reason="burial",
                buried_frac=round(bf, 2),
                buried_in=bh,
                swallow_frac=round(sf, 2),
            )
            continue
        inst.transform = [[float(v) for v in row] for row in np.asarray(m).tolist()]
        sess.state.assembly.joints.extend(
            [
                {
                    "step": task["step"],
                    "moving_part": pid,
                    "fixed_part": i1.part_id,
                    "moving_instance": inst.instance_id,
                    "fixed_instance": i1.instance_id,
                    "moving_port": p1["moving_port"],
                    "fixed_port": p1["fixed_port"],
                    "axis_flipped": bool(flip1),
                    "approach_axis": _port_axis(sess, i1, p1["fixed_port"]),
                },
                {
                    "step": task["step"],
                    "moving_part": pid,
                    "fixed_part": i2.part_id,
                    "moving_instance": inst.instance_id,
                    "fixed_instance": i2.instance_id,
                    "moving_port": p2["moving_port"],
                    "fixed_port": p2["fixed_port"],
                    "axis_flipped": bool(ndot2 > 0.0),
                    "approach_axis": _port_axis(sess, i2, p2["fixed_port"]),
                    "bridge": True,
                },
            ]
        )
        sess._scene_cache = None
        report.setdefault("bridge_retries", []).append(
            {"step": task["step"], "residual_mm": round(res, 2)}
        )
        log.info(
            "guide.preassembly.bridge_retry",
            step=task["step"],
            residual_mm=round(res, 2),
        )


async def _place_tasks(
    sess: GuideToolSession,
    tasks: list[dict[str, Any]],
    lift: float,
    anchor_rot: np.ndarray | None,
    report: dict[str, Any],
) -> None:
    """The deterministic placement pass for one anchor rotation."""
    # leg reservations are per-trial intent — they must not leak across
    # rotation trials (the next attempt re-declares them from its own
    # misses) nor into the assembly mission's port accounting
    sess._reserved_ports = {}
    # the planner task list carries the chain context a later
    # request_repair needs to re-bind a torn-down premount root
    sess._planner_tasks = tasks
    for ti, task in enumerate(tasks):
        task.pop("bridge_miss", None)  # stale residual of a prior trial
        leg_of = task.get("_leg_of")
        if leg_of is not None and tasks[leg_of].get("_bridged"):
            # partner bridge closed both mates — this sub-step is covered
            report["skipped"].append({**task, "reason": "bridge leg absorbed"})
            continue
        pid = _tpart(sess, task)
        if not pid:
            report["failed"].append({**task, "reason": f"unresolved part '{task['part']}'"})
            continue
        # premount spawns are not quota-bound: the step-requirements quota
        # counts required_parts, while two premount copies at the same step
        # are two distinct side-located fixtures — never "already satisfied"
        if not task.get("premount") and _already_satisfied(sess, task["step"], pid):
            report["skipped"].append({**task, "reason": "already satisfied"})
            continue
        lookahead = _lookahead(sess, tasks, ti, pid)
        feed_perp = _feeds_bridge_axis(sess, tasks, ti, pid)
        if feed_perp is not None:
            # the chain feeds a loop: aim free ports at the OTHER leg's
            # placed instances (real positions, no direction words needed)
            fd = _feeds_bridge_dir(sess, tasks, ti, task, pid)
            if fd:
                lookahead = ([*lookahead[0], *fd], lookahead[1])
        if task.get("premount"):
            # initial-state hardware is not mated onto a kit port — give it
            # a documented reference pose beside/below the host instead of
            # a fake joint to an incompatible rim
            st0 = sess.state.step_by_number(task["step"])
            hint0 = (
                f"{task.get('target') or ''} {task.get('text') or ''} {st0.title if st0 else ''}"
            )
            placed = await _place_premount_ref(
                sess, task, pid, _dir_axes(hint0), feed_perp, tasks=tasks, ti=ti
            )
            if not placed:
                placed = await _try_attach(
                    sess, task, pid, lookahead, feed_perp, tasks=tasks, ti=ti
                )
        else:
            placed = await _try_bridge(sess, task, pid)
        if not placed:
            placed = await _try_attach(sess, task, pid, lookahead, feed_perp, tasks=tasks, ti=ti)
        if not placed and task.get("anchor"):
            placed = await _place_anchor(sess, task, pid, lift, anchor_rot)
        # a target_miss must NOT env-fall — the ref says where it belongs
        # and that place doesn't exist; free-space placement fakes a pose
        if not placed and not task.get("target_miss"):
            placed = await _try_env(sess, task, pid)
        if placed:
            report["placed"].append({**task, "part_id": pid, "instance_id": placed})
        else:
            report["failed"].append(
                {
                    **task,
                    "part_id": pid,
                    "reason": task.get("target_miss") or "no candidate",
                }
            )


def _attempt_quality(sess: GuideToolSession, report: dict[str, Any]) -> tuple[float, ...]:
    """How consistent one trial placement came out: more parts placed and
    smaller measured bridge residuals win. The scorecard orientation
    only ranks candidates — this is the measured verdict."""
    resid = 0.0
    parts = {p.id: p for p in sess.state.parts}
    inst = {i.instance_id: i for i in sess.state.assembly.instances}
    for j in sess.state.assembly.joints:
        if not j.get("bridge"):
            continue
        mv = inst.get(str(j.get("moving_instance") or ""))
        fx = inst.get(str(j.get("fixed_instance") or ""))
        if mv is None or fx is None:
            continue
        mp = next((p for p in parts[mv.part_id].ports if p.name == j.get("moving_port")), None)
        tp = next((p for p in parts[fx.part_id].ports if p.name == j.get("fixed_port")), None)
        if mp is None or tp is None:
            continue
        resid += solver.evaluate_mate(
            mp,
            np.asarray(mv.transform, dtype=float).reshape(4, 4),
            tp,
            np.asarray(fx.transform, dtype=float).reshape(4, 4),
            moving_part=parts[mv.part_id],
            fixed_part=parts[fx.part_id],
        )[0]
    # orphan penalty — an instance that placed but never reached the anchor
    # through joints is debris the assembly mission must fix. A rotation
    # that lands every part connected beats one leaving the same count
    # stranded beside the host (observed: elbow committed onto a floating
    # stub chain, flagged disconnected at audit time).
    bboxes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for iid, i in inst.items():
        part = parts.get(i.part_id)
        if part is None or i.transform is None:
            continue
        bboxes[iid] = solver.world_bbox(
            part.bbox_min, part.bbox_max, np.asarray(i.transform, dtype=float)
        )
    pairs = [
        (str(j.get("moving_instance") or ""), str(j.get("fixed_instance") or ""))
        for j in sess.state.assembly.joints
    ]
    roots = {iid for iid, i in inst.items() if i.premounted}
    orphans = solver.disconnected_instances(bboxes, pairs, sorted(bboxes), extra_roots=roots)
    # open declared mates: a bridge task that fell back to a single mate
    # holds ONE joint where the plan declared two — that is an open leg,
    # not a finished bridge, and must lose to a trial that closed both
    # (otherwise the single-mate fallback scores identical to a real
    # close and trial selection becomes a coin flip).
    legs_by_inst: dict[str, int] = {}
    for j in sess.state.assembly.joints:
        mv_id = str(j.get("moving_instance") or "")
        legs_by_inst[mv_id] = legs_by_inst.get(mv_id, 0) + 1
    open_mates = 0
    for p in report["placed"]:
        # only DECLARED mates count — anchors, premounts (ref-placed
        # initial-state hardware) and free/env placements expect no joint
        if p.get("premount") or not str(p.get("target") or "").strip():
            continue
        want = 2 if str(p.get("target2") or "").strip() else 1
        open_mates += max(0, want - legs_by_inst.get(str(p.get("instance_id") or ""), 0))
    return (
        float(len(report["placed"])),
        -float(len(report["failed"])),
        -float(len(orphans)),
        -float(open_mates),
        -round(resid, 1),
    )


async def run_preassembly(sess: GuideToolSession) -> dict[str, Any]:
    """Place what the step plan determines — returns (and persists) a report.

    Orientation is a verified choice, not a one-shot guess: the top
    scoring rotations are trial-placed and the attempt with the most
    placed parts and smallest measured bridge residual is kept. Ties in
    the port-scorecard happen (same tube's front/rear ends score within
    noise) — only the measured result is authoritative."""
    tasks = _plan(sess)
    anchor_pid = next((_tpart(sess, t) for t in tasks if t.get("anchor")), None)
    anchor_part = sess.state.part_by_id(anchor_pid) if anchor_pid else None
    rot_cands = (
        [rot for _, rot in _anchor_orientations(sess, anchor_part, tasks)[:3]]
        if anchor_part is not None
        else [None]
    )
    asm = sess.state.assembly
    snap_i = len(asm.instances)
    snap_j = len(asm.joints)
    snap_si = {k: len(v) for k, v in asm.step_instances.items()}
    best: tuple[tuple[float, ...], dict[str, Any], list, list, dict] | None = None
    trials: list[dict[str, Any]] = []
    for rot_i, rot in enumerate(rot_cands):
        report: dict[str, Any] = {"placed": [], "skipped": [], "failed": []}
        trial_misses: list[dict[str, Any]] = []
        lift = _anchor_lift(sess, tasks, rot)
        try:
            await _place_tasks(sess, tasks, lift, rot, report)
            # durable per-trial evidence: _retry_bridges pops bridge_miss
            # from the task dicts — snapshot before the retry runs
            trial_misses = [
                {"step": t["step"], **t["bridge_miss"]} for t in tasks if t.get("bridge_miss")
            ]
            _lift_correct_for_bridges(sess, anchor_pid, lift, report, tasks)
            await _retry_bridges(sess, tasks, report)
            quality = (
                *_attempt_quality(sess, report),
                # unclosed bridge misses keep their measured residual as
                # evidence — the open-mate penalty alone ties rotations
                # whose misses differ 4mm vs 19mm
                -round(
                    sum(
                        float(r.get("res_mm") or 0.0)
                        for r in report.get("bridge_retries") or []
                        if r.get("rejected")
                    ),
                    1,
                ),
            )
        except Exception:
            # a crashed trial must not poison the next rotation's attempt —
            # the rollback below still runs, then worse rotations get tried
            quality = (-1e9, -1e9, -1e9, -1e9)
            log.exception("guide.preassembly.trial_failed")
        # durable per-trial evidence: misses and retries live on ephemeral
        # task dicts that the next trial clears — snapshot them now or the
        # winning report alone can't explain WHY a rotation scored as it did
        trials.append(
            {
                "rot_idx": rot_i,
                "quality": [float(v) for v in quality],
                "placed": len(report["placed"]),
                "failed": len(report["failed"]),
                "bridge_misses": trial_misses,
                "bridge_retries": list(report.get("bridge_retries") or []),
                "lift_correction_mm": report.get("lift_correction_mm"),
            }
        )
        tail_i = list(asm.instances[snap_i:])
        tail_j = list(asm.joints[snap_j:])
        tail_si = {k: list(v[snap_si.get(k, 0) :]) for k, v in asm.step_instances.items()}
        del asm.instances[snap_i:]
        del asm.joints[snap_j:]
        for k, v in asm.step_instances.items():
            del v[snap_si.get(k, 0) :]
        sess._scene_cache = None
        if best is None or quality > best[0]:
            best = (quality, report, tail_i, tail_j, tail_si)
        if quality[1] == 0.0 and quality[2] == 0.0 and quality[3] == 0.0 and quality[4] > -2.0:
            break  # fully consistent plan — no need to try worse rotations
    assert best is not None
    _q, report, tail_i, tail_j, tail_si = best
    asm.instances.extend(tail_i)
    asm.joints.extend(tail_j)
    for k, v in tail_si.items():
        asm.step_instances.setdefault(k, []).extend(v)
    sess._reserved_ports = {}
    sess._scene_cache = None
    sess.state.assembly.planner = {
        "ran": True,
        "placed": len(report["placed"]),
        "skipped": len(report["skipped"]),
        "failed": report["failed"][:10],
        "quality": list(_q),
        "lift_correction_mm": report.get("lift_correction_mm"),
        "bridge_retries": report.get("bridge_retries") or [],
        "target_misses": [
            {"step": t["step"], "target": t.get("target"), "miss": t["target_miss"]}
            for t in tasks
            if t.get("target_miss")
        ],
        "pid_conflicts": [
            {"step": t["step"], **c} for t in tasks for c in (t.get("pid_conflicts") or [])
        ],
        "trials": trials,
        "plan_dedup": getattr(sess, "_plan_dedup", None) or [],
    }
    sess.state.save(sess.state_dir)
    log.info(
        "guide.preassembly.done",
        placed=len(report["placed"]),
        skipped=len(report["skipped"]),
        failed=len(report["failed"]),
    )
    return report


# direction words manuals use to disambiguate symmetric mounts —
# axis: X = across the device (operator left/right), Y = depth (+front),
# Z = up. Side signs follow the operator-view convention (solver.GUIDE_*):
# manual "links" = the operator's left facing the +Y front = +X world —
# the older left=-X table was part-relative (driver view) and mirrored
# every side-qualified placement.
_DIR_TOKENS: dict[str, tuple[int, float]] = {
    "links": (0, 1.0),
    "link": (0, 1.0),
    "left": (0, 1.0),
    "rechts": (0, -1.0),
    "recht": (0, -1.0),
    "right": (0, -1.0),
    "vorne": (1, 1.0),
    "vorder": (1, 1.0),
    "front": (1, 1.0),
    "hinten": (1, -1.0),
    "hinter": (1, -1.0),
    "rear": (1, -1.0),
    "back": (1, -1.0),
    "oben": (2, 1.0),
    "ober": (2, 1.0),
    "upper": (2, 1.0),
    "top": (2, 1.0),
    "unten": (2, -1.0),
    "unter": (2, -1.0),
    "lower": (2, -1.0),
    "bottom": (2, -1.0),
}

# moving-part orientation words — "vertikales Rohr" wants the part's long
# axis along Z, "horizontal" wants it ⊥Z
_VERTICAL = {"vertikal", "senkrecht", "vertical"}
_HORIZONTAL = {"horizontal", "waagerecht", "waagrecht"}


# "Öffnung nach oben" / "nach unten zeigend" describe the direction a FREE
# port must face — not where the target sits. Kept separate: mixing them
# into location axes pushed mounts to the wrong side
_OPEN_PHRASE = re.compile(r"nach\s+(oben|unten|links|rechts|vorne|hinten)\w*")


def _open_axes(text: str) -> list[tuple[int, float]]:
    """(axis, sign) hints from 'nach <dir>' opening/orientation phrases."""
    out: list[tuple[int, float]] = []
    seen: set[int] = set()
    for word in _OPEN_PHRASE.findall((text or "").lower()):
        hit = _DIR_TOKENS.get(word)
        if hit and hit[0] not in seen:
            out.append(hit)
            seen.add(hit[0])
    return out


def _dir_axes(text: str) -> list[tuple[int, float]]:
    """One (axis, sign) hint per axis found in a target/location phrase."""
    t = _OPEN_PHRASE.sub(" ", " " + (text or "").lower() + " ")
    out: list[tuple[int, float]] = []
    seen: set[int] = set()
    for tok, (ax, sg) in _DIR_TOKENS.items():
        if ax in seen:
            continue
        if tok in t:
            out.append((ax, sg))
            seen.add(ax)
    return out


def _orient_word(text: str) -> str | None:
    t = " " + (text or "").lower() + " "
    if any(w in t for w in _VERTICAL):
        return "V"
    if any(w in t for w in _HORIZONTAL):
        return "H"
    return None


def _feeds_bridge_axis(
    sess: GuideToolSession,
    tasks: list[dict[str, Any]],
    ti: int,
    pid: str,
) -> int | None:
    """Axis a later bridge's OTHER leg approaches along, when this task's
    part (or the chain built on it) is one bridge endpoint. A straight
    fitting continues its host port's axis — so that port must face
    PERPENDICULAR to the incoming leg, or a 90° bridge can never close.
    Leg direction comes from the bridge task's own words ("vertikales
    Rohr"); absent a word, chains build upward → assume Z."""
    downstream = {pid}
    for t in tasks[ti + 1 :]:
        pp = _tpart(sess, t)
        tp = _ttgt(sess, t)
        t2 = _ttgt(sess, t, "target2")
        if t2 and (tp in downstream or t2 in downstream):
            other = t.get("target") if t2 in downstream else t.get("target2")
            text = f"{other or ''} {t.get('text') or ''}".lower()
            if any(w in text for w in _HORIZONTAL):
                return None  # horizontal legs can run along X or Y — no axis
            return 2
        if pp and tp in downstream:
            downstream.add(pp)
    return None


def _chain_side_dir(
    sess: GuideToolSession,
    tasks: list[dict[str, Any]],
    task: dict[str, Any],
    feed_perp: int,
) -> np.ndarray | None:
    """Horizontal direction the floor chain feeding this bridge stands
    at — a host port feeding the bridge must FACE the chain or the elbow
    can never close. Derived from the premount task sharing this task's
    left/right signature, evaluated with the same host-port pick the
    premount placement itself uses (world frame, rotation-aware)."""
    insts = sess.state.assembly.instances
    host_inst = insts[0] if insts else None
    if host_inst is None or not host_inst.transform:
        return None
    host = sess.state.part_by_id(host_inst.part_id)
    if host is None:
        return None
    host_view = _world_part_view(host_inst, host)
    c_w = np.asarray(
        _world_pos(
            host_inst.transform,
            [(host.bbox_min[i] + host.bbox_max[i]) / 2 for i in range(3)],
        )
    )
    my_sides = _side_words(f"{task.get('target') or ''} {task.get('text') or ''}")
    for t in tasks:
        if not t.get("premount"):
            continue
        st0 = sess.state.step_by_number(t["step"])
        ph = f"{t.get('target') or ''} {t.get('text') or ''} {st0.title if st0 else ''}"
        p_lr = _side_words(ph) & {"l", "r"}
        if p_lr and not (p_lr & my_sides):
            continue
        xy_axes = [(a, s) for a, s in _dir_axes(ph) if a < 2]
        fp = _pick_host_port(host_view, xy_axes, feed_perp)
        if fp is None:
            continue
        d = np.asarray(fp.pos[:2], dtype=float) - c_w[:2]
        n = float(np.linalg.norm(d))
        if n > 1e-6:
            return d / n
    return None


def _feeds_bridge_dir(
    sess: GuideToolSession,
    tasks: list[dict[str, Any]],
    ti: int,
    task: dict[str, Any],
    pid: str,
) -> list[tuple[int, float]]:
    """(axis, sign) hints pointing from this task's anchor toward the OTHER
    bridge leg's placed instances. A chain part's free ports should face
    where the loop eventually closes — the l500 must grow UP toward the
    l70 stubs, not down into the void. Uses the partner's actual placed
    position instead of direction words, so it is robust on manuals whose
    chain steps carry no 'nach oben'-phrases at all. [] when the loop
    partner is not placed yet or the direction is degenerate."""
    downstream = {pid}
    for t in tasks[ti + 1 :]:
        pp = _tpart(sess, t)
        tp = _ttgt(sess, t)
        t2 = _ttgt(sess, t, "target2")
        if t2 and (tp in downstream or t2 in downstream):
            other = t.get("target") if t2 in downstream else t.get("target2")
            pool = _ref_instances(sess, other)
            if not pool:
                return []
            anchor_iid = (
                _pick_target_instance(sess, task["target"], moving_pid=pid)
                if task.get("target")
                else None
            )
            anchor = next(
                (
                    i
                    for i in sess.state.assembly.instances
                    if (i.instance_id or i.part_id) == anchor_iid
                ),
                None,
            ) or (sess.state.assembly.instances[-1] if sess.state.assembly.instances else None)
            if anchor is None or not anchor.transform:
                return []
            a_part = sess.state.part_by_id(anchor.part_id)
            if a_part is None:
                return []
            a_pos = np.asarray(
                _world_pos(
                    anchor.transform,
                    [(a_part.bbox_min[i] + a_part.bbox_max[i]) / 2 for i in range(3)],
                ),
                dtype=float,
            )
            p_locs = []
            for inst in pool:
                if not inst.transform:
                    continue
                pt = sess.state.part_by_id(inst.part_id)
                if pt is None:
                    continue
                p_locs.append(
                    np.asarray(
                        _world_pos(
                            inst.transform,
                            [(pt.bbox_min[i] + pt.bbox_max[i]) / 2 for i in range(3)],
                        ),
                        dtype=float,
                    )
                )
            if not p_locs:
                return []
            d = np.mean(p_locs, axis=0) - a_pos
            n = float(np.linalg.norm(d))
            if n < 1.0:
                return []
            d = d / n
            return [(i, float(np.sign(d[i]))) for i in range(3) if abs(d[i]) > 0.3]
        if pp and tp in downstream:
            downstream.add(pp)
    return []


def _feeds_bridge_reach(
    sess: GuideToolSession,
    tasks: list[dict[str, Any]],
    ti: int,
    task: dict[str, Any],
    pid: str,
    feed_perp: int | None,
) -> tuple[list[tuple[list[float], list[float]]], float]:
    """World tips a bridge-feeding chain's free mouth should stand NEAR:
    for every placed instance of the bridge's OTHER leg, the free-port
    (position, outward axis) pairs the bridge will plug into. A 90°-style
    bridge closes only when the rising column stands about one arm-span
    BEYOND the tip along its axis — the elbow's body sits past the mated
    end so its second mouth can face back at the leg; a column on the
    tip's near side is inside-out and can never close. Returns
    ((pos, axis) tips, arm span). [] when the loop partner is not placed."""
    if feed_perp is None:
        return [], 0.0
    downstream = {pid}
    for t in tasks[ti + 1 :]:
        pp = _tpart(sess, t)
        tp = _ttgt(sess, t)
        t2 = _ttgt(sess, t, "target2")
        if t2 and (tp in downstream or t2 in downstream):
            other = t.get("target") if t2 in downstream else t.get("target2")
            pool = _ref_instances(sess, other)
            if not pool:
                return [], 0.0
            bpid = _tpart(sess, t)
            bpart = sess.state.part_by_id(bpid) if bpid else None
            arm = max(_horiz_port_span(bpart), 20.0) if bpart else 40.0
            tips: list[tuple[list[float], list[float]]] = []
            for inst in pool:
                if not inst.transform:
                    continue
                pt = sess.state.part_by_id(inst.part_id)
                if pt is None:
                    continue
                used = _used_port_names(sess, inst)
                for port in pt.ports or []:
                    if port.kind == "cylinder" and port.name not in used:
                        tips.append(
                            (
                                _world_pos(inst.transform, port.pos),
                                _world_dir(inst.transform, port.axis),
                            )
                        )
            return tips, arm
        if pp and tp in downstream:
            downstream.add(pp)
    return [], 0.0


def _reach_score(
    moving: Any,
    mated_port: str,
    transform: list[list[float]],
    tips: list[tuple[list[float], list[float]]],
    arm: float,
    feed_perp: int,
) -> float:
    """Bonus when a free mouth's axis reaches the closing spot of a bridge
    tip at the tip's level. The chain grows ALONG the mouth's axis — the
    column's far end is where the mouth's ray crosses the tip's
    feed-coordinate, so a tilted socket that merely stands nearer at its
    own height no longer fakes a reachable column: its far end lands
    hundreds of mm off.

    The closing spot is ONE-SIDED: the bridge body must sit BEYOND the
    mated end along the tip's outward axis (target = tip + axis·arm,
    measured in the plane perpendicular to the leg). A column standing
    between the tip and its own pipe is the inside-out solution — same
    ring distance, unreachable mouth direction — and must score 0. Ports
    whose axis doesn't point toward the tip's level score 0 too (a mouth
    opening sideways can't raise a column to the tip)."""
    if not tips or not transform or arm <= 0.0:
        return 0.0
    pl = [i for i in range(3) if i != feed_perp]
    tol = max(arm * 0.6, 15.0)
    best = 0.0
    for p in moving.ports or []:
        if p.kind != "cylinder" or p.name == mated_port:
            continue
        wp = np.asarray(_world_pos(transform, p.pos), dtype=float)
        wa = np.asarray(_world_dir(transform, p.axis), dtype=float)
        a = float(wa[feed_perp])
        if abs(a) < 0.15:
            continue
        for tip_pos, tip_axis in tips:
            t = (float(tip_pos[feed_perp]) - float(wp[feed_perp])) / a
            if t <= 0.0:
                continue
            d = float(
                math.hypot(
                    wp[pl[0]]
                    + wa[pl[0]] * t
                    - (float(tip_pos[pl[0]]) + float(tip_axis[pl[0]]) * arm),
                    wp[pl[1]]
                    + wa[pl[1]] * t
                    - (float(tip_pos[pl[1]]) + float(tip_axis[pl[1]]) * arm),
                )
            )
            best = max(best, float(np.exp(-((d / tol) ** 2))))
    return 2.0 * best


def _mounted_on_host(sess: GuideToolSession, fixed_inst: Any) -> bool:
    """Is the fixed instance the assembly's base/host — the anchor every
    fitting mounts onto? Hardware on a host presents its free port
    outward; chain mates (pipe→elbow) must not get the radial prior."""
    insts = sess.state.assembly.instances
    return bool(insts and fixed_inst is insts[0])


def _outward_free_score(
    moving: Any,
    mated_port: str,
    transform: list[list[float]],
    fixed_port_world: list[float],
    host_center: list[float],
) -> float:
    """Hardware mounted on a host presents its open port pointing AWAY
    from the host body — radial outward — so downstream parts can mate
    to it (a rear-facing socket lets a 90° elbow's free opening point
    up)."""
    d = [fixed_port_world[i] - host_center[i] for i in range(3)]
    n = float(np.sqrt(sum(x * x for x in d))) or 1.0
    d = [x / n for x in d]
    best = 0.0
    for p in moving.ports:
        if p.name == mated_port:
            continue
        w = _world_dir(transform, p.axis)
        best = max(best, sum(w[i] * d[i] for i in range(3)))
    return best


def _world_pos(transform: list[list[float]], pos: list[float]) -> list[float]:
    return [sum(transform[r][c] * pos[c] for c in range(3)) + transform[r][3] for r in range(3)]


def _world_dir(transform: list[list[float]], vec: list[float]) -> list[float]:
    return [sum(transform[r][c] * vec[c] for c in range(3)) for r in range(3)]


def _lookahead(
    sess: GuideToolSession,
    tasks: list[dict[str, Any]],
    ti: int,
    pid: str,
) -> tuple[list[tuple[int, float]], str | None]:
    """Direction/orient requirements of the NEXT task mating onto this
    part — the elbow being placed now must leave a free port facing where
    the 'vertikales Rohr' will need it. Applies only when the next task's
    target resolves to this part or to nothing (chain fallback); a target
    resolving elsewhere constrains that part, not this one."""
    for nxt in tasks[ti + 1 :]:
        if nxt.get("premount") or nxt.get("anchor"):
            continue  # reference placements mate nothing onto this part —
            # their host target must not cut the chain's hint walk
        npid = _tpart(sess, nxt)
        if not npid or npid == pid:
            continue
        tpid = _ttgt(sess, nxt)
        if tpid is not None and tpid != pid:
            return [], None
        text = f"{nxt.get('target') or ''} {nxt.get('text') or ''}"
        # only explicit opening phrases carry approach direction — bare
        # direction words in the next task's target ("unterer Bogen") are
        # positional qualifiers and would tilt this part's free port
        return _open_axes(text), _orient_word(text)
    return [], None


def _orient_score(
    moving: Any,
    mated_port: str,
    transform: list[list[float]],
    axes: list[tuple[int, float]],
    orient: str | None,
    next_axes: tuple[list[tuple[int, float]], str | None] = ([], None),
) -> float:
    """How well the candidate leaves the part ready for the NEXT mate:
    remaining ports should face the hinted direction (an elbow mounted
    'unten' keeps its free socket pointing down for the vertical pipe),
    and 'vertikal'/'horizontal' pin the part's dominant bbox axis."""
    score = 0.0
    n_axes, n_orient = next_axes if next_axes else ([], None)
    free = [p for p in moving.ports if p.name != mated_port]
    if axes:
        best = 0.0
        for p in free:
            w = _world_dir(transform, p.axis)
            best = max(best, max(sg * w[ax] for ax, sg in axes))
        score += best
    if n_axes or n_orient:
        # lookahead: a free port must aim where the NEXT part approaches —
        # ports mate anti-parallel, so the incoming part extends along the
        # free port's own axis direction
        best = 0.0
        for p in free:
            w = _world_dir(transform, p.axis)
            v = max(sg * w[ax] for ax, sg in n_axes) if n_axes else 0.0
            if n_orient == "V":
                v = max(v, w[2])
            elif n_orient == "H":
                v = max(v, 1.0 - abs(w[2]))
            best = max(best, v)
        score += 0.8 * best
    if orient:
        dims = [moving.bbox_max[i] - moving.bbox_min[i] for i in range(3)]
        dom = dims.index(max(dims))
        w = _world_dir(transform, [1.0 if i == dom else 0.0 for i in range(3)])
        z = abs(w[2])
        score += z if orient == "V" else -z
    else:
        # no orientation word: assemblies overwhelmingly grow upward — a
        # weak vertical bias keeps long parts from sprawling sideways off
        # a compact cluster, but explicit text always wins over it
        dims = [moving.bbox_max[i] - moving.bbox_min[i] for i in range(3)]
        dom = dims.index(max(dims))
        w = _world_dir(transform, [1.0 if i == dom else 0.0 for i in range(3)])
        score += 0.4 * abs(w[2])
    return score


def _bbox_corners_world(
    bbox_min: list[float], bbox_max: list[float], transform: list[list[float]]
) -> list[list[float]]:
    return solver.world_corners(bbox_min, bbox_max, np.asarray(transform, dtype=float)).tolist()


def _cluster_bbox_growth(
    sess: GuideToolSession, moving: Any, transform: list[list[float]]
) -> float:
    """How much the candidate inflates the placed set's world bbox — a
    compactness prior: attaching a long part sideways into empty space is
    a worse read of any manual than keeping the build dense."""
    if not transform:
        return 0.0
    corners = _bbox_corners_world(moving.bbox_min, moving.bbox_max, transform)
    lo = [min(c[i] for c in corners) for i in range(3)]
    hi = [max(c[i] for c in corners) for i in range(3)]
    for inst in sess.state.assembly.instances:
        fp = sess.state.part_by_id(inst.part_id)
        if fp is None or not inst.transform:
            continue
        for c in _bbox_corners_world(fp.bbox_min, fp.bbox_max, inst.transform):
            for i in range(3):
                lo[i] = min(lo[i], c[i])
                hi[i] = max(hi[i], c[i])
    # growth = final bbox volume minus the placed-only volume — cheaper to
    # approximate with the union extent product
    return (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])


def _same_transform_spot(
    sess: GuideToolSession, moving_pid: str, transform: list[list[float]]
) -> bool:
    """Two instances of one part at ~identical transforms is a stack, not
    an assembly — reject candidates duplicating an existing placement."""
    if not transform:
        return False
    t = [transform[r][3] for r in range(3)]
    for inst in sess.state.assembly.instances:
        if inst.part_id != moving_pid or not inst.transform:
            continue
        e = [inst.transform[r][3] for r in range(3)]
        if max(abs(t[i] - e[i]) for i in range(3)) < 2.0:
            return True
    return False


def _score_pairs_for_instance(
    sess: GuideToolSession,
    moving: Any,
    inst: Any,
    iid: str,
    axes: list[tuple[int, float]],
    open_axes: list[tuple[int, float]],
    orient: str | None,
    feed_perp: int | None,
    picked: bool,
    chain_dir: np.ndarray | None = None,
    sibling_pos: list[list[float]] | None = None,
) -> list[tuple[float, float, float, str, dict[str, Any]]]:
    """(hint, picked-bonus, solver-score, iid, pair) rows for one placed
    instance — the fixed port's world POSITION follows the location axes
    ("unterer linker Anschluss"), while its world AXIS follows opening
    phrases ("Öffnung nach oben") — a pipe mated to a downward-facing port
    runs downward. ``feed_perp`` is the axis a later bridge's other leg
    approaches along: the mated port must be PERPENDICULAR to it, or a
    90° bridge can never close (a vertical pipe can't elbow onto a
    vertical stub)."""
    if inst is None or not inst.transform:
        return []
    fixed = sess.state.part_by_id(inst.part_id)
    if fixed is None:
        return []
    # a port is occupied by a joint on EITHER side — a rim that already
    # received a pipe (as moving port) cannot host another; coincident
    # extraction duplicates count as the same physical connection
    used = _used_port_names(sess, inst)
    # location words must DISAMBIGUATE symmetric interfaces, not outrank
    # the physical fit: raw mm ("oberer" → +376 for a top funnel vs +71
    # for the real stub) let a merely-higher port win over the right
    # interface by hundreds of points. Normalize by the host's world
    # span per axis (bounded ~±0.5 each) and fold the solver fit into the
    # same sum at 4x — a snug thread interface beats a merely-higher
    # coarse seat, equal fits still split cleanly left/right/up/down.
    mn_w, mx_w = solver.world_bbox(
        fixed.bbox_min, fixed.bbox_max, np.asarray(inst.transform, dtype=float).reshape(4, 4)
    )
    center_w = (mn_w + mx_w) / 2.0
    span_w = np.maximum(mx_w - mn_w, 1.0)
    corners_w = np.array(
        [
            [x, y, z]
            for x in (mn_w[0], mx_w[0])
            for y in (mn_w[1], mx_w[1])
            for z in (mn_w[2], mx_w[2])
        ]
    )
    out: list[tuple[float, float, float, str, dict[str, Any]]] = []
    # uncapped solver call — the tool truncates to its top-8 by solver
    # score, which silently drops ports a hint needs
    for pair in solver.find_matching_ports(
        moving, fixed, used_fixed_ports=used, include_mismatch=True
    ):
        fp = next((p for p in fixed.ports if p.name == pair.get("fixed_port")), None)
        wp = _world_pos(inst.transform, fp.pos) if fp else [0.0, 0.0, 0.0]
        axis_hint = 0.0
        if fp is not None:
            fa = _world_dir(inst.transform, fp.axis)
            # a mouth buried deep inside the host silhouette along its own
            # axis is an interior junction — unreachable without tunneling
            # through the body, same rule the anchor orientation applies
            if (
                float(
                    (corners_w @ solver._unit(np.asarray(fa))).max()
                    - np.dot(np.asarray(wp), solver._unit(np.asarray(fa)))
                )
                > PORT_EXPOSURE_MAX_MM
            ):
                continue
            if fp.kind == "plane":
                # a rim/socket mate is what assembly manuals mean — flat
                # faces only win when no cylindrical port is available
                axis_hint -= 2.0
            axis_hint += sum(sg * fa[ax] for ax, sg in open_axes)
            if orient == "V":
                axis_hint += abs(fa[2])
            elif orient == "H":
                axis_hint += 1.0 - abs(fa[2])
            if feed_perp is not None:
                # bridge feasibility dominates location words: a stub
                # PARALLEL to the incoming leg can never be bridged to —
                # a 90° elbow physically cannot close that loop
                if abs(fa[feed_perp]) > 0.8:
                    axis_hint -= 10.0
                else:
                    axis_hint += 6.0 * (1.0 - abs(fa[feed_perp]))
                if chain_dir is not None:
                    # the mated port must also FACE the chain's side — a
                    # rear pipe end is a valid female mouth too, but a
                    # bridge from the front chain can never reach it
                    fa_xy = np.asarray([fa[0], fa[1]], dtype=float)
                    n_xy = float(np.linalg.norm(fa_xy))
                    if n_xy > 0.3:
                        axis_hint += 4.0 * float(np.dot(fa_xy / n_xy, chain_dir))
            if float(pair.get("score") or 0.0) < 0.0:
                axis_hint += 2.0 * float(pair["score"])
        pos_hint = 1.5 * sum(
            sg * (wp[ax] - float(center_w[ax])) / float(span_w[ax]) for ax, sg in axes
        )
        if sibling_pos:
            # paired stubs sit tens of mm apart on one face; opposite
            # faces are hundreds of mm away — a ~150mm-decaying pull
            # binds same-part siblings to the same stub cluster without
            # ever beating the physical fit
            d = min(float(np.linalg.norm(np.asarray(wp) - np.asarray(sp))) for sp in sibling_pos)
            pos_hint += 3.0 * max(0.0, 1.0 - d / 150.0)
        hint = pos_hint + 25.0 * axis_hint + 4.0 * float(pair.get("score") or 0.0)
        out.append((hint, 1.0 if picked else 0.0, float(pair.get("score") or 0.0), iid, pair))
    return out


def _used_port_names(sess: GuideToolSession, inst: Any, *, owner: str | None = None) -> set[str]:
    """Ports occupied on an instance — expanded over ports on the same
    MOUTH. Extraction emits several rim detections per opening (outer rim,
    bore lip, male+female surfaces) spread along the mouth's axis: a spigot
    shows lips 25mm apart on one barrel. Physical occupancy is per mouth —
    mating any lip occupies the whole opening — so the grouping key is the
    axis LINE: ports sharing an axis (either direction) whose positions
    differ only along it are the same mouth. Positions differing across the
    axis are genuinely separate openings (a pipe's two ends, twin bores).

    Ports RESERVED by a pending bridge leg count as occupied for every
    task except the owner that declared the mate — a greedy later attach
    must not steal the mouth a missed bridge still intends to close."""
    used = (
        {
            str(j.get("fixed_port"))
            for j in sess.state.assembly.joints
            if j.get("fixed_instance") == inst.instance_id
            or (not j.get("fixed_instance") and j.get("fixed_part") == inst.part_id)
        }
        | {
            str(j.get("moving_port"))
            for j in sess.state.assembly.joints
            if j.get("moving_instance") == inst.instance_id
        }
        | {
            p
            for p, o in getattr(sess, "_reserved_ports", {}).get(str(inst.instance_id), {}).items()
            if o != owner
        }
    )
    fp = sess.state.part_by_id(inst.part_id)
    if fp is None:
        return used
    for name in list(used):
        p = next((q for q in fp.ports if q.name == name), None)
        if p is None:
            continue
        pa = solver._unit(solver._v(p.axis))
        pp = solver._v(p.pos)
        for q in fp.ports:
            if q.name in used:
                continue
            qa = solver._unit(solver._v(q.axis))
            dot = float(np.dot(pa, qa))
            if abs(dot) <= 0.9:
                continue
            d = solver._v(q.pos) - pp
            same_spot = max(abs(float(d[i])) for i in range(3)) < 2.5
            # lips spread along one barrel share the axis LINE in the same
            # direction — a pipe's far end is collinear too but faces the
            # opposite way, so the line-grouping requires signed alignment
            off_axis = d - float(np.dot(d, pa)) * pa
            same_line = dot > 0.9 and float(np.linalg.norm(off_axis)) < 2.5
            if same_spot or same_line:
                used.add(q.name)
    return used


def _free_port_names(sess: GuideToolSession, inst: Any) -> set[str]:
    fp = sess.state.part_by_id(inst.part_id)
    return {p.name for p in (fp.ports if fp else [])} - _used_port_names(sess, inst)


def _bridge_search(
    sess: GuideToolSession, task: dict[str, Any], pid: str
) -> tuple[float, float, Any, tuple, tuple, np.ndarray] | None:
    """Two-sided mate for bridging parts (elbow joining pipe A to pipe B):
    when the sub-step names a second target and the part has >=2 ports,
    solve both mates simultaneously — the roll around the primary axis is
    chosen so the SECOND mate also closes.

    Returns ``(key, residual, transform, (i1, p1), (i2, p2), resid_vec)``
    for the best candidate or None when nothing solves. The residual is
    NOT bound-checked here — the caller decides whether it closes,
    records a ``bridge_miss`` for the lift-correction pass, or commits."""
    if not str(task.get("target2") or "").strip():
        return None
    moving = sess.state.part_by_id(pid)
    if moving is None or len(moving.ports) < 2:
        return None
    # instance pools via the structured resolver: '(aus) Schritt N' pins
    # provenance, the kind noun forms a candidate pool — a part-level pid
    # is not required, which is what killed every instance-ref bridge
    # ('oberes Rohr aus Schritt 3' resolved to None → bridge never ran)
    p1_pool, p2_pool = _bridge_pools(sess, task)
    if not p1_pool or not p2_pool:
        return None
    st_b = sess.state.step_by_number(task["step"])
    hint_b = f"{task.get('target') or ''} {task.get('target2') or ''} {task.get('text') or ''} {st_b.title if st_b else ''}"
    axes_b = _dir_axes(hint_b)

    def _side(i: Any, p: Any, port_name: str) -> float:
        if not (i.transform and p and p.ports):
            return 0.0
        fp = next((q for q in p.ports if q.name == port_name), None)
        wp = (
            _world_pos(i.transform, fp.pos)
            if fp
            else _world_pos(i.transform, [(p.bbox_min[k] + p.bbox_max[k]) / 2 for k in range(3)])
        )
        # per-axis normalization: summing raw mm lets one large coordinate
        # (e.g. a tall 'obere' Z) saturate the outer tanh and drown the
        # 'links' term entirely — each named axis must weigh in equally
        return float(sum(sg * math.tanh(float(wp[ax]) / 40.0) for ax, sg in axes_b))

    best: tuple[float, float, Any, tuple, tuple, np.ndarray, bool, float] | None = None
    owner = _task_owner(task)
    for i1 in p1_pool:
        fixed1 = sess.state.part_by_id(i1.part_id)
        if fixed1 is None:
            continue
        # a bridge joins two DISTINCT free ends — mating both mouths
        # onto one tip is the degenerate self-loop a roll can always
        # fake on residual, never a physical closure
        for i2 in (x for x in p2_pool if x.instance_id != i1.instance_id):
            fixed2 = sess.state.part_by_id(i2.part_id)
            if fixed2 is None:
                continue
            p1s = solver.find_matching_ports(
                moving,
                fixed1,
                used_fixed_ports=_used(sess, i1, owner=owner),
                include_mismatch=True,
            )[:4]
            p2s = solver.find_matching_ports(
                moving,
                fixed2,
                used_fixed_ports=_used(sess, i2, owner=owner),
                include_mismatch=True,
            )[:4]
            for p1 in p1s:
                for p2 in p2s:
                    if p1["moving_port"] == p2["moving_port"]:
                        continue
                    solved = solver.solve_bridge_attachment(
                        moving,
                        [
                            (p1["moving_port"], fixed1, i1.transform, p1["fixed_port"]),
                            (p2["moving_port"], fixed2, i2.transform, p2["fixed_port"]),
                        ],
                    )
                    if solved is None:
                        continue
                    m, flip1 = solved
                    mp2 = next(p for p in moving.ports if p.name == p2["moving_port"])
                    fp2 = next(p for p in fixed2.ports if p.name == p2["fixed_port"])
                    t_m = np.asarray(m, dtype=float).reshape(4, 4)
                    t_f = np.asarray(i2.transform, dtype=float).reshape(4, 4)
                    eng = solver._engage_mm(mp2, fp2, moving_part=moving, fixed_part=fixed2)
                    mpw = t_m[0:3, 0:3] @ solver._v(mp2.pos) + t_m[0:3, 3]
                    fpw = (
                        t_f[0:3, 0:3] @ (solver._v(fp2.pos) - solver._v(fp2.axis) * eng)
                        + t_f[0:3, 3]
                    )
                    resid_v = mpw - fpw
                    res = float(np.linalg.norm(resid_v))
                    # the second leg is only a mate when its port axes land
                    # (anti)parallel under the shared transform — extracted
                    # rim axes carry an ambiguous sign, so the convention is
                    # settled at commit time, but a PERPENDICULAR mouth is no
                    # mate in either convention and must not win on position
                    _g2, ndot2 = solver.evaluate_mate(mp2, t_m, fp2, t_f)
                    # side words ("linkes Rohr … linkes oberes Rohr")
                    # disambiguate which INSTANCE pair the bridge closes —
                    # bounded: a direction hint may break near-ties but can
                    # never buy an unclosed gap (raw mm would swamp res)
                    side = _side(i1, fixed1, p1["fixed_port"]) + _side(i2, fixed2, p2["fixed_port"])
                    key = res + 400.0 * (1.0 - abs(ndot2)) ** 2 - 15.0 * float(np.tanh(side))
                    if best is None or key < best[0]:
                        best = (key, res, m, (i1, p1), (i2, p2), resid_v, flip1, ndot2)
    return best


def _bridge_bound(sess: GuideToolSession, task: dict[str, Any], pid: str, best: tuple) -> float:
    """Acceptance limit for a bridge residual: at most half the second
    socket's grip (plug must reach well into the bore)."""
    _key, _res, _m, _p1, (_i2, p2), _rv, _f1, _n2 = best
    moving = sess.state.part_by_id(pid)
    # the fixed part of the SECOND leg is whichever instance the search
    # committed — instance pools may span sibling pids
    fixed2 = sess.state.part_by_id(_i2.part_id if _i2 is not None else "")
    mp2b = next((q for q in (moving.ports if moving else []) if q.name == p2["moving_port"]), None)
    fp2b = next(
        (q for q in (fixed2.ports if fixed2 else []) if q.name == p2["fixed_port"]),
        None,
    )
    sd2 = max(
        solver._socket_depth(mp2b) if mp2b is not None else 0.0,
        solver._socket_depth(fp2b) if fp2b is not None else 0.0,
    )
    return max(1.0, min(sd2 * 0.5, 15.0))


async def _try_bridge(sess: GuideToolSession, task: dict[str, Any], pid: str) -> str | None:
    best = _bridge_search(sess, task, pid)
    if best is None:
        return None
    _key, res, m, (i1, p1), (i2, p2), resid_v, flip1, ndot2 = best
    # a bridge that can't physically close isn't a bridge — when the best
    # residual exceeds half the second socket's grip the plug barely
    # reaches the bore, and a second mouth whose axes land perpendicular
    # is no mate in either sign convention. Fall back to the primary mate
    # instead of recording an open/rotated gap as a joint. The measured
    # residual is KEPT on the task — a mostly-vertical miss is a lift
    # error the correction pass can still close, then the bridge retries.
    if res > _bridge_bound(sess, task, pid, best) or abs(ndot2) < BRIDGE_AXIS_DOT:
        task["bridge_miss"] = {
            "resid": [float(v) for v in resid_v],
            "i1": str(i1.instance_id),
            "i2": str(i2.instance_id),
            "i2_port": p2["fixed_port"],
            "res": float(res),
            "ndot": float(ndot2),
        }
        # declare intent: the second leg's mouth stays spoken for — a
        # later task's greedy attach must not consume the port this
        # bridge still means to close on retry
        reserved = getattr(sess, "_reserved_ports", None)
        if reserved is None:
            reserved = sess._reserved_ports = {}
        reserved.setdefault(str(i2.instance_id), {})[str(p2["fixed_port"])] = _task_owner(task)
        log.info(
            "guide.preassembly.bridge_miss",
            step=task["step"],
            part=pid,
            res_mm=round(res, 2),
            bound_mm=round(_bridge_bound(sess, task, pid, best), 2),
            ndot2=round(ndot2, 2),
            i1=str(i1.instance_id),
            i2=str(i2.instance_id),
            resid=[round(float(v), 1) for v in resid_v],
        )
        return None
    cid = f"bridge-{pid}-{task['step']}-{task['substep_idx']}"
    sess._preview_cache[cid] = {
        "transform": m,
        "collision_free": True,
        "moving_port": p1["moving_port"],
        "fixed_port": p1["fixed_port"],
        "fixed_part": i1.part_id,
        "fixed_instance": i1.instance_id,
        # BOTH legs engage — the second mouth's overlap with its mate's
        # box is engagement space, not burial
        "mate_instances": [i1.instance_id, i2.instance_id],
        "candidate_id": cid,
        "axis_flipped": flip1,
    }
    res = await place_instance(
        sess,
        {
            "part_id": pid,
            "candidate_id": cid,
            "step": task["step"],
            "substep_idx": task["substep_idx"],
            "premount": bool(task.get("premount")),
        },
    )
    if not res.get("ok"):
        # the two-leg solve exists but placement gates refused it — log the
        # reason or the miss is indistinguishable from an unsolvable bridge
        log.info(
            "guide.preassembly.bridge_place_failed",
            step=task["step"],
            part=pid,
            i1=str(i1.instance_id),
            i2=str(i2.instance_id),
            error=str(res.get("error") or "")[:140],
        )
        return None
    insts = sess.state.assembly.instances
    iid = insts[-1].instance_id if insts else None
    sess.state.assembly.joints.append(
        {
            "step": task["step"],
            "moving_part": pid,
            "fixed_part": i2.part_id,
            "moving_instance": iid,
            "fixed_instance": i2.instance_id,
            "moving_port": p2["moving_port"],
            "fixed_port": p2["fixed_port"],
            "approach_axis": _port_axis(sess, i2, p2["fixed_port"]),
            # rim-axis extraction carries an ambiguous sign: raw ndot > 0
            # under the committed transform means the audit must read the
            # recorded axis negated — same convention as axis_flipped on
            # single-mate joints
            "axis_flipped": bool(ndot2 > 0.0),
            "bridge": True,
        }
    )
    # a cross-substep merge (if any) is confirmed only now — the leg
    # task checks this flag before deciding between skip and new instance
    task["_bridged"] = True
    return iid


def _used(sess: GuideToolSession, inst: Any, *, owner: str | None = None) -> set[str]:
    return _used_port_names(sess, inst, owner=owner)


def _task_owner(task: dict[str, Any]) -> str:
    """Reservation owner key — one placement task owns the ports its
    pending bridge intends to close; only that task's own retry may
    still see them free."""
    return f"{task.get('step')}:{task.get('substep_idx')}"


def _port_axis(sess: GuideToolSession, inst: Any, port_name: str) -> list[float]:
    """FIXED port's axis in the fixed part's LOCAL frame — the joint's
    approach_axis convention (unity.py rotates it by the fixed instance's
    transform). find_matching_ports candidates carry no axis, so every
    joint site must look the port up by name."""
    part = sess.state.part_by_id(str(inst.part_id))
    port = next((p for p in (part.ports if part else []) if p.name == port_name), None)
    return [float(v) for v in port.axis] if port else [0.0, 0.0, 1.0]


def _sibling_port_spots(sess: GuideToolSession, pid: str) -> list[list[float]]:
    """World positions of the fixed ports that already-placed instances of
    part `pid` mated onto — "rechtes Anschlussrohr" targets the OTHER stub
    of the pair: adjacent to the first sibling's mate, not a distant port."""
    insts = {i.instance_id: i for i in sess.state.assembly.instances}
    out: list[list[float]] = []
    for j in sess.state.assembly.joints:
        mv = insts.get(str(j.get("moving_instance") or ""))
        if mv is None or mv.part_id != pid:
            continue
        fi = insts.get(str(j.get("fixed_instance") or ""))
        fp_part = sess.state.part_by_id(fi.part_id) if fi else None
        fp = next(
            (p for p in (fp_part.ports if fp_part else []) if p.name == j.get("fixed_port")),
            None,
        )
        if fi is not None and fi.transform and fp is not None:
            out.append(_world_pos(fi.transform, fp.pos))
    return out


def _target_pool_iids(sess: GuideToolSession, task: dict[str, Any]) -> set[str] | None:
    """Instance-id set for the task's target ref. Empty set = the ref
    carried no instance signal (generic grouping may proceed); None = a
    structured ref matched NOTHING placed — flagged as target_miss so
    callers fail honestly instead of widening to every placed instance
    (observed: '(Schritt 1)' pin → free-fall → pipe straight onto the
    casing, skipping its adapter)."""
    pool = _ref_instances(sess, task["target"])
    if pool is None:
        return set()
    iids = {i.instance_id or i.part_id for i in pool}
    if not iids:
        task["target_miss"] = (
            f"target '{task['target'][:60]}' names a placed instance but nothing placed matches it"
        )
        return None
    return iids


def _pin_aware_pool(
    sess: GuideToolSession,
    task: dict[str, Any],
    resolved_pid: str | None,
    resolved_iids: set[str],
) -> set[str] | None:
    """Reconcile the bound pid's instance set with the ref's pinned
    instance pool. Instance refs ("linkes Rohr aus Schritt 3") and
    ambiguous kind nouns ("Rohrbogen" between two elbows) resolve no
    single pid — but they still carry provenance/kind signal: prefer
    THAT pool over the geometric free-for-all that cross-wired l500
    onto the wrong elbow branch. None = structured MISS (flagged by
    _target_pool_iids, no widening)."""
    pool_iids = _target_pool_iids(sess, task)
    if pool_iids is None or not pool_iids:
        return pool_iids if pool_iids is None else resolved_iids
    overlap = resolved_iids & pool_iids
    if overlap:
        return overlap  # provenance narrows inside the resolved kind
    if resolved_iids:
        # a bound pid that contradicts the pinned instance pool is the
        # wrong pid ('rechtes vertikales Rohr (Schritt 9)' bound to l70
        # while step 9 placed l500) — the pin wins and the clash is
        # durable evidence, not a silent pick
        task.setdefault("pid_conflicts", []).append(
            {"key": "target", "bound_pid": resolved_pid, "ref": task["target"][:80]}
        )
    return pool_iids


async def _try_attach(
    sess: GuideToolSession,
    task: dict[str, Any],
    pid: str,
    next_axes: tuple[list[tuple[int, float]], str | None] = ([], None),
    feed_perp: int | None = None,
    tasks: list[dict[str, Any]] | None = None,
    ti: int | None = None,
) -> str | None:
    """Port-driven attach onto the best target instance; None if nothing
    works (no pairs / all candidates collide).

    Candidates are gathered from the resolved target instance AND every
    placed instance: manuals often name a feature ("linkes oberes
    Anschlussrohr") that isn't itself a part, or name a pre-mounted piece
    ("Adapter am unteren Anschluss") while meaning the connection beneath
    it. Direction words in the target then rank each candidate pair by the
    fixed port's world position along the hinted axes — without them the
    resolved instance keeps precedence."""
    resolved_pid = _ttgt(sess, task) if task["target"] else None
    # _pick_target_instance resolves refs structurally — provenance pin
    # ('Schritt N'), kind pool, side rank — so it also serves targets the
    # part-level resolver leaves unbound
    picked_iid = (
        _pick_target_instance(sess, task["target"], moving_pid=pid) if task.get("target") else None
    )
    st = sess.state.step_by_number(task["step"])
    # direction words live in the sub-step prose ("vertikales Rohr", "nach
    # oben öffnen"), the target name alone rarely carries them
    hint_text = f"{task['target'] or ''} {task.get('text') or ''} {st.title if st else ''}"
    # location axes rank the FIXED port's world position; "nach <dir>"
    # opening phrases instead constrain THIS part's free ports
    axes = _dir_axes(hint_text)
    open_axes = _open_axes(hint_text)
    # the accessible side is +Y (AGENTS frame contract: +Y = front) —
    # manuals that don't say front/back mean the working side; a weak
    # bias breaks front/rear ties without overriding explicit words
    if not any(a == 1 for a, _ in axes):
        axes = [*axes, (1, 0.3)]
    orient = _orient_word(hint_text)
    inst_by_iid = {(i.instance_id or i.part_id): i for i in sess.state.assembly.instances}
    moving = sess.state.part_by_id(pid)
    if moving is None:
        return None
    # a resolved part name restricts candidates to THAT part's instances —
    # direction words only disambiguate which of its ports/instances, never
    # switch to an unrelated part (a high free rim would otherwise invite
    # pipe-on-pipe stacks). Feature names that resolve to nothing ("linkes
    # oberes Anschlussrohr") fall through to every placed instance.
    resolved_iids = {iid for iid, i in inst_by_iid.items() if i.part_id == resolved_pid}
    pinned = bool(task.get("target")) and _ref_step(task["target"] or "") is not None
    if task.get("target") and (pinned or not resolved_iids):
        narrowed = _pin_aware_pool(sess, task, resolved_pid, resolved_iids)
        if narrowed is None:
            return None
        resolved_iids = narrowed
    # chain locality: an attachment almost always mates onto something the
    # manual JUST placed (pipe → adapter → casing in the last steps).
    # Recent instances form the middle tier so an unresolvable target
    # ("Rohrbogen") reaches for the pipe it follows, not the casing's
    # highest free port.
    recent_iids = {
        iid for iid, i in inst_by_iid.items() if (i.placed_in_step or 0) >= task["step"] - 2
    }
    rest_iids = [iid for iid in inst_by_iid if iid not in resolved_iids]
    groups = (
        [
            [iid for iid in inst_by_iid if iid in resolved_iids],
            [iid for iid in rest_iids if iid in recent_iids],
            [iid for iid in rest_iids if iid not in recent_iids],
        ]
        if resolved_iids
        else [
            [iid for iid in inst_by_iid if iid in recent_iids],
            [iid for iid in inst_by_iid if iid not in recent_iids],
        ]
    )
    scored: list[tuple[float, float, float, str, dict[str, Any]]] = []
    # sibling-instance ports: a second "Pipe_l500" targeting "rechtes
    # Anschlussrohr" means the OTHER stub of the same pair — adjacent to
    # the first sibling's stub, not on the casing's opposite face
    sib_spots = _sibling_port_spots(sess, pid)
    for group in groups:
        if not group:
            continue
        anchor_iid = (
            sess.state.assembly.instances[0].instance_id if sess.state.assembly.instances else None
        )
        chain_dir = (
            _chain_side_dir(sess, tasks or [], task, feed_perp) if feed_perp is not None else None
        )
        # the bridge tip the chain must reach: a free mouth's POSITION is
        # what the roll actually chooses — direction terms alone can't see
        # a socket sitting 150mm off the closing spot
        reach_tips, reach_arm = (
            _feeds_bridge_reach(sess, tasks, ti, task, pid, feed_perp)
            if (tasks and ti is not None and feed_perp is not None)
            else ([], 0.0)
        )
        for iid in group:
            # the perpendicular-port rule applies where a bridge-feeding
            # chain STARTS — the host port — not mid-chain, where a
            # vertical pipe legitimately mates an upward socket
            scored.extend(
                _score_pairs_for_instance(
                    sess,
                    moving,
                    inst_by_iid.get(iid),
                    iid,
                    axes,
                    open_axes,
                    orient,
                    feed_perp if iid == anchor_iid else None,
                    iid == picked_iid,
                    chain_dir if iid == anchor_iid else None,
                    sibling_pos=sib_spots,
                )
            )
        if scored:
            break  # resolved part yielded pairs — other part types stay out
    if not scored:
        return None
    # the picked INSTANCE outranks port-level hints: "rechter oberer
    # Adapter" means adapter#2 — a free port on the already-paired #1 must
    # never win on position alone (observed: both L70s stacked onto #1)
    scored.sort(key=lambda t: (t[1], t[0], t[2]), reverse=True)
    for _h, _r, _s, target_iid, pair in scored[:6]:
        prev = await solve_attachment_preview(
            sess,
            {
                "part_id": pid,
                "moving_port": pair.get("moving_port", ""),
                "target_part_id": target_iid,
                "target_port": pair.get("fixed_port", ""),
                "step": task["step"],
                "substep_idx": task.get("substep_idx", 0),
            },
        )
        if not prev.get("ok"):
            continue
        # orientation-aware pick among the roll/variant candidates: the
        # first collision-free one is NOT automatically the readable build.
        # Rows strip "transform" (kept in _preview_cache by candidate_id)
        fixed_inst = inst_by_iid.get(target_iid)
        fixed_part = sess.state.part_by_id(fixed_inst.part_id) if fixed_inst else None
        fp = next(
            (
                p
                for p in (fixed_part.ports if fixed_part else [])
                if p.name == pair.get("fixed_port")
            ),
            None,
        )
        fp_world = _world_pos(fixed_inst.transform, fp.pos) if (fixed_inst and fp) else [0.0] * 3
        host_center = (
            _world_pos(
                fixed_inst.transform,
                [(fixed_part.bbox_min[i] + fixed_part.bbox_max[i]) / 2 for i in range(3)],
            )
            if fixed_inst and fixed_part
            else [0.0] * 3
        )
        cands = [c for c in prev.get("candidates", []) if c.get("collision_free", True)]
        cands.sort(
            key=lambda c: (
                _orient_score(
                    moving,
                    pair.get("moving_port", ""),
                    (sess._preview_cache.get(c.get("candidate_id") or "") or {}).get("transform")
                    or [],
                    # positional qualifiers ("linker unterer Anschluss")
                    # locate the FIXED port — they must never steer this
                    # part's free ports; only explicit opening phrases may
                    open_axes,
                    orient,
                    next_axes,
                )
                + (
                    2.0
                    * _outward_free_score(
                        moving,
                        pair.get("moving_port", ""),
                        (sess._preview_cache.get(c.get("candidate_id") or "") or {}).get(
                            "transform"
                        )
                        or [],
                        fp_world,
                        host_center,
                    )
                    if _mounted_on_host(sess, fixed_inst)
                    else 0.0
                )
                + _reach_score(
                    moving,
                    pair.get("moving_port", ""),
                    (sess._preview_cache.get(c.get("candidate_id") or "") or {}).get("transform")
                    or [],
                    reach_tips,
                    reach_arm,
                    feed_perp if feed_perp is not None else 0,
                ),
                -_cluster_bbox_growth(
                    sess,
                    moving,
                    (sess._preview_cache.get(c.get("candidate_id") or "") or {}).get("transform")
                    or [],
                ),
                -float(c.get("joint_gap_mm") or 0.0),
            ),
            reverse=True,
        )
        for cand in cands:
            tr = (sess._preview_cache.get(cand.get("candidate_id") or "") or {}).get("transform")
            if tr and _same_transform_spot(sess, pid, tr):
                continue
            res = await place_instance(
                sess,
                {
                    "part_id": pid,
                    "candidate_id": cand["candidate_id"],
                    "step": task["step"],
                    "substep_idx": task["substep_idx"],
                    "premount": bool(task.get("premount")),
                },
            )
            if res.get("ok"):
                insts = [i for i in sess.state.assembly.instances if i.part_id == pid]
                return insts[-1].instance_id if insts else None
    return None


def _rot_from_to(a: list[float], b: list[float]) -> list[list[float]]:
    """Rotation matrix (3x3) mapping unit-ish vector a onto unit-ish b."""
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    va /= np.linalg.norm(va) or 1.0
    vb /= np.linalg.norm(vb) or 1.0
    v = np.cross(va, vb)
    c = float(np.dot(va, vb))
    if c < -0.999999:
        # antiparallel: rotate 180° about any perpendicular axis
        perp = np.cross(va, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(va, [0.0, 1.0, 0.0])
        perp /= np.linalg.norm(perp)
        return (2.0 * np.outer(perp, perp) - np.eye(3)).tolist()
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return (np.eye(3) + k + k @ k * (1.0 / (1.0 + c))).tolist()


def _horiz_port_span(part: Any) -> float:
    """Largest distance between two cylinder ports projected onto the
    horizontal plane — an elbow's sideways leg length."""
    cyl = [p for p in (part.ports or []) if p.kind == "cylinder"]
    best = 0.0
    for i, a in enumerate(cyl):
        for b in cyl[i + 1 :]:
            d = float(np.hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]))
            best = max(best, d)
    return best


def _next_chain_task(
    scan: list[dict[str, Any]],
    start: int,
    match: Callable[[dict[str, Any]], bool],
    sides: set[str],
    *,
    skip_anchor: bool,
) -> tuple[int, dict[str, Any]] | None:
    """Index+task of the next chain link targeting the current tip.

    Sibling branches share part ids, so a first-match-by-order walk binds
    the WRONG side's chain whenever the sibling's task carries no side
    signature and ours follows it later. Preference: the first task whose
    own side signature intersects ours wins; an unsigned task is only a
    fallback. Tasks signed with a DIFFERENT side are skipped — including
    partial overlap that CONTRADICTS an axis ('d,l' against 'd,r' shares
    'd' but is still the LEFT chain, not ours)."""
    unsigned: tuple[int, dict[str, Any]] | None = None
    for i in range(start, len(scan)):
        t = scan[i]
        if t.get("premount") or (skip_anchor and t.get("anchor")):
            continue
        if not match(t):
            continue
        t_sides = _task_side_signature(t)
        if sides and t_sides:
            if _sides_conflict(t_sides, sides) or not (t_sides & sides):
                continue
        elif sides:
            if unsigned is None:
                unsigned = (i, t)
            continue
        return i, t
    return unsigned


def _walk_premount_chain(
    sess: GuideToolSession, tasks: list[dict[str, Any]], prem_idx: int
) -> tuple[list[str], dict[str, Any] | None]:
    """(mid part ids, bridge task) of the chain a premount task feeds —
    same walk as _chain_height, stopping at the bridge that closes it."""
    tip = _tpart(sess, tasks[prem_idx])
    sides = set(tasks[prem_idx].get("_ref_sides") or [])
    mids: list[str] = []
    scan = tasks[prem_idx + 1 :]

    def _match(t: dict[str, Any]) -> bool:
        # a task continues the chain when its target resolves to the tip —
        # instance refs ('Rohr aus Schritt N') bind no pid but their kind
        # pool still contains it
        tp = _ttgt(sess, t)
        if tp == tip:
            return True
        pool = _kind_pool(sess, str(t.get("target") or "")) or set()
        return tip in pool

    pos = 0
    while True:
        nxt = _next_chain_task(scan, pos, _match, sides, skip_anchor=False)
        if nxt is None:
            break
        i, t = nxt
        pos = i + 1
        if str(t.get("target2") or "").strip():
            return mids, t
        pp = _tpart(sess, t)
        if not pp:
            log.debug(
                "guide.preassembly.chain_walk_break",
                prem_idx=prem_idx,
                step=t.get("step"),
                part=t.get("part"),
                mids=mids,
            )
            break
        mids.append(pp)
        tip = pp
    log.debug(
        "guide.preassembly.chain_walk_no_bridge",
        prem_idx=prem_idx,
        mids=mids,
        last_tip=tip,
    )
    return mids, None


def _partner_tip_out(
    sess: GuideToolSession, pids: set[str] | None, out: list[float]
) -> float | None:
    """Outward coordinate of the bridge partner's free end — a placed
    instance port whose axis points ~along +out. ``pids`` is the kind
    pool the target2 reference resolved to."""
    best: float | None = None
    for inst in sess.state.assembly.instances:
        if (pids and inst.part_id not in pids) or not inst.transform:
            continue
        part2 = sess.state.part_by_id(inst.part_id)
        if part2 is None or not part2.ports:
            continue
        used = _used_port_names(sess, inst)
        for p in part2.ports:
            if p.kind != "cylinder" or p.name in used:
                continue
            wa = _world_dir(inst.transform, p.axis)
            if wa[0] * out[0] + wa[1] * out[1] < 0.6:
                continue
            wp = _world_pos(inst.transform, p.pos)
            s = wp[0] * out[0] + wp[1] * out[1]
            if best is None or s > best:
                best = s
    return best


def _chain_out_correction(
    sess: GuideToolSession,
    tasks: list[dict[str, Any]],
    prem_idx: int,
    out: list[float],
    ref_out: float,
    part: Any,
) -> float:
    """Back-substitute the premount's outward offset from the bridge it
    must close: the chain's column has to stand so the top elbow's
    secondary socket can land just beyond the partner's free tip. Without
    the correction the column sits next to the host and the bridge ends
    ~half a fitting short — the residual the solver can't roll away."""
    mids, bridge = _walk_premount_chain(sess, tasks, prem_idx)
    if bridge is None:
        return 0.0
    t2_pool = _kind_pool(sess, str(bridge.get("target2") or ""))
    tip_out = _partner_tip_out(sess, t2_pool, out)
    bpart = sess.state.part_by_id(_tpart(sess, bridge) or "")
    if tip_out is None or bpart is None:
        return 0.0
    # the column must stand so the secondary socket's mouth lands ~one
    # engagement depth BEHIND the tip plane (the pipe end inserts INTO
    # the socket, it doesn't stop at its face)
    column_needed = tip_out + max(_horiz_port_span(bpart) * 0.7, 25.0) - 14.0
    # where the column lands with the default offset: reference + the
    # premount's half-extent + each mid part's horizontal leg
    half = max(float(part.bbox_max[i] - part.bbox_min[i]) * abs(out[i]) for i in range(3)) / 2.0
    column_default = (
        ref_out
        + half
        + 3.0
        + sum(
            _horiz_port_span(mp) * 0.7
            for mpid in mids
            if (mp := sess.state.part_by_id(mpid)) is not None
        )
    )
    return max(0.0, column_needed - column_default)


def _side_matched_instance(
    sess: GuideToolSession,
    tasks: list[dict[str, Any]],
    pid: str,
    want_sides: set[str],
) -> tuple[Any | None, str]:
    """The placed instance of ``pid`` sitting on the reference's side —
    branch chains are side-bound ("linker unterer Adapter" feeds the LEFT
    column). Matches the placing task's own side signature first, then the
    instance's world position along the wanted axes. Returns ``(instance,
    how)`` — how ∈ signature | position | single | none, so the caller can
    record whether the partner tip was side-confirmed or a guess."""
    cands = [i for i in sess.state.assembly.instances if i.part_id == pid and i.transform]
    if len(cands) <= 1:
        return (cands[0], "single") if cands else (None, "none")
    best, best_s = None, -1.0
    for i in cands:
        placer = next(
            (
                t
                for t in tasks
                if t["step"] == i.placed_in_step
                and _tpart(sess, t) == pid
                and not t.get("premount")
            ),
            None,
        )
        s = float(len(_task_side_signature(placer) & want_sides)) if placer is not None else 0.0
        if s > best_s:
            best_s, best = s, i
    if best_s > 0:
        return best, "signature"
    # no side text — fall back to position: L/R spreads along ±X
    axes = [(0, -1.0)] if "l" in want_sides else ([(0, 1.0)] if "r" in want_sides else [])
    if axes:
        return (
            max(
                cands,
                key=lambda i: sum(
                    sg * float(np.asarray(_world_pos(i.transform, [0.0, 0.0, 0.0]))[a])
                    for a, sg in axes
                ),
            ),
            "position",
        )
    return cands[0], "fallback"


def _free_cyl_port_names(sess: GuideToolSession, inst: Any) -> set[str]:
    return {p.name for p in _free_cyl_ports(sess, inst)}


def _free_cyl_ports(sess: GuideToolSession, inst: Any) -> list[Any]:
    part = sess.state.part_by_id(inst.part_id)
    if part is None:
        return []
    used = _used_port_names(sess, inst)
    return [p for p in (part.ports or []) if p.kind == "cylinder" and p.name not in used]


def _target_is_tip(sess: GuideToolSession, name: str | None, tip: str) -> bool:
    """Does the task target mean the chain's current tip? Positional
    instance refs ("offene Muffe des linken unteren Rohrbogens") resolve
    to no part name — the kind pool is the same candidate set the
    parallel walk uses (category pools AND '(Schritt N)' provenance
    pinning, which resolves 'des rechten Rohrs (Schritt 9)' to exactly
    the part step 9 produced)."""
    # step-referenced names are instance refs: bare name resolution picks
    # the wrong same-kind sibling — the provenance pin decides
    if _ref_step(name) is not None:
        return tip in (_kind_pool(sess, name or "") or set())
    pid = _resolve_name(sess, name or "")
    if pid is not None:
        return pid == tip
    return tip in (_kind_pool(sess, name or "") or set())


_SIDE_AXES = ({"l", "r"}, {"u", "d"})


def _sides_conflict(a: set[str], b: set[str]) -> bool:
    """Do two side signatures contradict on an axis? 'l' vs 'r' (or 'u'
    vs 'd') is a conflict — shared secondary words ('d' on 'd,l' vs
    'd,r') never rescue a contradiction on the discriminating axis."""
    return any(g & a and g & b and (g & a) != (g & b) for g in _SIDE_AXES)


def _side_filtered_chain(
    sess: GuideToolSession,
    tasks: list[dict[str, Any]],
    ti: int,
    pid: str,
    sides: set[str],
) -> tuple[list[str], dict[str, Any] | None]:
    """Forward walk from the premount, restricted to OUR side's tasks —
    sibling branches share part ids, so a right-side elbow must not
    contaminate the left chain's link order."""
    tip = pid
    mids: list[str] = []
    scan = tasks[ti + 1 :]
    pos = 0
    while True:
        nxt = _next_chain_task(
            scan,
            pos,
            lambda t, _tip=tip: _target_is_tip(sess, t.get("target"), _tip),
            sides,
            skip_anchor=True,
        )
        if nxt is None:
            break
        i, t = nxt
        pos = i + 1
        if str(t.get("target2") or "").strip():
            return mids, t
        pp = _tpart(sess, t)
        if not pp:
            log.debug(
                "guide.preassembly.side_chain_break",
                ti=ti,
                pid=pid,
                step=t.get("step"),
                mids=mids,
            )
            break
        mids.append(pp)
        tip = pp
    log.debug(
        "guide.preassembly.side_chain_no_bridge",
        ti=ti,
        pid=pid,
        sides=sorted(sides),
        mids=mids,
        last_tip=tip,
    )
    return mids, None


def _bridge_second_mate(
    sess: GuideToolSession, bridge: dict[str, Any], chain_pids: set[str]
) -> str | None:
    """Resolve the bridge's ``target2`` to a part id. Positional refs
    ("linkes oberes Rohr") resolve to no name — fall back to category
    candidates minus the chain's own links: the second mate is never a
    mid of the chain it closes."""
    t2 = _ttgt(sess, bridge, "target2")
    if t2 is not None:
        return t2
    from kiara.guide.part_tools import _suggest_parts

    cands = set(_suggest_parts(sess, bridge.get("target2") or "")) - chain_pids
    return cands.pop() if len(cands) == 1 else None


def _chain_solve_refs(
    sess: GuideToolSession,
    tasks: list[dict[str, Any]],
    ti: int,
    pid: str,
    sides: set[str],
) -> tuple[tuple[list[str], dict[str, Any], Any, Any, Any, list[Any], str] | None, str]:
    """Resolve the chain refs the premount back-solve needs —
    (mids, bridge, bpart, t2part, tip_inst, free_tip, tip_how) or a reason tag."""
    mids, bridge = _side_filtered_chain(sess, tasks, ti, pid, sides)
    if bridge is None:
        return None, "no_bridge_in_chain"
    if not mids:
        return None, "no_mid_links"
    bpid = _tpart(sess, bridge)
    t2 = _bridge_second_mate(sess, bridge, {pid, bpid, *mids})
    bpart = sess.state.part_by_id(bpid) if bpid else None
    t2part = sess.state.part_by_id(t2) if t2 else None
    if bpart is None:
        return None, "bridge_part_unresolved"
    if t2part is None:
        return None, "target2_unresolved"
    tip_inst, tip_how = _side_matched_instance(sess, tasks, t2, sides)
    if tip_inst is None or not tip_inst.transform:
        return None, "no_placed_tip_instance"
    free_tip = _free_cyl_ports(sess, tip_inst)
    if not free_tip:
        return None, "no_free_tip_port"
    return (mids, bridge, bpart, t2part, tip_inst, free_tip, tip_how), "ok"


def _premount_chain_transform(
    sess: GuideToolSession,
    tasks: list[dict[str, Any]],
    ti: int,
    task: dict[str, Any],
    pid: str,
    host_inst: Any = None,
) -> tuple[list[list[float]] | None, str]:
    """Back-solve a premounted fitting's pose through the chain it feeds.

    The fitting's real seat is wherever the chain CLOSES: the bridge at
    the top mates the chain's last pipe AND an already-placed partner
    tip — unwind the tip's world pose link by link (bridge → mids →
    premount) through the same solver the forward pass uses, and the
    only consistent premount pose falls out. Returns ``(4x4 transform,
    "ok")`` — or ``(None, reason)`` when the plan has no closable chain
    (heuristic handles those). The reason tag is durable evidence: the
    silent fallback used to leave wrong premount poses unexplainable."""
    part = sess.state.part_by_id(pid)
    if part is None:
        return None, "part_unresolved"
    sides = set(task.get("_ref_sides") or [])
    refs, reason = _chain_solve_refs(sess, tasks, ti, pid, sides)
    if refs is None:
        return None, reason
    mids, _bridge, bpart, t2part, tip_inst, free_tip, tip_how = refs
    task["_chain_tip_instance"] = str(getattr(tip_inst, "instance_id", ""))
    task["_chain_tip_match"] = tip_how
    tf_tip = np.asarray(tip_inst.transform, dtype=float).reshape(4, 4)
    # the chain's second leg points toward the premount's side: a "lower"
    # premount means the pipe rises +Z toward the bridge — the bridge's
    # secondary socket therefore faces DOWN (-Z) to receive it
    leg_axis = np.array([0.0, 0.0, -1.0 if "d" in sides else 1.0])
    snaps = list(np.linspace(0.0, 360.0, 72, endpoint=False))
    b_cyl = [p for p in (bpart.ports or []) if p.kind == "cylinder"]
    if len(b_cyl) < 2:
        return None, "bridge_ports_missing"
    best_b = _solve_bridge_onto_tip(bpart, b_cyl, t2part, tf_tip, free_tip, leg_axis, snaps)
    if best_b is None:
        return None, "bridge_solve_fail"
    # unwind mid-chain top-down: each part's remaining cylinder port is
    # the link downward (pipes/elbows have exactly two ends)
    _s, prev_m, prev_port = best_b
    prev_part = bpart
    out_dir = np.asarray(_world_dir(tip_inst.transform, free_tip[0].axis))
    mid_mats: list[tuple[str, np.ndarray]] = []
    for mpid in reversed(mids):
        nxt_link = _solve_mid_link(
            sess, mpid, prev_part, prev_m, prev_port, leg_axis, out_dir, snaps
        )
        if nxt_link is None:
            return None, f"midlink_fail:{mpid}"
        _s, prev_m, prev_part, prev_port = nxt_link
        mid_mats.append((mpid, prev_m))
    # final link: the premount part mates the lowest mid's free end
    best_a: tuple[float, np.ndarray] | None = None
    for ap in part.ports or []:
        if ap.kind != "cylinder":
            continue
        for c in solver.solve_attachment(
            part,
            ap.name,
            prev_part,
            prev_m.tolist(),
            prev_port,
        ):
            if not c.get("geometry_ok"):
                continue
            s = -float(c["joint_gap_mm"])
            if best_a is None or s > best_a[0]:
                best_a = (s, np.asarray(c["transform"], dtype=float).reshape(4, 4))
    if best_a is None:
        return None, "final_mate_fail"
    veto = _pass_through_veto(sess, part, best_a[1], mid_mats, host_inst)
    if veto is not None:
        return None, veto
    return best_a[1].tolist(), "ok"


def _pass_through_veto(
    sess: GuideToolSession,
    part: Any,
    premount_m: np.ndarray,
    mid_mats: list[tuple[str, np.ndarray]],
    host_inst: Any,
) -> str | None:
    """The chain's anchor end sits outside the host but an unwound mid
    link lands inside the host body — the chain solves by routing
    THROUGH the casing, not around it. A legit in-host chain (premount
    inside too, e.g. an electronics bay) keeps the solve."""
    host = sess.state.part_by_id(host_inst.part_id) if host_inst is not None else None
    if host is None or not getattr(host_inst, "transform", None) or not mid_mats:
        return None
    hb = solver.world_bbox(
        host.bbox_min, host.bbox_max, np.asarray(host_inst.transform, dtype=float)
    )
    pmn, pmx = solver.world_bbox(part.bbox_min, part.bbox_max, premount_m)
    if solver.union_containment(pmn, pmx, [hb]) >= ROUTED_PARTNER_OUT_FRAC:
        return None
    for mpid, mm in mid_mats:
        mp = sess.state.part_by_id(mpid)
        if mp is None:
            continue
        mn, mx = solver.world_bbox(mp.bbox_min, mp.bbox_max, mm)
        if solver.union_containment(mn, mx, [hb]) > ROUTED_MIDLINK_AABB:
            return f"route_through_host:{mpid}"
    return None


def _solve_bridge_onto_tip(
    bpart: Any,
    b_cyl: list[Any],
    t2part: Any,
    tf_tip: np.ndarray,
    free_tip: list[Any],
    leg_axis: np.ndarray,
    snaps: list[float],
) -> tuple[float, np.ndarray, str] | None:
    """Bridge pose on the tip: whichever socket mates, its OTHER socket
    must face down the chain leg — otherwise the bridge can never close."""
    ctr_local = (
        np.asarray(t2part.bbox_min, dtype=float) + np.asarray(t2part.bbox_max, dtype=float)
    ) / 2.0
    ctr_w = tf_tip[0:3, 0:3] @ ctr_local + tf_tip[0:3, 3]
    best: tuple[float, np.ndarray, str] | None = None
    for bs in b_cyl:
        rest = [p for p in b_cyl if p.name != bs.name]
        if not rest:
            continue
        # the bridge's second socket — several rim detections per mouth
        # mean the next differently-NAMED port can still be the same
        # opening; farthest position is the other socket
        bs_pos = solver._v(bs.pos)
        other = max(rest, key=lambda p: float(np.linalg.norm(solver._v(p.pos) - bs_pos)))
        for tp_p in free_tip:
            tip_w = tf_tip[0:3, 0:3] @ solver._v(tp_p.pos) + tf_tip[0:3, 3]
            # the fitting's body sits OUTSIDE the mated end — a mirrored
            # (inside-out) convention puts the second mouth behind the tip
            # face where the chain can never rise; both score identically on
            # axis alignment, so break the tie by which side the other mouth
            # lands on relative to the fixed part's body
            away = tip_w - ctr_w
            an = float(np.linalg.norm(away))
            away = away / an if an > 1e-6 else np.zeros(3)
            for c in solver.solve_attachment(
                bpart,
                bs.name,
                t2part,
                tf_tip.tolist(),
                tp_p.name,
                rotation_snaps=snaps,
            ):
                if not c.get("geometry_ok"):
                    continue
                m = np.asarray(c["transform"], dtype=float).reshape(4, 4)
                wa = solver._unit(m[0:3, 0:3] @ solver._v(other.axis))
                ow = m[0:3, 0:3] @ solver._v(other.pos) + m[0:3, 3]
                out_s = float(np.dot(ow - tip_w, away))
                s = (
                    float(np.dot(wa, leg_axis))
                    - c["joint_gap_mm"] / 50.0
                    + 0.5 * float(math.tanh(out_s / 25.0))
                )
                if best is None or s > best[0]:
                    best = (s, m, other.name)
    return best


def _solve_mid_link(
    sess: GuideToolSession,
    mpid: str,
    prev_part: Any,
    prev_m: np.ndarray,
    prev_port: str,
    leg_axis: np.ndarray,
    out_dir: np.ndarray,
    snaps: list[float],
) -> tuple[float, np.ndarray, Any, str] | None:
    """One mid-chain link: the part mates its best cylinder port to the
    link above; its REMAINING port becomes the next link downward. Angled
    fittings prefer free ends pointing back toward the device body."""
    mpart = sess.state.part_by_id(mpid)
    if mpart is None:
        return None
    m_cyl = [p for p in (mpart.ports or []) if p.kind == "cylinder"]
    flat = out_dir[:2]
    flat = flat / np.linalg.norm(flat) if np.linalg.norm(flat) > 1e-6 else np.zeros(2)
    best: tuple[float, np.ndarray, Any] | None = None
    for mp_p in m_cyl:
        rest = [p for p in m_cyl if p.name != mp_p.name]
        if not rest:
            continue
        # continuation port = the OTHER opening — fittings carry several
        # rim detections per mouth, so rest[0] can sit on the same end the
        # part just mated with (adapter socket→elbow socket: gap 15mm,
        # dead chain). Farthest position = the other end for pipes AND
        # the other leg for elbows.
        mp_pos = solver._v(mp_p.pos)
        nxt = max(rest, key=lambda p: float(np.linalg.norm(solver._v(p.pos) - mp_pos)))
        far_from_mate = (
            abs(
                float(np.dot(solver._unit(solver._v(nxt.axis)), solver._unit(solver._v(mp_p.axis))))
            )
            < 0.7
        )
        for c in solver.solve_attachment(
            mpart,
            mp_p.name,
            prev_part,
            prev_m.tolist(),
            prev_port,
            rotation_snaps=snaps,
        ):
            if not c.get("geometry_ok"):
                continue
            m = np.asarray(c["transform"], dtype=float).reshape(4, 4)
            wa = solver._unit(m[0:3, 0:3] @ solver._v(nxt.axis))
            s = -float(c["joint_gap_mm"])
            if far_from_mate:
                s -= 3.0 * float(np.dot(wa[:2], flat))
            else:
                s -= 3.0 * float(np.dot(wa, -leg_axis))
            # the chain unwinds monotonically toward the premount: the
            # continuation port must sit further along the leg than the
            # mouth it just mated — a fitting mounted 'upside-down' (its
            # continuation ABOVE the mate) reads identical on direction
            # scoring but sends the chain back toward the bridge and
            # floats the premount mid-air
            mw = m[0:3, 0:3] @ solver._v(mp_p.pos) + m[0:3, 3]
            nw = m[0:3, 0:3] @ solver._v(nxt.pos) + m[0:3, 3]
            s += float(np.dot(nw - mw, leg_axis)) / 50.0
            if best is None or s > best[0]:
                best = (s, m, nxt)
    if best is None:
        return None
    s, m, nxt_p = best
    return s, m, mpart, nxt_p.name


def _premount_host_gap(
    sess: GuideToolSession, part: Any, tr: list[list[float]], host_inst: Any
) -> float | None:
    """World-bbox gap (mm) between a candidate premount pose and the host
    instance — the same quantity the post-hoc connectivity audit gates
    on (``PREMOUNT_HOST_GAP_MM``), measured at bind time so the decision
    is evidence, not a surprise later."""
    if host_inst is None or not host_inst.transform:
        return None
    host = sess.state.part_by_id(host_inst.part_id)
    if host is None:
        return None
    pc = _bbox_corners_world(part.bbox_min, part.bbox_max, tr)
    hc = _bbox_corners_world(host.bbox_min, host.bbox_max, host_inst.transform)
    pa = (
        tuple(min(c[i] for c in pc) for i in range(3)),
        tuple(max(c[i] for c in pc) for i in range(3)),
    )
    ha = (
        tuple(min(c[i] for c in hc) for i in range(3)),
        tuple(max(c[i] for c in hc) for i in range(3)),
    )
    return float(_bbox_gap(pa, ha))


def _premount_heuristic_tr(
    sess: GuideToolSession,
    task: dict[str, Any],
    part: Any,
    host_view: Any,
    fp: Any | None,
    axes: list[tuple[int, float]],
    tasks: list[dict[str, Any]] | None,
    ti: int,
) -> tuple[list[list[float]], Any | None]:
    """Heuristic premount pose beside/below the host — the documented
    reference placement. ``fp`` and ``host_view`` are already world-frame
    (``_world_part_view``); ``fp=None`` falls back to the radial
    silhouette. Returns ``(4x4 transform, the part's outward port)``."""
    xy_axes = [(a, s) for a, s in axes if a < 2]
    center_w = [(host_view.bbox_min[i] + host_view.bbox_max[i]) / 2 for i in range(3)]
    best_p = list(fp.pos) if fp is not None else None
    if best_p is not None:
        ref_xy = best_p[:2]
    else:
        d = [0.0, 0.0, 0.0]
        for ax, sg in xy_axes:
            d[ax] += sg
        n = float(np.sqrt(d[0] ** 2 + d[1] ** 2)) or 1.0
        d = [d[0] / n, d[1] / n, 0.0]
        ext = [(host_view.bbox_max[i] - host_view.bbox_min[i]) / 2 for i in range(3)]
        t_min = min((ext[i] / abs(d[i])) for i in range(3) if abs(d[i]) > 1e-6)
        ref_xy = [center_w[i] + d[i] * t_min for i in range(3)][:2]
    # outward = the host port's own horizontal facing (the direction the
    # connection opens toward); fall back to radial from the host centre
    if fp is not None and abs(fp.axis[2]) < 0.7:
        out = [fp.axis[0], fp.axis[1], 0.0]
    else:
        out = [ref_xy[0] - center_w[0], ref_xy[1] - center_w[1], 0.0]
    n = float(np.sqrt(out[0] ** 2 + out[1] ** 2)) or 1.0
    out = [out[0] / n, out[1] / n, 0.0]
    # height: a "lower" hint drops the fitting to the ground plane — the
    # missing host body (e.g. the heat pump under its casing) can't be
    # invented, so the floor is the stable documented reference
    below = any(sg < 0 for ax, sg in axes if ax == 2)
    # outward-facing port = the one sticking out most along its own axis
    ports = part.ports or []
    out_port = (
        max(ports, key=lambda p: sum(p.pos[i] * p.axis[i] for i in range(3))) if ports else None
    )
    out_axis = out_port.axis if out_port else [1.0, 0.0, 0.0]
    r = _rot_from_to(list(out_axis), out)
    # rotate the part bbox to measure the footprint; the outward port's own
    # position defines the "free end" that must stay outside the host
    corners_l = _bbox_corners_world(part.bbox_min, part.bbox_max, np.eye(4).tolist())
    corners_w = [[sum(r[i][c] * p[c] for c in range(3)) for i in range(3)] for p in corners_l]
    min_z = min(p[2] for p in corners_w)
    z_target = (-min_z + 1.0) if below else (best_p[2] if best_p else 0.0)
    # keep the part just outside the host silhouette: its INNER face sits
    # gap mm past the reference point — the centre offset is the rotated
    # extent along `out`, not the bare gap
    pl = [(part.bbox_min[i] + part.bbox_max[i]) / 2 for i in range(3)]
    pc = [sum(r[i][c] * pl[c] for c in range(3)) for i in range(3)]
    face_in = min(sum(out[k] * p[k] for k in range(3)) for p in corners_w)
    off = 3.0 - face_in
    if tasks is not None:
        ref_out = ref_xy[0] * out[0] + ref_xy[1] * out[1]
        off += _chain_out_correction(sess, tasks, ti, out, ref_out, part)
    tr = [
        r[0] + [ref_xy[0] + out[0] * off - pc[0]],
        r[1] + [ref_xy[1] + out[1] * off - pc[1]],
        r[2] + [z_target - pc[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
    return tr, out_port


def _premount_pose_pick(
    sess: GuideToolSession,
    task: dict[str, Any],
    pid: str,
    part: Any,
    host_inst: Any,
    host_view: Any,
    xy_axes: list[tuple[int, float]],
    axes: list[tuple[int, float]],
    feed_perp: int | None,
    tasks: list[dict[str, Any]] | None,
    ti: int,
) -> tuple[Any | None, list[list[float]], float | None]:
    """Best heuristic premount pose — side-scored host ports ranked by
    predicted chain closure when the task feeds a resolvable bridge
    chain. Returns ``(fp, transform, predicted_res_mm)``."""
    cand_fps: list[Any | None] = [
        fp for _s, fp in _score_host_ports(host_view, xy_axes, feed_perp)
    ][:6] or [None]
    best: (
        tuple[tuple[float, float, float], Any | None, list[list[float]], float | None, float] | None
    ) = None
    for ci, fp in enumerate(cand_fps):
        tr_i, out_port_i = _premount_heuristic_tr(sess, task, part, host_view, fp, axes, tasks, ti)
        res_i: float | None = None
        cross_i = 0.0
        if tasks is not None:
            res_i, cross_i = _premount_closure_res(
                sess, tasks, ti, task, pid, tr_i, out_port_i, host_inst.part_id
            )
        key = (0.0 if res_i is not None else 1.0, res_i if res_i is not None else 0.0, float(ci))
        if best is None or key < best[0]:
            best = (key, fp, tr_i, res_i, cross_i)
    if best is None:
        return None, [], None
    _key, fp, tr, res, cross = best
    if cross > 0.0:
        # every candidate still committed — but the evidence stays: the
        # chosen pose's estimated chain route passes through the host body
        task["_route_through_host"] = round(cross, 2)
    return fp, tr, res


def _premount_closure_res(
    sess: GuideToolSession,
    tasks: list[dict[str, Any]],
    ti: int,
    task: dict[str, Any],
    pid: str,
    tr: list[list[float]],
    out_port: Any | None,
    host_pid: str,
) -> tuple[float | None, float]:
    """Predicted gap between where the chain growing from pose ``tr``
    would end and the partner tip its declared bridge must reach — None
    when the task feeds no resolvable bridge chain (nothing to predict).
    Estimate only: chain height along the leg axis from the part's
    outward port — the same reach model ``_chain_height`` documents."""
    mids, bridge = _walk_premount_chain(sess, tasks, ti)
    if bridge is None or not mids:
        return None, 0.0
    bpid = _tpart(sess, bridge)
    chain_pids = {pid, *mids}
    if bpid:
        chain_pids.add(bpid)
    t2 = _bridge_second_mate(sess, bridge, chain_pids)
    if t2 is None:
        return None, 0.0
    sides = set(task.get("_ref_sides") or [])
    tip_inst, _how = _side_matched_instance(sess, tasks, t2, sides)
    if tip_inst is None or not tip_inst.transform:
        return None, 0.0
    free_tip = _free_cyl_ports(sess, tip_inst)
    if not free_tip:
        return None, 0.0
    tip_w = np.asarray(_world_pos(tip_inst.transform, free_tip[0].pos), dtype=float)
    start = (
        np.asarray(_world_pos(tr, out_port.pos), dtype=float)
        if out_port is not None
        else np.asarray([tr[0][3], tr[1][3], tr[2][3]], dtype=float)
    )
    leg_axis = np.array([0.0, 0.0, -1.0 if "d" in sides else 1.0])
    h = _chain_height(sess, tasks, ti, host_pid)
    chain_tip = start + leg_axis * h
    res = float(np.linalg.norm(chain_tip - tip_w))
    # route-through-host penalty: the straight estimate is coarse, so this
    # only reorders near ties — a start→tip segment crossing the host's
    # AABB means the predicted chain dives through the body it should
    # clear. The mesh-level audit is the authoritative gate; here we
    # merely prefer poses whose estimated route stays outside.
    hpart = sess.state.part_by_id(host_pid)
    host_boxes = [
        solver.world_bbox(
            hpart.bbox_min,
            hpart.bbox_max,
            np.asarray(inst.transform, dtype=float),
        )
        for inst in sess.state.assembly.instances
        if hpart is not None and inst.part_id == host_pid and inst.transform
    ]
    if host_boxes:
        t = np.linspace(0.0, 1.0, 32)[:, None]
        seg = start[None, :] + (chain_tip - start)[None, :] * t
        inside = np.zeros(len(seg), dtype=bool)
        for hmn, hmx in host_boxes:
            inside |= np.all(seg >= hmn[None, :], axis=1) & np.all(seg <= hmx[None, :], axis=1)
        cross = float(inside.mean())
        res += cross * ROUTED_CROSS_PENALTY_MM
        return res, cross
    return res, 0.0


async def _premount_back_solve_place(
    sess: GuideToolSession,
    task: dict[str, Any],
    pid: str,
    part: Any,
    host_inst: Any,
    tasks: list[dict[str, Any]],
    ti: int,
) -> str | None:
    """Chain back-solve commit path of ``_place_premount_ref``: the
    partner tip fixes the premount pose exactly when the chain resolves.
    Returns the placed instance id or ``None`` (reason on the task)."""
    tr, bs_reason = _premount_chain_transform(sess, tasks, ti, task, pid, host_inst)
    if tr is None:
        task["_back_solve_reason"] = bs_reason
        log.info(
            "guide.preassembly.premount_back_solve_miss",
            part=pid,
            step=task["step"],
            reason=bs_reason,
        )
        return None
    cid = f"premount-chain-{pid}-{task['step']}"
    sess._preview_cache[cid] = {
        "transform": tr,
        "collision_free": True,
        "candidate_id": cid,
    }
    res = await place_instance(
        sess,
        {
            "part_id": pid,
            "candidate_id": cid,
            "step": task["step"],
            "substep_idx": task["substep_idx"],
            "premount": True,
            "_premount_task": True,
        },
    )
    if not res.get("ok"):
        task["_back_solve_reason"] = "place_rejected"
        return None
    task["_premount_pose_source"] = "chain_back_solve"
    host_gap = _premount_host_gap(sess, part, tr, host_inst)
    if host_gap is not None:
        task["_premount_host_gap_mm"] = round(host_gap, 1)
        task["_premount_host_adjacent"] = bool(host_gap <= PREMOUNT_HOST_GAP_MM)
    insts = sess.state.assembly.instances
    log.info(
        "guide.preassembly.premount_chain",
        part=pid,
        instance=insts[-1].instance_id if insts else None,
    )
    return insts[-1].instance_id if insts else None


async def _place_premount_ref(
    sess: GuideToolSession,
    task: dict[str, Any],
    pid: str,
    axes: list[tuple[int, float]],
    feed_perp: int | None = None,
    *,
    tasks: list[dict[str, Any]] | None = None,
    ti: int = 0,
) -> str | None:
    """Reference placement for initial-state hardware that does NOT sit on
    a host port (e.g. fittings pre-mounted on the device body, beside or
    below the casing): place the part under the host port where its chain
    closes back to the host, at floor level, with its leading free port
    pointing outward."""
    part = sess.state.part_by_id(pid)
    host_inst = sess.state.assembly.instances[0] if sess.state.assembly.instances else None
    # host = the instance the premount target resolved to, else the anchor
    if task.get("target"):
        tp = _ttgt(sess, task)
        for i in sess.state.assembly.instances:
            if i.part_id == tp:
                host_inst = i
                break
    # chain back-solve first: when the premount feeds a bridge chain, the
    # partner tip fixes its pose exactly — the heuristic is the fallback
    if tasks is not None:
        placed = await _premount_back_solve_place(sess, task, pid, part, host_inst, tasks, ti)
        if placed:
            return placed
    if part is None or host_inst is None or not host_inst.transform:
        return None
    host = sess.state.part_by_id(host_inst.part_id)
    if host is None:
        return None
    # reference point: the host port the chain closes at — side words give
    # left/right (the vertical word only means "on the floor"); when the
    # chain feeds a bridge, the closable port wins over the side score.
    # The pick must run on WORLD positions — under an anchor rotation a
    # local "left" port can land on the world right.
    xy_axes = [(a, s) for a, s in axes if a < 2]
    host_view = _world_part_view(host_inst, host)
    task["_premount_pose_source"] = "heuristic"
    # closure-aware candidate choice: every side-scored host port yields
    # a plausible-looking pose, but only poses whose chain tip lands
    # within reach of the declared partner tip can ever close the bridge
    # — a wrong commit here leaves a ~500mm residual no leaf repair can
    # fix. Rank candidates by predicted residual when a chain resolves.
    best_fp, tr, best_res = _premount_pose_pick(
        sess, task, pid, part, host_inst, host_view, xy_axes, axes, feed_perp, tasks, ti
    )
    if not tr:
        return None
    if best_fp is not None:
        task["_premount_host_port"] = str(best_fp.name)
    if best_res is not None:
        task["_closure_res_mm"] = round(float(best_res), 1)
        task["_bridge_closure_predicted"] = bool(best_res <= CLOSURE_SLACK_MM)
        if not task["_bridge_closure_predicted"]:
            log.info(
                "guide.preassembly.premount_unclosable",
                part=pid,
                step=task["step"],
                host_port=str(getattr(best_fp, "name", "")),
                predicted_res_mm=round(float(best_res), 1),
            )
    cid = f"premount-ref-{pid}-{task['step']}"
    sess._preview_cache[cid] = {
        "transform": tr,
        "collision_free": True,
        "candidate_id": cid,
    }
    res = await place_instance(
        sess,
        {
            "part_id": pid,
            "candidate_id": cid,
            "step": task["step"],
            "substep_idx": task["substep_idx"],
            "premount": True,
            "_premount_task": True,
        },
    )
    if not res.get("ok"):
        return None
    insts = sess.state.assembly.instances
    if insts:
        # durable binding provenance: request_repair re-runs this exact
        # task through the closure-aware path after a cascade teardown
        pm_tasks = getattr(sess, "_premount_tasks", None)
        if pm_tasks is None:
            pm_tasks = sess._premount_tasks = {}
        pm_tasks[insts[-1].instance_id] = task
        return insts[-1].instance_id
    return None


async def _place_anchor(
    sess: GuideToolSession,
    task: dict[str, Any],
    pid: str,
    lift: float = 0.0,
    rot: np.ndarray | None = None,
) -> str | None:
    """The base/host part rests upright at the origin — env-hint previews
    drifted it into open space when nothing else was placed yet. `lift`
    raises it above the floor when lower premounted hardware needs the
    vertical room (host on a device, fittings below it). `rot` re-orients
    the host first when the manual's attach tasks need its interfaces on
    a different side — asset frames are arbitrary."""
    part = sess.state.part_by_id(pid)
    if part is None:
        return None
    r = rot if rot is not None else np.eye(3)
    mn_r, _ = _rotated_bbox(part.bbox_min, part.bbox_max, r)
    cid = f"anchor-{pid}-{task['step']}"
    sess._preview_cache[cid] = {
        "transform": [
            [float(r[0][0]), float(r[0][1]), float(r[0][2]), 0.0],
            [float(r[1][0]), float(r[1][1]), float(r[1][2]), 0.0],
            [float(r[2][0]), float(r[2][1]), float(r[2][2]), -float(mn_r[2]) + lift],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "collision_free": True,
        "candidate_id": cid,
    }
    res = await place_instance(
        sess,
        {
            "part_id": pid,
            "candidate_id": cid,
            "step": task["step"],
            "substep_idx": task["substep_idx"],
            "premount": bool(task.get("premount")),
        },
    )
    if not res.get("ok"):
        return None
    insts = sess.state.assembly.instances
    return insts[-1].instance_id if insts else None


async def _try_env(sess: GuideToolSession, task: dict[str, Any], pid: str) -> str | None:
    prev = await solve_env_preview(sess, {"part_id": pid, "step": task["step"]})
    if not prev.get("ok"):
        return None
    for cand in prev.get("candidates", []):
        if not cand.get("collision_free", True):
            continue
        tr = (sess._preview_cache.get(cand.get("candidate_id") or "") or {}).get("transform")
        if tr and _same_transform_spot(sess, pid, tr):
            continue
        res = await place_instance(
            sess,
            {
                "part_id": pid,
                "candidate_id": cand["candidate_id"],
                "step": task["step"],
                "substep_idx": task["substep_idx"],
                "premount": bool(task.get("premount")),
            },
        )
        if res.get("ok"):
            insts = [i for i in sess.state.assembly.instances if i.part_id == pid]
            return insts[-1].instance_id if insts else None
    return None
