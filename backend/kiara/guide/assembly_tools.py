"""Assembly-mission tools — deterministic port matching, candidate previews
(server-cached, LLM picks by id), placement, collision checks, renders.

The LLM NEVER submits a transform matrix (plan §4): ``solve_*_preview``
returns candidates carrying opaque ``candidate_id``s; ``place_instance``
consumes one from the session's server-side cache. Ported from KIARA's
p5 loop tools, hardened per the master plan.
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from kiara import storage
from kiara.guide import scene as gscene
from kiara.guide import solver
from kiara.guide.state import AssemblyInstance
from kiara.guide.tolerances import (
    MISS_RESIDUAL_MAX_MM,
    POSTHOC_GAP_CAP_MM,
    POSTHOC_GAP_FACTOR,
    POSTHOC_NDOT_GATE,
    PREMOUNT_HOST_GAP_MM,
)
from kiara.guide.tools import _b, _fn, _i, _num, _s
from kiara.logging import get_logger

if TYPE_CHECKING:
    from kiara.guide.session import GuideToolSession

log = get_logger(__name__)

_PREVIEW_TTL = 64  # candidates kept per mission session

SCHEMAS: dict[str, dict[str, Any]] = {
    "find_matching_ports": _fn(
        "find_matching_ports",
        "Deterministically rank compatible port pairs between a part to "
        "place and an already-placed part — call BEFORE solve_attachment_preview "
        "to pick the right ports.",
        {
            "part_id": _s("part to place"),
            "target_part_id": _s("placed target — part_id or instance_id (adapter#1)"),
        },
        ["part_id", "target_part_id"],
    ),
    "solve_attachment_preview": _fn(
        "solve_attachment_preview",
        "Compute candidate placements for a port pair (roll snaps, gap/"
        "normal gates, collision-checked). Returns candidate_id list — "
        "pass one to place_instance.",
        {
            "part_id": _s("part to place"),
            "moving_port": _s("port name on the moving part"),
            "target_part_id": _s("placed target — part_id or instance_id (adapter#1)"),
            "target_port": _s("port name on the target part"),
            "step": _i("step number — its text drives the growth-direction hint"),
            "substep_idx": _i("index within the step's sub_steps (default 0)"),
        },
        ["part_id", "moving_port", "target_part_id", "target_port"],
    ),
    "solve_free_preview": _fn(
        "solve_free_preview",
        "BBox-based placement honouring a spatial hint (on table / on top / "
        "left / right / front / back of the placed set). For parts without "
        "ports or loosely specified mounts. Returns ONE candidate_id.",
        {
            "part_id": _s("part to place"),
            "hint": _s("spatial hint: 'on table'|'top'|'left'|'right'|'front'|'back'"),
        },
        ["part_id"],
    ),
    "solve_env_preview": _fn(
        "solve_env_preview",
        "Free placement derived by keyword-scanning the step/sub-step text "
        "(German + English hints). Returns ONE candidate_id.",
        {
            "part_id": _s("part to place"),
            "step": _i("step number whose text drives the hint"),
        },
        ["part_id", "step"],
    ),
    "place_instance": _fn(
        "place_instance",
        "Commit a placement using a candidate_id from a solve_*_preview "
        "call — you cannot invent transforms. Records the instance + joint.",
        {
            "part_id": _s("part being placed"),
            "candidate_id": _s("candidate id from a preview call"),
            "step": _i("step number this placement belongs to"),
            "substep_idx": _i("index within the step's sub_steps (default 0)"),
        },
        ["part_id", "candidate_id", "step"],
    ),
    "rotate_instance": _fn(
        "rotate_instance",
        "Apply an additional roll rotation (deg) about the placed part's "
        "attachment axis — only for placed instances.",
        {
            "part_id": _s("placed part_id or instance_id (adapter#1)"),
            "degrees": _num("roll degrees"),
        },
        ["part_id", "degrees"],
    ),
    "unplace_instance": _fn(
        "unplace_instance",
        "Remove a part's placement (and its joints) so it can be re-placed.",
        {
            "part_id": _s("part_id or instance_id to unplace"),
            "confirm_demolish": _b(
                "required to remove an instance the geometry audit does NOT "
                "flag — proves the teardown is intentional, not a panic loop"
            ),
        },
        ["part_id"],
    ),
    "request_repair": _fn(
        "request_repair",
        "Surgical repair of one step: removes ONLY the instances the "
        "geometry audit currently flags for that step (bad joints, burial, "
        "disconnected, open declared mates) — healthy placements and their "
        "joints stay. Returns what the step must re-place.",
        {"step": _i("step number")},
        ["step"],
    ),
    "resolve_open_mates": _fn(
        "resolve_open_mates",
        "Deterministically close open declared mates: a placed instance "
        "whose step declared a second mate (bridge leg) that never became "
        "a joint gets BOTH mates re-solved and its joints rewritten — "
        "committed only when residual/burial gates pass. Use this when a "
        "step is complete but validate_assembly_geometry reports "
        "bridge_incomplete; place_instance refuses at that point.",
        {"step": _i("limit to open legs declared by this step (0 = all)")},
        [],
    ),
    "reset_step": _fn(
        "reset_step",
        "Remove ALL placements of one step — use when the step's assembly "
        "went wrong and must be redone.",
        {
            "step": _i("step number"),
            "confirm_demolish": _b(
                "required when the step holds instances the geometry audit "
                "does NOT flag — request_repair is the surgical alternative"
            ),
        },
        ["step"],
    ),
    "render_assembly": _fn(
        "render_assembly",
        "Render the current assembly (all placed parts) to a PNG via the "
        "executor and attach it for visual verification.",
        {
            "view": _s("camera: iso|front|top|right (default iso)"),
            "step": _i("limit to parts placed up to this step (0 = all)"),
            "each_step": _b(
                "render EVERY step state in one call (per-step build "
                "progression) — preferred for reviews over looping step renders"
            ),
        },
        [],
    ),
    "check_collisions": _fn(
        "check_collisions",
        "manifold3d boolean intersection check — either for one part's "
        "current transform or all placed pairs.",
        {"part_id": _s("check only this part (default: all pairs)")},
        [],
    ),
    "validate_assembly_geometry": _fn(
        "validate_assembly_geometry",
        "Geometry audit: joint gaps + normal alignment for every recorded "
        "joint — the numbers review scores on.",
        {},
        [],
    ),
    "validate_assembly_completeness": _fn(
        "validate_assembly_completeness",
        "Check every assembly step's required_parts are placed and every "
        "placement happened inside a step — the coverage gate.",
        {},
        [],
    ),
}


def _next_inst_no(existing: list[AssemblyInstance]) -> int:
    """Smallest free ``part#N`` suffix — an unplace frees its number for
    the next placement. Repair loops drifted through dead ids ('elbow#3
    does not exist — placed: #1' while the agent kept quoting #3);
    reissuing the freed id makes the label the agent was told real again
    instead of inventing #4."""
    used = set()
    for i in existing:
        tail = str(i.instance_id or "").rsplit("#", 1)
        if len(tail) == 2 and tail[1].isdigit():
            used.add(int(tail[1]))
    n = 1
    while n in used:
        n += 1
    return n


def _inst_by_id(s: GuideToolSession, inst_id: str) -> AssemblyInstance | None:
    return next((i for i in s.state.assembly.instances if i.instance_id == inst_id), None)


def _insts_of(s: GuideToolSession, pid: str) -> list[AssemblyInstance]:
    return [i for i in s.state.assembly.instances if i.part_id == pid]


def _resolve_inst(s: GuideToolSession, x: str) -> tuple[AssemblyInstance | None, str | None]:
    """Resolve a placed instance by instance_id ("adapter#1") or part_id
    (shortcut when exactly one instance of that part is placed — ambiguous
    ids fail loudly and name the valid instance ids)."""
    inst = _inst_by_id(s, x)
    if inst is not None:
        return inst, None
    # a "part#N" reference to a non-existent instance must NOT silently
    # resolve to a different instance — name the real candidates instead
    if "#" in x:
        siblings = _insts_of(s, x.split("#")[0])
        ids = [i.instance_id for i in siblings]
        return None, (
            f"instance '{x}' does not exist — "
            + (
                f"placed instances of that part: {ids}"
                if ids
                else f"part '{x.split('#')[0]}' has NO placed instances "
                f"(placed now: {[i.instance_id for i in s.state.assembly.instances]})"
            )
        )
    insts = _insts_of(s, x)
    if len(insts) == 1:
        return insts[0], None
    if insts:
        ids = [i.instance_id for i in insts]
        return None, f"'{x}' has {len(insts)} placed instances — pass instance_id: {ids}"
    placed = [i.instance_id for i in s.state.assembly.instances][:15]
    return None, f"no placed instance '{x}' — placed: {placed}"


def _name_index(s: GuideToolSession) -> dict[str, str]:
    index = {_norm2(p.name): p.id for p in s.state.parts}
    index.update({_norm2(p.id): p.id for p in s.state.parts})
    # upload filenames are identifiers too — steps name parts after the
    # CAD asset ("Elbow_90deg_RN22_socket_to_spigot"), which shares no
    # tokens with the manual's display name ("Rohrbogen Muffe/Spitzende")
    for p in s.state.parts:
        stem = Path(str(p.mesh_path or "")).stem
        stem = re.sub(r"^[0-9a-f-]{8,}__", "", stem)  # asset-uuid prefix
        stem = re.sub(r"_mm$", "", stem)
        if stem:
            index.setdefault(_norm2(stem), p.id)
    return index


def _exact_lookup(s: GuideToolSession, name: str) -> str | None:
    """The exact resolution tier, canonically: a declared alias, registered
    name, id or filename stem equal up to whitespace/punctuation. Manuals
    are internally inconsistent about digit spacing ('DN 22' in the parts
    list, 'DN22' in step texts) and repair missions copy whichever surface
    spelling they meet first — exact-match on the raw normalized form made
    correct declarations invisible to the coverage lint (heatpump run 1:
    two repair cycles died on one space). Keys stay in surface form for
    containment/evidence consumers; only the equality comparison canonicalizes."""
    canon = _squash(name)
    if not canon:
        return None
    # first-hit iteration — mirrors the store/index precedence exactly
    # (aliases before registrations, earliest registration wins inside the
    # index's setdefault semantics). A squash collision between two
    # declarations on DIFFERENT parts is an agent-made ambiguity; resolution
    # stays deterministic in insertion order either way.
    for k, pid in s._aliases_store.items():
        if _squash(k) == canon:
            return pid
    for k, pid in _name_index(s).items():
        if _squash(k) == canon:
            return pid
    return None


def _part_err(s: GuideToolSession) -> str:
    ids = [p.id for p in s.state.parts][:15]
    return f"part not found — valid part_ids: {ids}"


def _part_ref(s: GuideToolSession, ref: Any) -> Any:
    """Resolve a part argument that may be a part id OR an instance id —
    agents iterating list_parts' `instances` pass 'pipe_l500#1' where a
    part id is expected (observed: 4x get_part_features error-streak). The
    intent is unambiguous — the instance's part — so resolve it instead of
    erroring."""
    ref = str(ref or "")
    part = s.state.part_by_id(ref)
    if part is not None:
        return part
    inst = _inst_by_id(s, ref)
    if inst is not None:
        return s.state.part_by_id(inst.part_id)
    return None


def _host_part_id(s: GuideToolSession) -> str | None:
    """The largest-bbox registered part — the assembly's host/base. In a
    multi-match target phrase the host name is almost always a locative
    qualifier ("Adapter AM GEHÄUSE" mates to the adapter), so it loses
    ties to any mountable part."""
    vols: list[tuple[float, str]] = []
    for p in s.state.parts:
        if p.bbox_min is None or p.bbox_max is None:
            continue
        vol = float(
            (p.bbox_max[0] - p.bbox_min[0])
            * (p.bbox_max[1] - p.bbox_min[1])
            * (p.bbox_max[2] - p.bbox_min[2])
        )
        vols.append((vol, p.id))
    vols.sort(reverse=True)
    # the host must be a real size outlier — among equal-sized parts the
    # biggest is arbitrary (two elbows tie) and demoting it picks randomly
    if len(vols) >= 2 and vols[0][0] < 3.0 * vols[1][0]:
        return None
    return vols[0][1] if vols else None


def _fuzzy_pid(n: str, cands: list[tuple[str, str]]) -> str | None:
    """Best full-name fuzzy match ≥0.92, or None. The cutoff sits above
    the one-token-swap band (socket→spigot ≈0.91) but below real typos
    (soket→socket ≈0.98); best-of rather than first-hit keeps sibling
    names deterministic."""
    import difflib

    best_pid, best_ratio = None, 0.0
    seen_pid: set[str] = set()
    for k, pid in cands:
        if pid in seen_pid:
            continue
        seen_pid.add(pid)
        r = difflib.SequenceMatcher(None, n, k).ratio()
        if r > best_ratio:
            best_ratio, best_pid = r, pid
    return best_pid if best_pid is not None and best_ratio >= 0.92 else None


_UNRESOLVED = object()  # sentinel: no context word found — keep resolving

# locative phrases attaching a feature noun to a host part —
# 'Anschlussrohr AM Gehäuse', 'Muffe DES Rohrs', 'socket OF the pipe'
_LOCATIVE = re.compile(r"\b(?:am|an|ans|auf|bei|des|dem|den|der|im|in|of|on)\s+", re.IGNORECASE)

# port-configuration counts are part of a fitting's label — '2x außen'
# names the socket-to-socket elbow, never its '1x außen 1x innen' sibling.
# _tokset splits '2x' into '2'+'x' so token overlap cannot see the
# contradiction; the count qualifier must be read on the normalized name.
_COUNT_QUAL = re.compile(r"\d+x\b")


def _resolve_context_ref(s: GuideToolSession, name: str, n: str) -> object:
    """Resolve a reference containing a declared context word.

    Two shapes exist and resolve differently: 'Adapter am Anschlussrohr'
    still names the kit part (the context word is its location), while
    the pure feature form 'oberes Anschlussrohr' denotes a device stub —
    resolvable ONLY through a feature's own binding or by demotion to the
    host. In BOTH shapes qualifier tokens must never guess a kit part:
    'oberes' aliased uniquely to pipe_l500 and bound the casing stub to a
    500mm pipe, spawning phantom premounts. Returns _UNRESOLVED when the
    name carries no context word at all."""
    from kiara.guide.part_tools import _context_tokens, _sig

    ctx_toks = _context_tokens(s, name)
    if not ctx_toks:
        return _UNRESOLVED
    residual = n
    for c in ctx_toks:
        residual = residual.replace(_norm2(c), " ")
    residual = " ".join(residual.split())
    if residual:
        hits = [
            (k, pid, k in residual)
            for k, pid in list(s._aliases_store.items()) + list(_name_index(s).items())
            if len(k) >= 3
            and (k in residual or residual in k)
            and _sig(k)[0] != "other"  # only category-bearing nouns bind
        ]
        rid = _pick_resolution(s, name, hits, [])
        if rid:
            return rid
    pids = {
        p
        for c in ctx_toks
        if (p := _exact_lookup(s, c))
    }
    if len(pids) > 1:
        _record_ambiguous(s, name, pids)
        return None
    if pids:
        return pids.pop()
    # a '(Schritt N)' pin is provenance — it must resolve what that step
    # placed, not be masked by host demotion (None lets _resolve_part's
    # pinned-step path run)
    from kiara.guide.preassembly import _STEP_REF

    if _STEP_REF.search(name):
        return None
    # unbound context feature — the stub belongs to the device itself
    return _host_part_id(s)


def _resolve_name(s: GuideToolSession, name: str, context: str = "", _depth: int = 0) -> str | None:
    """Resolve a manual label to a part id: alias → exact name/id →
    containment. Manuals attach qualifiers to part names ("Gehäuse, linker
    oberer Anschluss", "Adapter links oben") — containment on the LONGEST
    matching alias/name keeps that usable instead of collapsing to free
    placement. ``context`` (e.g. the parent step text) breaks token ties:
    "Anschluss 2x außen" matches both elbow names equally, but the step's
    "(Muffe auf Muffe)" confirms which one's tokens are actually meant."""
    n = _norm2(name)
    if not n:
        return None
    hit = _exact_lookup(s, name)
    if hit:
        return hit
    ctx_hit = _resolve_context_ref(s, name, n)
    if ctx_hit is not _UNRESOLVED:
        return ctx_hit
    cands = list(s._aliases_store.items()) + list(_name_index(s).items())
    # typo-robust match for long names — registered part names come from
    # upload filenames and carry the SOURCE'S typos ("soket_to_socket");
    # the plan spells the word correctly and then ties against the wrong
    # sibling name on token overlap. A high-ratio fuzzy hit on the whole
    # normalized name is stronger evidence than token ties.
    if len(n) >= 12:
        hit = _fuzzy_pid(n, cands)
        if hit:
            return hit
    # keys shorter than 3 chars would containment-match almost anything.
    # Direction matters: a registered name CONTAINED IN the query means
    # the query is more specific — the longest such key legitimately
    # disambiguates. The QUERY contained in several registered names
    # means the name is more generic than the parts ('rohrbogen'
    # substring-matches BOTH elbow kinds) — picking the longest name was
    # an arbitrary guess that bound the wrong elbow kind.
    hits = [(k, pid, k in n) for k, pid in cands if len(k) >= 3 and (k in n or n in k)]
    # token-overlap fallback: feature phrases ("Rohrbogen am linken
    # Anschluss", "vertikales Rohr 500mm") share a part's distinctive
    # tokens even with no alias/containment — ≥2 shared tokens keeps it
    # specific, longest key breaks ties toward the richer name. A SINGLE
    # shared token also resolves when it's distinctive — used by exactly
    # one part ("Gehäuse" in "linker oberer Anschluss am Gehäuse");
    # generic tokens shared by several parts ("rohr") still need 2 hits.
    nt = _tokset(n)
    ctx = _tokset(context)
    tok_owners: dict[str, set[str]] = {}
    for k, pid in cands:
        for t in _tokset(k):
            tok_owners.setdefault(t, set()).add(pid)
    scored = []
    from kiara.guide.part_tools import _sig

    name_cat, _ = _sig(name)
    q_counts = set(_COUNT_QUAL.findall(n))
    for k, pid in cands:
        shared = _tokset(k) & nt
        overlap = len(shared)
        if overlap < 2 and not any(len(tok_owners.get(t, set())) == 1 for t in shared):
            continue
        # count-qualifier contradiction vetoes: 'Rohrbogen 2x außen' can
        # never name the part registered '1x außen 1x innen' — the shared
        # 'außen' token otherwise wins the overlap and binds the wrong
        # sibling kind (observed: bridge elbows bound to the 1x kind)
        k_counts = set(_COUNT_QUAL.findall(k))
        if q_counts and k_counts and not q_counts <= k_counts:
            continue
        # category guard on token matches: shared size tokens ("dn22")
        # must not map a fitting name onto a pipe part — 'Adapter DN22'
        # resolved to pipe_l70 in the two-pipes run and sent the agent
        # hunting nonexistent adapter targets
        if name_cat != "other":
            part = s.state.part_by_id(pid)
            pcat, _ = _sig(f"{part.name} {part.id}" if part else k)
            if pcat != "other" and pcat != name_cat:
                continue
        # context confirms distinctive tokens: "Anschluss 2x außen" ties
        # on rohrbogen/dn/22 for both elbows — the step's "(Muffe auf
        # Muffe)" leaves spitzende's token UNCONFIRMED → fewer unconfirmed
        # tokens = the meant part. Bare names keep longest-key.
        tie = -len(_tokset(k) - nt - ctx) if ctx else 0
        scored.append((overlap, tie, len(k), pid))
    pid = _pick_resolution(s, name, hits, scored)
    if pid or _depth:
        return pid
    return _feature_of_host_pid(s, name, context)


def _feature_of_host_pid(s: GuideToolSession, name: str, context: str) -> str | None:
    """'<head> am/des/of <host>' names a feature living ON a host part —
    'linkes oberes Anschlussrohr am Gehäuse' is the casing's premounted
    stub, not one of the two kit pipes (the pipe-category head killed
    the casing token, resolved to None, and preassembly cascade-failed
    every target in the run).

    The head decides: tokens that also appear in registered part names
    mean the head names a real kit kind ('Rohr am Anschluss' = a pipe
    instance — positional machinery must pick which one, so we leave it
    unresolved rather than flipping to the host). A head sharing NO
    token with any registered name is a feature noun ('Anschlussrohr',
    'Seite', 'Stutzen') — it can't denote a kit part, so the resolved
    host is the mate target. This is the same conclusion a
    mark_context_part declaration produces, derived from the
    attachment phrase when the model skipped the declaration."""
    n = _norm2(name)
    name_toks = {t for p in s.state.parts for t in _tokset(_norm2(f"{p.name} {p.id}"))}
    for m in _LOCATIVE.finditer(n):
        tail = n[m.end() :].strip()
        if len(tail) < 3:
            continue
        host_pid = _resolve_name(s, tail, context, 1)
        if not host_pid:
            continue
        head = n[: m.start()].strip()
        if _tokset(head) & name_toks:
            # the head names a real kit kind — an ambiguous or
            # positional ref; the normal machinery must decide
            continue
        return host_pid
    return None


def _record_ambiguous(s: GuideToolSession, name: str, pids: set[str]) -> None:
    """A tie between different parts is a finding, not a guess."""
    amb = getattr(s, "_ambiguous", None)
    if amb is None:
        amb = s._ambiguous = {}
    amb.setdefault(name, sorted(pids))


def _pick_resolution(
    s: GuideToolSession,
    name: str,
    hits: list[tuple[str, str, bool]],
    scored: list[tuple[int, int, int, str]],
) -> str | None:
    """Choose among containment/token candidates — ambiguity returns None
    and is recorded for the plan lint to surface."""
    # host demotion: a target phrase naming BOTH the biggest part and a
    # mountable one mates to the mountable — "Adapter am Gehäuse" means
    # the adapter, the casing is just where it sits. Only applies with a
    # real alternative: a phrase naming ONLY the host still resolves to it
    host = _host_part_id(s)
    matched = {pid for _, pid, _ in hits} | {t[3] for t in scored}
    if host and host in matched and len(matched) > 1:
        hits = [h for h in hits if h[1] != host]
        scored = [t for t in scored if t[3] != host]
    hits_in = [(k, pid) for k, pid, is_in in hits if is_in]
    hits_n = [(k, pid) for k, pid, is_in in hits if not is_in]
    if hits_in:
        # query contains the full registered name — longest key is the
        # most specific match; a tie between DIFFERENT parts is ambiguous
        top = max(len(k) for k, _ in hits_in)
        tied = {pid for k, pid in hits_in if len(k) == top}
        if len(tied) > 1:
            _record_ambiguous(s, name, tied)
            return None
        return max(hits_in, key=lambda kv: len(kv[0]))[1]
    # positional evidence before fuzzy/token scoring: "Rohrbogen am
    # rechten unteren Anschluss" names the elbow placed in a rechts+unten
    # step — a sibling's incidental token match ('anschluss' happens to
    # sit in ONE registered name) must not pick the upper bridge elbow.
    # The candidate set is the whole kind-family of the scored/hit pids:
    # the ref is "the <kind> at <side>", every same-kind sibling competes
    side_pids = {t[3] for t in scored} | {pid for _, pid in hits_n}
    if side_pids:
        from kiara.guide.part_tools import _sig

        name_cat, _ = _sig(name)
        if name_cat != "other":
            side_pids |= {p.id for p in s.state.parts if _sig(f"{p.name} {p.id}")[0] == name_cat}
    if len(side_pids) > 1:
        # numeric model tokens are identity, not position: "l = 70 mm"
        # can never mean the 500mm sibling — resolve on numeric coverage
        # BEFORE positional evidence (the sibling's own placement step
        # legitimately carries the same side words and would win otherwise)
        side_pids = _narrow_by_numerics(s, name, side_pids)
        if len(side_pids) == 1:
            return side_pids.pop()
    if len(side_pids) > 1:
        pick = _ref_side_disambiguate(s, name, side_pids)
        if pick:
            return pick
    if hits_n:
        # the query is a generic substring of registered names — more
        # than one part id means genuine ambiguity, never a guess
        pids = {pid for _, pid in hits_n}
        if len(pids) > 1:
            _record_ambiguous(s, name, pids)
            return None
        return hits_n[0][1]
    if scored:
        best = max(scored)
        tied = {t[3] for t in scored if t[:3] == best[:3]}
        if len(tied) > 1:
            _record_ambiguous(s, name, tied)
            return None
        return best[3]
    return None


def _narrow_by_numerics(s: GuideToolSession, name: str, pids: set[str]) -> set[str]:
    """Restrict candidates to those covering the ref's numeric tokens —
    'l = 70 mm' can never mean the 500mm sibling. Model numbers are
    identity, not position, so this runs before positional evidence."""
    ref_nums = {t for t in _tokset(name) if any(c.isdigit() for c in t)}

    def _cover(pid: str) -> int:
        p = s.state.part_by_id(pid)
        ptoks = _tokset(f"{p.name} {p.id}") if p else set()
        return len(ref_nums & {t for t in ptoks if any(c.isdigit() for c in t)})

    cov = {pid: _cover(pid) for pid in pids}
    best = max(cov.values(), default=0)
    if best <= 0:
        return pids
    return {pid for pid, c in cov.items() if c == best}


def _ref_side_disambiguate(s: GuideToolSession, name: str, pids: set[str]) -> str | None:
    """Side words in a reference pin WHICH of the tied parts is meant:
    "Rohrbogen am rechten unteren Anschluss" — both elbow kinds tie on
    rohrbogen/anschluss, but only the spigot elbow is placed in a
    'rechts unten' step. A candidate wins when ONE of its placement
    steps' side signature covers the reference's full signature; a
    unique winner resolves, else the tie stands."""
    if getattr(s, "_in_side_disamb", False):
        return None
    from kiara.guide.preassembly import _side_words

    ref_sides = _side_words(name)
    if not ref_sides:
        return None
    try:
        s._in_side_disamb = True
        winners: set[str] = set()
        for pid in pids:
            for st in s.state.steps:
                placed_here = any(
                    (ss.part_pid or _resolve_name(s, str(ss.part or ""), st.text)) == pid
                    for ss in st.sub_steps
                )
                if not placed_here:
                    placed_here = any(
                        _resolve_name(s, n, st.text) == pid for n in st.required_parts
                    )
                if placed_here and ref_sides <= _side_words(f"{st.title} {st.text}"):
                    winners.add(pid)
                    break
        return winners.pop() if len(winners) == 1 else None
    finally:
        s._in_side_disamb = False


def _tokset(text: str) -> set[str]:
    """Content tokens (letters / digit-runs) of a normalized name."""
    return {t for t in re.findall(r"[a-zäöüß]+|\d+", _norm2(text)) if len(t) >= 2 or t.isdigit()}


# sub_step actions that consume a NEW part occurrence — orient/check inspect
# or adjust an already-placed instance and must not inflate the count
_PLACE_ACTIONS = {"place", "attach", "insert", "fasten", "mount"}


def _step_requirements(s: GuideToolSession) -> dict[int, dict[str, int]]:
    """Per-step required instance counts: {step_no: {part_id: n}}. Each
    placement sub-step names one occurrence of a part; steps without
    sub-steps fall back to required_parts occurrences (1 per name)."""
    reqs: dict[int, dict[str, int]] = {}
    for st in s.state.steps:
        if st.action_type != "assembly":
            continue
        counts: dict[str, int] = {}
        for ss in st.sub_steps:
            if ss.action not in _PLACE_ACTIONS:
                continue
            # the canonical binding (planlint.canonicalize_refs) is the
            # identity when present — the step prose context stays the
            # fallback for plans authored before binding existed
            pid = ss.part_pid or _resolve_name(
                s, ss.part, context=f"{ss.text or ''} {st.text} {st.title}"
            )
            if pid:
                counts[pid] = counts.get(pid, 0) + 1
        if not counts:
            for n in st.required_parts:
                pid = _resolve_name(s, n, context=f"{st.text} {st.title}")
                counts[pid or _norm2(n) + " (unresolved)"] = (
                    counts.get(pid or _norm2(n) + " (unresolved)", 0) + 1
                )
        reqs[st.number] = counts
    return reqs


def _completeness_issues(s: GuideToolSession) -> list[str]:
    """Every instance a step requires must exist — per-step counting, a part
    placed once does NOT satisfy later steps that need their own copy."""
    issues: list[str] = []
    # a committed bridge joint's moving instance also covers the absorbed
    # leg sub-step ("freie Muffe aufs Rohr") — one physical instance can
    # satisfy two placement substeps when the second names a mate, not a
    # new occurrence
    legs: dict[tuple[int, str], int] = {}
    for j in s.state.assembly.joints:
        if j.get("bridge"):
            key = (int(j.get("step", 0)), str(j.get("moving_part") or ""))
            legs[key] = legs.get(key, 0) + 1
    for st_no, counts in _step_requirements(s).items():
        for pid, need in counts.items():
            have = sum(
                1
                for i in s.state.assembly.instances
                if i.placed_in_step == st_no and i.part_id == pid
            ) + legs.get((st_no, pid), 0)
            if have < need:
                msg = f"step {st_no}: '{pid}' needs {need} instance(s), has {have}"
                if pid.endswith(" (unresolved)"):
                    msg += (
                        " — the name matches no registered part: "
                        "alias_part it onto a registered part or "
                        "update_step to drop it from required_parts"
                    )
                issues.append(msg)
    # every step TARGET resolving to a registered part needs a placed
    # instance — a fitting cannot joint onto a host the plan referenced
    # but nobody placed (heatpump run: steps targeted the casing, it
    # stayed unplaced, the adapter→casing joint became impossible and the
    # fittings grew as a detached pipe tree). A host is reference
    # geometry, not an optional part.
    placed_parts = {i.part_id for i in s.state.assembly.instances}
    seen_target_issues: set[str] = set()
    for st in s.state.steps:
        if st.action_type != "assembly":
            continue
        for ss in st.sub_steps:
            for nm, bound in ((ss.target, ss.target_pid), (ss.target2, ss.target2_pid)):
                pid = bound or _resolve_name(s, nm, context=f"{ss.text or ''} {st.text} {st.title}")
                if pid and pid not in placed_parts and pid not in seen_target_issues:
                    seen_target_issues.add(pid)
                    issues.append(
                        f"step {st.number}: target '{nm}' resolves to "
                        f"'{pid}' but no instance of it is placed — place "
                        "it first (the host is reference geometry, "
                        "not optional)"
                    )
    if not s.state.assembly.instances:
        issues.append("no parts placed at all")
    return issues


def _named_port(s: GuideToolSession, part_id: str, name: Any) -> Any:
    part = s.state.part_by_id(part_id)
    if part is None:
        return None
    return next((p for p in part.ports if p.name == name), None)


def _placed_bboxes(s: GuideToolSession) -> list[dict[str, Any]]:
    out = []
    for inst in s.state.assembly.instances:
        part = s.state.part_by_id(inst.part_id)
        if part is None:
            continue
        mn, mx = solver.transform_bbox(part, inst.transform)
        out.append(
            {
                "instance_id": inst.instance_id,
                "part_id": inst.part_id,
                "bbox_min_world": mn,
                "bbox_max_world": mx,
            }
        )
    return out


def _scene(s: GuideToolSession) -> gscene.Scene:
    sc = getattr(s, "_scene_cache", None)
    if sc is None:
        sc = gscene.Scene()
        for inst in s.state.assembly.instances:
            part = s.state.part_by_id(inst.part_id)
            if part is not None and part.mesh_path:
                sc.add(inst.instance_id or inst.part_id, part.mesh_path, inst.transform)
        s._scene_cache = sc
    return sc


def _cache_candidates(s: GuideToolSession, cands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for c in cands:
        cid = uuid.uuid4().hex[:12]
        s._preview_cache[cid] = c
        row = {k: v for k, v in c.items() if k != "transform"}
        row["orientation"] = _orientation_label(c.get("normal_dot"))
        row["candidate_id"] = cid
        out.append(row)
    # bound the cache
    while len(s._preview_cache) > _PREVIEW_TTL:
        s._preview_cache.pop(next(iter(s._preview_cache)))
    return out


def _consumed_ports(s: GuideToolSession, inst: Any) -> set[str]:
    """Port names already joined on this instance — as the fixed side OR
    as the moving side of a joint. A consumed port is a dead end: every
    candidate/suggestion path must exclude it or the fix-up output sends
    the agent back into the exact sink it just escaped."""
    return {
        str(j.get("fixed_port"))
        for j in s.state.assembly.joints
        if j.get("fixed_instance") == inst.instance_id
        or (not j.get("fixed_instance") and j.get("fixed_part") == inst.part_id)
    } | {
        str(j.get("moving_port"))
        for j in s.state.assembly.joints
        if j.get("moving_instance") == inst.instance_id
    }


def _consumed_by(s: GuideToolSession, inst: Any) -> dict[str, str]:
    """Port → the mate holding it — 'consumed' alone cannot distinguish a
    correct joint from the port theft that starved a declared mate."""
    out: dict[str, str] = {}
    for j in s.state.assembly.joints:
        if j.get("fixed_instance") == inst.instance_id or (
            not j.get("fixed_instance") and j.get("fixed_part") == inst.part_id
        ):
            out.setdefault(
                str(j.get("fixed_port")),
                f"step {j.get('step')}: {j.get('moving_instance') or j.get('moving_part')}",
            )
        if j.get("moving_instance") == inst.instance_id:
            out.setdefault(
                str(j.get("moving_port")),
                f"step {j.get('step')}: {j.get('fixed_instance') or j.get('fixed_part')}",
            )
    return out


async def find_matching_ports(s: GuideToolSession, a: dict[str, Any]) -> dict[str, Any]:
    moving = _part_ref(s, a.get("part_id", ""))
    fixed_inst, err = _resolve_inst(s, str(a.get("target_part_id", "")))
    if moving is None or fixed_inst is None:
        return {"ok": False, "error": err or _part_err(s)}
    fixed = s.state.part_by_id(fixed_inst.part_id)
    if fixed is None:
        return {"ok": False, "error": _part_err(s)}
    used = _consumed_ports(s, fixed_inst)
    cands = solver.find_matching_ports(moving, fixed, used_fixed_ports=used, include_mismatch=True)
    if not cands:
        return {
            "ok": True,
            "candidates": [],
            "note": "no compatible port pairs — use solve_free_preview or "
            "solve_env_preview for bbox placement",
        }
    # ports that already ate _DEAD_PAIR_CAP all-rejected previews stay in
    # the ranking (they may be the plan's true pair) but must be flagged —
    # an unflagged top score just redirects the model into a measured sink
    dead = _dead_fixed_ports(s, fixed_inst)
    for c in cands:
        fp = str(c.get("target_port") or c.get("fixed_port") or "")
        if fp in dead:
            c["dead_end"] = True
    out: dict[str, Any] = {
        "ok": True,
        "candidates": cands[:8],
        "moving_ports": [p.model_dump() for p in moving.ports][:10],
    }
    if dead:
        out["dead_fixed_ports"] = sorted(dead)
    # the intended pair up front — candidates are already compatibility-
    # ranked; the first one whose fixed port is still free is the pair the
    # plan means. Spelling it out kills the "agent combines ports ad hoc"
    # failure mode observed in repair loops.
    for c in cands:
        fp = str(c.get("target_port") or c.get("fixed_port") or "")
        if fp and fp not in used and fp not in dead:
            pair = {
                "moving_port": c.get("moving_port"),
                "target_port": fp,
                "target_instance": fixed_inst.instance_id,
                "port_loc": c.get("port_loc") or c.get("fixed_loc"),
            }
            # operator-relative side of the fixed port in WORLD space —
            # 'linker oberer Anschluss' must bind to the operator-left port
            # deterministically, not to whichever X sign the agent guesses
            side = _fixed_port_world_side(s, fixed, fixed_inst, fp)
            if side:
                pair["world_side"] = side
            out["suggested_pair"] = pair
            break
    return out


def _fixed_port_world_side(
    s: GuideToolSession, fixed: Any, fixed_inst: Any, port_name: str
) -> str | None:
    """Operator-view side of a fixed port's world position, measured
    against the fixed instance's own world bbox centre."""
    port = next((p for p in fixed.ports if p.name == port_name), None)
    if port is None or fixed_inst.transform is None:
        return None
    t = np.asarray(fixed_inst.transform, dtype=float).reshape(4, 4)
    pw = t[0:3, 0:3] @ np.asarray(port.pos, dtype=float) + t[0:3, 3]
    mn, mx = solver.world_bbox(
        np.asarray(fixed.bbox_min, dtype=float),
        np.asarray(fixed.bbox_max, dtype=float),
        t,
    )
    return solver.operator_side_label(pw, (mn + mx) / 2.0)


async def solve_attachment_preview(s: GuideToolSession, a: dict[str, Any]) -> dict[str, Any]:
    moving = _part_ref(s, a.get("part_id", ""))
    fixed_inst, err = _resolve_inst(s, str(a.get("target_part_id", "")))
    if moving is None or fixed_inst is None:
        return {"ok": False, "error": err or _part_err(s)}
    fixed = s.state.part_by_id(fixed_inst.part_id)
    if fixed is None:
        return {"ok": False, "error": _part_err(s)}
    cands = _attachment_candidates(s, a, moving, fixed, fixed_inst)
    if not cands:
        return _no_cand_err(s, moving, fixed, fixed_inst)
    # collision-check each candidate against the placed set; also expose the
    # burial fraction so the LLM can prefer a candidate whose body stays
    # OUTSIDE foreign parts instead of discovering the sink only at commit
    _annotate_candidates(s, _scene(s), cands, moving, fixed, fixed_inst)
    gvec, gspec = _grow_dir_hint(s, a)
    ovec, ospec = _out_dir_hint(s, a, moving)
    _rank_candidates(s, a, cands, moving, fixed, fixed_inst, gvec, gspec, ovec, ospec)
    slim = _cache_candidates(s, cands)
    out: dict[str, Any] = {
        "ok": True,
        "candidates": slim,
        "note": "pass one candidate_id to place_instance — candidates with "
        "geometry_ok=false are pre-rejected (buried/swallowing); pick a "
        "geometry_ok=true candidate or a different port pair",
    }
    # one decisive recommendation — the agent's job is choosing the JOINT,
    # not diffing a table of roll variants. The first geometry_ok row is
    # already the ranked winner (direction > out-port > gap).
    top = next((c for c in slim if c.get("geometry_ok")), None)
    if top:
        why = [f"gap {top.get('joint_gap_mm', 0):.2f}mm"]
        if top.get("dir_match") is not None:
            why.append(f"growth match {top['dir_match']:.2f}")
        if top.get("out_dir_match") is not None:
            why.append(f"free-port faces follower {top['out_dir_match']:.2f}")
        out["recommended"] = {
            "candidate_id": top["candidate_id"],
            "why": ", ".join(why),
            "note": "the intended mate — pass this id to place_instance "
            "unless the render proves it wrong",
        }
    if gspec:
        hint_txt = f"grow_dir '{gspec}'"
        if gvec is not None:
            hint_txt += f" {[round(v, 2) for v in gvec]}"
        out["grow_dir"] = hint_txt + " — prefer high dir_match"
    if ospec:
        out["out_dir"] = (
            f"next part grows '{ospec}'"
            + (f" {[round(v, 2) for v in ovec]}" if ovec is not None else "")
            + " — prefer high out_dir_match (free port faces the follower)"
        )
    if not any(c["geometry_ok"] for c in cands):
        _add_alternative_pairs(out, s, moving, fixed, fixed_inst, a)
        # a gap identical across every candidate of the pair is a
        # structural offset, not probe luck — most often the FIXED
        # instance itself sits wrong (e.g. re-placed without a port
        # mate). Say so or the model keeps re-probing ports it cannot fix
        gaps = {round(float(c.get("joint_gap_mm") or 0.0), 2) for c in cands if c.get("transform")}
        if len(gaps) == 1:
            out["fixed_instance_hint"] = (
                f"every candidate sits {gaps.pop():.1f}mm off — constant "
                "gap means the pair's frames never meet: check whether "
                f"'{fixed_inst.instance_id}' itself is placed correctly "
                "before re-probing ports"
            )
    return out


def _annotate_candidates(
    s: GuideToolSession,
    sc: Any,
    cands: list[dict[str, Any]],
    moving: Any,
    fixed: Any,
    fixed_inst: Any,
) -> None:
    """Per-candidate collision + burial annotation: flags collision_free,
    buried/swallow fractions, and folds the commit gates into geometry_ok
    so the agent only ever sees viable candidates ranked on top."""
    for c in cands:
        c["fixed_part"] = fixed.id
        c["fixed_instance"] = fixed_inst.instance_id
        if moving.mesh_path:
            rep = sc.collision_report(moving.id, moving.mesh_path, c["transform"])
            c["collision_free"] = rep["ok"]
            c["collisions"] = rep["collisions"][:3]
        bf, bh, sf, si = _candidate_burial(s, moving, c)
        if bf > 0.05:
            c["buried_frac"] = round(bf, 2)
            c["buried_in"] = bh
        if sf > 0.05 and moving.id != _host_part_id(s):
            c["swallow_frac"] = round(sf, 2)
            c["swallows"] = si
        # the commit gates (buried >0.45, swallow >0.6) reject these at
        # place_instance — fold them into geometry_ok NOW so the agent
        # only ever sees viable candidates ranked on top; committing a
        # buried candidate is deterministic rejection, not a choice
        if bf > 0.45:
            c["geometry_ok"] = False
            c["rejected_reason"] = f"mates the body {round(bf * 100)}% inside foreign '{bh}'"
        elif sf > 0.6 and moving.id != _host_part_id(s):
            c["geometry_ok"] = False
            c["rejected_reason"] = f"lands on top of '{si}' ({round(sf * 100)}% enveloped)"


def _attachment_candidates(
    s: GuideToolSession,
    a: dict[str, Any],
    moving: Any,
    fixed: Any,
    fixed_inst: Any,
) -> list[dict[str, Any]]:
    """Default-snap candidates plus the analytic cardinal rolls: a
    multi-mouth fitting's roll DOF carries 'socket faces up', which the
    solver baseline + 4 snaps rarely includes."""
    tf = fixed_inst.transform or solver.identity_transform()
    mp_name, fp_name = str(a.get("moving_port", "")), str(a.get("target_port", ""))
    return solver.solve_attachment(
        moving, mp_name, fixed, tf, fp_name
    ) + solver.cardinal_roll_candidates(moving, mp_name, fixed, tf, fp_name)


def _rank_candidates(
    s: GuideToolSession,
    a: dict[str, Any],
    cands: list[dict[str, Any]],
    moving: Any,
    fixed: Any,
    fixed_inst: Any,
    gvec: Any,
    gspec: str,
    ovec: Any,
    ospec: str,
) -> None:
    """Direction-aware candidate ordering (in place).

    ``dir_match`` — the moving body's growth direction vs the step text
    ("vertikal nach unten"). ``out_dir_match`` — the direction of this
    part's best FREE port vs where the NEXT part grows: a 90° elbow's
    free socket must face the "vertikale Röhre" coming after it — the
    roll chosen HERE is where verticality is actually decided (a pipe
    seated in a socket has no roll freedom left). Geometry verdicts
    always outrank both; the hints only order legal candidates."""
    ft = fixed_inst.transform or solver.identity_transform()
    for c in cands:
        if gspec:
            gdir = solver.candidate_grow_dir(
                moving, c["transform"], fixed, ft, str(a.get("target_port", ""))
            )
            c["dir_match"] = round(solver.grow_dir_score(gdir, gspec, gvec), 3)
        if ospec:
            mt = np.asarray(c["transform"], dtype=float).reshape(4, 4)
            best = 0.0
            for p in moving.ports:
                if p.name == str(a.get("moving_port", "")):
                    continue
                wa = mt[0:3, 0:3] @ np.asarray(p.axis, dtype=float)
                n = float(np.linalg.norm(wa))
                if n > 1e-6:
                    best = max(best, solver.grow_dir_score(wa / n, ospec, ovec))
            c["out_dir_match"] = round(best, 3)
    cands.sort(
        key=lambda c: (
            not c["geometry_ok"],
            -(c.get("out_dir_match") or 0.5),
            -(c.get("dir_match") or 0.5),
            c.get("joint_gap_mm") or 0.0,
        )
    )


def _out_dir_hint(s: GuideToolSession, a: dict[str, Any], moving: Any) -> tuple[Any, str]:
    """Direction the NEXT part grows — found on the first sub_step AFTER
    the current one (plan order) that targets the moving part. Its text
    describes the follow-on part's insertion ("unteren Seite in die
    Muffe" → the follower grows +z), which is exactly where THIS part's
    free port must face. Only sub_steps after (step, substep_idx) count —
    earlier mates don't constrain this fitting's remaining sockets."""
    step_no = int(a.get("step") or 0)
    ss_idx = int(a.get("substep_idx") or 0)
    if not step_no:
        return None, ""
    for st in sorted(s.state.steps, key=lambda x: x.number):
        for i, ss in enumerate(st.sub_steps):
            if (st.number, i) <= (step_no, ss_idx):
                continue
            refs = (
                (ss.target or "").split("(")[0].strip(),
                (ss.target2 or "").split("(")[0].strip(),
                # canonicalized bindings reach refs that name the part
                # descriptively ("die freie Öffnung des Rohrbogens") —
                # without them the follower's direction never reaches the
                # roll choice here
                str(getattr(ss, "target_pid", "") or ""),
                str(getattr(ss, "target2_pid", "") or ""),
            )
            if moving.id not in refs:
                continue
            vec, spec = solver.direction_hint(ss.text or "")
            if spec:
                return vec, spec
            return None, ""  # targeted mate without direction words — no hint
    return _sibling_out_hint(s, moving)


def _sibling_out_hint(s: GuideToolSession, moving: Any) -> tuple[Any, str]:
    """Free-port direction of an already-placed instance of the SAME part.
    A parallel pair of elbows has parallel free sockets — the sibling's
    proven roll is the strongest roll hint available."""
    for inst in s.state.assembly.instances:
        if inst.part_id != moving.id or inst.transform is None:
            continue
        j = next(
            (
                x
                for x in s.state.assembly.joints
                if str(x.get("fixed_instance")) == inst.instance_id
            ),
            None,
        )
        pname = (j or {}).get("fixed_port")
        p = next((p for p in moving.ports if p.name == pname), None)
        if p is None:
            continue
        mt = np.asarray(inst.transform, dtype=float).reshape(4, 4)
        wa = mt[0:3, 0:3] @ np.asarray(p.axis, dtype=float)
        n = float(np.linalg.norm(wa))
        if n > 1e-6:
            return wa / n, "dir"
    return None, ""


def _sibling_dir_hint(s: GuideToolSession, pid: str) -> tuple[Any, str]:
    """Growth vector of an already-placed instance of the SAME part —
    repeated fittings in a manual are almost always a parallel pair (two
    vertical pipes, two symmetric rails). The sibling's measured growth
    (fixed-port → body-centre direction) beats any text inference: the
    first copy's proven build becomes the second copy's hint."""
    insts = {i.instance_id: i for i in s.state.assembly.instances}
    for inst in s.state.assembly.instances:
        if inst.part_id != pid or inst.transform is None:
            continue
        j = next(
            (
                x
                for x in s.state.assembly.joints
                if str(x.get("moving_instance")) == inst.instance_id
            ),
            None,
        )
        fi = insts.get(str(j.get("fixed_instance"))) if j else None
        fp_part = s.state.part_by_id(fi.part_id) if fi else None
        fp = next(
            (
                p
                for p in (fp_part.ports if fp_part else [])
                if p.name == (j or {}).get("fixed_port")
            ),
            None,
        )
        part = s.state.part_by_id(pid)
        if not (fi and fi.transform and fp and part):
            continue
        ft = np.asarray(fi.transform, dtype=float).reshape(4, 4)
        port_w = ft[0:3, 0:3] @ np.asarray(fp.pos, dtype=float) + ft[0:3, 3]
        mn, mx = solver.world_bbox(
            part.bbox_min, part.bbox_max, np.asarray(inst.transform, dtype=float)
        )
        d = (mn + mx) / 2.0 - port_w
        n = float(np.linalg.norm(d))
        if n > 1e-6:
            return d / n, "dir"
    return None, ""


def _no_cand_err(s: GuideToolSession, moving: Any, fixed: Any, fixed_inst: Any) -> dict[str, Any]:
    # self-healing error: name the valid ports AND the compatible pairs so
    # the next call succeeds instead of guessing port names blindly
    used = _consumed_ports(s, fixed_inst)
    err_out: dict[str, Any] = {
        "ok": False,
        "error": "no candidates for those port names",
        "moving_ports": [p.name for p in moving.ports],
        "fixed_ports": [p.name for p in fixed.ports],
    }
    if used:
        # durable evidence: a consumed port looks identical to a bad name
        # in the bare port list — the agent re-probed exactly this sink.
        # WHO holds each port decides whether the exhaustion is correct
        # or the theft that starved a declared mate
        err_out["fixed_ports_in_use"] = sorted(used)
        err_out["fixed_ports_consumed_by"] = _consumed_by(s, fixed_inst)
    empty = []
    if not moving.ports:
        empty.append(moving.id)
    if not fixed.ports:
        empty.append(fixed.id)
    if empty:
        err_out["error"] = (
            f"{empty} have no extracted ports — run get_part_features on them first, then retry"
        )
        err_out["next_action"] = f"get_part_features({empty[0]!r})"
        return err_out
    # suggestions must exclude consumed ports — recommending a used port
    # sends the agent straight back into the dead end it just escaped
    auto = solver.find_matching_ports(moving, fixed, used_fixed_ports=used, include_mismatch=True)
    if auto:
        err_out["compatible_pairs"] = auto[:6]
        err_out["hint"] = "retry with moving_port/target_port from compatible_pairs"
    return err_out


def _grow_dir_hint(s: GuideToolSession, a: dict[str, Any]) -> tuple[Any, str]:
    """(vector|None, spec) — direction intent parsed from the referenced
    sub_step (+step) text. No hint when step/substep are absent or the
    prose carries no directional word."""
    st = s.state.step_by_number(int(a.get("step") or 0))
    if st is None:
        return None, ""
    idx = int(a.get("substep_idx") or 0)
    ss_txt = ""
    if 0 <= idx < len(st.sub_steps):
        ss_txt = st.sub_steps[idx].text or ""
    vec, spec = solver.direction_hint(f"{ss_txt} {st.text or ''} {st.title or ''}")
    if spec:
        return vec, spec
    # cross-step evidence: a LATER sub_step on the same part often carries
    # the direction word the placing step lacks ("Rohrbogen auf die linke
    # vertikale Röhre" — the pipe itself was placed two steps earlier).
    # sub_step.part carries the part id, optionally with a "(links)" suffix
    pid = str(a.get("part_id") or "")
    if pid:
        # first hit in plan order wins — the placing sub_step's own
        # end-side phrasing outranks later descriptive mentions
        for st2 in s.state.steps:
            for ss in st2.sub_steps:
                refs = (
                    (ss.part or "").split("(")[0].strip(),
                    (ss.target or "").split("(")[0].strip(),
                    (ss.target2 or "").split("(")[0].strip(),
                )
                if pid not in refs:
                    continue
                vec, spec = solver.direction_hint(ss.text or "")
                if spec:
                    return vec, spec
    return _sibling_dir_hint(s, pid)


def _add_alternative_pairs(
    out: dict[str, Any],
    s: GuideToolSession,
    moving: Any,
    fixed: Any,
    fixed_inst: Any,
    a: dict[str, Any],
) -> None:
    """All candidates for the probed pair are pre-rejected — name the pairs
    that still have a chance so the next call succeeds instead of
    re-probing this sink. Consumed fixed ports are excluded: suggesting a
    port that is already joined just redirects into another dead end.
    Ports already dead-pair-capped this session are excluded for the same
    reason — otherwise the top-ranked suggestion IS the measured sink."""
    used = _consumed_ports(s, fixed_inst)
    auto = solver.find_matching_ports(moving, fixed, used_fixed_ports=used, include_mismatch=True)
    probed = (str(a.get("moving_port", "")), str(a.get("target_port", "")))
    dead = _dead_fixed_ports(s, fixed_inst)
    alt = [
        p
        for p in auto
        if (p.get("moving_port"), p.get("fixed_port")) != probed
        and str(p.get("fixed_port")) not in dead
    ]
    if used:
        out["fixed_ports_in_use"] = sorted(used)
    if dead:
        out["dead_fixed_ports"] = sorted(dead)
    if alt:
        out["alternative_pairs"] = alt[:6]
        out["hint"] = (
            "every candidate for this pair is pre-rejected — retry "
            "solve_attachment_preview with a pair from alternative_pairs; "
            "do NOT re-commit this pair"
        )


def _dead_fixed_ports(s: GuideToolSession, fixed_inst: Any) -> set[str]:
    """Fixed ports on ``fixed_inst`` whose previews hit _DEAD_PAIR_CAP this
    session — the sink the model must stop re-probing. The threshold is the
    GATE's, not 'one failed probe': a single all-rejected preview only
    proves that one moving_port failed — other moving ports on the same
    part may still mate, so exclusion below the cap would hide viable
    pairs. Dead keys hold the RAW target_part_id arg, which may name the
    instance as id, part id or alias — resolve each key and keep ports
    whose target IS this instance."""
    from kiara.guide.session import _DEAD_PAIR_CAP

    dead: set[str] = set()
    for (tgt, port), n in (s._dead_pair_counts or {}).items():
        if n < _DEAD_PAIR_CAP or not port:
            continue
        if tgt == str(fixed_inst.instance_id) or tgt == str(fixed_inst.part_id):
            dead.add(port)
            continue
        inst, _ = _resolve_inst(s, tgt)
        if inst is not None and inst.instance_id == fixed_inst.instance_id:
            dead.add(port)
    return dead


async def solve_free_preview(s: GuideToolSession, a: dict[str, Any]) -> dict[str, Any]:
    part = _part_ref(s, a.get("part_id", ""))
    if part is None:
        return {"ok": False, "error": _part_err(s)}
    t = solver.solve_free_placement(part, _placed_bboxes(s), str(a.get("hint", "")))
    sc = _scene(s)
    rep = (
        sc.collision_report(part.id, part.mesh_path, t)
        if part.mesh_path
        else {"ok": True, "collisions": []}
    )
    cands = [
        {
            "transform": t,
            "hint": str(a.get("hint", "")),
            "collision_free": rep["ok"],
            "collisions": rep["collisions"][:3],
            "joint_gap_mm": None,
            "normal_dot": None,
            "geometry_ok": True,
        }
    ]
    return {"ok": True, "candidates": _cache_candidates(s, cands)}


async def solve_env_preview(s: GuideToolSession, a: dict[str, Any]) -> dict[str, Any]:
    part = _part_ref(s, a.get("part_id", ""))
    if part is None:
        return {"ok": False, "error": _part_err(s)}
    step = s.state.step_by_number(int(a.get("step", 0)))
    text = step.text if step else ""
    t = solver.solve_env_placement(part, _placed_bboxes(s), text)
    sc = _scene(s)
    rep = (
        sc.collision_report(part.id, part.mesh_path, t)
        if part.mesh_path
        else {"ok": True, "collisions": []}
    )
    cands = [
        {
            "transform": t,
            "hint": "env",
            "collision_free": rep["ok"],
            "collisions": rep["collisions"][:3],
            "geometry_ok": True,
        }
    ]
    return {"ok": True, "candidates": _cache_candidates(s, cands)}


def _target_mismatch(
    s: GuideToolSession, step: Any, pid: str, req_idx: int, cand: dict[str, Any]
) -> str | None:
    """Reject a candidate whose fixed part contradicts the substep's declared
    target — the solver happily returns collision-free candidates mating to
    the casing when the plan says 'Adapter', burying the part in the host.
    Unresolvable targets are host/env features (a casing nozzle is not a
    registered part) and skip the check; bridge substeps accept either
    target/target2."""
    ctx = f"{step.text} {step.title}"
    subs = [
        (i, ss)
        for i, ss in enumerate(step.sub_steps)
        if ss.action in _PLACE_ACTIONS
        and (ss.part_pid or _resolve_name(s, ss.part, context=f"{ss.text or ''} {ctx}")) == pid
    ]
    targets: list[tuple[str, str | None]] = []
    for idx, ss in subs:
        if req_idx and idx != req_idx and any(i == req_idx for i, _ in subs):
            continue
        for name, bound in ((ss.target, ss.target_pid), (ss.target2, ss.target2_pid)):
            if name:
                targets.append(
                    (name, bound or _resolve_name(s, name, context=f"{ss.text or ''} {ctx}"))
                )
    resolved = {t for _, t in targets if t}
    fixed_pid = str(cand.get("fixed_part") or "")
    if not resolved or fixed_pid in resolved:
        return None
    wanted = next(n for n, t in targets if t)
    want_pid = sorted(resolved)[0]
    placed_want = [i.instance_id for i in _insts_of(s, want_pid)]
    ref = placed_want[0] if len(placed_want) == 1 else want_pid
    return (
        f"candidate mates to '{fixed_pid or 'nothing'}' but step {step.number} "
        f"requires target '{wanted}' (resolves to '{want_pid}') — re-run "
        "solve_attachment_preview/find_matching_ports with "
        f"target_part_id='{ref}'"
    )


def _candidate_burial(
    s: GuideToolSession, part: Any, cand: dict[str, Any]
) -> tuple[float, str | None, float, str | None]:
    """Burial in BOTH directions, both against instances the candidate is
    NOT mating to (its fixed instance legitimately swallows the plug):

    - ``buried``: fraction of the moving part's world AABB inside foreign
      instances — the transform pushes the body into a foreign host
      (pipe sliding through a fitting into the casing behind it).
    - ``swallow``: the worst fraction of a foreign instance's AABB inside
      the candidate's box — the candidate lands ON TOP of already-placed
      parts (an elbow dropped over an existing adapter+pipe stack keeps
      valid port mates yet duplicates a branch in the same space).

    Returns (buried_frac, buried_host, swallow_frac, swallowed_id)."""
    if part.bbox_min is None or part.bbox_max is None or cand.get("transform") is None:
        return 0.0, None, 0.0, None
    mn, mx = solver.world_bbox(
        part.bbox_min, part.bbox_max, np.asarray(cand["transform"], dtype=float)
    )
    partner = str(cand.get("fixed_instance") or "")
    # a bridge candidate engages TWO instances — both mouths legitimately
    # overlap the mate's box; without this the second mouth reads as burial
    mates = {partner} | {str(v) for v in cand.get("mate_instances") or ()}
    boxes = _placed_boxes(s, exclude=mates)
    enclosures = _enclosure_hosts(boxes)
    chain2 = _joint_neighbours(s, partner)
    foreign: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    chain: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for iid, bb in boxes.items():
        if iid in enclosures:
            continue  # cavity placement — the collision check governs
        (chain if iid in chain2 else foreign)[iid] = bb
    frac = solver.union_containment(mn, mx, list(foreign.values()))
    host = None
    if frac > 0.0:
        best = 0.0
        for iid, bb in foreign.items():
            f = solver.union_containment(mn, mx, [bb])
            if f > best:
                best, host = f, iid
    # FULL containment inside a chain-2 host is still a tunnel — partial
    # overlap is engagement adjacency, >0.85 means it went THROUGH
    for iid, bb in chain.items():
        f = solver.union_containment(mn, mx, [bb])
        if f > 0.85 and f > frac:
            frac, host = f, iid
    swallow = 0.0
    swallowed = None
    for iid, bb in boxes.items():
        if iid in enclosures:
            continue
        f = solver.union_containment(bb[0], bb[1], [(mn, mx)])
        if f > swallow:
            swallow, swallowed = f, iid
    return frac, host, swallow, swallowed


def _placed_boxes(
    s: GuideToolSession, *, exclude: str | set[str] = ""
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """instance_id → world AABB for every placed instance (minus ``exclude``)."""
    skip = {exclude} if isinstance(exclude, str) else set(exclude)
    boxes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for inst in s.state.assembly.instances:
        if inst.instance_id in skip or inst.transform is None:
            continue
        p2 = s.state.part_by_id(inst.part_id)
        if p2 is None or p2.bbox_min is None or p2.bbox_max is None:
            continue
        boxes[inst.instance_id or inst.part_id] = solver.world_bbox(
            p2.bbox_min, p2.bbox_max, np.asarray(inst.transform, dtype=float)
        )
    return boxes


def _joint_neighbours(s: GuideToolSession, instance_id: str) -> set[str]:
    """Instances the given one is already jointed to — the candidate's
    joint neighbourhood. An elbow mating an adapter that sits inside the
    casing legitimately reaches into the casing's volume: plugged chains
    share engagement space (candidate→partner→partner's mates)."""
    out: set[str] = set()
    for j in s.state.assembly.joints:
        for a, b in (
            (j.get("moving_instance"), j.get("fixed_instance")),
            (j.get("fixed_instance"), j.get("moving_instance")),
        ):
            if a == instance_id and b:
                out.add(str(b))
    return out


def _enclosure_hosts(
    boxes: dict[str, tuple[np.ndarray, np.ndarray]],
) -> set[str]:
    """Instances acting as ENCLOSURES — delegates to solver.enclosure_hosts
    so the preview gate, post-commit audit and unity emit share ONE rule."""
    return solver.enclosure_hosts(boxes)


def _burial_gate_error(
    s: GuideToolSession, part: Any, pid: str, cand: dict[str, Any]
) -> dict[str, Any] | None:
    """Rejection payload when a candidate's transform puts the part inside
    foreign geometry — either direction (part swallowed by a host, or
    landing on top of placed hardware)."""
    buried_frac, buried_host, swallow_frac, swallowed_id = _candidate_burial(s, part, cand)
    # enclosure exemption: a cover/host-scale part legitimately contains
    # already-built hardware (last-step "Verkleidung über alles"); the
    # swallow gate targets parts that duplicate a branch at the same spot
    if swallow_frac > 0.6 and pid != _host_part_id(s):
        return {
            "ok": False,
            "error": f"candidate lands on top of '{swallowed_id}' — "
            f"{round(swallow_frac * 100)}% of that placed part ends up "
            f"inside '{pid}'s box. This duplicates an already-built "
            "branch at the same spot: mate to a port of that instance "
            "instead (it is the physical continuation), or pick a "
            "different target port",
        }
    if buried_frac <= 0.45:
        return None
    # name the actionable alternatives concretely — retrying the same
    # candidate_id is the observed dead-loop; the fix is a DIFFERENT
    # moving port (the part's other end) or a different target port
    other_ports = [p.name for p in part.ports if p.name != cand.get("moving_port")]
    hint = (
        f"run solve_attachment_preview with a different moving_port "
        f"(other ports of '{pid}': {other_ports[:6]}) or a different "
        "target (find_matching_ports first)."
    )
    if str(cand.get("fixed_part") or "") == _host_part_id(s):
        # the host shell itself is not a fitting — manuals name the
        # device when they mean the hardware mounted ON it. The real
        # mate is a placed non-host instance (adapter/socket).
        fittings = [
            i.instance_id for i in s.state.assembly.instances if i.part_id != _host_part_id(s)
        ]
        hint = (
            f"'{cand.get('fixed_part')}' is the host SHELL, not a "
            "fitting — parts never mate INTO it; they mate the "
            f"hardware mounted on it. Placed fittings: {fittings[:8]}. "
            "Preview against one of those instance ids instead."
        )
    return {
        "ok": False,
        "error": f"candidate buries {round(buried_frac * 100)}% of "
        f"'{pid}' inside '{buried_host}' — it is not jointed to that "
        "part. The mate direction points the body into a foreign "
        f"host. Do NOT retry this candidate — {hint}",
        "other_moving_ports": other_ports,
    }


def _premount_quota_error(
    pid: str, existing: list[Any], premount_allow: int, kit: int | None
) -> dict[str, Any] | None:
    """Premounted copies are device-side hardware, NOT kit items — the
    Stückliste "Menge 2" counts the loose adapters shipped for mounting;
    the two already seated on the pump must not consume that bound. The
    premount count itself stays bounded by the plan's spawned quota."""
    if sum(1 for i in existing if i.premounted) >= premount_allow:
        return {
            "ok": False,
            "error": f"'{pid}' already has {premount_allow} premounted "
            "instance(s) — the plan's premount quota is exhausted; "
            "unplace_instance one first to reposition it",
        }
    return None


def _kit_bound(s: GuideToolSession, part: Any) -> int | None:
    """Hard physical bound: the kit's shipped count for this part. The
    registered quantity wins; otherwise fall back to the Stückliste counts
    the doc mission captured (register calls often omit quantity — the
    heatpump run placed 4x a 2-piece pipe because nothing bounded it)."""
    if getattr(part, "quantity", None) is not None:
        return int(part.quantity)
    doc = getattr(s.state, "document", None)
    for nrm, qty in (getattr(doc, "detected_part_qty", None) or {}).items():
        pid = _exact_lookup(s, nrm)
        if pid == part.id:
            return int(qty)
    return None


def _quota_error(
    s: GuideToolSession,
    pid: str,
    step_no: int,
    existing: list[Any],
    reqs: dict[Any, dict[str, int]],
    need: int,
    premount: bool,
    premount_allow: int,
    kit: int | None,
) -> dict[str, Any] | None:
    """Placement-quota gates: per-step counts, global requirement counts,
    host singletons, and the Stückliste hard bound. Returns the rejection
    dict or None when the placement may proceed."""
    need_here = reqs.get(step_no, {}).get(pid, 0)
    have_here = sum(1 for i in existing if i.placed_in_step == step_no)
    if not premount and need_here and have_here >= need_here:
        still_open = [
            st_no
            for st_no, req in reqs.items()
            if req.get(pid, 0)
            > sum(1 for i in existing if i.placed_in_step == st_no and i.part_id == pid)
        ]
        hint = (
            f" — step(s) {still_open} still need it: call place_instance "
            f"with step={still_open[0]} (or unplace_instance first to move "
            "an existing one)"
            if still_open
            else f" — all {need} required instance(s) already placed"
        )
        out: dict[str, Any] = {
            "ok": False,
            "error": f"step {step_no} already has its {have_here}/{need_here} "
            f"required '{pid}' instance(s){hint}",
        }
        # the quota refusal loops forever when the real gap is an open
        # declared mate — name it and the tool that actually closes it
        if open_legs := _open_bridge_legs(s):
            out["open_declared_mates"] = open_legs
            out["next_action"] = (
                "resolve_open_mates — adding instances cannot close an "
                "already-placed part's second leg"
            )
        return out
    if not premount and need and need_here == 0 and len(existing) >= need:
        out = {
            "ok": False,
            "error": f"all {need} required '{pid}' instance(s) already placed — "
            "use unplace_instance to reposition instead of adding more",
        }
        if open_legs := _open_bridge_legs(s):
            out["open_declared_mates"] = open_legs
            out["next_action"] = (
                "resolve_open_mates — these open declared mates cannot be "
                "closed by another place_instance call"
            )
        return out
    if not premount and need == 0 and existing:
        # parts the manual never mounts (host/anchor referenced only in
        # check steps) exist exactly once — never let a repair loop add
        # another casing/base. Name the still-open requirements too: the
        # caller usually wants the OTHER part id that is actually missing
        open_req = [
            f"{p}@step{st_no}"
            for st_no, req in reqs.items()
            for p, n in req.items()
            if n
            > sum(
                1
                for i in s.state.assembly.instances
                if i.placed_in_step == st_no and i.part_id == p
            )
        ]
        hint = f" — still needed elsewhere: {open_req[:6]}" if open_req else ""
        return {
            "ok": False,
            "error": f"'{pid}' is already placed and not required by any "
            f"assembly step — it is the fixed host, not a mountable part{hint}",
        }
    # Stückliste quantity is a hard bound — the kit ships exactly N copies
    # (premounts live OUTSIDE it: "N + M vormontiert" ships N in the kit
    # and M already on the device — the premounted copies are device-side
    # hardware and must NOT consume the kit bound, or a torn-down kit
    # instance can never be re-placed); a plan overflowing it is a steps
    # bug, not a geometry problem, and the error must say so
    kit_existing = [i for i in existing if not getattr(i, "premounted", False)]
    if not premount and kit is not None and len(kit_existing) >= kit:
        return {
            "ok": False,
            "error": f"parts list ships only {kit}x '{pid}' — all "
            "placed. The plan requires more copies than the kit has: fix "
            "the step plan (wrong part mapping), or unplace_instance one first",
        }
    if premount:
        err = _premount_quota_error(pid, existing, premount_allow, kit)
        if err:
            return err
    cap = (
        (kit + premount_allow)
        if kit is not None and premount
        else kit
        if kit is not None
        else (need + premount_allow if premount else max(need, 2) + 2)
    )
    counted = len(existing) if premount else len(kit_existing)
    if counted >= cap:
        return {
            "ok": False,
            "error": f"'{pid}' already has {len(existing)} instances (required {need}) — "
            "unplace_instance one first or ask_user",
        }
    return None


async def place_instance(s: GuideToolSession, a: dict[str, Any]) -> dict[str, Any]:
    pid = str(a.get("part_id", ""))
    part = s.state.part_by_id(pid)
    if part is None:
        return {"ok": False, "error": _part_err(s)}
    cid = str(a.get("candidate_id", ""))
    cand = s._preview_cache.get(cid)
    if cand is None:
        return {"ok": False, "error": "unknown/expired candidate_id — run a solve_*_preview first"}
    step_no = int(a.get("step", 0))
    step = s.state.step_by_number(step_no)
    if step is None:
        return {"ok": False, "error": f"step {step_no} not found"}
    existing = _insts_of(s, pid)
    reqs = _step_requirements(s)
    need = sum(req.get(pid, 0) for req in reqs.values())
    # per-step quota: a step that already holds its required count of this
    # part must not absorb another — repairs go through unplace_instance,
    # not through stacking extras into an already-satisfied step
    # planner-driven pre-mounts (initial-state hardware the manual names but
    # never mounts itself — e.g. fittings already on the device) legitimately
    # add instances beyond the step requirements; they still respect the cap
    # premount makes sense for initial-state hardware NO step mounts
    # (need==0), and for planner-spawned premount tasks — the manual can
    # both ship a part in the kit AND have pre-mounted copies on the
    # device ("Adapter 2 + 2 vormontiert"). A bare premount=true from the
    # agent on a step-required part remains quota evasion — only the
    # planner's spawned task carries the _premount_task marker.
    premount = bool(a.get("premount")) and (need == 0 or bool(a.get("_premount_task")))
    kit = _kit_bound(s, part)
    # unknown-kit premounts are bounded by the planner's spawned quota
    # (kit-mounted copies don't consume it); the placed-premounted count
    # keeps the allowance durable across session rebuilds, 2 is the
    # absent-a-plan fallback for genuine initial-state pairs
    premount_allow = (
        max(
            int(getattr(s, "_premount_quota", {}).get(pid, 0)),
            sum(1 for i in existing if i.premounted),
            2,
        )
        if premount
        else 0
    )
    err = _quota_error(s, pid, step_no, existing, reqs, need, premount, premount_allow, kit)
    if err:
        return err
    if not cand.get("collision_free", True):
        return {
            "ok": False,
            "error": "candidate collides with placed parts — pick another or rotate",
            "collisions": cand.get("collisions", []),
        }
    # burial gate: a mate whose transform sinks the body into an instance it
    # is NOT connected to is physically wrong even when port gap/normals and
    # mesh collision pass (long pipe through its fitting into the host
    # behind it — invisible to boolean collision inside a hollow AABB)
    err = _burial_gate_error(s, part, pid, cand)
    if err:
        return err
    # the candidate must mate to the part the plan declares — a solver
    # preview run against the wrong fixed part (e.g. casing instead of the
    # adapter already seated on it) produces perfectly collision-free
    # candidates that bury the moving part in the host
    if not premount:
        err = _target_mismatch(s, step, pid, int(a.get("substep_idx", 0)), cand)
        if err:
            return {"ok": False, "error": err}
    transform = cand["transform"]
    inst = AssemblyInstance(
        part_id=pid,
        # next index from the max live suffix — len()+1 recycles a live id
        # after unplace (observed: two distinct 'elbow#2' instances)
        instance_id=f"{pid}#{_next_inst_no(existing)}",
        transform=[[float(v) for v in row] for row in transform],
        placed_in_step=step_no,
        substep_idx=int(a.get("substep_idx", 0)),
        premounted=premount,
    )
    s.state.assembly.instances.append(inst)
    s.state.assembly.step_instances.setdefault(str(step_no), []).append(inst.instance_id)
    if cand.get("moving_port") and cand.get("fixed_port"):
        fixed_part = s.state.part_by_id(str(cand.get("fixed_part") or ""))
        fixed_port = next(
            (p for p in (fixed_part.ports if fixed_part else []) if p.name == cand["fixed_port"]),
            None,
        )
        s.state.assembly.joints.append(
            {
                "step": step_no,
                "moving_part": pid,
                "fixed_part": str(cand.get("fixed_part") or ""),
                "moving_instance": inst.instance_id,
                "fixed_instance": str(cand.get("fixed_instance") or ""),
                "moving_port": cand["moving_port"],
                "fixed_port": cand["fixed_port"],
                # solver emitted this candidate under the flipped moving-axis
                # convention — post-hoc joint audits must evaluate with the
                # same convention or normal_dot reads +1 on a valid mate
                "axis_flipped": bool(cand.get("axis_flipped")),
                # FIXED port's axis in the FIXED part's local frame — unity.py
                # rotates it by the fixed instance's transform for arrows, and
                # rotate_instance rolls about it at the port's world position
                "approach_axis": list(fixed_port.axis) if fixed_port else [0, 0, -1],
            }
        )
    s._scene_cache = None
    s.state.assembly.status = "partial"
    return {
        "ok": True,
        "placed": pid,
        "step": step_no,
        "joint_gap_mm": cand.get("joint_gap_mm"),
        "normal_dot": cand.get("normal_dot"),
        "orientation": _orientation_label(cand.get("normal_dot")),
    }


async def rotate_instance(s: GuideToolSession, a: dict[str, Any]) -> dict[str, Any]:
    inst, err = _resolve_inst(s, str(a.get("part_id", "")))
    if inst is None:
        return {"ok": False, "error": err}
    part = s.state.part_by_id(inst.part_id)
    deg = float(a.get("degrees", 0.0))
    if abs(deg) < 1e-6 or part is None:
        return {"ok": False, "error": "degrees must be non-zero"}
    joint = next(
        (
            j
            for j in s.state.assembly.joints
            if (j.get("moving_instance") or j.get("moving_part")) == inst.instance_id
            or (not j.get("moving_instance") and j.get("moving_part") == inst.part_id)
        ),
        None,
    )
    m = np.asarray(inst.transform, dtype=float).reshape(4, 4)
    if joint is not None:
        # roll about the mate axis at the FIXED port's world position —
        # approach_axis is stored in the fixed part's local frame
        fixed = _inst_by_id(s, str(joint.get("fixed_instance", ""))) or next(
            iter(_insts_of(s, str(joint.get("fixed_part", "")))), None
        )
        fixed_part = s.state.part_by_id(str(joint.get("fixed_part", "")))
        fixed_port = next(
            (
                p
                for p in (fixed_part.ports if fixed_part else [])
                if p.name == joint.get("fixed_port")
            ),
            None,
        )
        axis_local = np.asarray(joint.get("approach_axis") or [0, 0, 1], dtype=float)
        if fixed is not None:
            fp = np.asarray(fixed.transform, dtype=float).reshape(4, 4)
            axis_w = fp[0:3, 0:3] @ axis_local
            if fixed_port is not None:
                pivot = fp[0:3, 0:3] @ np.asarray(fixed_port.pos, dtype=float) + fp[0:3, 3]
            else:
                pivot = fp[0:3, 3]
            inst.transform = (solver.delta_about_pivot(axis_w, deg, pivot) @ m).tolist()
        else:
            inst.transform = (solver.delta_about_pivot(axis_local, deg, m[0:3, 3]) @ m).tolist()
    else:
        # free parts: rotate about own bbox center
        c = (np.asarray(part.bbox_min) + np.asarray(part.bbox_max)) / 2.0
        pivot = m[0:3, 0:3] @ c + m[0:3, 3]
        inst.transform = (solver.delta_about_pivot(np.array([0, 0, 1.0]), deg, pivot) @ m).tolist()
    s._scene_cache = None
    return {"ok": True, "instance_id": inst.instance_id, "rolled_deg": deg}


def _orphaned_subtree(s: GuideToolSession, gone: set[str]) -> set[str]:
    """Instances whose ONLY joint path to a host runs through ``gone`` —
    a fixpoint over the LIVE joint graph, computed before teardown
    mutates it. A bridge instance still jointed to a second healthy host
    survives; unjointed instances (premounts, the anchor) never join."""
    live = {i.instance_id or i.part_id for i in s.state.assembly.instances}
    doomed: set[str] = set()
    changed = True
    while changed:
        changed = False
        for j in s.state.assembly.joints:
            mov = str(j.get("moving_instance") or "")
            if not mov or mov in gone or mov in doomed:
                continue
            others = [
                str(fj.get("fixed_instance") or "")
                for fj in s.state.assembly.joints
                if str(fj.get("moving_instance") or "") == mov
            ]
            if others and all(fx in gone or fx in doomed or fx not in live for fx in others):
                doomed.add(mov)
                changed = True
    return doomed


def _remove_instance(s: GuideToolSession, inst: Any) -> str:
    """Delete one instance, its step mapping and every joint touching it —
    the shared teardown primitive for unplace/reset/repair."""
    iid = inst.instance_id
    s.state.assembly.instances = [i for i in s.state.assembly.instances if i.instance_id != iid]
    for k, ids in list(s.state.assembly.step_instances.items()):
        s.state.assembly.step_instances[k] = [x for x in ids if x != iid]
    s.state.assembly.joints = [
        j
        for j in s.state.assembly.joints
        if (j.get("moving_instance") or j.get("moving_part")) != iid
        and (j.get("fixed_instance") or j.get("fixed_part")) != iid
        and j.get("moving_instance") is not None  # legacy part_id joints stay part-scoped
    ]
    # legacy joints (no instance ids) belong to the removed instance too
    s.state.assembly.joints = [
        j
        for j in s.state.assembly.joints
        if j.get("moving_instance") is not None
        or (j.get("moving_part") != inst.part_id and j.get("fixed_part") != inst.part_id)
    ]
    s._scene_cache = None
    return str(iid)


async def unplace_instance(s: GuideToolSession, a: dict[str, Any]) -> dict[str, Any]:
    inst, err = _resolve_inst(s, str(a.get("part_id", "")))
    if inst is None:
        return {"ok": False, "error": err}
    iid = inst.instance_id
    # demolition gate: the audit names WHICH instances are wrong — removing
    # a healthy one while a flagged repair target exists is a panic
    # teardown, not a fix (observed: one open bridge leg → all 12
    # instances demolished, never recovered). 'confirm_demolish' is the
    # explicit opt-out; request_repair is the surgical alternative.
    flagged = _flagged_instances(s)
    if flagged and str(iid) not in flagged and not a.get("confirm_demolish"):
        return {
            "ok": False,
            "error": f"'{iid}' is not flagged by the geometry audit — "
            f"flagged: {sorted(flagged)[:8]}. Use request_repair(step) for "
            "surgical teardown of the flagged instances, or pass "
            "confirm_demolish=true if this removal is genuinely intended.",
            "flagged": sorted(flagged),
        }
    # dependents BEFORE removal: instances jointed ONTO this one lose
    # their anchor — naming them up front stops the 'demolish the host,
    # orphan the subtree' cascade (observed: casing#1 removed to fix an
    # unrelated buried adapter → 4 adapter joints stranded). Match what
    # _remove_instance kills: instance-keyed joints on this instance AND
    # legacy part-scoped joints on this part.
    dependents = sorted(
        str(j.get("moving_instance") or j.get("moving_part"))
        for j in s.state.assembly.joints
        if str(j.get("fixed_instance") or j.get("fixed_part") or "")
        in {str(inst.instance_id), str(inst.part_id)}
    )
    iid = _remove_instance(s, inst)
    # tell the caller IMMEDIATELY which step requirement just lost its
    # instance — otherwise the hole only surfaces at completeness
    # validation, after the repair loop already spent turns elsewhere
    reqs = _step_requirements(s)
    holes = [
        f"step {st_no} still requires {n}x '{inst.part_id}' (has "
        f"{sum(1 for i in s.state.assembly.instances if i.placed_in_step == st_no and i.part_id == inst.part_id)})"
        for st_no, req in reqs.items()
        for p, n in [(inst.part_id, req.get(inst.part_id, 0))]
        if n
        > sum(
            1
            for i in s.state.assembly.instances
            if i.placed_in_step == st_no and i.part_id == inst.part_id
        )
    ]
    out: dict[str, Any] = {"ok": True, "unplaced": iid}
    if dependents:
        out["stranded_dependents"] = dependents
        out.setdefault("warning", "")
        out["warning"] += (
            (" — " if out["warning"] else "")
            + f"removed instance anchored {len(dependents)} dependent(s): "
            f"{dependents[:6]} — their joints are gone; re-place "
            f"'{iid}' or re-anchor them"
        )
    if holes:
        out["warning"] = out.get("warning", "") + (
            (" — " if out.get("warning") else "")
            + "removed instance leaves open requirement(s): "
            + "; ".join(holes[:5])
            + " — re-place it in this step or the completeness check will block"
        )
    # surgical-repair hint: the audit already names WHICH instances are
    # wrong — unplacing a healthy one rebuilds more than it repairs
    if flagged and iid not in flagged:
        out.setdefault("warning", "")
        out["warning"] += (
            (" — " if out["warning"] else "")
            + f"the geometry audit flags {sorted(flagged)[:6]}, not "
            f"'{iid}' — repair starts at the flagged instances"
        )
    return out


def _mate_blocking_root(s: GuideToolSession, iid: str) -> dict[str, Any] | None:
    """Walk the joint graph upstream from ``iid`` to the instance a repair
    must re-bind. A premount's unjointed pose is the cause; a chain
    jointed onto a host is repaired at the LAST MOVABLE link (its bind to
    the host port is the defect), never at the host itself. Returns
    ``{root, step, kind, host?}``."""
    insts = {i.instance_id or i.part_id: i for i in s.state.assembly.instances}
    first = str(s.state.assembly.instances[0].instance_id) if s.state.assembly.instances else ""
    fixed_of: dict[str, str] = {}
    for j in s.state.assembly.joints:
        fixed_of.setdefault(str(j.get("moving_instance")), str(j.get("fixed_instance")))
    cur, seen = iid, set()
    while cur and cur not in seen:
        seen.add(cur)
        inst = insts.get(cur)
        if inst is None:
            return None
        if getattr(inst, "premounted", False):
            return {"root": cur, "step": inst.placed_in_step, "kind": "premount"}
        nxt = fixed_of.get(cur)
        nxt_inst = insts.get(nxt) if nxt else None
        if nxt_inst is not None and getattr(nxt_inst, "premounted", False):
            return {"root": nxt, "step": nxt_inst.placed_in_step, "kind": "premount"}
        if nxt is None or nxt not in fixed_of:
            if nxt_inst is not None:
                # cur's upstream is an anchor/dead-end — its bind to that
                # host is the repairable defect, not the host itself
                kind = "anchor_binding" if nxt == first else "host_binding"
                return {"root": cur, "step": inst.placed_in_step, "kind": kind, "host": nxt}
            kind = "anchor" if cur == first else "unjoined"
            return {"root": cur, "step": inst.placed_in_step, "kind": kind}
        cur = nxt
    return None


def _routed_inside_audit(
    s: GuideToolSession,
    bboxes: dict[str, tuple[np.ndarray, np.ndarray]],
    ikey: Any,
) -> list[dict[str, Any]]:
    """Pass-through detection + repair-boundary enrichment: removing the
    flagged inside link itself changes nothing — the chain root that sent
    it through the host is the instance a repair must re-place. Name it
    in the evidence or the model repairs leaves forever."""
    sc = _scene(s)
    routed_inside = solver.routed_inside_instances(
        bboxes,
        _joint_pairs(s, ikey, bboxes),
        lambda h, p: sc.mesh_interior_frac(h, p),
    )
    for r in routed_inside:
        root = _mate_blocking_root(s, str(r["instance"]))
        if root is not None:
            r["boundary_root"] = root["root"]
            r["root_step"] = root["step"]
            r["issue"] += f" — repair boundary: re-place {root['root']} (step {root['step']})"
    return routed_inside


def _flagged_instances(s: GuideToolSession) -> set[str]:
    """Instances the geometry audit currently implicates — the surgical
    repair target set."""
    audit = joint_geometry_audit(s)
    flagged: set[str] = set()
    for key in (
        "bad_joints",
        "buried_instances",
        "disconnected_instances",
        "unfulfilled_mates",
        "unexpected_mates",
        "bridge_incomplete",
    ):
        for it in audit.get(key) or []:
            if isinstance(it, dict):
                if it.get("instance"):
                    flagged.add(str(it["instance"]))
                for end in str(it.get("joint") or "").split("→"):
                    if end:
                        flagged.add(end)
            elif isinstance(it, str):
                flagged.add(it)
    # routed_inside: the inside link AND its boundary root (leaf repairs
    # re-derive the same through-host route under the same chain root)
    for r in audit.get("routed_inside") or []:
        if r.get("instance"):
            flagged.add(str(r["instance"]))
        if r.get("boundary_root"):
            flagged.add(str(r["boundary_root"]))
    # mate_blocking: chain roots measured unclosable by resolve_open_mates
    # (residual beyond pairing-error scale) — the leaf stays flagged too,
    # but repairing the leaf can never close a ~500mm upstream offset
    flagged.update(getattr(s, "_mate_blocking", {}).values())
    return flagged


async def reset_step(s: GuideToolSession, a: dict[str, Any]) -> dict[str, Any]:
    step_no = str(int(a.get("step", 0)))
    ids = list(s.state.assembly.step_instances.get(step_no, []))
    # same demolition gate as unplace_instance: while the audit flags
    # instances SOMEWHERE, resetting a step that holds unflagged ones
    # destroys healthy geometry along with the defect — request_repair
    # removes only the flagged. A clean audit (flagged empty) leaves
    # reset as a legitimate repositioning tool.
    flagged = _flagged_instances(s)
    unflagged = [iid for iid in ids if iid not in flagged]
    if flagged and unflagged and not a.get("confirm_demolish"):
        return {
            "ok": False,
            "error": f"step {step_no} holds unflagged instances {unflagged[:6]} "
            f"— resetting demolishes healthy placements (flagged overall: "
            f"{sorted(flagged)[:8]}). request_repair({step_no}) removes only "
            "the flagged ones; pass confirm_demolish=true for a full reset.",
            "flagged": sorted(flagged),
            "unflagged": sorted(unflagged),
        }
    for iid in ids:
        inst = _inst_by_id(s, iid)
        if inst is None:  # legacy rows stored part_id, not instance_id
            inst = next(iter(_insts_of(s, iid)), None)
        if inst is not None:
            s.state.assembly.instances.remove(inst)
    s.state.assembly.step_instances[step_no] = []
    s.state.assembly.joints = [
        j for j in s.state.assembly.joints if int(j.get("step", 0)) != int(step_no)
    ]
    s._scene_cache = None
    return {"ok": True, "unplaced": ids}


async def request_repair(s: GuideToolSession, a: dict[str, Any]) -> dict[str, Any]:
    step_no = int(a.get("step", 0))
    flagged = _flagged_instances(s)
    targets = [
        i
        for i in s.state.assembly.instances
        if i.placed_in_step == step_no and (i.instance_id or i.part_id) in flagged
    ]
    if not targets:
        return {
            "ok": True,
            "unplaced": [],
            "note": f"no audit-flagged instances in step {step_no} "
            f"(flagged overall: {sorted(flagged)[:8]}) — nothing to repair; "
            "if the step still fails checks, the defect is upstream",
        }
    # cascade: the subtree hanging on a torn-down chain root is floating
    # debris the moment its only upstream path is gone — compute it on
    # the LIVE joint graph (root teardown scrubs the edges it fed on)
    doomed = _orphaned_subtree(s, {str(i.instance_id or i.part_id) for i in targets})
    removed = [_remove_instance(s, i) for i in targets]
    cascade = [
        _remove_instance(s, i)
        for i in list(s.state.assembly.instances)
        if str(i.instance_id or i.part_id) in doomed
    ]
    # re-bind torn-down premount roots through the same deterministic
    # path that placed them — the chain context in the planner tasks
    # re-derives the pose, and closure-aware candidate ranking picks the
    # host port that can actually close the declared bridge this time
    from kiara.guide import preassembly  # local — tools registry imports us

    rebound: list[dict[str, Any]] = []
    pm_tasks: dict[str, dict[str, Any]] = getattr(s, "_premount_tasks", {}) or {}
    plan_tasks = getattr(s, "_planner_tasks", None) or []
    for iid in list(removed):
        task = pm_tasks.pop(iid, None)
        if task is None:
            continue
        pid = preassembly._tpart(s, task)
        if pid is None:
            continue
        tasks = plan_tasks or [task]
        ti = tasks.index(task) if task in tasks else 0
        st0 = s.state.step_by_number(task["step"])
        hint0 = f"{task.get('target') or ''} {task.get('text') or ''} {st0.title if st0 else ''}"
        new_iid = await preassembly._place_premount_ref(
            s,
            task,
            pid,
            preassembly._dir_axes(hint0),
            preassembly._feeds_bridge_axis(s, tasks, ti, pid),
            tasks=tasks,
            ti=ti,
        )
        rebound.append(
            {
                "root": iid,
                "rebound": new_iid,
                "pose_source": task.get("_premount_pose_source"),
                "host_port": task.get("_premount_host_port"),
                "closure_res_mm": task.get("_closure_res_mm"),
                "closure_predicted": task.get("_bridge_closure_predicted"),
            }
        )
    parts_needed = sorted({i.part_id for i in targets})
    log.info(
        "guide.request_repair",
        step=step_no,
        removed=removed,
        cascade=cascade,
        rebound=rebound,
        flagged=sorted(flagged)[:8],
    )
    out: dict[str, Any] = {
        "ok": True,
        "unplaced": removed + cascade,
        "re_place": parts_needed,
        "note": f"removed {len(removed)} flagged instance(s); healthy "
        "placements and joints kept — re-place "
        f"{parts_needed} in step {step_no} to close it",
    }
    if cascade:
        out["cascade_removed"] = cascade
    if rebound:
        out["rebound"] = rebound
    return out


def _open_bridge_legs(s: GuideToolSession) -> list[dict[str, Any]]:
    """Read-only enumeration of placed instances whose declared second
    mate (``target2``) never materialized as a second joint — the
    audit's bridge_incomplete contract without the materialize side
    effects, for hint paths that only want to point at the tool."""
    insts, _jointed, _moved, joint_n = _joint_maps(s)
    out: list[dict[str, Any]] = []
    for i in insts.values():
        iid = i.instance_id or i.part_id
        st = s.state.step_by_number(i.placed_in_step)
        if st is None or not (0 <= i.substep_idx < len(st.sub_steps)):
            continue
        sub = st.sub_steps[i.substep_idx]
        if sub.action not in _PLACE_ACTIONS:
            continue
        ctx = f"{st.text} {st.title}"
        if (sub.part_pid or _resolve_name(s, str(sub.part or ""), ctx)) != i.part_id:
            continue
        if str(getattr(sub, "target2", "") or "").strip() and joint_n.get(iid, 0) < 2:
            out.append(
                {
                    "instance": iid,
                    "step": i.placed_in_step,
                    "target2": str(getattr(sub, "target2", "") or "")[:80],
                }
            )
    return out


async def resolve_open_mates(s: GuideToolSession, a: dict[str, Any]) -> dict[str, Any]:
    """Close the open second leg of a placed bridge part — the mate the
    step declared via ``target2`` that never became a joint.

    place_instance cannot do this (it refuses once a step holds its
    required count) and a single-pair preview cannot seat two legs at
    once — this re-solves BOTH declared mates with the same bounded
    bridge search preassembly runs, commits the pair of joints only
    when the residual and burial gates pass, and restores the previous
    joints otherwise. Declared-mate conflicts (target bound to the
    wrong part) belong to request_repair — the error names that path."""
    from kiara.guide import preassembly  # local — tools registry imports us

    step_no = int(a.get("step") or 0)
    mates = _declared_mates(s)
    open_legs = [o for o in mates["bridge_incomplete"] if not step_no or o["step"] == step_no]
    insts = {i.instance_id or i.part_id: i for i in s.state.assembly.instances}
    tasks: list[dict[str, Any]] = []
    for o in open_legs:
        inst = insts.get(o["instance"])
        st = s.state.step_by_number(inst.placed_in_step) if inst is not None else None
        if st is None or not (0 <= inst.substep_idx < len(st.sub_steps)):
            continue
        sub = st.sub_steps[inst.substep_idx]
        tasks.append(
            {
                "step": inst.placed_in_step,
                "substep_idx": inst.substep_idx,
                "part": str(sub.part or ""),
                "target": str(sub.target or ""),
                "target2": str(sub.target2 or ""),
                "part_pid": sub.part_pid or "",
                "target_pid": sub.target_pid or "",
                "target2_pid": sub.target2_pid or "",
                # seeded miss: the retry pops it for evidence fields only
                "bridge_miss": {"resid": [0.0, 0.0, 0.0], "res": 0.0},
            }
        )
    if not tasks:
        problems = [
            *mates["unfulfilled_mates"],
            *mates["unexpected_mates"],
            *mates["unverifiable_mates"],
        ]
        out: dict[str, Any] = {
            "ok": False,
            "error": f"no open bridge legs{(' in step ' + str(step_no)) if step_no else ''}",
        }
        if problems:
            out["declared_mate_problems"] = problems
            out["next_action"] = (
                "the declared mates do not match the joints — "
                "request_repair(step=...) removes the flagged instances; "
                "an unverifiable name means the plan's target text is wrong"
            )
        return out
    report: dict[str, Any] = {}
    await preassembly._retry_bridges(s, tasks, report)
    retries = report.get("bridge_retries") or []
    resolved = [r for r in retries if not r.get("rejected")]
    failed = [r for r in retries if r.get("rejected")]
    s._preview_cache = {}  # transforms moved — stale candidates are lies
    # upstream attribution: a residual beyond the pairing-error scale is a
    # binding error somewhere UP the chain — find the chain root so the
    # repair hits the cause, not the measured leaf (observed: leaf repair
    # loops died on a ~425mm premount offset they could never close).
    # Fresh measurement each call — a re-solved chain stops blocking.
    blocking: dict[str, str] = {}
    s._mate_blocking = blocking
    for f in failed:
        res_mm = float(f.get("res_mm") or 0.0)
        if res_mm <= MISS_RESIDUAL_MAX_MM:
            continue
        cause = _mate_blocking_root(s, str(f.get("i1") or ""))
        if cause is None:
            continue
        f["rejected"] = "uncloseable"
        f["upstream_cause"] = cause
        blocking[cause["root"]] = cause["root"]
    out = {"ok": not failed, "resolved": resolved, "failed": failed}
    # tasks the retry skipped silently (non-leaf instance, missing
    # substep) leave the leg open without a failure record — recount so
    # 'ok' never claims a closed mate that is still dangling
    still_open = _open_bridge_legs(s)
    if still_open:
        out["still_open"] = still_open
        out["ok"] = False
        out.setdefault("failed", []).extend(
            {"step": o["step"], "rejected": "skipped", "instance": o["instance"]}
            for o in still_open
            if not any(r.get("step") == o["step"] for r in failed)
        )
    if not out["ok"]:
        out["error"] = "declared mate(s) still open"
        unclose = [f for f in failed if f.get("upstream_cause")]
        if unclose:
            c = unclose[0]["upstream_cause"]
            out["next_action"] = (
                f"the mate is uncloseable: chain root '{c['root']}' "
                f"(step {c['step']}, {c['kind']}) sits "
                f"{unclose[0].get('res_mm')}mm off — request_repair(step="
                f"{c['step']}) to re-bind the root; repairing the leaf "
                "cannot close an upstream offset"
            )
        else:
            out["next_action"] = (
                "validate_assembly_geometry shows the measured gap — if the "
                "declared target is wrong or unreachable, request_repair the "
                "step instead of re-placing more instances"
            )
    return out


async def render_assembly(s: GuideToolSession, a: dict[str, Any]) -> dict[str, Any]:
    if s.executor is None:
        return {"ok": False, "error": "executor unavailable"}
    upto = int(a.get("step", 0) or 0)
    each = bool(a.get("each_step"))
    step_nos = (
        sorted({i.placed_in_step for i in s.state.assembly.instances} | {0}) if each else [upto]
    )
    images: list[str] = []
    rendered_total = 0
    attempted = 0
    first_err = ""
    for sn in step_nos:
        entries = []
        for i, inst in enumerate(s.state.assembly.instances):
            if sn and inst.placed_in_step > sn:
                continue
            part = s.state.part_by_id(inst.part_id)
            if part is None or not part.mesh_path or not Path(part.mesh_path).exists():  # noqa: ASYNC240
                continue
            entries.append(
                {
                    "mesh_path": part.mesh_path,
                    "transform": inst.transform,
                    "color": gscene.PALETTE[i % len(gscene.PALETTE)],
                    "opacity": 1.0,
                }
            )
        if not entries:
            continue
        attempted += 1
        # ensure() not bare mkdir: the executor (uid 1000) writes the PNG —
        # a root-created 0o755 state_dir blocks it with Errno 13, which the
        # old code then misreported as 'nothing placed' (phantom review
        # blockers on a healthy scene). ensure retro-fixes old dirs too.
        out = storage.ensure(s.state_dir / "renders") / f"assembly_s{sn}_{uuid.uuid4().hex[:8]}.png"
        res = await s.executor.render_assembly(
            {"entries": entries, "view": str(a.get("view") or "iso"), "out_path": str(out)}
        )
        if res.get("ok"):
            images.append(str(res["image_path"]))
            rendered_total += len(entries)
        elif not first_err:
            first_err = str(res.get("error") or res)[:200]
    if not images:
        # honest failure reasons — 'nothing placed' is only true when the
        # scene had no renderable instances; an executor/backend failure
        # must surface as an infra error or the reviewer will file phantom
        # blockers against a healthy assembly
        if attempted:
            return {
                "ok": False,
                "error": f"render failed for {attempted} step(s) — executor: {first_err}",
            }
        return {"ok": False, "error": "nothing placed (or no meshes) yet"}
    return s._images_result(images, rendered=rendered_total, steps=len(images))


async def check_collisions(s: GuideToolSession, a: dict[str, Any]) -> dict[str, Any]:
    pid = str(a.get("part_id", "") or "")
    sc = _scene(s)
    if pid:
        inst, err = _resolve_inst(s, pid)
        part = s.state.part_by_id(inst.part_id) if inst else None
        if inst is None or part is None or not part.mesh_path:
            return {"ok": False, "error": err or "instance not placed or no mesh"}
        key = inst.instance_id or inst.part_id
        # check against all OTHERS — temporarily drop self
        sc.remove(key)
        try:
            rep = sc.collision_report(key, part.mesh_path, inst.transform)
        finally:
            sc.add(key, part.mesh_path, inst.transform)
        return {"ok": True, "instance_id": key, **rep}
    rep = sc.all_pairs_collision_report()
    if s.state.guide_mode == "blender":
        rep["mode_note"] = (
            "coarse Blender joints interpenetrate by design — contacts ARE "
            "the joints (an adapter socketed into a solid-modeled pipe has "
            "no hollow to mate into). Judge step-render visibility and "
            "layout, never hit counts."
        )
    return {"ok": True, **rep}


def _joint_pairs(
    s: GuideToolSession,
    _ikey: Any,
    bboxes: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> list[tuple[str, str]]:
    """Joint graph as (instance, instance) pairs, resolved through _ikey so
    legacy part-keyed joints land on their first instance.

    Blender mode declares no joints — the scene IS the assembly, so
    physical contact defines the graph: without it every inserted part
    reads as buried and every instance as disconnected.

    Joints outliving a torn-down instance are stale evidence, not scene
    edges — without the bboxes guard the buried audit indexes the dead
    endpoint and the whole geometry validator crashes on the stale id."""
    pairs: list[tuple[str, str]] = []
    for j in s.state.assembly.joints:
        a = _ikey(j.get("moving_instance") or j.get("moving_part"))
        b = _ikey(j.get("fixed_instance") or j.get("fixed_part"))
        if bboxes is not None and (a not in bboxes or b not in bboxes):
            continue
        pairs.append((a, b))
    if s.state.guide_mode == "blender" and bboxes:
        have = {frozenset(p) for p in pairs}
        pairs += [p for p in solver.touch_pairs(bboxes) if frozenset(p) not in have]
    return pairs


def _buried_instances_audit(
    s: GuideToolSession,
    bboxes: dict[str, tuple[np.ndarray, np.ndarray]],
    _ikey: Any,
) -> list[dict[str, Any]]:
    return solver.buried_instances(bboxes, _joint_pairs(s, _ikey, bboxes))


def _connectivity_audit(
    s: GuideToolSession,
    bboxes: dict[str, tuple[np.ndarray, np.ndarray]],
    _ikey: Any,
) -> list[dict[str, Any]]:
    """Every placed instance must be reachable from the anchor host through
    the joint graph — a fitting cluster assembled NEXT TO the casing is
    topologically complete yet physically wrong (observed: heatpump run
    joined 10 joints adapter→pipe→elbow, zero joints to the casing)."""
    insts = {i.instance_id: i for i in s.state.assembly.instances}
    # premounted hardware is a second rigid root ONLY while it sits on the
    # machine body — 'vormontiert am Gerät' is a spatial claim, not a free
    # pass: a premount floating a metre below the host roots nothing, and
    # its subtree must earn connectivity through real joints (observed:
    # premount adapters spawned at floor level while the casing hovered
    # ~1m up — the exemption hid the entire disconnected pipe tree)
    host_pid = _host_part_id(s)
    host_boxes = [
        bboxes[iid] for iid, i in insts.items() if i.part_id == host_pid and iid in bboxes
    ]
    roots: set[str] = set()
    for iid, i in insts.items():
        if not i.premounted or iid not in bboxes:
            continue
        if any(_bbox_gap(bboxes[iid], hb) <= PREMOUNT_HOST_GAP_MM for hb in host_boxes):
            roots.add(iid)
    return solver.disconnected_instances(
        bboxes, _joint_pairs(s, _ikey, bboxes), sorted(insts), extra_roots=roots
    )


def _bbox_gap(a: tuple[Any, Any], b: tuple[Any, Any]) -> float:
    """Min corner-to-corner distance between two AABBs (0 when they
    overlap/touch) — adjacency measure for 'mounted on'."""
    mn_a, mx_a = np.asarray(a[0], dtype=float), np.asarray(a[1], dtype=float)
    mn_b, mx_b = np.asarray(b[0], dtype=float), np.asarray(b[1], dtype=float)
    d = np.maximum(np.maximum(mn_a - mx_b, mn_b - mx_a), 0.0)
    return float(np.linalg.norm(d))


def _orientation_label(ndot: Any) -> str | None:
    """Semantic read of a mate normal_dot for model-facing output — the
    raw scalar needs solver convention knowledge (-1.0 = the correct
    antiparallel mate) that a reviewer otherwise has to guess (observed:
    it invented 'should be +1.0' and filed a phantom blocker)."""
    if ndot is None:
        return None
    nd = float(ndot)
    if nd <= POSTHOC_NDOT_GATE:
        return "antiparallel_ok"
    return "flipped" if nd > 0.5 else "angled"


def joint_geometry_audit(s: GuideToolSession) -> dict[str, Any]:
    """Deterministic physical audit — shared by the validator tool, the
    review-write guard and the emit path so every gate sees THE SAME
    numbers.

    Beyond gap/alignment this catches what boolean collision cannot:
    a part swallowed inside another part's cavity (pipe inside a union
    nut inside the casing wall intersects NO solid — but its AABB sits
    inside the union of the others)."""
    insts = {i.instance_id: i for i in s.state.assembly.instances}
    # legacy joints may reference part_id instead of instance_id — resolve
    # those keys to the (first) instance of that part so every key below
    # is an INSTANCE id; duplicating instances under their part key would
    # count each part as a foreign host containing itself
    part_to_iid: dict[str, str] = {}
    for i in s.state.assembly.instances:
        part_to_iid.setdefault(i.part_id, i.instance_id)

    def _ikey(ref: Any) -> str:
        k = str(ref or "")
        return k if k in insts else part_to_iid.get(k, k)

    bboxes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for iid, inst in insts.items():
        part = s.state.part_by_id(inst.part_id)
        if part is None or inst.transform is None:
            continue
        bboxes[iid] = solver.world_bbox(
            part.bbox_min, part.bbox_max, np.asarray(inst.transform, dtype=float)
        )
    buried = _buried_instances_audit(s, bboxes, _ikey)
    disconnected = _connectivity_audit(s, bboxes, _ikey)
    routed_inside = _routed_inside_audit(s, bboxes, _ikey)
    # world-space dominant axis per instance — layout evidence for the
    # reviewer ("pipe vertical" is checkable against the manual, not
    # vibes): a 500mm pipe must not report horizontal when the figure
    # shows it hanging down
    axis_profiles = []
    for iid, (mn, mx) in bboxes.items():
        span = np.asarray(mx, dtype=float) - np.asarray(mn, dtype=float)
        tot = float(span.sum())
        if tot <= 0:
            continue
        i = int(np.argmax(span))
        axis_profiles.append(
            {
                "instance": iid,
                "dominant_axis": ("x", "y", "z")[i],
                "extent_mm": round(float(span[i]), 1),
                "axis_share": round(float(span[i]) / tot, 2),
            }
        )
    sib_pairs = solver.sibling_pairs(
        bboxes,
        {iid: i.part_id for iid, i in insts.items()},
        {iid: i.transform for iid, i in insts.items() if i.transform is not None},
        {p.id: p for p in s.state.parts},
    )
    rows: list[dict[str, Any]] = []
    bad: list[dict[str, Any]] = []
    approx: list[dict[str, Any]] = []
    for j in s.state.assembly.joints:
        mv = insts.get(_ikey(j.get("moving_instance") or j.get("moving_part")))
        fx = insts.get(_ikey(j.get("fixed_instance") or j.get("fixed_part")))
        if mv is None or fx is None:
            continue
        mp = _named_port(s, mv.part_id, j.get("moving_port"))
        tp = _named_port(s, fx.part_id, j.get("fixed_port"))
        if mp is None or tp is None:
            continue
        if j.get("axis_flipped"):
            mp = mp.model_copy(update={"axis": [-a for a in mp.axis]})
        gap, ndot = solver.evaluate_mate(
            mp,
            np.asarray(mv.transform, dtype=float).reshape(4, 4),
            tp,
            np.asarray(fx.transform, dtype=float).reshape(4, 4),
            moving_part=s.state.part_by_id(mv.part_id),
            fixed_part=s.state.part_by_id(fx.part_id),
        )
        # plug-in-socket joints stay engaged as long as the plug tip is
        # inside the bore — a union nut never bottoms out. Tolerance =
        # the receiving socket's depth (whichever side is female); face
        # joints (both flush) keep the tight post-hoc limit.
        socket_depth = 0.0
        if str(getattr(tp, "gender", "")) == "female":
            socket_depth = float(getattr(tp, "depth", 0.0) or 0.0)
        elif str(getattr(mp, "gender", "")) == "female":
            socket_depth = float(getattr(mp, "depth", 0.0) or 0.0)
        allow = max(solver.GAP_GATE_MM * POSTHOC_GAP_FACTOR, min(socket_depth, POSTHOC_GAP_CAP_MM))
        ok = gap < allow and ndot <= POSTHOC_NDOT_GATE  # post-hoc tolerance wider than gate
        row = {
            "joint": f"{mv.instance_id or mv.part_id}→{fx.instance_id or fx.part_id}",
            "gap_mm": round(gap, 4),
            "normal_dot": round(ndot, 4),
            "orientation": _orientation_label(ndot),
            "allow_mm": round(allow, 2),
            "ok": ok,
        }
        # a joint seated on a SYNTHESIZED thread site is an approximation —
        # but only when the seat tier actually fired: a female mouth onto a
        # male stub nested in a socket whose drawn OD the bore can't take
        # (the stub stands in for a thread the mesh doesn't model). A slim
        # nested stub that really fits the bore is a plain spigot joint —
        # extraction just emitted the tube end as nested, nothing inferred.
        if (
            mp is not None
            and solver._thread_seat(mp, tp) is not None
            and solver._inner_r(mp) * 1.15 + 0.5 < solver._outer_r(tp)
        ):
            row["approximated_interface"] = True
            approx.append(
                {
                    **row,
                    "note": "joint seats on an approximated thread site inside "
                    "an enclosing socket — verify against the manual figure "
                    "that this is the intended connection, not a fitting "
                    "sunk into an oversized opening",
                }
            )
        rows.append(row)
        if not ok:
            bad.append(row)
    return {
        "normal_dot_convention": (
            "-1.0 = perfect antiparallel mate (correct); +1.0 = flipped "
            "onto the wrong side; 'ok' and 'orientation' already encode it — "
            "only ok:false rows need action"
        ),
        "joints": rows,
        "bad_joints": bad,
        "buried_instances": buried,
        "disconnected_instances": disconnected,
        "routed_inside": routed_inside,
        "axis_profiles": axis_profiles,
        "sibling_pairs": sib_pairs,
        "approximated_joints": approx,
        **_declared_mates(s),
        **_side_evidence(s.state, bboxes),
    }


def _side_evidence(state: Any, bboxes: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """Operator-side consistency, evidence-only: an instance placed under a
    target phrase carrying an explicit left/right qualifier must sit on
    that side of the anchor. A mirrored binding is durable review data —
    reported, never silently corrected (rotation cannot fix it anyway).
    Only axis-0 (lateral) qualifiers are checked; a centred placement is
    'ambiguous', not a mismatch."""
    from kiara.guide.preassembly import _dir_axes

    if len(bboxes) < 2:
        return {"side_checked": 0, "side_mismatches": []}
    anchor_iid = max(bboxes, key=lambda k: float(np.prod(bboxes[k][1] - bboxes[k][0])))
    anchor_ctr = (bboxes[anchor_iid][0] + bboxes[anchor_iid][1]) / 2.0
    anchor_half = float((bboxes[anchor_iid][1] - bboxes[anchor_iid][0])[0]) / 2.0
    checked = 0
    mismatches: list[dict[str, Any]] = []
    for iid, inst in (
        (k, i) for k, i in {i.instance_id: i for i in state.assembly.instances}.items()
    ):
        if iid == anchor_iid or iid not in bboxes:
            continue
        st = next((x for x in state.steps if x.number == inst.placed_in_step), None)
        if st is None or not (0 <= inst.substep_idx < len(st.sub_steps)):
            continue
        ss = st.sub_steps[inst.substep_idx]
        # only the atomic action's own qualifier fields — step-level prose
        # names sides of OTHER instances ("linkes Rohr aus Schritt 5") and
        # would flag mirrored where nothing is wrong
        texts = [str(ss.target or ""), str(ss.text or ""), str(ss.side or "")]
        axes = [a for a in _dir_axes(" ".join(texts)) if a[0] == 0]
        if not axes:
            continue
        checked += 1
        ctr = (bboxes[iid][0] + bboxes[iid][1]) / 2.0
        rel = float(ctr[0] - anchor_ctr[0])
        for _, sg in axes:
            expected = "left" if sg > 0 else "right"  # GUIDE_LEFT = +X
            if abs(rel) < max(anchor_half * 0.1, 1.0):
                continue  # centred — cannot falsify the side
            actual = "left" if rel > 0 else "right"
            if actual != expected:
                mismatches.append(
                    {
                        "instance": iid,
                        "step": inst.placed_in_step,
                        "declared_side": expected,
                        "actual_side": actual,
                        "offset_mm": round(rel, 1),
                        "issue": f"{iid} declared '{expected}' but sits "
                        f"{abs(rel):.0f} mm on the {actual} side of the "
                        f"anchor — operator-view convention binds "
                        f"'links' to +X (GUIDE_LEFT); mirrored binding?",
                    }
                )
    return {"side_checked": checked, "side_mismatches": mismatches}


def _joint_maps(
    s: GuideToolSession,
) -> tuple[dict[str, Any], dict[str, set[str]], dict[str, set[str]], dict[str, int]]:
    insts = {i.instance_id or i.part_id: i for i in s.state.assembly.instances}
    jointed: dict[str, set[str]] = {}
    moved: dict[str, set[str]] = {}
    joint_n: dict[str, int] = {}
    for j in s.state.assembly.joints:
        mv_id = str(j.get("moving_instance") or "")
        fx_id = str(j.get("fixed_instance") or "")
        mv = insts.get(mv_id)
        fx = insts.get(fx_id)
        if mv is None or fx is None:
            continue
        jointed.setdefault(mv_id, set()).add(fx.part_id)
        jointed.setdefault(fx_id, set()).add(mv.part_id)
        moved.setdefault(mv_id, set()).add(fx.part_id)
        joint_n[mv_id] = joint_n.get(mv_id, 0) + 1
        joint_n[fx_id] = joint_n.get(fx_id, 0) + 1
    return insts, jointed, moved, joint_n


def _materialize_declared_mates(
    s: GuideToolSession,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Audit-time self-heal: a declared mate whose transforms already seat
    the port pair (gap inside post-hoc tolerance, normals antiparallel) is
    physically real — the missing joint is bookkeeping, not a placement
    error. Materialize it deterministically instead of sending the model
    into a repair loop that demolishes correct geometry (observed: bridge
    leg-2 joints geometrically perfect but absent → mission unplaced both
    elbows). Verified with the same post-hoc gate the joint audit applies;
    failures stay durable as unfulfilled findings."""
    insts, jointed, _, _ = _joint_maps(s)
    materialized: list[dict[str, Any]] = []
    still_missing: list[dict[str, Any]] = []
    for i in insts.values():
        iid = i.instance_id or i.part_id
        st = s.state.step_by_number(i.placed_in_step)
        if st is None or not i.transform or len(i.transform) != 4:
            continue
        mv_tf = np.asarray(i.transform, dtype=float).reshape(4, 4)
        declared, _un = _substep_declared_mates(s, i, st, f"{st.text} {st.title}")
        for pid in sorted(declared - jointed.get(iid, set())):
            mv_part = s.state.part_by_id(i.part_id)
            best: tuple[float, float, Any, Any, Any] | None = None
            for fx in s.state.assembly.instances:
                fxid = fx.instance_id or fx.part_id
                if fx.part_id != pid or fxid == iid or not fx.transform or len(fx.transform) != 4:
                    continue
                fx_part = s.state.part_by_id(fx.part_id)
                if mv_part is None or fx_part is None:
                    continue
                fx_tf = np.asarray(fx.transform, dtype=float).reshape(4, 4)
                for mp in mv_part.ports:
                    for tp in fx_part.ports:
                        if not solver._gender_ok(mp, tp):
                            continue
                        gap, ndot = solver.evaluate_mate(
                            mp,
                            mv_tf,
                            tp,
                            fx_tf,
                            moving_part=mv_part,
                            fixed_part=fx_part,
                        )
                        if best is None or gap < best[0]:
                            best = (gap, ndot, fx, mp, tp)
            if best is None:
                still_missing.append({"instance": iid, "missing": pid})
                continue
            gap, ndot, fx, mp, tp = best
            socket_depth = 0.0
            if str(getattr(tp, "gender", "")) == "female":
                socket_depth = float(getattr(tp, "depth", 0.0) or 0.0)
            elif str(getattr(mp, "gender", "")) == "female":
                socket_depth = float(getattr(mp, "depth", 0.0) or 0.0)
            allow = max(
                solver.GAP_GATE_MM * POSTHOC_GAP_FACTOR, min(socket_depth, POSTHOC_GAP_CAP_MM)
            )
            if not (gap < allow and ndot <= POSTHOC_NDOT_GATE):
                still_missing.append({"instance": iid, "missing": pid, "gap_mm": round(gap, 2)})
                continue
            s.state.assembly.joints.append(
                {
                    "step": st.number,
                    "moving_part": i.part_id,
                    "fixed_part": fx.part_id,
                    "moving_instance": iid,
                    "fixed_instance": fx.instance_id or fx.part_id,
                    "moving_port": mp.name,
                    "fixed_port": tp.name,
                    "axis_flipped": bool(ndot > 0.0),
                    "approach_axis": [
                        float(v) for v in (mv_tf[0:3, 0:3] @ np.asarray(mp.axis, dtype=float))
                    ],
                    "materialized": True,
                }
            )
            jointed.setdefault(iid, set()).add(pid)
            materialized.append(
                {
                    "instance": iid,
                    "fixed_instance": fx.instance_id or fx.part_id,
                    "part": pid,
                    "gap_mm": round(gap, 2),
                    "normal_dot": round(ndot, 3),
                    "orientation": _orientation_label(ndot),
                }
            )
            log.info(
                "guide.audit.materialized_mate",
                instance=iid,
                fixed=fx.instance_id or fx.part_id,
                gap_mm=round(gap, 2),
            )
    return materialized, still_missing


def _declared_mates(s: GuideToolSession) -> dict[str, list[dict[str, Any]]]:
    """Plan-vs-joints reconciliation: a placement sub-step declares its
    mates (``target``/``target2``); the joint it materialized must match.

    ``unfulfilled`` — a declared mate part has no joint to the instance
    (a bridge that closed only one leg, a target the solver quietly
    dropped). ``unexpected`` — a joint the instance's own placement
    created lands on a part the sub-step never declared (the mate went
    somewhere the plan did not intend). Both fire regardless of whether
    the joint itself is geometrically clean — a perfect mate on the
    wrong part is still the wrong assembly. Geometrically satisfied
    mates are materialized first — see _materialize_declared_mates."""
    materialized, _still = _materialize_declared_mates(s)
    insts, jointed, moved, joint_n = _joint_maps(s)
    unfulfilled: list[dict[str, Any]] = []
    unexpected: list[dict[str, Any]] = []
    unverifiable: list[dict[str, Any]] = []
    bridge_open: list[dict[str, Any]] = []
    for i in insts.values():
        iid = i.instance_id or i.part_id
        st = s.state.step_by_number(i.placed_in_step)
        if st is None or not (0 <= i.substep_idx < len(st.sub_steps)):
            continue
        sub = st.sub_steps[i.substep_idx]
        if sub.action not in _PLACE_ACTIONS:
            continue
        ctx = f"{st.text} {st.title}"
        # the sub-step must actually name this part — required_parts
        # fallback tasks index required_parts, not sub_steps, and would
        # otherwise audit against an unrelated sibling action
        if (sub.part_pid or _resolve_name(s, str(sub.part or ""), ctx)) != i.part_id:
            continue
        declared, unresolved = _substep_declared_mates(s, i, st, ctx)
        missing = sorted(declared - jointed.get(iid, set()))
        if missing:
            unfulfilled.append(
                {
                    "instance": iid,
                    "step": i.placed_in_step,
                    "declared": sorted(declared),
                    "missing": missing,
                    "issue": f"{iid} declared mate(s) {missing} never materialized "
                    f"as joints{_mate_gaps(s, i, missing)}",
                }
            )
        if unresolved:
            unverifiable.append(
                {
                    "instance": iid,
                    "step": i.placed_in_step,
                    "names": unresolved,
                    "note": f"{iid} mates to {sorted(moved.get(iid, set()))} — "
                    f"target name(s) {unresolved} resolve to no part, "
                    "the pairing cannot be verified against the plan",
                }
            )
            # an unresolved name still carries its KIND noun — 'Bohrung
            # des Adapters (Schritt 1)' cannot bind a part, but a joint
            # onto the casing is verifiably NOT an adapter mate. Check
            # the mate against the kind pool instead of dropping the
            # unexpected-mates check entirely
            uf, ux = _unresolved_kind_check(s, iid, i.placed_in_step, unresolved, declared, moved)
            unfulfilled += uf
            unexpected += ux
        elif extra := sorted(moved.get(iid, set()) - declared):
            unexpected.append(
                {
                    "instance": iid,
                    "step": i.placed_in_step,
                    "declared": sorted(declared),
                    "jointed": extra,
                    "issue": f"{iid} jointed to {extra} — the sub-step declared {sorted(declared)}",
                }
            )
        # bridge contract: a declared second mate needs two joints — the
        # raw string check fires even when the name resolves to nothing
        # (positional refs, typos): one joint = a dangling leg
        if str(getattr(sub, "target2", "") or "").strip() and joint_n.get(iid, 0) < 2:
            bridge_open.append(
                {
                    "instance": iid,
                    "step": i.placed_in_step,
                    "target2": str(getattr(sub, "target2", "") or ""),
                    "issue": f"{iid} declared a second mate "
                    f"({str(getattr(sub, 'target2', '') or '')[:60]}) but holds "
                    f"{joint_n.get(iid, 0)} joint(s) — bridge leg open",
                }
            )
    unfulfilled += _unplaced_substeps(s, insts)
    return {
        "materialized_mates": materialized,
        "unfulfilled_mates": unfulfilled,
        "unexpected_mates": unexpected,
        "unverifiable_mates": unverifiable,
        "bridge_incomplete": bridge_open,
    }


def _mate_gaps(s: GuideToolSession, inst: Any, missing: list[str]) -> str:
    """Measured port distance to each unmaterialized mate — '392mm apart'
    reads as a broken plan, '2mm' as a retryable miss. Without the number
    the mission cannot tell these apart and churns on the impossible."""
    import numpy as np

    part = s.state.part_by_id(inst.part_id)
    if part is None or inst.transform is None or not part.ports:
        return ""
    tm = np.asarray(inst.transform, dtype=float).reshape(4, 4)
    mv = np.array([tm[0:3, 0:3] @ np.asarray(p.pos) + tm[0:3, 3] for p in part.ports])
    out = []
    for pid in missing:
        tp = s.state.part_by_id(pid)
        if tp is None or not tp.ports:
            continue
        best = None
        for tgt in s.state.assembly.instances:
            if tgt.part_id != pid or tgt.transform is None:
                continue
            tt = np.asarray(tgt.transform, dtype=float).reshape(4, 4)
            for q in tp.ports:
                qw = tt[0:3, 0:3] @ np.asarray(q.pos, dtype=float) + tt[0:3, 3]
                d = float(np.linalg.norm(mv - qw, axis=1).min())
                best = d if best is None else min(best, d)
        if best is not None:
            out.append(f"{pid}~{round(best)}mm")
    return f" (nearest port gaps: {', '.join(out)})" if out else ""


def _substep_declared_mates(
    s: GuideToolSession,
    i: Any,
    st: Any,
    ctx: str,
) -> tuple[set[str], list[str]]:
    """Declared mates for one placed instance: every sub-step of its step
    naming the part contributes target/target2 — extraction may split a
    bridge into insert + orient/check where the second leg lands on a
    non-placement sub-step; all of them are mates the placement must
    materialize."""
    declared: set[str] = set()
    unresolved: list[str] = []
    for ss in st.sub_steps:
        if (ss.part_pid or _resolve_name(s, str(ss.part or ""), ctx)) != i.part_id:
            continue
        for nm, bound in (
            (ss.target, ss.target_pid),
            (getattr(ss, "target2", ""), ss.target2_pid),
        ):
            nm = str(nm or "").strip()
            if not nm:
                continue
            pid = bound or _resolve_name(s, nm, ctx)
            if pid:
                declared.add(pid)
            else:
                # positional instance refs ("linkes vertikales Rohr",
                # "offene Muffe des unteren Bogens") legitimately resolve
                # to no part name — the mate under them is unverifiable,
                # NOT undeclared; suppressing avoids flagging correct
                # placements as deviations
                unresolved.append(nm)
    return declared, unresolved


def _unresolved_kind_check(
    s: GuideToolSession,
    iid: str,
    step_no: int,
    unresolved: list[str],
    declared: set[str],
    moved: dict[str, set[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Kind-level verification for mates whose target name bound no part:
    a joint INTO the ref's kind pool satisfies it loosely; a joint fully
    outside it is both an unfulfilled kind-mate and an unexpected mate."""
    from kiara.guide.preassembly import _kind_pool

    unfulfilled: list[dict[str, Any]] = []
    unexpected: list[dict[str, Any]] = []
    moved_pids = moved.get(iid, set())
    satisfied: set[str] = set()
    for nm in unresolved:
        # each ref is its own mate contract — pooling them union-wide let
        # ONE joint satisfy BOTH declared bridge legs ('vertikales Rohr
        # aus Schritt 7' + 'oberes Rohr aus Schritt 3' pooled {l70,l500}
        # and the single l500 joint covered the missing l70 leg)
        kp = _kind_pool(s, nm)
        if not kp:
            continue
        if moved_pids & kp:
            satisfied |= kp
        else:
            unfulfilled.append(
                {
                    "instance": iid,
                    "step": step_no,
                    "declared": sorted(declared),
                    "missing": [nm],
                    "issue": f"{iid} declared mate '{nm[:50]}' "
                    f"(kind pool {sorted(kp)}) never materialized — it "
                    f"jointed to {sorted(moved_pids)} instead",
                }
            )
    if extra := sorted(moved_pids - declared - satisfied):
        unexpected.append(
            {
                "instance": iid,
                "step": step_no,
                "declared": sorted(declared),
                "jointed": extra,
                "issue": f"{iid} jointed to {extra} — the sub-step "
                f"declared {sorted(declared)} and ref(s) {unresolved}",
            }
        )
    return unfulfilled, unexpected


def _unplaced_substeps(s: GuideToolSession, insts: dict[str, Any]) -> list[dict[str, Any]]:
    """Placement sub-steps that left NO instance — silent task loss no
    per-instance check can see (e.g. a place sub-step under a step the
    planner skipped, or a failed placement). Legs merged into a bridge's
    ``target2`` by the plan view are exempt — they consumed no instance
    by design."""
    try:
        from kiara.guide.preassembly import _plan

        leg_keys = {(t["step"], t["substep_idx"]) for t in _plan(s) if t.get("_leg_of") is not None}
    except Exception:
        leg_keys = set()
    placed_keys = {(i.placed_in_step, i.substep_idx) for i in insts.values() if i.substep_idx >= 0}
    out: list[dict[str, Any]] = []
    for st in s.state.steps:
        for i, ss in enumerate(st.sub_steps):
            if ss.action not in _PLACE_ACTIONS:
                continue
            if (st.number, i) in placed_keys or (st.number, i) in leg_keys:
                continue
            out.append(
                {
                    "instance": str(ss.part or "?"),
                    "step": st.number,
                    "declared": [],
                    "missing": [str(ss.target or "")],
                    "issue": f"sub-step {st.number}.{i} declared a placement of "
                    f"{ss.part!r} — no instance materialized",
                }
            )
    return out


async def validate_assembly_geometry(s: GuideToolSession, a: dict[str, Any]) -> dict[str, Any]:
    audit = joint_geometry_audit(s)
    col = _scene(s).all_pairs_collision_report()
    return {
        "ok": not audit["bad_joints"]
        and col["ok"]
        and not audit["buried_instances"]
        and not audit["disconnected_instances"]
        and not audit["routed_inside"]
        and not audit["unfulfilled_mates"]
        and not audit["unexpected_mates"]
        and not audit["bridge_incomplete"],
        **audit,
        "collisions": col["collisions"],
        # a part buried inside another's AABB is WRONG even when boolean
        # collision sees no intersection (cavity-hidden = invisible to
        # manifold intersection but physically impossible)
    }


async def validate_assembly_completeness(s: GuideToolSession, a: dict[str, Any]) -> dict[str, Any]:
    issues = _completeness_issues(s)
    placed = sorted(i.instance_id or i.part_id for i in s.state.assembly.instances)
    return {"ok": not issues, "issues": issues, "placed": placed}


def _done_guard(s: GuideToolSession) -> dict[str, Any] | None:
    if not s.state.assembly.instances:
        return {"ok": False, "error": "nothing placed — run solve_*_preview + place_instance"}
    # completeness gate: every required INSTANCE per step must be placed —
    # a part placed once does not satisfy later steps needing their own copy
    issues = _completeness_issues(s)
    if issues:
        return {"ok": False, "error": "incomplete assembly: " + "; ".join(issues[:6])}
    # physical gate: done must not ship a scene the audit calls wrong —
    # bad joints, buried parts, floating clusters, real solid
    # intersections. The reviewer reads the same numbers; the mission
    # must fix them HERE, not explain them away.
    audit = joint_geometry_audit(s)
    col = _scene(s).all_pairs_collision_report()
    probs: list[str] = []
    probs += [f"bad joint {r['joint']}" for r in audit["bad_joints"][:4]]
    probs += [f"{b['instance']} buried" for b in audit["buried_instances"][:4]]
    probs += [d["issue"] for d in audit["disconnected_instances"][:4]]
    probs += [f"collision {c}" for c in col["collisions"][:4]]
    probs += [r["issue"] for r in audit["routed_inside"][:4]]
    # plan-vs-joints reconciliation gates too — a mate declared in the
    # plan that never materialized (or landed on an undeclared part, or
    # left a bridge leg open) means the SCENE does not match the MANUAL
    # even when every joint is geometrically clean. Without these the
    # mission reported success on a bridge with a dangling leg
    probs += [u["issue"] for u in audit["unfulfilled_mates"][:4]]
    probs += [u["issue"] for u in audit["unexpected_mates"][:4]]
    probs += [b["issue"] for b in audit["bridge_incomplete"][:4]]
    if probs:
        return {"ok": False, "error": "unhealthy assembly: " + "; ".join(probs)}
    s.state.assembly.status = "complete"
    return None


def _norm2(x: str | None) -> str:
    """Canonical label form: case/punctuation-insensitive PLUS umlaut-folded
    both ways (ä→a, ae→a) — manuals and extractors mix "Wärmepumpe" with
    "Waermepumpe" freely. Applied to every alias/key AND lookup so a
    digraph label still resolves the umlaut part name."""
    import re

    n = re.sub(r"[^a-z0-9äöüß]+", " ", (x or "").lower()).strip()
    n = n.replace("ä", "a").replace("ö", "o").replace("ü", "u").replace("ß", "ss")
    return re.sub(r"ae|oe|ue", lambda m: m.group(0)[0], n)


def _squash(x: str | None) -> str:
    """Alnum-only canonical form — whitespace/punctuation are never
    semantically significant in part names ('Rohrbogen DN 22' vs 'Rohrbogen
    DN22' are the same token in every manual), so the exact resolution tier
    compares in this space. Still declaration-exact: no containment, no
    token inference — the strictness the coverage lint audits is preserved."""
    return re.sub(r"[^a-z0-9]+", "", _norm2(x))


from kiara.guide.tools import DONE_GUARDS  # noqa: E402

DONE_GUARDS["assembly"] = _done_guard

HANDLERS = {
    "find_matching_ports": find_matching_ports,
    "solve_attachment_preview": solve_attachment_preview,
    "solve_free_preview": solve_free_preview,
    "solve_env_preview": solve_env_preview,
    "place_instance": place_instance,
    "rotate_instance": rotate_instance,
    "unplace_instance": unplace_instance,
    "request_repair": request_repair,
    "resolve_open_mates": resolve_open_mates,
    "reset_step": reset_step,
    "render_assembly": render_assembly,
    "check_collisions": check_collisions,
    "validate_assembly_geometry": validate_assembly_geometry,
    "validate_assembly_completeness": validate_assembly_completeness,
}
