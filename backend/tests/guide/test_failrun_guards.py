"""Guards added from the 2026-11-30 eval failure analysis.

Three runs died on infrastructure/reporting bugs, not geometry:

* ``render_assembly`` reported "nothing placed" when the EXECUTOR failed
  (renders/ was root-owned, the uid-1000 executor hit Errno 13) — the
  reviewer filed phantom blockers against a healthy 13/13 scene and the
  repair loop demolished it.
* Dead-pair sinks (rim_4→rim_4, constant 10.7mm gap) were re-suggested
  by ``alternative_pairs``/``find_matching_ports``/``suggested_pair``
  even after _dead_pair_gate capped them.
* ``unplace_instance`` orphaned joint dependents without naming them.
* ``update_step`` on a missing step never mentioned ``create_step``.
* ``get_page_text`` re-reads burned the budget; diverse error classes
  stayed under every per-class cap.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

from kiara.guide.assembly_tools import (
    _add_alternative_pairs,
    find_matching_ports,
    render_assembly,
    unplace_instance,
)
from kiara.guide.session import GuideToolSession
from kiara.guide.state import (
    AssemblyInstance,
    DocumentIndex,
    GuidePart,
    GuideState,
    GuideStep,
    GuideSubStep,
    PageSummary,
    PortInfo,
)


def _ctx() -> MagicMock:
    ctx = MagicMock()
    ctx.runtime_settings = MagicMock(guide_image_budget=4)
    return ctx


def _sess(
    state: GuideState, mission: str = "assembly", executor=None, tmp_path=None
) -> GuideToolSession:
    return GuideToolSession(
        _ctx(),
        mission=mission,
        state=state,
        state_dir=str(tmp_path) if tmp_path else "/tmp/x",
        project_id=None,  # type: ignore[arg-type]
        guide_assets=[],
        executor=executor,
    )


def _socket(name: str, pos=(0, 0, 0)) -> PortInfo:
    return PortInfo(
        name=name,
        kind="cylinder",
        pos=list(pos),
        axis=[0, 0, -1],
        radius=11.0,
        inner_radius=9.9,
        outer_radius=12.8,
        depth=18.0,
        gender="female",
    )


def _spigot(name: str = "spigot") -> PortInfo:
    return PortInfo(
        name=name,
        kind="cylinder",
        pos=[0, 0, 0],
        axis=[0, 0, 1],
        radius=10.7,
        inner_radius=0.0,
        outer_radius=0.0,
        depth=0.0,
        gender="male",
    )


# --- P0-2: truthful render errors ---------------------------------------


def test_render_assembly_executor_failure_is_not_nothing_placed(tmp_path) -> None:
    """Executor failure must surface as infra error — 'nothing placed'
    made the reviewer file phantom blockers on a healthy scene."""
    mesh = tmp_path / "part.glb"
    mesh.write_bytes(b"glb")
    state = GuideState()
    state.parts.append(GuidePart(id="a", name="A", mesh_path=str(mesh)))
    state.assembly.instances.append(
        AssemblyInstance(
            part_id="a", instance_id="a#1", transform=[[1, 0, 0, 0]] * 3 + [[0, 0, 0, 1]]
        )
    )
    ex = MagicMock()
    ex.render_assembly = AsyncMock(
        return_value={"ok": False, "error": "Permission denied: renders"}
    )
    sess = _sess(state, executor=ex, tmp_path=tmp_path)
    res = asyncio.run(render_assembly(sess, {"step": 0}))
    assert res["ok"] is False
    assert "render failed" in res["error"]
    assert "Permission denied" in res["error"]
    assert "nothing placed" not in res["error"]


def test_render_assembly_truly_empty_scene(tmp_path) -> None:
    state = GuideState()  # no instances at all
    ex = MagicMock()
    ex.render_assembly = AsyncMock(return_value={"ok": True, "image_path": "x.png"})
    sess = _sess(state, executor=ex, tmp_path=tmp_path)
    res = asyncio.run(render_assembly(sess, {"step": 0}))
    assert res["ok"] is False
    assert "nothing placed" in res["error"]
    ex.render_assembly.assert_not_called()  # never attempted → honest "empty"


# --- P1-4: dead-pair exclusion ------------------------------------------


def _dead_pair_state() -> tuple[GuideState, AssemblyInstance]:
    state = GuideState()
    state.parts.append(
        GuidePart(
            id="hose",
            name="hose",
            ports=[_spigot("end")],
            bbox_min=[-40, -40, -40],
            bbox_max=[40, 40, 40],
        )
    )
    state.parts.append(
        GuidePart(
            id="casing",
            name="casing",
            ports=[_socket("rim_4"), _socket("rim_41", pos=(50, 0, 0))],
            bbox_min=[-40, -40, -40],
            bbox_max=[40, 40, 40],
        )
    )
    inst = AssemblyInstance(
        part_id="casing",
        instance_id="casing#1",
        transform=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    )
    state.assembly.instances.append(inst)
    return state, inst


def test_find_matching_ports_flags_dead_and_suggests_other(tmp_path) -> None:
    """A measured sink port must be flagged dead AND skipped by
    suggested_pair — the top-ranked suggestion being the sink is how the
    model re-probed rim_4 38x."""
    state, _ = _dead_pair_state()
    sess = _sess(state, tmp_path=tmp_path)
    sess._dead_pair_counts[("casing#1", "rim_4")] = 3  # capped sink
    res = asyncio.run(find_matching_ports(sess, {"part_id": "hose", "target_part_id": "casing#1"}))
    assert res["ok"] is True
    assert res["dead_fixed_ports"] == ["rim_4"]
    dead = [c for c in res["candidates"] if c.get("dead_end")]
    assert dead and all(str(c.get("fixed_port") or c.get("target_port")) == "rim_4" for c in dead)
    # suggested pair must NOT point at the dead port
    assert res["suggested_pair"]["target_port"] == "rim_41"


def test_add_alternative_pairs_excludes_dead(tmp_path) -> None:
    state, inst = _dead_pair_state()
    sess = _sess(state, tmp_path=tmp_path)
    sess._dead_pair_counts[("casing#1", "rim_4")] = 3
    moving = state.part_by_id("hose")
    fixed = state.part_by_id("casing")
    out: dict = {}
    _add_alternative_pairs(
        out, sess, moving, fixed, inst, {"moving_port": "end", "target_port": "rim_4"}
    )
    assert out["dead_fixed_ports"] == ["rim_4"]
    for pair in out.get("alternative_pairs", []):
        assert str(pair.get("fixed_port")) != "rim_4"


# --- P1-7: unplace_instance dependents warning ---------------------------


def test_unplace_instance_warns_stranded_dependents(tmp_path, monkeypatch) -> None:
    """Removing a host must name the joints it orphaned — the cascade that
    demolished casing#1 left 4 adapters unanchored with no warning."""
    import kiara.guide.assembly_tools as at

    monkeypatch.setattr(at, "joint_geometry_audit", lambda s: {})
    state = GuideState()
    state.parts.append(GuidePart(id="casing", name="C"))
    state.parts.append(GuidePart(id="adapter", name="A"))
    state.assembly.instances.append(AssemblyInstance(part_id="casing", instance_id="casing#1"))
    state.assembly.instances.append(AssemblyInstance(part_id="adapter", instance_id="adapter#1"))
    state.assembly.joints.append(
        {"moving_instance": "adapter#1", "fixed_instance": "casing#1", "step": 2}
    )
    sess = _sess(state, tmp_path=tmp_path)
    res = asyncio.run(unplace_instance(sess, {"part_id": "casing#1"}))
    assert res["ok"] is True
    assert res["stranded_dependents"] == ["adapter#1"]
    assert "anchored 1 dependent" in res["warning"]
    assert not state.assembly.joints  # joint torn down with the host


# --- P2-8: update_step not-found hint ------------------------------------


def test_update_step_not_found_names_create_step_in_steps_mission(tmp_path) -> None:
    from kiara.guide.step_tools import update_step

    state = GuideState()
    state.steps.append(GuideStep(number=1, text="t"))
    sess = _sess(state, mission="steps", tmp_path=tmp_path)
    res = asyncio.run(update_step(sess, {"number": 12, "text": "x"}))
    assert res["ok"] is False
    assert "create_step" in res["error"]


def test_update_step_not_found_lists_valid_elsewhere(tmp_path) -> None:
    from kiara.guide.step_tools import update_step

    state = GuideState()
    state.steps.append(GuideStep(number=1, text="t"))
    sess = _sess(state, mission="assembly", tmp_path=tmp_path)
    res = asyncio.run(update_step(sess, {"number": 12, "text": "x"}))
    assert res["ok"] is False
    assert "valid steps" in res["error"] and "create_step" not in res["error"]


# --- P2-9: get_page_text escalation --------------------------------------


def test_get_page_text_rereads_warn_then_refuse(tmp_path) -> None:
    state = GuideState()
    state.document = DocumentIndex(
        pages=[PageSummary(page=1, text="step text", classification="steps")]
    )
    sess = _sess(state, mission="steps", tmp_path=tmp_path)
    first = sess._tool_get_page_text({"page": 1})
    assert first["ok"] is True and "re-read" not in first.get("note", "")
    second = sess._tool_get_page_text({"page": 1})
    assert second["ok"] is True and "re-read" in second.get("note", "")
    third = sess._tool_get_page_text({"page": 1})
    assert third["ok"] is False and third["_streak_exempt"] is True


# --- P2-10: session-total error nudge ------------------------------------


def test_err_total_nudge_names_spend_in_guardrail(tmp_path) -> None:
    """Diverse error classes stay under every per-class cap — the
    guardrail must name the total spend so the model wraps up."""
    sess = _sess(GuideState(), tmp_path=tmp_path)
    sess._err_total = 10
    sess._err_class_counts[("bogus_tool", "boom")] = 4  # past _ERR_CLASS_CAP=3
    res = sess._err_class_gate("bogus_tool", {"ok": False, "error": "boom"})
    assert res["ok"] is False and res["_streak_exempt"] is True
    assert f"{sess._err_total} failed calls" in res["error"]


# --- P4: annotate dedupe --------------------------------------------------


def test_add_text_dedupes_identical_rerun(tmp_path) -> None:
    from kiara.guide.annotate_tools import add_text

    state = GuideState()
    state.steps.append(GuideStep(number=1, text="t"))
    sess = _sess(state, mission="annotate", tmp_path=tmp_path)
    a = {"step": 1, "text": "Schlauch aufschieben", "position": [1, 2, 3]}
    first = asyncio.run(add_text(sess, dict(a)))
    second = asyncio.run(add_text(sess, dict(a)))
    assert first["ok"] and second["ok"]
    assert second["deduped"] is True and second["index"] == first["index"]
    assert len(state.annotations) == 1


def test_add_arrow_dedupes_identical_rerun(tmp_path) -> None:
    from kiara.guide.annotate_tools import add_arrow

    state = GuideState()
    state.steps.append(GuideStep(number=1, text="t"))
    state.parts.append(GuidePart(id="hose", name="h"))
    sess = _sess(state, mission="annotate", tmp_path=tmp_path)
    a = {"step": 1, "part_id": "hose", "direction": "down", "label": "hier"}
    first = asyncio.run(add_arrow(sess, dict(a)))
    second = asyncio.run(add_arrow(sess, dict(a)))
    assert first["ok"] and second["ok"]
    assert second["deduped"] is True and second["index"] == first["index"]
    assert len(state.annotations) == 1


# --- P1-5/6: _restore_floor degrade --------------------------------------


def test_restore_floor_degrades_when_complete(tmp_path) -> None:
    """Mission dies but the deterministic floor already satisfies every
    step requirement → degrade to done, let review judge the real state."""
    from kiara.guide.guide_runner import _restore_floor

    state = GuideState()
    state.steps.append(
        GuideStep(
            number=1,
            text="place casing",
            required_parts=["casing"],
            sub_steps=[GuideSubStep(action="place", part="casing", part_pid="casing")],
        )
    )
    snap_inst = AssemblyInstance(part_id="casing", instance_id="casing#1", placed_in_step=1)
    state.assembly.instances.append(snap_inst)
    snap = state.assembly.model_copy(deep=True)
    sess = _sess(state, tmp_path=tmp_path)
    ok = _restore_floor(state, tmp_path, snap, sess, "assembly", "budget")
    assert ok is True
    assert "assembly" in state.missions_done


def test_restore_floor_refuses_when_incomplete(tmp_path) -> None:
    """A floor with open step requirements must NOT degrade — the mission
    genuinely failed."""
    from kiara.guide.guide_runner import _restore_floor

    state = GuideState()
    state.steps.append(
        GuideStep(
            number=1,
            text="place casing",
            required_parts=["casing"],
            sub_steps=[GuideSubStep(action="place", part="casing", part_pid="casing")],
        )
    )
    snap = state.assembly.model_copy(deep=True)  # empty floor
    sess = _sess(state, tmp_path=tmp_path)
    ok = _restore_floor(state, tmp_path, snap, sess, "assembly", "budget")
    assert ok is False
    assert "assembly" not in state.missions_done
