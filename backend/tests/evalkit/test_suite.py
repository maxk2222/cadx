"""Suite loading / validation: the 3 shipped cases + schema rules."""

from __future__ import annotations

import json

import pytest

from kiara.evalkit.paths import SUITE_DIR
from kiara.evalkit.suite import (
    ASSET_STAGES,
    CHILD_VERSION_STAGES,
    SAME_VERSION_STAGES,
    EvalCase,
    EvalStage,
    load_case,
    load_suite,
)


def test_shipped_suite_loads_and_validates():
    cases = load_suite()
    # pinned in the loader's difficulty order — the deletion protection of
    # the suite: a silently dropped case weakens the regression net, so the
    # exact roll is asserted here. adding a case means updating THIS list
    # (the files test below derives from it and needs no pin of its own).
    assert [c.name for c in cases] == [
        "l_bracket_rib",
        "m10_csk_screw",
        "m8_tapped_plate",
        "agent_fem_bc",
        "ball_m8_tap",
        "block_sidewall_tap",
        "helical_pinion_shaft",
        "m8_hex_screw_threadlen",
        "nema17_mount_research",
        "sprocket_520_45t",
        "aircraft_wing",
        "bearing_bracket_topopt",
        "kiara_guide_no_pipes",
        "kiara_guide_two_pipes",
        "kiara_heatpump_guide",
        "kiara_ikea_lack",
        "marine_propeller",
        "marine_propeller_autonomous",
        "pressure_tank_autonomous",
        "robot_arm_infill_escalate",
        "robot_arm_infill_guided",
        "robot_arm_mount",
        "robot_arm_mount_autonomous",
        "kiara_abench_122",
        "kiara_abench_274",
        "kiara_abench_281",
        "kiara_guide_bare",
        "kiara_guide_text_endstate",
        "kiara_guide_textonly",
        "kiara_ikea_bekvaem",
        "kiara_ikea_bekvaem2",
        "kiara_ikea_eket",
        "kiara_abench_11",
        "kiara_abench_245",
        "kiara_abench_365",
        "kiara_guide_blender",
        "kiara_guide_missing_part",
        "kiara_ikea_dalfred",
        "kiara_ikea_eket2",
    ]
    # structural invariant instead of a difficulty pin: the loader sorts by
    # difficulty, so the sequence is non-decreasing — that is the whole truth
    # a test can assert here. the exact distribution is editorial content of
    # the case files; pinning it duplicated friction without protection.
    diffs = [c.difficulty for c in cases]
    assert diffs == sorted(diffs)
    for c in cases:
        assert c.project.startswith("eval:")
        assert c.stages[0].type in ("generate", "meshgen", "guide")
        for s in c.stages:
            assert s.type in CHILD_VERSION_STAGES | SAME_VERSION_STAGES | ASSET_STAGES
            for g in s.gates:
                assert g.get("type"), f"gate without type in {c.name}/{s.id}"


def test_case_entities_split():
    """Every stage type maps to exactly one entity class."""
    all_types = CHILD_VERSION_STAGES | SAME_VERSION_STAGES | ASSET_STAGES
    assert not (CHILD_VERSION_STAGES & SAME_VERSION_STAGES)
    assert not (CHILD_VERSION_STAGES & ASSET_STAGES)
    # fem/reexport write onto the same version — never a child
    assert {"fem", "reexport"} <= SAME_VERSION_STAGES
    assert {"generate", "optimize", "meshgen"} <= CHILD_VERSION_STAGES
    assert {"imagegen", "imageedit"} <= ASSET_STAGES
    for c in load_suite():
        for s in c.stages:
            assert s.type in all_types


def test_enabled_stages_filter():
    case = load_case("robot_arm_mount")
    assert case is not None
    enabled = case.enabled_stages()
    assert [s.id for s in enabled] == ["codegen", "fem", "topopt", "refine"]
    refine = enabled[-1]
    assert refine.type == "refine"
    assert refine.load_cases and refine.material == "aluminum"
    assert {g.get("type") for g in refine.gates} >= {"holes", "fem"}
    only_fem = case.enabled_stages({"fem"})
    assert [s.id for s in only_fem] == ["fem"]
    by_type = case.enabled_stages({"optimize"})
    assert [s.id for s in by_type] == ["topopt"]


def test_load_case_unknown_returns_none():
    assert load_case("does_not_exist") is None


def test_stage_validator_requirements():
    with pytest.raises(ValueError, match="unknown stage type"):
        EvalStage(id="x", type="bogus")
    with pytest.raises(ValueError, match="needs a prompt"):
        EvalStage(id="x", type="generate")
    with pytest.raises(ValueError, match="needs `params`"):
        EvalStage(id="x", type="params")
    ok = EvalStage(id="x", type="generate", prompt="box")
    assert ok.enabled is True


def test_case_validator_rules(tmp_path):
    bad = {
        "name": "bad",
        "stages": [
            {"id": "a", "type": "fem"},  # first stage must be generate/meshgen
        ],
    }
    with pytest.raises(ValueError, match="first stage"):
        EvalCase.model_validate(bad)
    dup = {
        "name": "bad2",
        "stages": [
            {"id": "a", "type": "generate", "prompt": "p"},
            {"id": "a", "type": "fem"},
        ],
    }
    with pytest.raises(ValueError, match="duplicate"):
        EvalCase.model_validate(dup)
    fwd = {
        "name": "bad3",
        "stages": [
            {"id": "a", "type": "generate", "prompt": "p", "from_stage": "later"},
            {"id": "later", "type": "fem"},
        ],
    }
    with pytest.raises(ValueError, match="earlier stage"):
        EvalCase.model_validate(fwd)


def test_suite_files_present():
    """Disk/loader consistency — not a second pin: every file on disk must be
    a loadable case and every loaded case must come from a file. The exact
    roll itself is pinned once in test_shipped_suite_loads_and_validates;
    duplicating it here only ever produced drift, never protection."""
    files = sorted(p.name for p in SUITE_DIR.glob("*.json"))
    case_files = sorted(f"{c.name}.json" for c in load_suite())
    assert files == case_files
    for p in SUITE_DIR.glob("*.json"):
        json.loads(p.read_text(encoding="utf-8"))  # valid JSON


def test_guide_stage_validation():
    # guide is a legal first stage and needs a pdf path
    ok = EvalStage(id="g", type="guide", pdf="evals/assets/x.pdf")
    assert ok.type == "guide" and ok.max_resumes == 3
    with pytest.raises(ValueError, match="needs `pdf`"):
        EvalStage(id="g", type="guide", pdf="")
    case = EvalCase(
        name="g_case",
        stages=[EvalStage(id="g", type="guide", pdf="x.pdf")],
    )
    assert case.stages[0].type == "guide"
    assert "guide" in CHILD_VERSION_STAGES
