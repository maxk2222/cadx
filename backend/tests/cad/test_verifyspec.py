"""verify_spec conformance report — pure dict inputs, no geometry needed.

The report consolidates executor-side evidence (analysis / features / dfm /
step roundtrip) into a canonical PASS/FAIL/UNVERIFIED verdict per tier. A
skipped detector must read UNVERIFIED, never FAIL.
"""

import json

import pytest

from kiara.cad.verifyspec import verify_spec


def _spec(**over):
    spec = {
        "name": "bracket",
        "length_x": {"value": 100.0, "source": "stated"},
        "width_y": {"value": 50.0, "source": "stated"},
        "height_z": {"value": 20.0, "source": "stated"},
        "features": [],
    }
    spec.update(over)
    return spec


def _res(**over):
    res = {
        "ok": True,
        "error": None,
        "analysis": {
            "bbox_size": [100.0, 50.0, 20.0],
            "solid_count": 1,
            "is_valid": True,
            "watertight": True,
            "volume": 100_000.0,
            "source": "brep",
        },
        "features": {
            "step_roundtrip": {"checked": True, "ok": True, "reimported_valid": True},
        },
        "dfm": {"process": "fdm", "warnings": [], "summary": ""},
    }
    res.update(over)
    return res


def _by_name(report):
    return {c["name"]: c for c in report["checks"]}


def test_clean_pass():
    report = verify_spec(_spec(), _res())
    assert report["status"] == "PASS"
    checks = _by_name(report)
    for name in ("executes", "single_valid_solid", "brep_defects", "step_roundtrip"):
        assert checks[name]["status"] == "PASS", checks[name]
    for name in ("envelope_x", "envelope_y", "envelope_z"):
        assert checks[name]["status"] == "PASS"
    assert checks["dfm"]["status"] == "PASS"
    json.dumps(report)


def test_requested_fillet_missing_on_reliable_brep_fails():
    spec = _spec(features=[{"name": "inner fillet", "type": "fillet", "dims": {"radius": 3.0}}])
    res = _res(features={"rounds": [], "fillets": [], "approximate": False})
    report = verify_spec(spec, res, feature_findings=[])
    check = _by_name(report)["feat_0_fillet"]
    assert check["status"] == "FAIL"
    assert "not detected" in check["evidence"]["reason"]
    assert report["status"] == "FAIL"


def test_requested_fillet_radius_passes_with_analytic_evidence():
    spec = _spec(features=[{"name": "inner fillet", "type": "fillet", "dims": {"radius": 3.0}}])
    res = _res(features={"rounds": [3.02], "approximate": False})
    report = verify_spec(spec, res, feature_findings=[])
    check = _by_name(report)["feat_0_fillet"]
    assert check["status"] == "PASS"
    assert check["evidence"]["matched_radius_mm"] == pytest.approx(3.02)


def test_missing_fillet_on_approximate_geometry_is_unverified():
    spec = _spec(features=[{"name": "inner fillet", "type": "fillet", "dims": {"radius": 3.0}}])
    res = _res(features={"rounds": [], "fillets": [], "approximate": True})
    check = _by_name(verify_spec(spec, res, feature_findings=[]))["feat_0_fillet"]
    assert check["status"] == "UNVERIFIED"


def test_wrong_fillet_radius_fails():
    spec = _spec(features=[{"name": "inner fillet", "type": "fillet", "dims": {"radius": 3.0}}])
    res = _res(features={"rounds": [1.0], "approximate": False})
    check = _by_name(verify_spec(spec, res, feature_findings=[]))["feat_0_fillet"]
    assert check["status"] == "FAIL"


def test_exec_failure_is_fail():
    res = _res(ok=False, error="sandbox timeout", analysis=None, features={}, dfm=None)
    report = verify_spec(_spec(), res)
    assert report["status"] == "FAIL"
    checks = _by_name(report)
    assert checks["executes"]["status"] == "FAIL"
    assert "timeout" in checks["executes"]["evidence"]["error"]
    # nothing downstream ran — UNVERIFIED, not more FAILs
    assert checks["single_valid_solid"]["status"] == "UNVERIFIED"
    assert checks["dfm"]["status"] == "UNVERIFIED"


def test_invalid_solid_fails_structural():
    res = _res(analysis={"bbox_size": [100.0, 50.0, 20.0], "solid_count": 1, "is_valid": False})
    report = verify_spec(_spec(), res)
    assert report["status"] == "FAIL"
    assert _by_name(report)["single_valid_solid"]["status"] == "FAIL"


def test_multi_solid_fails():
    res = _res(analysis={"bbox_size": [100.0, 50.0, 20.0], "solid_count": 3, "is_valid": True})
    assert _by_name(verify_spec(_spec(), res))["single_valid_solid"]["status"] == "FAIL"


def test_catalog_threaded_fastener_allows_valid_compound_geometry():
    spec = _spec(
        standard_parts=[
            {"class_name": "CounterSunkScrew", "fastener_type": "iso10642", "size": "M10-1.5"}
        ]
    )
    res = _res(
        analysis={"bbox_size": [100.0, 50.0, 20.0], "solid_count": 24, "is_valid": True},
        thread_count=1,
        bom=[{"part_class": "CounterSunkScrew", "type": "iso10642", "size": "M10-1.5", "count": 1}],
    )
    check = _by_name(verify_spec(spec, res))["single_valid_solid"]
    assert check["status"] == "PASS"
    assert check["evidence"]["declared_standard_component_set"] is True


def test_dim_drift_fails_envelope():
    res = _res(analysis={"bbox_size": [100.0, 50.0, 40.0], "solid_count": 1, "is_valid": True})
    report = verify_spec(_spec(), res)
    assert report["status"] == "FAIL"
    z = _by_name(report)["envelope_z"]
    assert z["status"] == "FAIL"
    assert z["evidence"]["expected_mm"] == 20.0
    assert z["evidence"]["actual_mm"] == 40.0
    # the conforming axes still pass
    assert _by_name(report)["envelope_x"]["status"] == "PASS"


def test_envelope_bound_shrunken_part_passes():
    # topopt semantics: stated dims are an upper bound — SIMP legitimately
    # removes material, so a smaller bbox must PASS, not "dim drift" FAIL
    res = _res(analysis={"bbox_size": [80.0, 40.0, 15.0], "solid_count": 1, "is_valid": True})
    report = verify_spec(_spec(), res, envelope_bound_only=True)
    checks = _by_name(report)
    for ax in "xyz":
        assert checks[f"envelope_{ax}"]["status"] == "PASS", checks[f"envelope_{ax}"]
        assert checks[f"envelope_{ax}"]["evidence"]["bound"] == "upper"
    assert report["status"] == "PASS"


def test_envelope_bound_overshoot_fails():
    # exceeding the stated envelope past tolerance is still a hard FAIL —
    # the bound only forgives shrinking, never growth
    res = _res(analysis={"bbox_size": [130.0, 50.0, 20.0], "solid_count": 1, "is_valid": True})
    report = verify_spec(_spec(), res, envelope_bound_only=True)
    x = _by_name(report)["envelope_x"]
    assert x["status"] == "FAIL"
    assert x["evidence"]["over_mm"] > 0
    assert report["status"] == "FAIL"


def test_envelope_bound_within_tolerance_passes():
    # a 1% overshoot sits inside the 2% tolerance band
    res = _res(analysis={"bbox_size": [101.0, 50.0, 20.0], "solid_count": 1, "is_valid": True})
    report = verify_spec(_spec(), res, envelope_bound_only=True)
    assert _by_name(report)["envelope_x"]["status"] == "PASS"


def test_inferred_dims_are_unverified_not_failed():
    spec = _spec(height_z={"value": 999.0, "source": "inferred"})
    report = verify_spec(spec, _res())
    assert _by_name(report)["envelope_z"]["status"] == "UNVERIFIED"
    assert report["status"] == "PASS"


def test_missing_feature_evidence_is_unverified():
    spec = _spec(features=[{"name": "mounting hole", "type": "hole", "count": 4}])
    res = _res(features={})
    report = verify_spec(spec, res)
    assert _by_name(report)["spec_features"]["status"] == "UNVERIFIED"
    assert report["status"] == "PASS"  # absent evidence is not a failure


def test_findings_none_is_unverified():
    spec = _spec(features=[{"name": "hole", "type": "hole"}])
    res = _res(features={"total_holes": 1, "hole_groups": [{"diameter": 5.0, "count": 1}]})
    report = verify_spec(spec, res)  # findings not supplied
    assert _by_name(report)["spec_features"]["status"] == "UNVERIFIED"
    assert report["status"] == "PASS"


def test_major_finding_fails_features():
    spec = _spec(features=[{"name": "hole", "type": "hole"}])
    res = _res(features={"total_holes": 0, "hole_groups": []})
    findings = [{"feature": "hole", "expected": "1 hole", "actual": "missing", "severity": "major"}]
    report = verify_spec(spec, res, feature_findings=findings)
    assert report["status"] == "FAIL"
    c = _by_name(report)["spec_features"]
    assert c["status"] == "FAIL"
    assert c["evidence"]["major_findings"] == 1


def test_minor_findings_do_not_fail():
    spec = _spec(features=[{"name": "hole", "type": "hole"}])
    res = _res(features={"total_holes": 1, "hole_groups": [{"diameter": 5.1, "count": 1}]})
    findings = [{"feature": "hole", "expected": "Ø5", "actual": "Ø5.1", "severity": "minor"}]
    report = verify_spec(spec, res, feature_findings=findings)
    assert _by_name(report)["spec_features"]["status"] == "PASS"
    assert report["status"] == "PASS"


def test_defect_present_fails_with_evidence():
    res = _res(
        analysis={"bbox_size": [100.0, 50.0, 20.0], "solid_count": 1, "is_valid": False},
        features={
            "defects": [
                {"kind": "BRepCheck_InvalidImbricationOfShell", "face": 3, "at": [1.0, 2.0, 3.0]}
            ],
            "step_roundtrip": {"checked": True, "ok": True},
        },
    )
    report = verify_spec(_spec(), res)
    assert report["status"] == "FAIL"
    c = _by_name(report)["brep_defects"]
    assert c["status"] == "FAIL"
    assert c["evidence"]["defects"][0]["face"] == 3


def test_step_roundtrip_warning_fails():
    res = _res(
        features={
            "step_roundtrip": {
                "checked": True,
                "ok": False,
                "warning": "STEP roundtrip: re-imported shape fails BRepCheck",
            }
        }
    )
    report = verify_spec(_spec(), res)
    assert report["status"] == "FAIL"
    assert _by_name(report)["step_roundtrip"]["status"] == "FAIL"


def test_step_roundtrip_skipped_is_unverified():
    res = _res(features={"step_roundtrip": {"checked": False, "skipped": "2000 faces > cap"}})
    report = verify_spec(_spec(), res)
    assert _by_name(report)["step_roundtrip"]["status"] == "UNVERIFIED"
    assert report["status"] == "PASS"


def test_skipped_detectors_never_fail():
    # light pipeline: no dfm, no feature evidence — only structural checks stand
    res = _res(features={}, dfm=None)
    report = verify_spec(_spec(min_wall_mm=0.8), res)
    assert _by_name(report)["dfm"]["status"] == "UNVERIFIED"
    assert _by_name(report)["min_wall"]["status"] == "UNVERIFIED"
    assert report["status"] == "PASS"


def test_dfm_high_warning_fails_robustness():
    res = _res(
        dfm={
            "process": "fdm",
            "warnings": [
                {"code": "thin_wall", "severity": "high", "message": "wall 0.3 mm < 0.8 mm"}
            ],
        }
    )
    report = verify_spec(_spec(min_wall_mm=0.8), res)
    assert _by_name(report)["dfm"]["status"] == "FAIL"
    assert _by_name(report)["min_wall"]["status"] == "FAIL"
    assert report["status"] == "FAIL"


def test_hole_pattern_when_recognition_ran():
    spec = _spec(features=[{"name": "bolt circle", "type": "pattern", "count": 6}])
    res = _res(
        features={
            "recognition_ran": True,
            "hole_patterns": [{"kind": "bolt_circle", "count": 6, "diameter": 42.0}],
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    assert _by_name(report)["hole_patterns"]["status"] == "PASS"


def test_hole_pattern_missing_fails():
    spec = _spec(features=[{"name": "bolt circle", "type": "pattern", "count": 6}])
    res = _res(features={"recognition_ran": True, "hole_patterns": []})
    report = verify_spec(spec, res, feature_findings=[])
    assert _by_name(report)["hole_patterns"]["status"] == "FAIL"
    assert report["status"] == "FAIL"


def test_pattern_unverified_when_recognition_skipped():
    spec = _spec(features=[{"name": "bolt circle", "type": "pattern", "count": 6}])
    res = _res(features={"recognition_ran": False})
    report = verify_spec(spec, res, feature_findings=[])
    assert _by_name(report)["hole_patterns"]["status"] == "UNVERIFIED"
    assert report["status"] == "PASS"


def test_no_spec_structural_only():
    report = verify_spec(None, _res())
    checks = _by_name(report)
    assert checks["envelope"]["status"] == "UNVERIFIED"
    assert "spec_features" not in checks
    assert report["status"] == "PASS"


def test_report_is_json_serializable():
    report = verify_spec(_spec(), _res())
    assert json.loads(json.dumps(report)) == report
    keys = set(report)
    assert keys == {"status", "checks", "summary", "dropped_features"}
    for c in report["checks"]:
        assert set(c) == {"name", "tier", "status", "evidence"}
        assert c["status"] in ("PASS", "FAIL", "UNVERIFIED")


def test_mesh_source_checks_are_unverified():
    res = _res(
        analysis={
            "bbox_size": [100.0, 50.0, 20.0],
            "solid_count": 1,
            "is_valid": True,
            "watertight": True,
            "source": "mesh",
        },
        features={},
    )
    report = verify_spec(_spec(), res)
    checks = _by_name(report)
    assert checks["brep_defects"]["status"] == "UNVERIFIED"
    assert checks["step_roundtrip"]["status"] == "UNVERIFIED"
    assert checks["single_valid_solid"]["status"] == "PASS"
    assert report["status"] == "PASS"


# ---------------------------------------------------------------------------
# M4 — per-feature placement checks (the l_bracket trap class)
# ---------------------------------------------------------------------------


def _feat(**over):
    f = {
        "name": "feat",
        "type": "hole",
        "description": "",
        "dims": {},
        "position": "",
        "axis": "",
        "count": 1,
        "source": "stated",
    }
    f.update(over)
    return f


def _hole_group(**over):
    g = {
        "id": "",
        "diameter": 5.0,
        "count": 1,
        "axis": "+z",
        "depth_class": "through",
        "centers": [],
        "blocked": 0,
        "elongated": False,
    }
    g.update(over)
    return g


def test_slot_on_wrong_axis_fails():
    """l_bracket trap: spec wants the leg slot through z, the part has the
    slot bored through x — envelope stays legal, placement must FAIL."""
    spec = _spec(features=[_feat(name="leg slot", type="slot", axis="z")])
    res = _res(
        features={
            "hole_groups": [_hole_group(id="s1", diameter=12.4, axis="+x", elongated=True)],
            "slots": 1,
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_axis"]
    assert c["status"] == "FAIL"
    assert c["evidence"]["expected_axis"] == "z"
    assert c["evidence"]["measured_axes"] == ["x"]
    assert c["evidence"]["measured_ids"] == ["s1"]
    assert report["status"] == "FAIL"


def test_round_hole_on_wrong_axis_fails():
    spec = _spec(features=[_feat(name="mount", type="hole", axis="z")])
    res = _res(features={"hole_groups": [_hole_group(id="h1", axis="+y")]})
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_axis"]
    assert c["status"] == "FAIL"
    assert c["evidence"]["expected_axis"] == "z"
    assert c["evidence"]["measured_axes"] == ["y"]
    assert "h1" in c["evidence"]["measured_ids"]


def test_slot_satisfied_by_round_hole_is_kind_mismatch():
    """A round bore never satisfies a slot spec — kind mismatch FAIL even
    without a stated axis (recognition evidence was available: absence is
    proven, not merely unmeasured)."""
    spec = _spec(features=[_feat(name="slot", type="slot")])
    res = _res(
        features={
            "hole_groups": [_hole_group(id="h1", axis="+z")],
            "recognition_ran": True,
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_kind"]
    assert c["status"] == "FAIL"
    assert "kind mismatch" in c["evidence"]["reason"]
    assert c["evidence"]["measured_kinds"] == ["hole"]


def test_hole_satisfied_by_measured_slot_is_kind_mismatch():
    spec = _spec(features=[_feat(name="mount", type="hole")])
    res = _res(
        features={
            "hole_groups": [_hole_group(id="s1", axis="+z", elongated=True)],
            "slots": 1,
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    assert _by_name(report)["feat_0_kind"]["status"] == "FAIL"


def test_correct_placement_passes():
    spec = _spec(features=[_feat(name="mount", type="hole", axis="z", count=2)])
    res = _res(
        features={
            "hole_groups": [_hole_group(id="h1", axis="-z", count=2)],
            "total_holes": 2,
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_axis"]
    assert c["status"] == "PASS"
    assert c["evidence"]["measured_ids"] == ["h1"]
    assert report["status"] == "PASS"


def test_placement_unverified_without_measured_data():
    """No measured void evidence at all -> UNVERIFIED, never FAIL."""
    spec = _spec(features=[_feat(name="mount", type="hole", axis="z")])
    res = _res(features={"step_roundtrip": {"checked": True, "ok": True}})
    report = verify_spec(spec, res, feature_findings=[])
    assert _by_name(report)["feat_0_axis"]["status"] == "UNVERIFIED"
    assert report["status"] == "PASS"


def test_rib_proud_of_envelope_fails():
    """l_bracket trap: ribs on the ±y side faces push the measured width past
    the stated 40 mm envelope."""
    spec = _spec(
        length_x={"value": 60.0, "source": "stated"},
        width_y={"value": 40.0, "source": "stated"},
        height_z={"value": 30.0, "source": "stated"},
        features=[_feat(name="ribs", type="rib", position="outer y sides")],
    )
    res = _res(analysis={"bbox_size": [60.0, 44.0, 30.0], "solid_count": 1, "is_valid": True})
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_envelope"]
    assert c["status"] == "FAIL"
    assert c["evidence"]["envelope_mm"] == {"y": 40.0}
    assert c["evidence"]["measured_extent_mm"]["y"] == 44.0
    assert c["evidence"]["protrusions"][0]["axis"] == "y"
    assert report["status"] == "FAIL"


def test_rib_inside_envelope_passes():
    spec = _spec(features=[_feat(name="ribs", type="rib", position="outer y sides")])
    report = verify_spec(spec, _res(), feature_findings=[])
    c = _by_name(report)["feat_0_envelope"]
    assert c["status"] == "PASS"
    assert c["evidence"]["measured_extent_mm"]["y"] == 50.0


def test_protrusion_unverified_without_stated_dims():
    spec = _spec(
        length_x={"value": 60.0, "source": "inferred"},
        width_y={"value": 40.0, "source": "inferred"},
        height_z={"value": 30.0, "source": "inferred"},
        features=[_feat(name="ribs", type="rib")],
    )
    report = verify_spec(spec, _res(), feature_findings=[])
    assert _by_name(report)["feat_0_envelope"]["status"] == "UNVERIFIED"


def test_boss_wider_than_envelope_fails():
    """A measured boss Ø60 on a stated-50-wide part cannot fit inside."""
    spec = _spec(features=[_feat(name="post", type="boss")])
    res = _res(features={"bosses": [{"id": "b1", "axis": "+z", "diameter": 60.0, "height": 8.0}]})
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_envelope"]
    assert c["status"] == "FAIL"
    assert any(p.get("boss_id") == "b1" for p in c["evidence"]["protrusions"])
    assert c["evidence"]["measured_ids"] == ["b1"]


def test_position_offset_verified():
    spec = _spec(features=[_feat(name="mount", type="hole", position="x=12")])
    res = _res(
        features={
            "hole_groups": [_hole_group(id="h1", centers=[[12.3, 0.0]])],
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_position"]
    assert c["status"] == "PASS"


def test_position_offset_violated_fails():
    spec = _spec(features=[_feat(name="mount", type="hole", position="x=12")])
    res = _res(features={"hole_groups": [_hole_group(id="h1", centers=[[20.0, 0.0]])]})
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_position"]
    assert c["status"] == "FAIL"
    assert c["evidence"]["violations"][0]["axis"] == "x"
    assert c["evidence"]["measured_ids"] == ["h1"]


def test_position_face_hint_checked():
    spec = _spec(features=[_feat(name="mount", type="hole", position="+y face")])
    res = _res(features={"hole_groups": [_hole_group(id="h1", centers=[[0.0, 8.0]])]})
    report = verify_spec(spec, res, feature_findings=[])
    assert _by_name(report)["feat_0_position"]["status"] == "PASS"
    res_bad = _res(features={"hole_groups": [_hole_group(id="h1", centers=[[0.0, -8.0]])]})
    report = verify_spec(spec, res_bad, feature_findings=[])
    assert _by_name(report)["feat_0_position"]["status"] == "FAIL"


def test_position_midplane_is_unverified_not_failed():
    spec = _spec(features=[_feat(name="mount", type="hole", position="front face")])
    res = _res(features={"hole_groups": [_hole_group(id="h1", centers=[[0.0, 0.0]])]})
    report = verify_spec(spec, res, feature_findings=[])
    assert _by_name(report)["feat_0_position"]["status"] == "UNVERIFIED"


def test_face_hint_ignores_foreign_candidate_axis_coords():
    """robot-arm M12 bore: declared '+z face' read a foreign pocket's z=10
    as the feature's mouth height while the real bore's z is unmeasured.
    Face evidence only counts position-consistent centres."""
    spec = _spec(
        height_z={"value": 40.0, "source": "stated"},
        features=[
            _feat(
                name="M12 tapped bore",
                type="hole",
                axis="z",
                position="x=0, y=0, through z=0..25, opens on top (+z) face",
            )
        ],
    )
    res = _res(
        analysis={
            "bbox_size": [100.0, 80.0, 40.0],
            "bbox_min": [-50.0, -40.0, 0.0],
            "bbox_max": [50.0, 40.0, 40.0],
            "solid_count": 1,
            "is_valid": True,
            "watertight": True,
            "volume": 100_000.0,
            "source": "brep",
        },
        features={
            "hole_groups": [
                _hole_group(id="h1", axis="+z", centers_xyz=[[0.0, 0.0, None]]),
                _hole_group(
                    id="h3",
                    axis="-z",
                    centers_xyz=[
                        [-42.0, -32.0, None],
                        [42.0, -32.0, None],
                        [-42.0, 32.0, None],
                        [42.0, 32.0, None],
                    ],
                ),
                _hole_group(
                    id="p1",
                    axis="-z",
                    depth_class="blind",
                    centers_xyz=[[-42.0, -32.0, 10.0]],
                ),
            ]
        },
    )
    c = _by_name(verify_spec(spec, res, feature_findings=[]))["feat_0_position"]
    assert c["status"] == "UNVERIFIED"
    assert not c["evidence"].get("violations")


def test_radial_count_missing_blades_fails():
    """propeller trap: spec declares 5 blades around z, the part is a solid
    disk — radial_peaks=0 must FAIL, not sail through as type=other."""
    spec = _spec(
        features=[
            _feat(
                name="blade",
                type="other",
                count=5,
                position="5 instances at 72 deg spacing around Z, radial from hub r=22",
            )
        ]
    )
    res = _res(features={"radial_peaks": {"x": 0, "y": 0, "z": 0}})
    c = _by_name(verify_spec(spec, res, feature_findings=[]))["feat_0_radial"]
    assert c["status"] == "FAIL"
    assert c["evidence"]["declared_count"] == 5
    assert c["evidence"]["measured"] == 0


def test_radial_count_matching_blades_passes():
    spec = _spec(
        features=[
            _feat(
                name="blade",
                type="other",
                count=5,
                position="5 instances at 72 deg spacing around Z",
            )
        ]
    )
    res = _res(features={"radial_peaks": {"x": 0, "y": 0, "z": 5}})
    c = _by_name(verify_spec(spec, res, feature_findings=[]))["feat_0_radial"]
    assert c["status"] == "PASS"
    assert c["evidence"]["axis"] == "z"


def test_radial_count_unverified_without_measurement():
    spec = _spec(
        features=[
            _feat(name="fins", type="other", count=4, position="4 fins evenly spaced around y")
        ]
    )
    res = _res(features={})
    c = _by_name(verify_spec(spec, res, feature_findings=[]))["feat_0_radial"]
    assert c["status"] == "UNVERIFIED"


def test_radial_count_skipped_for_plain_other_feature():
    """count=1 or no radial wording → no feat_N_radial check at all."""
    spec = _spec(features=[_feat(name="logo", type="other", count=1, position="top face")])
    res = _res(features={"radial_peaks": {"x": 0, "y": 0, "z": 1}})
    checks = _by_name(verify_spec(spec, res, feature_findings=[]))
    assert "feat_0_radial" not in checks


def test_radial_count_not_applied_to_void_features():
    """a bolt circle is already verified via hole_groups — the radial
    silhouette check must not double-report on void-typed features."""
    spec = _spec(
        features=[
            _feat(
                name="bolt circle",
                type="hole",
                axis="z",
                count=4,
                position="4 holes at 90 deg spacing around z",
            )
        ]
    )
    res = _res(
        features={
            "radial_peaks": {"x": 0, "y": 0, "z": 0},
            "hole_groups": [
                _hole_group(
                    id="h1",
                    axis="+z",
                    centers_xyz=[
                        [20.0, 0.0, None],
                        [0.0, 20.0, None],
                        [-20.0, 0.0, None],
                        [0.0, -20.0, None],
                    ],
                )
            ],
        }
    )
    checks = _by_name(verify_spec(spec, res, feature_findings=[]))
    assert "feat_0_radial" not in checks


def test_radial_count_any_axis_fallback():
    """'evenly spaced' with no resolvable axis compares the dominant profile."""
    spec = _spec(
        features=[_feat(name="teeth", type="other", count=6, position="6 teeth evenly spaced")]
    )
    res = _res(features={"radial_peaks": {"x": 0, "y": 0, "z": 4}})
    c = _by_name(verify_spec(spec, res, feature_findings=[]))["feat_0_radial"]
    assert c["status"] == "FAIL"
    assert c["evidence"]["measured"] == 4


def test_face_hint_still_fails_when_all_centres_candidates():
    """No declared coords: every candidate is consistent, so a topmost
    centre far below the +z face is still a real violation."""
    spec = _spec(
        height_z={"value": 40.0, "source": "stated"},
        features=[_feat(name="vent", type="hole", axis="z", position="+z face")],
    )
    res = _res(
        analysis={
            "bbox_size": [100.0, 80.0, 40.0],
            "bbox_min": [-50.0, -40.0, 0.0],
            "bbox_max": [50.0, 40.0, 40.0],
            "solid_count": 1,
            "is_valid": True,
            "watertight": True,
            "volume": 100_000.0,
            "source": "brep",
        },
        features={
            "hole_groups": [
                _hole_group(
                    id="p1",
                    axis="-z",
                    depth_class="blind",
                    centers_xyz=[[-42.0, -32.0, 10.0]],
                ),
            ]
        },
    )
    assert (
        _by_name(verify_spec(spec, res, feature_findings=[]))["feat_0_position"]["status"] == "FAIL"
    )


def test_position_prose_is_unverified():
    spec = _spec(features=[_feat(name="mount", type="hole", position="somewhere sensible")])
    res = _res(features={"hole_groups": [_hole_group(id="h1", centers=[[0.0, 8.0]])]})
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_position"]
    assert c["status"] == "UNVERIFIED"
    assert "not machine-parseable" in c["evidence"]["reason"]


def _res_bbox90(**over):
    """90 mm long part spanning x in [-45, +45] — the end-offset fixture."""
    res = _res(
        analysis={
            "bbox_size": [90.0, 30.0, 20.0],
            "bbox_min": [-45.0, -15.0, 0.0],
            "bbox_max": [45.0, 15.0, 20.0],
            "solid_count": 1,
            "is_valid": True,
        }
    )
    res.update(over)
    return res


def test_position_end_offset_verified():
    """'75mm from -X end' resolves against the measured bbox to x=xmin+75=+30
    — not the absolute x=75 the codegen bug produced."""
    spec = _spec(
        features=[_feat(name="mount", type="hole", position="75mm from -X end, centered in Y")]
    )
    res = _res_bbox90(features={"hole_groups": [_hole_group(id="h1", centers=[[30.2, 0.0]])]})
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_position"]
    assert c["status"] == "PASS"
    assert c["evidence"]["expected"]["ends"] == [{"axis": "x", "end": "-x", "offset_mm": 75.0}]
    assert c["evidence"]["expected"]["coords"]["y"] == 0.0


def test_position_end_offset_violated_fails():
    """Bore placed at absolute x=75 instead of xmin+75=+30 -> FAIL with delta."""
    spec = _spec(features=[_feat(name="mount", type="hole", position="75mm from -X end")])
    res = _res_bbox90(features={"hole_groups": [_hole_group(id="h1", centers=[[75.0, 0.0]])]})
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_position"]
    assert c["status"] == "FAIL"
    v = c["evidence"]["violations"][0]
    assert v["axis"] == "x"
    assert v["expected_mm"] == 30.0
    assert v["measured_mm"] == 75.0
    assert v["delta_mm"] == 45.0


def test_position_end_offset_max_end():
    """'10mm from the +x edge' -> x=xmax-10=+35."""
    spec = _spec(features=[_feat(name="mount", type="hole", position="10 mm from the +x edge")])
    res = _res_bbox90(features={"hole_groups": [_hole_group(id="h1", centers=[[35.0, 0.0]])]})
    report = verify_spec(spec, res, feature_findings=[])
    assert _by_name(report)["feat_0_position"]["status"] == "PASS"


def test_position_end_offset_without_bbox_is_unverified():
    """End-relative hints need bbox_min/bbox_max — sizes alone can't resolve
    them, so the hint stays UNVERIFIED rather than guessing."""
    spec = _spec(features=[_feat(name="mount", type="hole", position="75mm from -X end")])
    res = _res(features={"hole_groups": [_hole_group(id="h1", centers=[[30.0, 0.0]])]})
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_position"]
    assert c["status"] == "UNVERIFIED"
    assert c["evidence"]["expected"]["ends"][0]["end"] == "-x"


def test_position_end_offset_and_centered_in_y():
    """'30 mm from -x end, centred in Y' -> x=xmin+30=-15 and y=0 both checked."""
    spec = _spec(
        features=[_feat(name="mount", type="hole", position="30 mm from -x end, centred in Y")]
    )
    res = _res_bbox90(features={"hole_groups": [_hole_group(id="h1", centers=[[-15.0, 0.4]])]})
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_position"]
    assert c["status"] == "PASS"
    assert c["evidence"]["expected"]["coords"]["y"] == 0.0
    # an off-centre y must FAIL the same check
    res_bad = _res_bbox90(features={"hole_groups": [_hole_group(id="h1", centers=[[-15.0, 9.0]])]})
    c = _by_name(verify_spec(spec, res_bad, feature_findings=[]))["feat_0_position"]
    assert c["status"] == "FAIL"
    assert c["evidence"]["violations"][0]["axis"] == "y"


def test_position_two_end_offsets_both_checked():
    """'20mm and 75mm from -X end' -> two expected centres at xmin+20/xmin+75."""
    spec = _spec(
        features=[_feat(name="mounts", type="hole", count=2, position="20mm and 75mm from -X end")]
    )
    res = _res_bbox90(
        features={
            "hole_groups": [_hole_group(id="h1", count=2, centers=[[-24.8, 0.0], [29.9, 0.0]])]
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    assert _by_name(report)["feat_0_position"]["status"] == "PASS"


def test_position_multi_point_groups_checked():
    """'x=-25, y=0 and x=+45, y=0' declares TWO points — each must own one
    measured centre within ±1.5 mm. The flat coords dict only ever saw the
    last x and let a missing duplicate pass."""
    spec = _spec(
        features=[_feat(name="mounts", type="hole", count=2, position="x=-25, y=0 and x=+45, y=0")]
    )
    res = _res(
        features={
            "hole_groups": [_hole_group(id="h1", count=2, centers=[[-25.3, 0.4], [45.2, -0.3]])]
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_position"]
    assert c["status"] == "PASS"
    assert c["evidence"]["expected"]["points"] == [
        {"x": -25.0, "y": 0.0},
        {"x": 45.0, "y": 0.0},
    ]


def test_position_multi_point_missing_instance_fails():
    """Only the second declared point measured -> the x=-25 group has no
    centre and the check FAILs instead of passing on x=45 alone."""
    spec = _spec(
        features=[_feat(name="mounts", type="hole", count=2, position="x=-25, y=0 and x=+45, y=0")]
    )
    res = _res(features={"hole_groups": [_hole_group(id="h1", centers=[[45.0, 0.0]])]})
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_position"]
    assert c["status"] == "FAIL"
    assert c["evidence"]["violations"][0]["point"]["x"] == -25.0


def test_position_end_range_stays_unverified():
    """'between 20 and 30mm from -x end' is a range — never a point check.
    The bare '-x' still degrades gracefully to a side-face hint."""
    spec = _spec(
        features=[_feat(name="mount", type="hole", position="between 20 and 30mm from -x end")]
    )
    res = _res_bbox90(features={"hole_groups": [_hole_group(id="h1", centers=[[-25.0, 0.0]])]})
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_position"]
    assert "ends" not in c["evidence"]["expected"]
    assert c["status"] == "PASS"  # face hint only: centre is on the -x side


def test_placement_checks_stay_json_serializable():
    spec = _spec(
        features=[
            _feat(name="slot", type="slot", axis="z"),
            _feat(name="ribs", type="rib", position="outer y sides"),
            _feat(name="mount", type="hole", position="x=12"),
        ]
    )
    res = _res(
        features={
            "hole_groups": [
                _hole_group(id="s1", axis="+x", elongated=True),
                _hole_group(id="h1", centers=[[20.0, 0.0]]),
            ],
            "slots": 1,
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    assert json.loads(json.dumps(report)) == report


def test_position_near_end_band_fails():
    """'near the +X end' resolves to the outermost 30% of the measured
    x-span — a bore at the wrong end FAILs instead of pooling a bare '+x'
    face hint. Bbox x spans [-45, +45] -> the band starts at x=+18."""
    spec = _spec(
        features=[
            _feat(
                name="mount",
                type="hole",
                dims={"diameter": 6.8},
                position="near the +X end, centered in Y",
            )
        ]
    )
    res = _res_bbox90(
        features={"hole_groups": [_hole_group(id="h1", diameter=6.8, centers=[[-35.0, 0.0]])]}
    )
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_position"]
    assert c["status"] == "FAIL"
    assert c["evidence"]["expected"]["nears"] == [{"axis": "x", "end": "+x"}]
    v = c["evidence"]["violations"][0]
    assert v["near"] == "+x" and v["measured_mm"] == -35.0


def test_position_near_end_band_passes():
    spec = _spec(
        features=[
            _feat(
                name="mount",
                type="hole",
                dims={"diameter": 6.8},
                position="near the +X end, centered in Y",
            )
        ]
    )
    res = _res_bbox90(
        features={"hole_groups": [_hole_group(id="h1", diameter=6.8, centers=[[30.0, 0.1]])]}
    )
    report = verify_spec(spec, res, feature_findings=[])
    assert _by_name(report)["feat_0_position"]["status"] == "PASS"


def test_position_dia_matched_no_pool_pass():
    """Ø8 spec at x=+30 must NOT be satisfied by a Ø12 void at +30 — only
    the dia-matched Ø8 group pools into the position check (the pass-by-
    pool defect: a different hole's centre used to satisfy the hint)."""
    spec = _spec(features=[_feat(name="m8", type="hole", dims={"diameter": 8.0}, position="x=30")])
    res = _res_bbox90(
        features={
            "hole_groups": [
                _hole_group(id="big", diameter=12.0, centers=[[30.0, 0.0]]),
                _hole_group(id="small", diameter=8.0, centers=[[-35.0, 0.0]]),
            ]
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_position"]
    assert c["status"] == "FAIL"
    assert c["evidence"]["measured_ids"] == ["small"]


def test_position_dia_matched_pools_right_hole():
    """Same layout, but the dia-matched Ø8 hole sits at the declared x."""
    spec = _spec(features=[_feat(name="m8", type="hole", dims={"diameter": 8.0}, position="x=30")])
    res = _res_bbox90(
        features={
            "hole_groups": [
                _hole_group(id="big", diameter=12.0, centers=[[-35.0, 0.0]]),
                _hole_group(id="small", diameter=8.0, centers=[[30.2, 0.0]]),
            ]
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    assert _by_name(report)["feat_0_position"]["status"] == "PASS"


def test_unrequested_void_fails():
    """An extra measured hole no spec feature declares is a FAIL even when
    the declared feature itself verifies."""
    spec = _spec(
        features=[_feat(name="mount", type="hole", dims={"diameter": 8.0}, position="x=30")]
    )
    res = _res_bbox90(
        features={
            "hole_groups": [
                _hole_group(id="h1", diameter=8.0, centers=[[30.0, 0.0]]),
                _hole_group(id="h2", diameter=5.0, centers=[[-20.0, 10.0]]),
            ]
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["unrequested_voids"]
    assert c["status"] == "FAIL"
    assert c["evidence"]["unmatched_ids"] == ["h2"]
    assert report["status"] == "FAIL"


def test_unrequested_void_excess_in_group_fails():
    """A dia-matched group carrying MORE centres than the declared count is
    the duplicate-bore case — the extra centre is unrequested."""
    spec = _spec(features=[_feat(name="mount", type="hole", dims={"diameter": 6.8}, count=1)])
    res = _res_bbox90(
        features={
            "hole_groups": [
                _hole_group(id="h1", diameter=6.8, count=2, centers=[[30.0, 0.0], [-35.0, 0.0]])
            ]
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["unrequested_voids"]
    assert c["status"] == "FAIL"
    assert c["evidence"]["unmatched_ids"] == ["h1"]


def test_unrequested_voids_pattern_center_is_not_a_member():
    """A bolt-circle pattern's own ``center`` is the pattern centre, not a
    void — counting it beside ``members`` inflates 3 real holes to 4 phantom
    centres and misflags the pattern as exceeding the declared count."""
    spec = _spec(
        features=[_feat(name="foot bolt hole", type="hole", count=3, dims={"diameter": 6.5})]
    )
    res = _res_bbox90(
        features={
            "hole_patterns": [
                {
                    "id": "p1",
                    "kind": "bolt_circle",
                    "count": 3,
                    "axis": "+z",
                    "center": [0.0, 0.0, 0.0],
                    "diameter": 81.8,
                    "member_diameter": 6.5,
                    "members": [
                        [-20.45, -35.42, 0.0],
                        [-20.45, 35.42, 0.0],
                        [40.9, 0.0, 0.0],
                    ],
                }
            ]
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    assert _by_name(report)["unrequested_voids"]["status"] == "PASS"


def test_unrequested_voids_pass_when_all_matched():
    """All measured voids accounted for — by dia or by declared position —
    plus a <3 mm pseudo-void that must never be counted."""
    spec = _spec(
        features=[_feat(name="mount", type="hole", dims={"diameter": 8.0}, position="x=30")]
    )
    res = _res_bbox90(
        features={
            "hole_groups": [
                _hole_group(id="h1", diameter=8.0, centers=[[30.0, 0.0]]),
                _hole_group(id="h2", diameter=8.2, centers=[[-40.0, 0.0]]),
                _hole_group(id="h3", diameter=2.0, centers=[[0.0, 0.0]]),
            ]
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["unrequested_voids"]
    assert c["status"] == "PASS"
    assert c["evidence"]["measured_voids"] == 2


def test_unrequested_voids_wildcard_feature_matches():
    """A spec void feature declaring neither dia nor position could be any
    measured void — in doubt the void counts as matched."""
    spec = _spec(features=[_feat(name="mount", type="hole", axis="z")])
    res = _res(features={"hole_groups": [_hole_group(id="h1", axis="+z", centers=[[9.0, 3.0]])]})
    report = verify_spec(spec, res, feature_findings=[])
    assert _by_name(report)["unrequested_voids"]["status"] == "PASS"


# ---------------------------------------------------------------------------
# slot semantics: through_axis vs elong_axis (the leg-slot phantom)
# ---------------------------------------------------------------------------


def _slot_group(**over):
    """A measured leg slot: 6.5x15 through the X-thin wall, elongated along
    Z — through_axis and elong_axis carry the two distinct directions the
    bare `axis` label used to conflate."""
    g = _hole_group(
        id="s1",
        diameter=10.5,  # equivalent-area diameter of a 6.5x15 void
        axis="+x",
        elongated=True,
        centers=[[-20.0, 0.0]],
        centers_xyz=[[None, 0.0, 25.0]],
        through_axis="+x",
        elong_axis="+z",
        width_mm=6.5,
        length_mm=15.0,
    )
    g.update(over)
    return g


def test_slot_orientation_text_direction_passes():
    """The eval phantom: spec declares the slot 'along Z' — the direction
    word names the ELONGATION for slots, and the measured slot elongated
    along +z through +x must PASS both the axis and orientation checks
    instead of flagging the through direction as a wrong axis."""
    spec = _spec(
        features=[_feat(name="leg slot", type="slot", position="centered in leg, along Z")]
    )
    res = _res(features={"hole_groups": [_slot_group()], "slots": 1})
    report = verify_spec(spec, res, feature_findings=[])
    checks = _by_name(report)
    assert checks["feat_0_orientation"]["status"] == "PASS"
    assert checks["feat_0_orientation"]["evidence"]["measured_elong_axes"] == ["z"]
    assert checks["feat_0_axis"]["status"] == "PASS"
    assert checks["feat_0_axis"]["evidence"]["measured_elong_axes"] == ["z"]


def test_slot_orientation_declared_axis_matches_elongation():
    """Slot feature with axis=z + measured elong_axis +z -> orientation PASS
    even though the slot pierces +x."""
    spec = _spec(features=[_feat(name="slot", type="slot", axis="z")])
    res = _res(features={"hole_groups": [_slot_group()], "slots": 1})
    checks = _by_name(verify_spec(spec, res, feature_findings=[]))
    assert checks["feat_0_orientation"]["status"] == "PASS"
    assert checks["feat_0_axis"]["status"] == "PASS"


def test_slot_drill_along_x_is_through_axis_not_elongation():
    """Intake prose can state both axes: 'long axis along Z, drill along X'.
    The latter is a through-direction phrase, not a conflicting elongation."""
    spec = _spec(
        features=[
            _feat(
                name="leg slot",
                type="slot",
                description="15 mm long axis along Z",
                position="centered at x=-28, y=0, z=25; drill along X",
            )
        ]
    )
    checks = _by_name(
        verify_spec(
            spec,
            _res(features={"hole_groups": [_slot_group()], "slots": 1}),
            feature_findings=[],
        )
    )
    assert checks["feat_0_axis"]["status"] == "PASS"
    assert checks["feat_0_orientation"]["status"] == "PASS"


def test_slot_orientation_mismatch_fails():
    """Spec wants the slot to run along Y; the measured slot runs along Z —
    a real orientation defect, FAIL with both directions in the reason."""
    spec = _spec(features=[_feat(name="leg slot", type="slot", position="along Y")])
    res = _res(features={"hole_groups": [_slot_group()], "slots": 1})
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_orientation"]
    assert c["status"] == "FAIL"
    assert c["evidence"]["reason"] == "slot elongated along +z, spec declares y"
    assert report["status"] == "FAIL"


def test_slot_orientation_langloch_type_checked():
    """A 'langloch'-typed feature is a slot for matching/orientation too."""
    spec = _spec(features=[_feat(name="Langloch", type="langloch", position="in Z-Richtung")])
    res = _res(features={"hole_groups": [_slot_group()], "slots": 1})
    checks = _by_name(verify_spec(spec, res, feature_findings=[]))
    assert checks["feat_0_orientation"]["status"] == "PASS"


def test_slot_orientation_through_axis_declaration_unverified():
    """f.axis declares the wall normal the slot pierces (featurebind maps
    it to oblong_slot's normal=). When the measured slot satisfies that
    through direction, orientation stays UNVERIFIED — the same letter is
    not second-guessed as an elongation declaration."""
    spec = _spec(features=[_feat(name="leg slot", type="slot", axis="x")])
    res = _res(features={"hole_groups": [_slot_group()], "slots": 1})
    checks = _by_name(verify_spec(spec, res, feature_findings=[]))
    assert checks["feat_0_axis"]["status"] == "PASS"  # through +x declared+met
    assert checks["feat_0_orientation"]["status"] == "UNVERIFIED"


def test_slot_orientation_unverified_without_elong_data():
    """Older payloads lack elong_axis — declared orientation evidence stays
    UNVERIFIED instead of fabricating a direction."""
    spec = _spec(features=[_feat(name="leg slot", type="slot", position="along Z")])
    res = _res(features={"hole_groups": [_hole_group(id="s1", axis="+x", elongated=True)]})
    checks = _by_name(verify_spec(spec, res, feature_findings=[]))
    assert checks["feat_0_orientation"]["status"] == "UNVERIFIED"


def test_slot_axis_fail_when_elong_runs_elsewhere():
    """The declared direction matches NEITHER through nor elongation —
    the axis check still fails (orientation fails alongside)."""
    spec = _spec(features=[_feat(name="leg slot", type="slot", axis="y")])
    res = _res(features={"hole_groups": [_slot_group()], "slots": 1})
    checks = _by_name(verify_spec(spec, res, feature_findings=[]))
    assert checks["feat_0_axis"]["status"] == "FAIL"
    assert checks["feat_0_orientation"]["status"] == "FAIL"


def test_unrequested_voids_slot_matched_by_dims_not_dia():
    """A 6.5x15 slot's equivalent-area diameter (~10.5) is >30% off the
    declared 6.5 width — matching width_mm/length_mm counts the slot as
    requested; the position check owns the actual placement error."""
    spec = _spec(
        features=[
            _feat(name="mount", type="hole", dims={"diameter": 8.0}, position="x=30"),
            _feat(
                name="leg slot",
                type="slot",
                dims={"width": 6.5, "slot_length": 15.0},
                position="y=10",
            ),
        ]
    )
    res = _res_bbox90(
        features={
            "hole_groups": [
                _hole_group(id="h1", diameter=8.0, centers=[[30.0, 0.0]]),
                _slot_group(centers=[[-35.0, 0.0]]),
            ]
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    checks = _by_name(report)
    assert checks["unrequested_voids"]["status"] == "PASS"
    # the misplaced slot is still a position FAIL — just not 'unrequested'
    assert checks["feat_1_position"]["status"] == "FAIL"


def test_unrequested_voids_slot_dims_mismatch_still_fails():
    """Dims that match nothing declared stay unrequested — a 9x18 void is
    not the spec's 6.5x15 slot."""
    spec = _spec(
        features=[
            _feat(name="mount", type="hole", dims={"diameter": 8.0}, position="x=30"),
            _feat(
                name="leg slot",
                type="slot",
                dims={"width": 6.5, "slot_length": 15.0},
                position="y=10",
            ),
        ]
    )
    res = _res_bbox90(
        features={
            "hole_groups": [
                _hole_group(id="h1", diameter=8.0, centers=[[30.0, 0.0]]),
                _slot_group(width_mm=9.0, length_mm=18.0, centers=[[-35.0, 0.0]]),
            ]
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["unrequested_voids"]
    assert c["status"] == "FAIL"
    assert c["evidence"]["unmatched_ids"] == ["s1"]


def test_x_through_slot_does_not_compare_bbox_midpoint_as_x_position():
    """Legacy XY centers for an X-through slot contain a bbox-derived X
    placeholder, not a measured slot X coordinate. The slot is centered in
    its measurable Y/Z plane; the through-axis coordinate stays UNVERIFIED."""
    spec = _spec(
        features=[
            _feat(
                name="leg slot",
                type="slot",
                position="x=-28, y=0, z=25",
                dims={"width": 6.5, "slot_length": 15.0},
            )
        ]
    )
    measured = _slot_group(
        centers=[[0.0, -0.05]],
        centers_xyz=[[None, 0.0, 25.0]],
    )
    report = verify_spec(
        spec, _res(features={"hole_groups": [measured], "slots": 1}), feature_findings=[]
    )
    check = _by_name(report)["feat_0_position"]
    assert check["status"] == "UNVERIFIED"
    assert not check["evidence"].get("violations")
    assert check["evidence"]["measured_centers_by_axis"] == [{"y": 0.0, "z": 25.0}]
    assert {"axis": "x", "expected_mm": -28.0} in check["evidence"]["unverified"]


def test_slot_explanatory_range_does_not_become_a_second_position_point():
    """The intake phrase gives one center and then parenthetical host bounds;
    z=20..35 must normalize to z=27.5, not become a second expected point."""
    spec = _spec(
        features=[
            _feat(
                name="leg slot",
                type="slot",
                position="x=-30..-26 (through), y=0 centered, "
                "z centered on leg height (~z=27.5 mid, i.e. z=20..35)",
                dims={"width": 6.5, "slot_length": 15.0},
            )
        ]
    )
    measured = _slot_group(centers_xyz=[[None, -0.05, 27.65]])
    report = verify_spec(
        spec, _res(features={"hole_groups": [measured], "slots": 1}), feature_findings=[]
    )
    check = _by_name(report)["feat_0_position"]
    assert check["status"] == "UNVERIFIED"  # only the through-axis X is unmeasured
    assert check["evidence"]["expected"]["coords"] == {
        "x": -28.0,
        "y": 0.0,
        "z": 27.5,
    }
    assert check["evidence"].get("points") is None
    assert check["evidence"]["unverified"][0]["axis"] == "x"


def test_legacy_x_through_centers_only_verify_the_measurable_y_axis():
    """Older serialized results remain safe: for +x voids, only legacy
    centers[1] is known to be Y; centers[0] is not compared as X."""
    spec = _spec(features=[_feat(name="leg slot", type="slot", position="x=-28, y=0")])
    measured = _slot_group(centers=[[0.0, -0.05]], centers_xyz=[])
    report = verify_spec(
        spec, _res(features={"hole_groups": [measured], "slots": 1}), feature_findings=[]
    )
    check = _by_name(report)["feat_0_position"]
    assert check["status"] == "UNVERIFIED"
    assert not check["evidence"].get("violations")
    assert check["evidence"]["measured_centers_by_axis"] == [{"y": -0.05}]


def test_x_through_slot_real_in_plane_position_error_still_fails():
    spec = _spec(
        features=[
            _feat(
                name="leg slot",
                type="slot",
                position="x=-28, y=10, z=25",
                dims={"width": 6.5, "slot_length": 15.0},
            )
        ]
    )
    measured = _slot_group(centers_xyz=[[None, 0.0, 25.0]])
    report = verify_spec(
        spec, _res(features={"hole_groups": [measured], "slots": 1}), feature_findings=[]
    )
    check = _by_name(report)["feat_0_position"]
    assert check["status"] == "FAIL"
    assert check["evidence"]["violations"][0]["axis"] == "y"
    assert {"axis": "x", "expected_mm": -28.0} in check["evidence"]["unverified"]


def test_structured_feature_center_is_used_by_position_check():
    spec = _spec(
        features=[
            _feat(
                name="leg slot",
                type="slot",
                centers=[{"x": -28.0, "y": 0.0, "z": 25.0}],
            )
        ]
    )
    measured = _slot_group(centers_xyz=[[None, 0.0, 25.0]])
    report = verify_spec(
        spec, _res(features={"hole_groups": [measured], "slots": 1}), feature_findings=[]
    )
    check = _by_name(report)["feat_0_position"]
    assert check["status"] == "UNVERIFIED"
    assert check["evidence"]["expected"]["points"] == [{"x": -28.0, "y": 0.0, "z": 25.0}]
    assert check["evidence"]["unverified"][0]["axes"] == ["x"]


def _threaded_spec(**over):
    spec = _spec(
        standard_parts=[
            {
                "class_name": "CounterSunkScrew",
                "fastener_type": "iso10642",
                "size": "M10-1.5",
                "length_mm": 150,
            }
        ],
    )
    spec.update(over)
    return spec


def test_export_mode_without_real_thread_fails():
    res = _res(
        detail_mode="export",
        thread_count=0,
        preview_thread_count=1,
        bom=[{"part_class": "CounterSunkScrew", "type": "iso10642", "size": "M10-1.5", "count": 1}],
    )
    check = _by_name(verify_spec(_threaded_spec(), res))["thread_features"]
    assert check["status"] == "FAIL"
    assert "smooth" in check["evidence"]["reason"]


def test_export_mode_with_real_thread_passes():
    res = _res(
        detail_mode="export",
        thread_count=1,
        preview_thread_count=1,
        bom=[{"part_class": "CounterSunkScrew", "type": "iso10642", "size": "M10-1.5", "count": 1}],
    )
    check = _by_name(verify_spec(_threaded_spec(), res))["thread_features"]
    assert check["status"] == "PASS"
    assert check["evidence"]["expected"] == 1


def test_preview_mode_needs_a_thread_marker_not_geometry():
    res = _res(detail_mode="preview", thread_count=0, preview_thread_count=1)
    check = _by_name(verify_spec(_threaded_spec(), res))["thread_features"]
    assert check["status"] == "PASS"
    bare = _res(detail_mode="preview", thread_count=0, preview_thread_count=0)
    check = _by_name(verify_spec(_threaded_spec(), bare))["thread_features"]
    assert check["status"] == "FAIL"


# ---------------------------------------------------------------------------
# bound semantics on derived results (topopt/infill/resample/refine meshes)
# ---------------------------------------------------------------------------


def test_bound_semantics_extra_voids_are_unverified():
    """A topopt result legitimately carries openings no spec feature asked
    for — the void inventory cannot be attributed on a derived artifact, so
    the sweep must read UNVERIFIED, never FAIL."""
    spec = _spec(features=[_feat(name="mount", type="hole", dims={"diameter": 8.0})])
    res = _res_bbox90(
        features={
            "hole_groups": [
                _hole_group(id="h1", diameter=8.0, centers=[[30.0, 0.0]]),
                _hole_group(id="h2", diameter=18.4, centers=[[-22.0, 0.0]]),
                _hole_group(id="h3", diameter=20.8, centers=[[-20.0, 24.0]]),
            ]
        }
    )
    report = verify_spec(spec, res, feature_findings=[], envelope_bound_only=True)
    c = _by_name(report)["unrequested_voids"]
    assert c["status"] == "UNVERIFIED"
    assert "optimization" in c["evidence"]["reason"]
    # the same measured set FAILS on a primary (non-derived) result
    report = verify_spec(spec, res, feature_findings=[])
    assert _by_name(report)["unrequested_voids"]["status"] == "FAIL"


def test_bound_semantics_absent_thread_is_unverified_not_failed():
    """A declared thread cannot leave helical evidence on a faceted topopt
    mesh — the check defers to the parametric rebuild (UNVERIFIED); measured
    evidence still verifies."""
    res = _res(detail_mode="preview", thread_count=0, preview_thread_count=0)
    report = verify_spec(_threaded_spec(), res, envelope_bound_only=True)
    c = _by_name(report)["thread_features"]
    assert c["status"] == "UNVERIFIED"
    assert "parametric rebuild" in c["evidence"]["reason"]

    good = _res(detail_mode="preview", thread_count=0, preview_thread_count=1)
    report = verify_spec(_threaded_spec(), good, envelope_bound_only=True)
    assert _by_name(report)["thread_features"]["status"] == "PASS"


def test_bound_semantics_export_mode_thread_still_strict():
    """An export-mode derived run that claims real thread geometry still has
    to show it — bound semantics does not loosen the export contract."""
    res = _res(detail_mode="export", thread_count=0, preview_thread_count=0)
    report = verify_spec(_threaded_spec(), res, envelope_bound_only=True)
    assert _by_name(report)["thread_features"]["status"] == "FAIL"


def test_frame_min_z_catches_mirrored_part():
    """Observed E2E (aircraft_wing): the model mirrored the wing below the
    XY plane — bbox_size matched (200x80x12) but min_z was -12. Dims alone
    cannot see that; the frame contract can."""
    res = _res()
    res["analysis"]["bbox_min"] = [-100.0, -40.0, -12.0]
    report = verify_spec(_spec(), res, feature_findings=[])
    c = _by_name(report)["frame_min_z"]
    assert c["status"] == "FAIL"
    assert report["status"] == "FAIL"


def test_frame_min_z_resting_part_passes():
    res = _res()
    res["analysis"]["bbox_min"] = [-50.0, -25.0, 0.0]
    c = _by_name(verify_spec(_spec(), res, feature_findings=[]))["frame_min_z"]
    assert c["status"] == "PASS"


def test_frame_min_z_tolerates_loft_noise():
    res = _res()
    res["analysis"]["bbox_min"] = [-50.0, -25.0, -0.0014]
    c = _by_name(verify_spec(_spec(), res, feature_findings=[]))["frame_min_z"]
    assert c["status"] == "PASS"


def test_frame_min_z_skipped_for_bound_results():
    """Optimized exports may legitimately carve the base away — the check
    is codegen-only; evalkit gates assert frame for derived results."""
    res = _res()
    res["analysis"]["bbox_min"] = [-50.0, -25.0, -12.0]
    report = verify_spec(_spec(), res, feature_findings=[], envelope_bound_only=True)
    assert "frame_min_z" not in _by_name(report)


def test_frame_min_z_floating_part_fails():
    """Resting means min z = 0 — a part floating above the plane violates
    the contract too."""
    res = _res()
    res["analysis"]["bbox_min"] = [-50.0, -25.0, 5.0]
    c = _by_name(verify_spec(_spec(), res, feature_findings=[]))["frame_min_z"]
    assert c["status"] == "FAIL"


def test_declared_through_hole_measured_sealed_fails():
    """robot_arm_mount trap: 1 mm recesses satisfy dia/axis checks while the
    declared through-hole is physically sealed by a membrane — depth_class
    'blind' + blocked>0 must turn this into a FAIL."""
    spec = _spec(
        features=[
            _feat(
                name="mounting holes",
                type="hole",
                dims={"diameter": 8.5, "depth": 10.0},
                axis="z",
                count=4,
                description="Clearance holes for M8 bolts",
            )
        ]
    )
    res = _res(
        features={
            "hole_groups": [
                _hole_group(
                    id="h2", diameter=8.5, count=4, axis="+z", depth_class="blind", blocked=4
                )
            ],
            "total_holes": 4,
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_void_depth"]
    assert c["status"] == "FAIL"
    assert c["evidence"]["expected"] == "through"
    assert c["evidence"]["blocked"] == 4
    assert report["status"] == "FAIL"


def test_declared_blind_tap_measured_blind_passes():
    """bearing_bracket taps: 'drilled from -z face, do NOT drill through' +
    depth → blind intent; a measured blind group satisfies it."""
    spec = _spec(
        features=[
            _feat(
                name="M8 tap",
                type="tapped_hole",
                dims={"diameter": 6.8, "depth": 10.0},
                axis="z",
                position="drilled from -z face, do NOT drill through",
            )
        ]
    )
    res = _res(
        features={
            "hole_groups": [
                _hole_group(
                    id="t1", diameter=6.8, count=1, axis="-z", depth_class="blind", blocked=0
                )
            ],
            "total_holes": 1,
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_void_depth"]
    assert c["status"] == "PASS"
    assert c["evidence"]["expected"] == "blind"


def test_declared_blind_measured_through_fails():
    """A bottomed bore drilled clean through loses its floor — declared
    blind intent fails against a measured open through-void."""
    spec = _spec(
        features=[
            _feat(
                name="blind recess",
                type="hole",
                dims={"diameter": 5.0, "depth": 8.0},
                description="blind hole, ends inside the block",
            )
        ]
    )
    res = _res(
        features={
            "hole_groups": [
                _hole_group(
                    id="h1", diameter=5.0, count=1, axis="+z", depth_class="through", blocked=0
                )
            ],
            "total_holes": 1,
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_void_depth"]
    assert c["status"] == "FAIL"
    assert "blind" in c["evidence"]["reason"]


def test_plain_hole_measured_open_through_passes():
    """An unmarked hole defaults to through intent — a clean open through
    group passes the depth check with no blind evidence."""
    spec = _spec(features=[_feat(name="mount", type="hole", dims={"diameter": 5.0})])
    res = _res(
        features={
            "hole_groups": [_hole_group(id="h1", diameter=5.0, axis="+z", depth_class="through")],
            "total_holes": 1,
        }
    )
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["feat_0_void_depth"]
    assert c["status"] == "PASS"
    assert c["evidence"]["expected"] == "through"


def test_covered_hole_feature_still_void_checked():
    """r7 bracket trap: a ThreadedHole standard part claiming the tap holes
    in covers_features hid them from every void check — the part passed
    verify_spec with three declared bores physically absent. Coverage
    delegates HOW a host void is built, never WHETHER it must exist."""
    spec = _spec(
        features=[
            _feat(
                name="M8 tap pilot",
                type="hole",
                dims={"diameter": 6.8, "depth": 10.0},
                description="blind tap from bottom face",
            )
        ],
        standard_parts=[
            {
                "class_name": "ThreadedHole",
                "size": "M8x1.25",
                "quantity": 1,
                "covers_features": ["M8 tap pilot"],
            }
        ],
    )
    res = _res(features={"hole_groups": [], "total_holes": 0})
    findings = [
        {
            "feature": "M8 tap pilot",
            "expected": "1 hole dia 6.8",
            "actual": "missing",
            "severity": "major",
        }
    ]
    report = verify_spec(spec, res, feature_findings=findings)
    checks = _by_name(report)
    feat_checks = [n for n in checks if n.startswith("feat_0_")]
    assert feat_checks, "covered host void must keep its per-feature checks"
    assert checks["feat_0_kind"]["status"] == "UNVERIFIED"
    assert report["status"] == "FAIL"


def test_covered_intrinsic_thread_still_skipped():
    """A covered 'thread'-typed feature is genuine part anatomy (the screw's
    own thread) — the coverage skip still applies to it."""
    spec = _spec(
        features=[
            _feat(
                name="stud thread",
                type="thread",
                dims={"diameter": 8.0},
            )
        ],
        standard_parts=[
            {
                "class_name": "HexScrew",
                "size": "M8-1.25",
                "length_mm": 20.0,
                "covers_features": ["stud thread"],
            }
        ],
    )
    res = _res(features={"hole_groups": [], "total_holes": 0})
    report = verify_spec(spec, res, feature_findings=[])
    checks = _by_name(report)
    assert not any(n.startswith("feat_0_") for n in checks)


def test_position_face_hint_uses_measured_midplane():
    """robot-arm trap: 'opens on -z face' on a part spanning z=0..40 — the
    mid-plane is the measured bbox centre (z=20), not the origin. A mouth
    measured at z=10 sits on the -z half and must not FAIL the hint."""
    spec = _spec(features=[_feat(name="mount", type="hole", position="opens on -z face")])
    res = _res(features={"hole_groups": [_hole_group(id="h1", centers_xyz=[[-42.0, -32.0, 10.0]])]})
    res["analysis"]["bbox_min"] = [-50.0, -40.0, 0.0]
    res["analysis"]["bbox_max"] = [50.0, 40.0, 40.0]
    report = verify_spec(spec, res, feature_findings=[])
    assert _by_name(report)["feat_0_position"]["status"] == "PASS"
    # a mouth measured at the opposite end still contradicts the claim
    res_bad = _res(
        features={"hole_groups": [_hole_group(id="h1", centers_xyz=[[-42.0, -32.0, 35.0]])]}
    )
    res_bad["analysis"]["bbox_min"] = [-50.0, -40.0, 0.0]
    res_bad["analysis"]["bbox_max"] = [50.0, 40.0, 40.0]
    report_bad = verify_spec(spec, res_bad, feature_findings=[])
    assert _by_name(report_bad)["feat_0_position"]["status"] == "FAIL"


def test_envelope_radial_fallback_rotational_part():
    """A spec declaring length_x == width_y describes a diameter, not two
    square extents: a pentagon-blade rotor reaching r=70 passes the Ø140
    contract even though its plan bbox is only ~133 mm wide. A square part
    that merely falls short does NOT pass — its radial reach (~0.707 D)
    sits far outside the band."""
    spec = _spec(
        length_x={"value": 140.0, "source": "stated"},
        width_y={"value": 140.0, "source": "stated"},
        height_z={"value": 28.0, "source": "stated"},
    )
    res = _res(
        analysis={
            "bbox_size": [133.4, 138.2, 28.0],
            "radial_extent_mm": 70.9,
            "solid_count": 1,
            "is_valid": True,
            "watertight": True,
            "volume": 26_000.0,
            "source": "brep",
        }
    )
    checks = _by_name(verify_spec(spec, res))
    assert checks["envelope_x"]["status"] == "PASS"
    assert checks["envelope_x"]["evidence"]["radial"] is True
    assert checks["envelope_y"]["status"] == "PASS"
    assert checks["envelope_z"]["status"] == "PASS"


def test_envelope_square_block_ignores_radial_fallback():
    """block_sidewall_tap regression: a 40x40x40 square block measures bbox
    40x40 exactly but its corner reach (~28.3mm > 20) makes the radial
    criterion fail. The radial reading of "x == y means diameter" must only
    rescue a failing bbox check, never veto a passing one."""
    spec = _spec(
        length_x={"value": 40.0, "source": "stated"},
        width_y={"value": 40.0, "source": "stated"},
        height_z={"value": 40.0, "source": "stated"},
    )
    res = _res(
        analysis={
            "bbox_size": [40.0, 40.0, 40.0],
            "radial_extent_mm": 28.28,
            "solid_count": 1,
            "is_valid": True,
            "watertight": True,
            "volume": 64_000.0,
            "source": "brep",
        }
    )
    checks = _by_name(verify_spec(spec, res))
    assert checks["envelope_x"]["status"] == "PASS"
    assert "radial" not in checks["envelope_x"]["evidence"]
    assert checks["envelope_y"]["status"] == "PASS"


def test_envelope_radial_fallback_does_not_rescue_square():
    spec = _spec(
        length_x={"value": 140.0, "source": "stated"},
        width_y={"value": 140.0, "source": "stated"},
    )
    res = _res(
        analysis={
            "bbox_size": [133.0, 133.0, 20.0],
            "radial_extent_mm": 94.0,
            "solid_count": 1,
            "is_valid": True,
            "watertight": True,
            "volume": 100_000.0,
            "source": "brep",
        }
    )
    checks = _by_name(verify_spec(spec, res))
    assert checks["envelope_x"]["status"] == "FAIL"
    assert checks["envelope_y"]["status"] == "FAIL"


def test_slot_kind_unverified_when_recognition_did_not_run():
    """A declared slot is only measurable by recognition — a keyway merging
    into a bore wall is no standalone tunnel. When recognition produced no
    evidence, 'kind mismatch' overstates: UNVERIFIED is the honest verdict."""
    spec = _spec(
        features=[
            {
                "name": "shaft bore",
                "type": "hole",
                "axis": "z",
                "dims": {"diameter": 10.0},
                "position": "x=0, y=0",
            },
            {
                "name": "keyway seat",
                "type": "slot",
                "axis": "z",
                "dims": {"width": 4.0},
                "position": "on bore wall +x",
            },
        ]
    )
    res = _res()
    res["features"] = {
        "hole_groups": [
            {
                "id": "h1",
                "diameter": 10.0,
                "axis": "+z",
                "depth_class": "through",
                "centers": [[0.0, 0.0]],
                "count": 1,
                "blocked": 0,
            }
        ],
        "hole_patterns": [],
        "slot_patterns": [],
        "bosses": [],
        "recognition_ran": False,
    }
    checks = _by_name(verify_spec(spec, res))
    assert checks["feat_1_axis"]["status"] == "UNVERIFIED"
    assert "recognition" in checks["feat_1_axis"]["evidence"]["reason"]


def test_slot_kind_mismatch_still_fails_when_recognition_ran():
    spec = _spec(
        features=[
            {
                "name": "keyway seat",
                "type": "slot",
                "axis": "z",
                "dims": {"width": 4.0},
                "position": "on bore wall +x",
            }
        ]
    )
    res = _res()
    res["features"] = {
        "hole_groups": [
            {
                "id": "h1",
                "diameter": 10.0,
                "axis": "+z",
                "depth_class": "through",
                "centers": [[0.0, 0.0]],
                "count": 1,
                "blocked": 0,
            }
        ],
        "hole_patterns": [],
        "slot_patterns": [],
        "bosses": [],
        "recognition_ran": True,
    }
    checks = _by_name(verify_spec(spec, res))
    assert checks["feat_0_axis"]["status"] == "FAIL"


def test_entry_face_resolves_declared_range_not_envelope():
    """robot-arm r21: mounting holes 'through Z (z=0 to z=10), entry face
    on +z' in a 40 mm tall part — the mouth is the plate's own +z top at
    z=10, not the part's z=40 envelope face. A plain side hint keeps the
    envelope reading (no range → no entry semantics)."""
    spec = _spec(
        height_z={"value": 40.0, "source": "stated"},
        features=[
            _feat(
                name="mounting_holes",
                type="hole",
                axis="z",
                count=4,
                position=("at (x=±42, y=±32), through Z (z=0 to z=10), entry face on +z"),
            )
        ],
    )
    res = _res(
        analysis={
            "bbox_size": [100.0, 80.0, 40.0],
            "bbox_min": [-50.0, -40.0, 0.0],
            "bbox_max": [50.0, 40.0, 40.0],
            "solid_count": 1,
            "is_valid": True,
            "watertight": True,
            "volume": 100_000.0,
            "source": "brep",
        },
        features={
            "hole_groups": [
                _hole_group(
                    id="h3",
                    axis="+z",
                    centers_xyz=[
                        [-42.0, -32.0, 10.0],
                        [42.0, -32.0, 10.0],
                        [-42.0, 32.0, 10.0],
                        [42.0, 32.0, 10.0],
                    ],
                ),
            ]
        },
    )
    c = _by_name(verify_spec(spec, res, feature_findings=[]))["feat_0_position"]
    assert c["status"] == "PASS"
    assert not c["evidence"].get("violations")


def test_entry_face_range_miss_still_fails():
    """The declared range end is load-bearing: a mouth measured away from
    the span's +z end contradicts 'entry face on +z'."""
    spec = _spec(
        features=[
            _feat(
                name="mounting_holes",
                type="hole",
                axis="z",
                count=4,
                position=("at (x=±42, y=±32), through Z (z=0 to z=10), entry face on +z"),
            )
        ],
    )
    res = _res(
        features={
            "hole_groups": [
                _hole_group(
                    id="h3",
                    axis="+z",
                    centers_xyz=[
                        [-42.0, -32.0, 30.0],
                        [42.0, -32.0, 30.0],
                        [-42.0, 32.0, 30.0],
                        [42.0, 32.0, 30.0],
                    ],
                ),
            ]
        },
    )
    c = _by_name(verify_spec(spec, res, feature_findings=[]))["feat_0_position"]
    assert c["status"] == "FAIL"


def test_unrequested_voids_open_channels_not_counted():
    """marine_propeller r22: a propeller's five inter-blade gaps measure
    as Ø49 voids whose rims reach past the silhouette (r=50 + 24.7 >
    radial_extent 70.75) — open channels between protrusions, not voids
    drilled in material. They must be skipped before counting."""
    spec = _spec(
        features=[
            _feat(name="shaft bore", type="through_bore", dims={"diameter": 10.0}),
            _feat(name="keyway", type="keyway_slot", dims={"width": 3.0}),
        ]
    )
    res = _res_bbox90(
        analysis={
            "bbox_size": [140.0, 140.0, 28.0],
            "bbox_min": [-70.0, -70.0, 0.0],
            "bbox_max": [70.0, 70.0, 28.0],
            "radial_extent_mm": 70.75,
            "solid_count": 1,
            "is_valid": True,
        },
        features={
            "hole_groups": [
                {
                    "id": f"h{i}",
                    "diameter": 49.4,
                    "count": 1,
                    "through_axis": "+z",
                    "centers_xyz": [[x, y, None]],
                }
                for i, (x, y) in enumerate(
                    [
                        (-34.94, 35.5),
                        (-44.54, -22.27),
                        (7.35, -49.29),
                        (23.04, 44.21),
                        (49.14, -8.18),
                    ]
                )
            ]
        },
    )
    report = verify_spec(spec, res, feature_findings=[])
    c = _by_name(report)["unrequested_voids"]
    assert c["status"] == "PASS"
    assert c["evidence"]["open_channels_skipped"] == 5


def test_unrequested_voids_interior_still_flagged():
    """A real undeclared bore keeps material around its full rim — its
    reach stays inside radial_extent and it is still counted."""
    spec = _spec(features=[_feat(name="shaft bore", type="through_bore", dims={"diameter": 10.0})])
    res = _res_bbox90(
        analysis={
            "bbox_size": [140.0, 140.0, 28.0],
            "bbox_min": [-70.0, -70.0, 0.0],
            "bbox_max": [70.0, 70.0, 28.0],
            "radial_extent_mm": 70.75,
            "solid_count": 1,
            "is_valid": True,
        },
        features={
            "hole_groups": [
                {
                    "id": "hx",
                    "diameter": 25.0,
                    "count": 1,
                    "through_axis": "+z",
                    "centers_xyz": [[20.0, 20.0, None]],
                }
            ]
        },
    )
    report = verify_spec(spec, res, feature_findings=[])
    assert _by_name(report)["unrequested_voids"]["status"] == "FAIL"
