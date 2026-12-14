from kiara.cad.allowlist import (
    apply_params_override,
    check_code,
    mesh_solid_flows_to_result,
    validate_overrides,
)

GOOD = """from build123d import *
PARAMS = {"length": 10.0, "name": "a", "flag": True}
result = Box(PARAMS["length"], 10, 10)
"""


def test_good_code_passes():
    r = check_code(GOOD)
    assert r.ok, r.errors
    assert r.params == {"length": 10.0, "name": "a", "flag": True}


def test_unused_params_warn_with_key_and_declaration_line():
    code = 'PARAMS = {"fillet_r": 2.0}\nresult = Box(10, 10, 10)\n'
    r = check_code(code)
    assert r.ok
    assert any(
        "line 1" in w and "PARAMS['fillet_r']" in w and "spec feature" in w for w in r.warnings
    )


def test_unused_params_direct_and_get_accesses_are_tracked():
    code = (
        'PARAMS = {"length": 10.0, "fillet_r": 2.0}\n'
        'result = Box(PARAMS["length"], 10, 10)\n'
        'r = PARAMS.get("fillet_r", 0)\n'
    )
    assert not any("PARAMS[" in w for w in check_code(code).warnings)


def test_unused_params_tracks_simple_aliases_and_helper_values():
    code = (
        'PARAMS = {"length": 10.0, "fillet_r": 2.0, "width": 4.0}\n'
        "p = PARAMS\n"
        'r = p["fillet_r"]\n'
        'result = Box(make_length(PARAMS["length"]), p.get("width"))\n'
    )
    assert not check_code(code).warnings


def test_unused_params_suppresses_ambiguous_map_and_dynamic_accesses():
    codes = [
        'PARAMS = {"length": 10.0, "width": 5.0}\nresult = Box(*PARAMS.values())\n',
        'PARAMS = {"length": 10.0, "width": 5.0}\nresult = Box(PARAMS[key], 1, 1)\n',
        'PARAMS = {"length": 10.0, "width": 5.0}\np = PARAMS\nresult = build(p)\n',
        'PARAMS = {"length": 10.0, "width": 5.0}\np = {**PARAMS}\nresult = Box(p["length"], 1, 1)\n',
    ]
    for code in codes:
        assert not any("never referenced" in w for w in check_code(code).warnings)


def test_unused_params_counts_export_only_reference():
    code = (
        'PARAMS = {"thread_pitch": 1.75}\n'
        'if KIARA_DETAIL_MODE == "export":\n'
        '    result = helix(PARAMS["thread_pitch"])\n'
        "else:\n"
        "    result = Box(10, 10, 10)\n"
    )
    assert not any("never referenced" in w for w in check_code(code).warnings)


def test_bd_warehouse_import_allowed():
    code = (
        GOOD
        + "from bd_warehouse.fastener import HexNut\nresult = HexNut(size='M3-0.5', fastener_type='iso4032')\n"
    )
    r = check_code(code)
    assert r.ok, r.errors


def test_forbidden_imports():
    for snippet in [
        "import os",
        "import cadquery",
        "from cq_warehouse import fastener",
        "import socket",
    ]:
        r = check_code(GOOD + snippet + "\n")
        assert not r.ok, snippet
        if "cadquery" in snippet or "cq_warehouse" in snippet:
            assert any("build123d" in e for e in r.errors)


def test_forbidden_calls():
    for snippet in ["open('x')", "eval('1')", "exec('x=1')", "__import__('os')", "input('?')"]:
        r = check_code(GOOD + snippet + "\n")
        assert not r.ok, snippet


def test_forbidden_attrs():
    r = check_code(GOOD + "x = ().__class__.__subclasses__()\n")
    assert not r.ok


def test_alias_bypass_blocked():
    """`o = open; o(...)` skipped every gate because only call sites and
    `__import__` name-loads were checked — a Load-context forbidden name
    must now be rejected where it is bound."""
    for snippet in [
        "o = open\nresult = o('/etc/passwd')\n",
        "g = getattr\nresult = g(object, '__subclasses__')()\n",
        "e = eval\nresult = e('1+1')\n",
        "x = globals\nresult = x()\n",
        "s = setattr\nresult = s(object, 'x', 1)\n",
        "b = __builtins__\nresult = b\n",
    ]:
        r = check_code(GOOD + snippet)
        assert not r.ok, snippet
        assert any("is not allowed" in e for e in r.errors), snippet


def test_store_side_of_forbidden_name_stays_legal():
    """`open = 5` is a Store-context write — allowed (binds a number, not
    the function). But a Load of the radioactive name is rejected even
    after shadowing: the checker does not track rebinding, and refusing
    `x = open` after `open = 5` costs a legit name nothing."""
    r = check_code(GOOD + "open = 5\nresult = Box(1, 1, 1)\n")
    assert r.ok, r.errors
    r2 = check_code(GOOD + "open = 5\nresult = open\n")
    assert not r2.ok


def test_dir_and_input_identifiers_stay_legal():
    """`dir`/`input` are plausible CAD identifiers (direction vector,
    input geometry) — they are Load-banned nowhere."""
    r = check_code(GOOD + "dir = [1, 0, 0]\ninp = 2.0\nresult = Box(inp, inp, inp)\n")
    assert r.ok, r.errors


def test_numpy_file_io_scoped_ban():
    """np.load/np.save write files and unpickle — banned only on
    numpy-rooted attributes (generic `.load` on other objects stays)."""
    for snippet in [
        "result = np.load('/tmp/x.npy')\n",
        "result = np.save('/tmp/x', np.zeros(3))\n",
        "arr = np.zeros(3)\nresult = arr.tofile('/tmp/x')\n",
        "arr = np.zeros(3)\nresult = arr.dump('/tmp/x')\n",
        "result = np.memmap('/tmp/x', shape=(3,))\n",
        "result = np.frombuffer(b'123')\n",
        "n = np\nresult = n.load('/tmp/x.npy')\n",
        "import numpy as n2\nresult = n2.loadtxt('/tmp/x')\n",
    ]:
        r = check_code(GOOD + snippet)
        assert not r.ok, snippet


def test_numpy_normal_use_stays_legal():
    r = check_code(
        GOOD
        + "import numpy as np\narr = np.zeros((3, 3))\nresult = Box(float(arr[0, 0]) + 1, 1, 1)\n"
    )
    assert r.ok, r.errors


def test_missing_params_and_result():
    r = check_code("from build123d import *\nresult = Box(1,1,1)\n")
    assert not r.ok and any("PARAMS" in e for e in r.errors)
    r2 = check_code("from build123d import *\nPARAMS = {}\nx = Box(1,1,1)\n")
    assert not r2.ok and any("result" in e for e in r2.errors)


def test_params_must_be_literals():
    r = check_code("PARAMS = {'a': len('x')}\nresult = Box(1,1,1)\n")
    assert not r.ok


def test_override_injection():
    out = apply_params_override(GOOD, {"length": 20.0})
    assert "PARAMS.update(__PARAMS_OVERRIDE__)" in out
    assert out.index("PARAMS.update") > out.index("PARAMS = {")


def test_validate_overrides():
    declared = {"length": 10.0, "name": "a", "flag": True}
    assert validate_overrides({"length": 5.0}, declared) == []
    errs = validate_overrides({"nope": 1, "flag": 3, "name": 5}, declared)
    assert len(errs) == 3


def test_surrogate_code_is_check_failure_not_crash():
    r = check_code("x = 1\ud800\nresult = Box(1,1,1)\n")
    assert not r.ok
    assert any("parseable" in e for e in r.errors)


def test_lint_discarded_transform_warns():
    code = (
        GOOD
        + "with BuildPart() as p:\n"
        + "    Box(60, 40, 6)\n"
        + "    Box(10, 40, 48).translate((25, 0, 6))\n"
    )
    r = check_code(code)
    assert r.ok  # warnings do not fail the check
    assert any("discarded" in w for w in r.warnings)


def test_lint_locate_inplace_no_warning():
    code = GOOD + "part = Box(1,1,1)\npart.locate(Pos(5,0,0))\nresult = part\n"
    r = check_code(code)
    assert not any("discarded" in w for w in r.warnings)


def test_lint_double_transform_warns():
    """Observed on l_bracket ribs: `wedge = wp.part.moved(Pos(0,y0,0))` then
    `wedge = wedge.translate(0, y0, 0)` — the second transform applied on top
    of the first and the rib floated outside the part."""
    code = (
        GOOD
        + "w = Box(10, 3, 10)\n"
        + "w = w.moved(Pos(0, 17, 0))\n"
        + "w = w.translate(0, 17, 0)\n"
        + "result = w\n"
    )
    r = check_code(code)
    assert r.ok
    assert any("twice" in w and "w" in w for w in r.warnings)
    # a single transform chain is fine — placement via Pos, one translate
    ok = GOOD + "w = Box(10, 3, 10)\nw = w.moved(Pos(0, 17, 0))\nresult = w\n"
    r2 = check_code(ok)
    assert not any("twice" in w for w in r2.warnings)


def test_lint_self_axis_rotation_warns():
    code = (
        GOOD
        + "cap = Cylinder(radius=2, height=10)\n"
        + "cap2 = cap.rotate(Axis.Z, 90)  # no-op: own axis\n"
        + "flat = cap.rotate(Axis.X, 90)  # fine\n"
    )
    r = check_code(code)
    assert any("no-op" in w and "Axis.Z" in w for w in r.warnings)
    # only ONE self-axis warning (Axis.X on a cylinder is legitimate)
    assert sum("no-op" in w for w in r.warnings) == 1


def test_lint_2d_shape_in_boolean_warns():
    code = GOOD + "mesh = Box(10, 10, 5)\nresult = mesh - Pos(0, 0, 0) * Ellipse(4, 2)\n"
    r = check_code(code)
    assert any("2D" in w for w in r.warnings)
    code2 = GOOD + "mesh = Box(10,10,5)\nresult = mesh.cut(Pos(1,1,0) * Ellipse(3, 2))\n"
    r2 = check_code(code2)
    assert any("2D" in w for w in r2.warnings)


def test_lint_rot_bad_kwargs_warns():
    """T1.1: Rot(a=, about=) — the observed grip failure — warns pre-exec."""
    code = GOOD + "bore = Cylinder(2, 10).moved(Rot(a=90, about=Axis.Y))\nresult = bore\n"
    r = check_code(code)
    assert any("keyword" in w and "Rot" in w for w in r.warnings)
    ok = GOOD + "bore = Cylinder(2, 10).moved(Rot(axis=Axis.Y, angle=90))\nresult = bore\n"
    r2 = check_code(ok)
    assert not any("keyword" in w for w in r2.warnings)


def test_lint_hallucinated_method_warns():
    """Observed: `body.removeSplitter()` — CadQuery idiom absent in build123d —
    caused a non-converging repair loop; warn with the real API name."""
    code = GOOD + "body = Box(10, 10, 5)\nbody = body.removeSplitter()\nresult = body\n"
    r = check_code(code)
    assert any("removeSplitter" in w and "clean()" in w for w in r.warnings)
    ok = GOOD + "body = Box(10, 10, 5)\nbody = body.clean()\nresult = body\n"
    r2 = check_code(ok)
    assert not any("removeSplitter" in w for w in r2.warnings)


def test_lint_builder_fused_readd_warns():
    """Observed on l_bracket rep: `slot_cutter = extrude(..., mode=Mode.ADD)`
    inside BuildPart fused the cutter at the origin; `add(slot_cutter,
    mode=Mode.SUBTRACT)` on the translated copy left a ghost pillar in the
    body and blocked slot detection."""
    code = (
        GOOD
        + "with BuildPart() as p:\n"
        + "    Box(60, 40, 6)\n"
        + "    with BuildSketch(Plane.YZ):\n"
        + "        RectangleRounded(6.5, 15, radius=2)\n"
        + "    cut = extrude(amount=6, mode=Mode.ADD)\n"
        + "    cut = cut.translate((-28, 0, 29))\n"
        + "    add(cut, mode=Mode.SUBTRACT)\n"
        + "result = p.part\n"
    )
    r = check_code(code)
    assert r.ok
    assert any("already fused" in w and "cut" in w for w in r.warnings)


def test_lint_clean_code_no_warnings():
    code = (
        GOOD
        + "with BuildPart() as p:\n"
        + "    Box(60, 40, 6)\n"
        + "    with Locations(Pos(25, 0, 6)):\n"
        + "        Box(10, 40, 48)\n"
        + "result = p.part\n"
    )
    r = check_code(code)
    assert r.ok and not r.warnings, r.warnings


def test_absurd_literal_warns():
    """Corrupted sampling emits literals like -8e+67 — flag them."""
    code = "PARAMS = {}\nresult = Box(-8e+67, 10, 10)\n"
    res = check_code(code)
    assert res.ok
    assert any("suspicious literal" in w for w in res.warnings)


def test_float_nonnumeric_string_warns():
    code = "PARAMS = {}\nresult = Box(float('.'), 10, 10)\n"
    res = check_code(code)
    assert res.ok
    assert any("float('.'" in w for w in res.warnings)


def test_bare_pos_times_primitive_inside_builder_is_error():
    code = (
        GOOD
        + """with BuildPart() as p:
    Pos(-28, 0, 4) * Box(4, 40, 50, align=(Align.CENTER, Align.CENTER, Align.MIN))
result = p.part
"""
    )
    r = check_code(code)
    assert not r.ok
    assert any("DISCARDED" in e for e in r.errors)


def test_bare_pos_times_primitive_outside_builder_is_warning():
    r = check_code(GOOD + "Pos(1, 2, 3) * Cylinder(2, 10)\n")
    assert r.ok
    assert any("DISCARDED" in w for w in r.warnings)


def test_pos_times_tracked_var_inside_builder_is_error():
    code = (
        GOOD
        + """with BuildPart() as p:
    Box(60, 40, 4, align=(Align.CENTER, Align.CENTER, Align.MIN))
rib = Pos(0, 10, 0) * Cylinder(1, 5)
with BuildPart() as q:
    Pos(1, 0, 0) * rib
result = p.part
"""
    )
    r = check_code(code)
    assert not r.ok


def test_locations_scoped_primitive_is_fine():
    code = (
        GOOD
        + """with BuildPart() as p:
    Box(60, 40, 4, align=(Align.CENTER, Align.CENTER, Align.MIN))
    with Locations(Pos(-28, 0, 4)):
        Box(4, 40, 50, align=(Align.CENTER, Align.CENTER, Align.MIN))
result = p.part
"""
    )
    r = check_code(code)
    assert r.ok, r.errors


def test_assigned_pos_times_primitive_is_fine():
    r = check_code(GOOD + "leg = Pos(-28, 0, 4) * Box(4, 40, 50)\nresult = leg\n")
    assert r.ok, r.errors


def test_add_pos_times_primitive_is_fine():
    code = (
        GOOD
        + """with BuildPart() as p:
    Box(60, 40, 4, align=(Align.CENTER, Align.CENTER, Align.MIN))
    add(Pos(-28, 0, 4) * Box(4, 40, 50))
result = p.part
"""
    )
    r = check_code(code)
    assert r.ok, r.errors


def test_shapelist_filter_is_error():
    code = (
        GOOD
        + """with BuildPart() as p:
    Box(10, 10, 10)
    edges = p.edges().filter_by(GeomType.LINE).filter(lambda e: e.center().X > 0)
    fillet(edges, radius=1)
result = p.part
"""
    )
    r = check_code(code)
    assert not r.ok
    assert any("filter" in e for e in r.errors)


def test_list_comprehension_edges_is_fine():
    code = (
        GOOD
        + """with BuildPart() as p:
    Box(10, 10, 10)
    edges = [e for e in p.edges().filter_by(GeomType.LINE) if e.center().X > 0]
    fillet(edges, radius=1)
result = p.part
"""
    )
    r = check_code(code)
    assert r.ok, r.errors


def test_center_attr_without_call_is_error():
    code = (
        GOOD
        + """with BuildPart() as p:
    Box(10, 10, 10)
    e = [x for x in p.edges() if x.center.X > 0]
result = p.part
"""
    )
    r = check_code(code)
    assert not r.ok
    assert any(".center().X" in e for e in r.errors)


def test_center_call_is_fine():
    code = (
        GOOD
        + """with BuildPart() as p:
    Box(10, 10, 10)
    e = [x for x in p.edges() if x.center().X > 0]
result = p.part
"""
    )
    r = check_code(code)
    assert r.ok, r.errors


def test_builder_part_augassign_is_warning():
    code = (
        GOOD
        + """with BuildPart() as p:
    Box(10, 10, 10)
    p.part += Pos(20, 0, 0) * Box(2, 2, 2)
result = p.part
"""
    )
    r = check_code(code)
    assert r.ok, r.errors
    assert any("add(" in w for w in r.warnings)


def test_oversized_fillet_on_box_warns():
    code = """from build123d import *
PARAMS = {"slot_w": 6.5}
L, T = 60.0, 4.0
with BuildPart() as p:
    Box(L, 40, T)
slot = Pos(-28, 0, 27) * Box(6, PARAMS["slot_w"], 15)
slot = fillet(slot.edges().filter_by(Axis.X), radius=PARAMS["slot_w"] / 2)
result = p.part
"""
    r = check_code(code)
    assert r.ok, r.errors
    assert any("oblong_slot" in w for w in r.warnings)


def test_sane_fillet_on_box_no_warning():
    code = """from build123d import *
PARAMS = {"r": 1.5}
with BuildPart() as p:
    Box(40, 20, 10)
b = fillet(Box(40, 20, 10).edges().filter_by(Axis.Z), radius=PARAMS["r"])
result = b
"""
    r = check_code(code)
    assert r.ok, r.errors
    assert not any("oblong_slot" in w for w in r.warnings)


def test_locate_inside_builder_warns():
    """`Box(...).locate(Pos(...))` inside BuildPart moves only the returned
    object — the builder fused a copy at the origin (observed: L-bracket leg
    at z=0..50 in the fused part while the returned object sat at z=4..54)."""
    code = (
        GOOD
        + """
with BuildPart() as p:
    Box(60, 40, 4, align=(Align.CENTER, Align.CENTER, Align.MIN))
    Box(4, 40, 50, align=(Align.MIN, Align.CENTER, Align.MIN)).locate(Pos(-30, 0, 4))
    part = p.part
result = part
"""
    )
    r = check_code(code)
    assert any("locate()" in w and "Pos(...)" in w for w in r.warnings)


def test_locate_on_builder_var_warns():
    code = (
        GOOD
        + """
with BuildPart() as p:
    Box(60, 40, 4, align=(Align.CENTER, Align.CENTER, Align.MIN))
    leg = Box(4, 40, 50, align=(Align.MIN, Align.CENTER, Align.MIN))
    leg.locate(Pos(-30, 0, 4))
    part = p.part
result = part
"""
    )
    r = check_code(code)
    assert any("locate()" in w for w in r.warnings)


def test_located_copy_assign_no_warning():
    """`part = obj.located(...)` outside the builder is the correct idiom."""
    code = (
        GOOD
        + """
with BuildPart() as p:
    Box(60, 40, 4, align=(Align.CENTER, Align.CENTER, Align.MIN))
    Pos(-30, 0, 4) * Box(4, 40, 50, align=(Align.MIN, Align.CENTER, Align.MIN))
    part = p.part
result = part
"""
    )
    r = check_code(code)
    assert not any("locate()" in w for w in r.warnings)


def test_extrude_on_xz_sketch_without_both_warns():
    """M5: the bracket gusset — BuildSketch(Plane.XZ) + extrude(amount=10) is
    one-sided (-Y); a body meant centred in Y ends up offset. Pattern taken
    from the CAD bracket run iterations/2 model.py (lines ~42-53)."""
    code = (
        GOOD
        + """with BuildPart() as p:
    add(result)
    with BuildSketch(Plane.XZ) as s:
        with BuildLine() as l:
            Polyline((-55, 35), (-55, 95), (15, 95), close=True)
        make_face()
    extrude(amount=10, mode=Mode.ADD)
result = p.part
"""
    )
    r = check_code(code)
    assert r.ok  # warning only, not an error
    assert any("one-sided" in w and "both=True" in w for w in r.warnings)


def test_extrude_on_xz_sketch_with_both_is_fine():
    code = (
        GOOD
        + """with BuildPart() as p:
    add(result)
    with BuildSketch(Plane.XZ) as s:
        with BuildLine() as l:
            Polyline((-55, 35), (-55, 95), (15, 95), close=True)
        make_face()
    extrude(amount=5, both=True, mode=Mode.ADD)
result = p.part
"""
    )
    r = check_code(code)
    assert not any("one-sided" in w for w in r.warnings)


def test_extrude_on_xy_sketch_no_warning():
    """Default XY sketch extrudes +Z — one-sided is the normal intent."""
    code = (
        GOOD
        + """with BuildPart() as p:
    with BuildSketch():
        Rectangle(10, 10)
    extrude(amount=5)
result = p.part
"""
    )
    r = check_code(code)
    assert not any("one-sided" in w for w in r.warnings)


def test_extrude_on_yz_sketch_warns_x():
    code = (
        GOOD
        + """with BuildPart() as p:
    with BuildSketch(Plane.YZ):
        Rectangle(10, 10)
    extrude(amount=5)
result = p.part
"""
    )
    r = check_code(code)
    assert any("one-sided (-X)" in w for w in r.warnings)


def test_extrude_after_new_xy_sketch_resets_warning():
    """A second sketch on another plane ends the XZ one-sided context."""
    code = (
        GOOD
        + """with BuildPart() as p:
    with BuildSketch(Plane.XZ):
        Rectangle(10, 10)
    extrude(amount=5, both=True)
    with BuildSketch():
        Circle(3)
    extrude(amount=4, mode=Mode.SUBTRACT)
result = p.part
"""
    )
    r = check_code(code)
    assert not any("one-sided" in w for w in r.warnings)


def test_loop_fuse_accumulator_warns():
    """Observed: a 40-segment cylinder arch fused via `arch = arch + seg` inside
    a loop — each iteration runs a full OCC boolean on the grown solid and the
    pipeline ground for >480 s."""
    code = (
        GOOD
        + "arch = None\n"
        + "for i in range(40):\n"
        + "    seg = Pos(i, 0, i) * Cylinder(5, 3)\n"
        + "    arch = seg if arch is None else arch + seg\n"
        + "result = arch\n"
    )
    r = check_code(code)
    assert r.ok
    assert any("accumulates booleans" in w for w in r.warnings)


def test_loop_augassign_fuse_warns():
    code = (
        GOOD
        + "part = Box(10, 10, 10)\n"
        + "for i in range(5):\n"
        + "    part += Pos(i, 0, 0) * Box(2, 2, 2)\n"
        + "result = part\n"
    )
    r = check_code(code)
    assert any("accumulates booleans" in w for w in r.warnings)


def test_fuse_after_loop_no_warning():
    code = (
        GOOD
        + "segs = []\n"
        + "for i in range(40):\n"
        + "    segs.append(Pos(i, 0, i) * Cylinder(5, 3))\n"
        + "arch = segs[0].fuse(*segs[1:])\n"
        + "result = arch\n"
    )
    r = check_code(code)
    assert not any("accumulates booleans" in w for w in r.warnings)


def test_parked_mesh_solid_flagged():
    """Observed: `mesh = load_mesh_solid()` inside try/except, never used —
    passed the substring guard while result was fully parametric."""
    code = (
        GOOD
        + "try:\n    mesh = load_mesh_solid()\nexcept Exception:\n    mesh = None\n"
        + "part = Box(10, 10, 10)\nresult = part\n"
    )
    assert not mesh_solid_flows_to_result(code)
    r = check_code(code)
    assert any("never reaches" in w for w in r.warnings)


def test_mesh_solid_used_passes():
    code = (
        GOOD
        + "mesh = load_mesh_solid()\n"
        + "part = cadlib.mesh_cut(mesh, Cylinder(2, 30))\nresult = part\n"
    )
    assert mesh_solid_flows_to_result(code)
    code_inline = GOOD + "result = load_mesh_solid() - Cylinder(2, 30)\n"
    assert mesh_solid_flows_to_result(code_inline)


def test_mesh_solid_absent_flagged():
    assert not mesh_solid_flows_to_result(GOOD + "part = Box(1,1,1)\nresult = part\n")


# --------------------------------------------------------------------- #
# B20a: order-aware dataflow — a mesh-derived name loses its status when
# re-assigned from a non-mesh expression (the fused-then-discarded bypass)
# --------------------------------------------------------------------- #


def test_mesh_solid_overwrite_flagged():
    """Observed evasion: `part = load_mesh_solid(); part = mesh_fuse(part, …)`
    then `part = l_profile` — the mesh body was fused and DISCARDED by
    overwrite while the name-presence check still passed."""
    code = (
        GOOD
        + "part = load_mesh_solid()\n"
        + "part = cadlib.mesh_fuse(part, Box(1, 1, 1))\n"
        + "part = Box(2, 2, 2)\n"  # parametric overwrite — mesh body dropped
        + "result = part\n"
    )
    assert not mesh_solid_flows_to_result(code)


def test_mesh_solid_fuse_chain_passes():
    code = (
        GOOD
        + "part = load_mesh_solid()\n"
        + "part = cadlib.mesh_fuse(part, Box(1, 1, 1))\n"
        + "result = part\n"
    )
    assert mesh_solid_flows_to_result(code)


def test_mesh_solid_inline_result_passes():
    code = GOOD + "result = load_mesh_solid() + Pos(0, 0, 5) * Box(3, 3, 3)\n"
    assert mesh_solid_flows_to_result(code)


def test_mesh_solid_never_used_flagged():
    """Bare-name parking without any flow into result stays rejected."""
    assert not mesh_solid_flows_to_result(
        GOOD + "mesh = load_mesh_solid()\nresult = Box(1, 1, 1)\n"
    )


def test_mesh_solid_result_reassign_last_wins():
    # `result = None` does not undo a later mesh-derived assignment
    code = GOOD + "part = load_mesh_solid()\nresult = None\nresult = part\n"
    assert mesh_solid_flows_to_result(code)
    # but a later parametric `result = …` overwrite drops the flag
    code2 = GOOD + "part = load_mesh_solid()\nresult = part\nresult = Box(1, 1, 1)\n"
    assert not mesh_solid_flows_to_result(code2)


def test_mesh_solid_builder_absorption_passes():
    """featurebind's host-bound hole snippets rebuild via `add(part)` inside
    `with BuildPart() as p` and read `p.part` back out — the bound builder
    absorbed the mesh-derived body, so the flow must survive."""
    code = (
        GOOD
        + "part = load_mesh_solid()\n"
        + "with BuildPart() as p:\n"
        + "    add(part)\n"
        + "    with Locations(Pos(1, 2, 0)):\n"
        + "        through_hole(7)\n"
        + "    part = p.part\n"
        + "result = part\n"
    )
    assert mesh_solid_flows_to_result(code)


def test_mesh_solid_builder_overwrite_flagged():
    """Same builder shape, but the absorbed body is parametric — the with
    block must not launder a non-mesh body back into `result`."""
    code = (
        GOOD
        + "part = load_mesh_solid()\n"
        + "part = Box(2, 2, 2)\n"  # overwrite loses the mesh body
        + "with BuildPart() as p:\n"
        + "    add(part)\n"
        + "    part = p.part\n"
        + "result = part\n"
    )
    assert not mesh_solid_flows_to_result(code)


def test_mesh_solid_builder_direct_call_passes():
    """`add(load_mesh_solid())` inside the builder feeds the mesh directly —
    `result = p.part` then carries it."""
    code = GOOD + "with BuildPart() as p:\n" + "    add(load_mesh_solid())\n" + "result = p.part\n"
    assert mesh_solid_flows_to_result(code)


def test_mesh_solid_augassign_keeps_flow():
    code = (
        GOOD
        + "part = load_mesh_solid()\n"
        + "part += Pos(0, 0, 5) * Box(3, 3, 3)\n"
        + "result = part\n"
    )
    assert mesh_solid_flows_to_result(code)


# --------------------------------------------------------------------- #
# B20b: declared CAD fallback marker
# --------------------------------------------------------------------- #


def test_declared_cad_fallback():
    from kiara.cad.allowlist import declared_cad_fallback

    code = (
        GOOD
        + 'cad_fallback = "mesh booleans collapsed the organic body"\n'
        + "result = Box(1, 1, 1)\n"
    )
    assert declared_cad_fallback(code) == "mesh booleans collapsed the organic body"
    assert declared_cad_fallback(GOOD) is None
    # non-string and non-literal values don't count
    assert declared_cad_fallback(GOOD + "cad_fallback = 5\n") is None
    assert declared_cad_fallback(GOOD + "cad_fallback = PARAMS\n") is None
    assert declared_cad_fallback("def broken(:\n") is None


# -- JSON-escape normalization (weak models double-encode the code blob) ---- #


def test_check_code_unescapes_escaped_model_output():
    """The r16 failure shape: the submitted `code` string arrives with
    literal \\n sequences and \\" escapes (the model ran its answer through
    an extra JSON-encode). It must decode, parse, and be handed back on
    CheckResult.code so the execution path runs the decoded source."""
    raw = (
        "from build123d import *\n"
        'PARAMS = {"length": 10.0}\n'
        'body = Box(PARAMS["length"], 10, 10)\n'
        "result = body\n"
    )
    escaped = raw.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    r = check_code(escaped)
    assert r.ok, r.errors
    assert r.code == raw
    assert any("escape" in w or "decoded" in w for w in r.warnings)


def test_check_code_unescape_truncated_blob_still_fails():
    """A completion-truncated blob must stay a repairable failure — decoding
    is not a license to accept half a JSON blob."""
    raw = "from build123d import *\nresult = Box(10, 10, 10)\npart2 = Box(5, 5, 5)\n"
    escaped = raw.replace("\n", "\\n")[:40]  # cut mid-statement
    r = check_code(escaped)
    assert not r.ok
    assert r.code is None


def test_check_code_unescape_garbage_stays_failure():
    r = check_code('{"code": "\\"def broken(:\\n')  # never valid either way
    assert not r.ok
    assert r.code is None


def test_check_code_clean_input_carries_no_replacement():
    r = check_code(GOOD)
    assert r.ok
    assert r.code is None  # verbatim input — nothing to adopt


def test_check_code_literal_escapes_in_strings_survive():
    """Legitimate `\\n` INSIDE a string literal parses fine already — the
    normalization pass must never rewrite working code."""
    code = GOOD + 'label = "a\\nb"\n'
    r = check_code(code)
    assert r.ok
    assert r.code is None


def test_check_code_escaped_preserves_inner_string_escapes():
    """Escaped output whose strings contain real escapes (`"a\\nb"` in the
    original source) must round-trip — the \\\\ sentinel keeps the inner
    backslash instead of turning it into a mid-literal newline."""
    raw = (
        "from build123d import *\n"
        'PARAMS = {"length": 1.0}\n'
        'label = "a\\nb"\n'
        'body = Box(PARAMS["length"], 1, 1)\n'
        "result = body\n"
    )
    escaped = raw.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    r = check_code(escaped)
    assert r.ok, r.errors
    assert r.code == raw


def test_check_code_escaped_still_enforces_result_contract():
    raw = (
        "from build123d import *\n"
        'PARAMS = {"length": 10.0}\n'
        "Box(10, 10, 10)\n"  # parses, but no `result`
    )
    escaped = raw.replace("\n", "\\n").replace('"', '\\"')
    r = check_code(escaped)
    assert not r.ok
    assert r.code == raw  # decoded — usable for the repair loop's context
    assert any("`result`" in e for e in r.errors)
