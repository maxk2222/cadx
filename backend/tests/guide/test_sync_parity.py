"""KIARA web-suite parity — the AR sync surface, end to end.

Covers the wire contract a Unity/headset client depends on: CAS push
(428/409/conflict body), no-op idempotence, pull-selection, conflict-copy,
upload-attempt lifecycle (manifest → raw-body media → atomic commit →
authoritative URL rewrite), media-reference delete protection, the model
store + model-changes feed, app-update 404 fail-soft, the retired
global_assets routes (must stay 404) and the deterministic GuideSchema
emitter (cumulative objects, prefab/modelLocation conventions).
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import uuid

import pytest
from fastapi.testclient import TestClient

from kiara.db.session import create_all


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(create_all())
    yield


@pytest.fixture(scope="module")
def client():
    from kiara.main import app

    with TestClient(app) as c:
        yield c


def _png_bytes(color=(200, 30, 30)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, "PNG")
    return buf.getvalue()


def _doc(gid: str, *, title: str = "T", step: int = 1) -> dict:
    return {
        "guideId": gid,
        "title": title,
        "formatVersion": 2,
        "steps": [
            {
                "objects": [],
                "semantic": {
                    "actionType": "assemble",
                    "focusParts": [],
                    "tools": [],
                    "safetyHint": "",
                },
                "step": step,
            }
        ],
    }


# ── CAS matrix ────────────────────────────────────────────────────────────────


def test_cas_create_then_preconditions(client: TestClient):
    gid = f"cas-{uuid.uuid4().hex[:8]}"
    doc = _doc(gid)
    doc["customField"] = {"keep": "me"}

    # creation requires NO expected base (unknown fields must survive + hash)
    r = client.post("/api/sync/guide", json={"guide": doc})
    assert r.status_code == 200
    g = r.json()
    assert g["version"] == 1
    assert g["customField"] == {"keep": "me"}  # extra=allow round-trips

    # a write to an existing guide without a base → 428
    r = client.post("/api/sync/guide", json={"guide": g})
    assert r.status_code == 428
    assert r.json()["detail"]["error"] == "expected_base_version_required"

    # stale base → 409 carrying the authoritative server guide
    r = client.post("/api/sync/guide", json={"guide": g, "expectedBaseVersion": 99})
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert detail["guideId"] == gid
    assert detail["expectedBaseVersion"] == 99
    assert detail["currentVersion"] == g["version"]
    assert detail["serverGuide"]["guideId"] == gid

    # creation WITH a base is a 404, not silent creation
    r = client.post(
        "/api/sync/guide",
        json={"guide": _doc(f"gone-{uuid.uuid4().hex[:8]}"), "expectedBaseVersion": 3},
    )
    assert r.status_code == 404


def test_cas_update_and_noop_idempotence(client: TestClient):
    gid = f"noop-{uuid.uuid4().hex[:8]}"
    g = client.post("/api/sync/guide", json={"guide": _doc(gid)}).json()

    # first round-trip adopts server-serialized fields (source_file_id etc.)
    r = client.post("/api/sync/guide", json={"guide": g, "expectedBaseVersion": g["version"]})
    assert r.status_code == 200
    g = r.json()

    # identical content + correct base → same version, same hash (§7f.1)
    r = client.post("/api/sync/guide", json={"guide": g, "expectedBaseVersion": g["version"]})
    assert r.status_code == 200
    again = r.json()
    assert again["version"] == g["version"]
    assert again["contentHash"] == g["contentHash"]

    # real edit advances exactly once
    g["title"] = "Changed"
    r = client.post("/api/sync/guide", json={"guide": g, "expectedBaseVersion": g["version"]})
    assert r.status_code == 200
    assert r.json()["version"] == g["version"] + 1


def test_force_is_inert(client: TestClient):
    gid = f"force-{uuid.uuid4().hex[:8]}"
    g = client.post("/api/sync/guide", json={"guide": _doc(gid)}).json()
    r = client.post("/api/sync/guide?force=true", json={"guide": g, "expectedBaseVersion": 99})
    assert r.status_code == 409  # force must never bypass CAS


def test_meta_pull_checkconflict(client: TestClient):
    gid = f"meta-{uuid.uuid4().hex[:8]}"
    g = client.post("/api/sync/guide", json={"guide": _doc(gid)}).json()

    r = client.get(f"/api/sync/guide/{gid}/meta")
    assert r.status_code == 200
    meta = r.json()
    assert meta["guideId"] == gid and meta["version"] == g["version"]
    assert meta["contentHash"] == g["contentHash"]

    # pull-selection: an outdated client copy is offered for re-download,
    # an up-to-date one is not (version comparison wins over updatedAt)
    g["title"] = "bumped"
    g2 = client.post(
        "/api/sync/guide", json={"guide": g, "expectedBaseVersion": g["version"]}
    ).json()
    assert g2["version"] > g["version"]
    r = client.post(
        "/api/sync/guides_from_db",
        json={
            "localGuides": [{"guideId": gid, "updatedAt": "2000-01-01T00:00:00.000Z", "version": 1}]
        },
    )
    assert r.status_code == 200
    assert gid in {d["guideId"] for d in r.json()}
    r = client.post(
        "/api/sync/guides_from_db",
        json={
            "localGuides": [
                {"guideId": gid, "updatedAt": g2["updatedAt"], "version": g2["version"]}
            ]
        },
    )
    assert r.status_code == 200
    assert gid not in {d["guideId"] for d in r.json()}

    r = client.post("/api/sync/guide/check_conflict", json={"guide": _doc(gid)})
    assert r.status_code == 200
    body = r.json()
    assert body["hasConflict"] is False
    assert body["recommendedAction"] in ("upload", "download_before_upload")


def test_conflict_copy_gets_fresh_identity(client: TestClient):
    gid = f"src-{uuid.uuid4().hex[:8]}"
    g = client.post("/api/sync/guide", json={"guide": _doc(gid, title="Orig")}).json()
    r = client.post(f"/api/sync/guide/{gid}/conflict-copy", json={"guide": g})
    assert r.status_code == 201
    copy = r.json()
    assert copy["guideId"] != gid
    assert copy["databaseId"] != g["databaseId"]
    assert copy["version"] == 1


def test_delete_with_precondition(client: TestClient):
    gid = f"del-{uuid.uuid4().hex[:8]}"
    g = client.post("/api/sync/guide", json={"guide": _doc(gid)}).json()
    r = client.delete(f"/api/sync/guide/{gid}", params={"expectedBaseVersion": 99})
    assert r.status_code == 409
    r = client.delete(f"/api/sync/guide/{gid}", params={"expectedBaseVersion": g["version"]})
    assert r.status_code == 204
    assert client.get(f"/api/sync/guide/{gid}").status_code == 404


def test_hash_canonicalization(client: TestClient):
    """Unknown top-level fields must participate in contentHash (extra=allow)."""
    gid = f"hash-{uuid.uuid4().hex[:8]}"
    doc = _doc(gid)
    doc["x_unknown"] = {"z": 1}
    g1 = client.post("/api/sync/guide", json={"guide": doc}).json()
    # server-owned keys are excluded; content keys stay — a differing unknown
    # field is a real authoring change
    g1["x_unknown"] = {"z": 2}
    r = client.post("/api/sync/guide", json={"guide": g1, "expectedBaseVersion": g1["version"]})
    assert r.status_code == 200 and r.json()["version"] == 2


# ── upload attempts ───────────────────────────────────────────────────────────


def test_attempt_lifecycle_and_authoritative_urls(client: TestClient):
    gid = f"att-{uuid.uuid4().hex[:8]}"
    g = client.post("/api/sync/guide", json={"guide": _doc(gid)}).json()

    payload = _png_bytes()
    sha = hashlib.sha256(payload).hexdigest()
    oid = str(uuid.uuid4())

    r = client.post(
        "/api/sync/guide-upload-attempts",
        json={
            "guideId": gid,
            "expectedBaseVersion": g["version"],
            "media": [
                {
                    "mediaKey": "m1",
                    "objectId": oid,
                    "assetType": "images",
                    "fileName": "a.png",
                    "sha256": sha,
                    "length": len(payload),
                    "required": True,
                }
            ],
        },
    )
    assert r.status_code == 201
    aid = r.json()["attemptId"]

    # commit before media arrived → 409 incomplete, nothing published
    g2 = dict(g)
    r = client.post(f"/api/sync/guide-upload-attempts/{aid}/commit", json={"guide": g2})
    assert r.status_code == 409

    # wrong sha → refused at PUT
    r = client.put(
        f"/api/sync/guide-upload-attempts/{aid}/media/m1",
        content=b"WRONGBYTES",
        headers={"Content-Type": "image/png"},
    )
    assert r.status_code == 400

    r = client.put(
        f"/api/sync/guide-upload-attempts/{aid}/media/m1",
        content=payload,
        headers={"Content-Type": "image/png"},
    )
    assert r.status_code == 200 and r.json()["state"] == "uploaded"

    # commit: client-predicted URL must be rewritten to the authoritative one
    g["title"] = "with-media"
    g["steps"][0]["objects"] = [
        {
            "objectId": oid,
            "step": 1,
            "objectNumber": 1,
            "isPhoto": True,
            "photoLocation": "/client/predicted/a.png",
            "prefabName": "P_Photograph",
        }
    ]
    r = client.post(f"/api/sync/guide-upload-attempts/{aid}/commit", json={"guide": g})
    assert r.status_code == 200
    stored = r.json()
    loc = stored["steps"][0]["objects"][0]["photoLocation"]
    assert loc.startswith(f"/api/sync/assets/{gid}/images/")
    assert "sha256" in loc  # content-addressed immutable final

    fetched = client.get(loc)
    assert fetched.status_code == 200 and fetched.content == payload

    # committed guide doc carries the new title
    assert stored["title"] == "with-media"

    # media referenced by the guide → delete is 409
    from kiara.guides.media_index import media_repository

    rows = media_repository.find_project_media_by_guide_id(gid)
    assert rows
    mid = rows[0]["id"]
    r = client.delete(f"/api/sync/media/{mid}")
    assert r.status_code == 409 and r.json()["detail"]["reason"] == "referenced"


def test_attempt_abort(client: TestClient):
    gid = f"abort-{uuid.uuid4().hex[:8]}"
    r = client.post(
        "/api/sync/guide-upload-attempts",
        json={"guideId": gid, "media": []},
    )
    assert r.status_code == 201
    aid = r.json()["attemptId"]
    r = client.delete(f"/api/sync/guide-upload-attempts/{aid}")
    assert r.status_code == 204
    r = client.delete(f"/api/sync/guide-upload-attempts/{aid}")
    assert r.status_code == 204  # abort is idempotent


# ── store + model changes + retired routes ────────────────────────────────────


def test_global_assets_stays_404(client: TestClient):
    for path in (
        "/api/sync/global_assets/tools/Arrow.glb",
        "/sync/global_assets",
        "/api/sync/global_assets",
    ):
        r = client.get(path)
        assert r.status_code == 404, path


def test_model_changes_and_store_surface(client: TestClient):
    r = client.get("/api/sync/model-changes", params={"guideId": "missing"})
    assert r.status_code in (200, 404)
    r = client.get("/api/sync/store")
    assert r.status_code == 200
    assert isinstance(r.json(), list)
    r = client.get("/api/sync/store/nonexistent")
    assert r.status_code in (400, 404)
    r = client.get(f"/api/sync/store/{uuid.uuid4()}")
    assert r.status_code == 404


def test_app_update_failsoft(client: TestClient):
    for path in (
        "/api/app/latest?platform=ml2",
        "/api/app/latest?platform=quest",
        "/api/app/download/ml2",
        "/api/app/latest?platform=bogus",
    ):
        r = client.get(path)
        assert r.status_code == 404, path  # never a 500 — the headset reads
        # non-200 as "no update available"


# ── instructions CRUD + derived-only translation ──────────────────────────────


def test_instructions_crud_cas(client: TestClient):
    gid = f"ins-{uuid.uuid4().hex[:8]}"
    r = client.post("/api/instructions", json=_doc(gid, title="Web"))
    assert r.status_code == 201
    g = r.json()

    r = client.patch(
        f"/api/instructions/{gid}/title",
        json={"title": "Web2", "expectedBaseVersion": g["version"]},
    )
    assert r.status_code == 200 and r.json()["title"] == "Web2"

    # stale web edit → same 409 discipline
    r = client.patch(
        f"/api/instructions/{gid}/title",
        json={"title": "Web3", "expectedBaseVersion": 99},
    )
    assert r.status_code == 409


def test_web_edit_propagates_to_glasses_pull(client: TestClient):
    """WS-E verification path, end to end: a guide pushed from the glasses
    is edited through the web CRUD surface — the edit must bump version and
    recompute contentHash (CAS server-side ownership), and the glasses pull
    must then offer the updated document to a client holding the pre-edit
    copy while considering an up-to-date client current."""
    gid = f"chain-{uuid.uuid4().hex[:8]}"
    g = client.post("/api/sync/guide", json={"guide": _doc(gid, title="v1")}).json()
    assert g["version"] >= 1
    hash_before = g["contentHash"]

    # web edit: PUT the full document with the correct base version
    edited = {**g, "title": "v2-webedit", "baseVersion": g["version"]}
    r = client.put(f"/api/instructions/{gid}", json=edited)
    assert r.status_code == 200, r.text
    g2 = r.json()
    assert g2["version"] > g["version"], "edit must increment the server-owned version"
    assert g2["contentHash"] != hash_before, "edit must recompute the content hash"
    assert g2["title"] == "v2-webedit"

    # glasses holding the pre-edit copy are offered the update; glasses that
    # already pulled it are not
    r = client.post(
        "/api/sync/guides_from_db",
        json={
            "localGuides": [{"guideId": gid, "updatedAt": g["updatedAt"], "version": g["version"]}]
        },
    )
    assert r.status_code == 200
    offered = {d["guideId"]: d for d in r.json()}
    assert gid in offered
    assert offered[gid]["title"] == "v2-webedit"
    assert offered[gid]["version"] == g2["version"]

    r = client.post(
        "/api/sync/guides_from_db",
        json={
            "localGuides": [
                {"guideId": gid, "updatedAt": g2["updatedAt"], "version": g2["version"]}
            ]
        },
    )
    assert r.status_code == 200
    assert gid not in {d["guideId"] for d in r.json()}

    # the management list reflects the same state — web edits and glasses
    # edits surface in one place (the WS-E store UI contract)
    r = client.get("/api/instructions")
    assert r.status_code == 200
    row = next(d for d in r.json() if d["guideId"] == gid)
    assert row["title"] == "v2-webedit"
    assert row["version"] == g2["version"]
    assert "arVisible" in row


# ── the deterministic emitter ─────────────────────────────────────────────────


def _fake_state(tmp_path) -> object:
    """Minimal GuideState-shaped object: two steps, one instance each."""
    from kiara.guide.state import (
        AssemblyInstance,
        AssemblyState,
        GuidePart,
        GuideState,
        GuideStep,
    )

    state = GuideState(project_id="p1", guide_version_id="v1")
    state.steps = [
        GuideStep(number=1, display_text="Setze Rohr A", required_parts=["Rohr A"]),
        GuideStep(
            number=2,
            display_text="Setze Bogen B",
            required_parts=["Bogen B"],
            safety_hint="Scharfe Kante",
        ),
    ]
    state.parts = [
        GuidePart(
            id="pipe_a",
            name="Rohr A",
            mesh_path=str(tmp_path / "pipe_a.glb"),
            bbox_min=[0, 0, 0],
            bbox_max=[100, 20, 20],
        ),
        GuidePart(
            id="elbow_b",
            name="Bogen B",
            mesh_path=str(tmp_path / "elbow_b.glb"),
            bbox_min=[0, 0, 0],
            bbox_max=[40, 40, 40],
        ),
    ]
    state.assembly = AssemblyState(
        instances=[
            AssemblyInstance(
                part_id="pipe_a",
                instance_id="pipe_a#1",
                transform=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                placed_in_step=1,
            ),
            AssemblyInstance(
                part_id="elbow_b",
                instance_id="elbow_b#1",
                transform=[[1, 0, 0, 50], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                placed_in_step=2,
            ),
        ],
        step_instances={"1": ["pipe_a#1"], "2": ["elbow_b#1"]},
    )
    return state


def test_guide_schema_emission(tmp_path):
    from kiara.guide.unity_schema import build_guide_doc

    state = _fake_state(tmp_path)
    doc = build_guide_doc(state, "guide-x", title="Emit")

    assert doc["guideId"] == "guide-x"
    assert doc["formatVersion"] == 2
    assert len(doc["steps"]) == 2

    s1, s2 = doc["steps"]

    # step 1: text + cad(pipe_a, new) + photo + hero(pipe_a)
    s1_cad = [o for o in s1["objects"] if o.get("is3DModel")]
    assert any(o["prefabName"] == "pipe_a(Clone)" for o in s1_cad)
    new_objs = [o for o in s1_cad if o.get("isNew") and not o.get("isHeroPreview")]
    assert [o["instanceId"] for o in new_objs] == ["pipe_a#1"]
    assert new_objs[0]["color"] == "#FFD700" and new_objs[0]["opacity"] == 0.85
    assert new_objs[0]["modelLocation"].endswith(
        "/api/sync/ar_assets/guide-x/cad_models/pipe_a.glb"
    )
    assert new_objs[0]["sourceUnits"] == "m"
    assert new_objs[0]["poseOrigin"] == "web" and new_objs[0]["localOverride"] is False

    # heroes: isHeroPreview + hero color, shared instance lineage
    heroes = [o for o in s1_cad if o.get("isHeroPreview")]
    assert [o["instanceId"] for o in heroes] == ["pipe_a#1"]
    assert heroes[0]["color"] == "#ff6600"

    # step 2 is CUMULATIVE: pipe_a context (dimmed) + elbow new
    s2_cad = [o for o in s2["objects"] if o.get("is3DModel") and not o.get("isHeroPreview")]
    by_iid = {o["instanceId"]: o for o in s2_cad}
    assert set(by_iid) == {"pipe_a#1", "elbow_b#1"}
    assert by_iid["pipe_a#1"]["isNew"] is False
    assert by_iid["pipe_a#1"]["color"] == "#808080"
    assert by_iid["elbow_b#1"]["isNew"] is True
    assert by_iid["pipe_a#1"]["introducedAtStep"] == 1
    assert by_iid["elbow_b#1"]["introducedAtStep"] == 2

    # stable lineage: same instance → same originalObjectId across steps
    s1_pipe = next(
        o for o in s1_cad if o["instanceId"] == "pipe_a#1" and not o.get("isHeroPreview")
    )
    assert s1_pipe["originalObjectId"] == by_iid["pipe_a#1"]["originalObjectId"]

    # text field conventions (P_MovableTextFieldWithButton, poseOrigin unity)
    texts = [o for o in s2["objects"] if o.get("isTextField")]
    assert texts and texts[0]["prefabName"] == "P_MovableTextFieldWithButton(Clone)"
    assert texts[0]["poseOrigin"] == "unity" and texts[0]["localOverride"] is True
    assert texts[0]["text"] == "Setze Bogen B"

    # photo object: shared objectId across both steps, P_Photograph
    p1 = next(o for o in s1["objects"] if o.get("prefabName") == "P_Photograph")
    p2 = next(o for o in s2["objects"] if o.get("prefabName") == "P_Photograph")
    assert p1["objectId"] == p2["objectId"]

    # semantic step metadata
    assert s2["semantic"]["actionType"] == "assemble"
    assert s2["semantic"]["safetyHint"] == "Scharfe Kante"
    assert s2["semantic"]["focusParts"] == ["Bogen B"]

    # stepId: stable per step, stamped on the step AND every object
    # (v2 editor shape) — uuid5-seeded like the object lineages
    assert s1["stepId"] != s2["stepId"]
    assert all(o.get("stepId") == s1["stepId"] for o in s1["objects"])
    assert all(o.get("stepId") == s2["stepId"] for o in s2["objects"])
    assert build_guide_doc(state, "guide-x", title="Emit")["steps"][0]["stepId"] == s1["stepId"]

    # determinism: same state → identical doc
    assert build_guide_doc(state, "guide-x", title="Emit") == doc


def test_publish_clean_filename():
    """The materialized cad_models name keeps the ORIGINAL stem — the
    content-store decoration ('{asset}__{orig}_{hash}_mm.glb') must not
    leak into filename/prefabName ('Casing.glb' → 'Casing(Clone)')."""
    from kiara.guides.publish import _clean_publish_stem

    assert (
        _clean_publish_stem("2b1caf4b-f4a8-4c57-89e2-7b6ce6a8ad48__Casing_fce1de29_mm.glb")
        == "Casing"
    )
    assert _clean_publish_stem("66f9f8d3__Pipe_l70_a13fdb77_mm.glb") == "Pipe_l70"
    assert _clean_publish_stem("Elbow_847092a5_mm.glb") == "Elbow"
    assert _clean_publish_stem("model.glb") == "model"
    assert _clean_publish_stem("plain_part.glb") == "plain_part"


def test_emit_yaw_compensation_toggle(tmp_path):
    """The client applies its 180° Y mesh-level fix only to FBX loads, so the
    pre-compensation must key on the emitted filename's extension: .fbx flips
    the rotation, .glb passes through unchanged."""
    from kiara.guide.unity_schema import build_guide_doc

    state = _fake_state(tmp_path)
    fbx = {"pipe_a": "pipe_a.fbx", "elbow_b": "elbow_b.fbx"}
    on = build_guide_doc(state, "g", emit_yaw_compensation=True, filename_overrides=fbx)
    off = build_guide_doc(state, "g", emit_yaw_compensation=False, filename_overrides=fbx)
    cad_on = next(o for o in on["steps"][0]["objects"] if o.get("is3DModel"))
    cad_off = next(o for o in off["steps"][0]["objects"] if o.get("is3DModel"))
    # yaw compensation changes the emitted rotation only, never position
    assert cad_on["pos"] == cad_off["pos"]
    assert cad_on["rot"] != cad_off["rot"]

    # same parts published as .glb: the client never applies the mesh fix,
    # so compensation must not leak into the emitted rotation
    glb_on = build_guide_doc(state, "g", emit_yaw_compensation=True)
    glb_off = build_guide_doc(state, "g", emit_yaw_compensation=False)
    g_on = next(o for o in glb_on["steps"][0]["objects"] if o.get("is3DModel"))
    g_off = next(o for o in glb_off["steps"][0]["objects"] if o.get("is3DModel"))
    assert g_on["filename"] == "pipe_a.glb"
    assert g_on["rot"] == g_off["rot"]


def test_zup_emission_matches_suite_frame_convention(tmp_path):
    """CAD-route objects must land in the same Unity quadrant the suite
    emits for the same semantic scene — verified against a published
    reference guide of the same assembly: working face (+Y world) sits
    at Unity -Z, operator-left/manual "links" (+X world) at Unity -X,
    up (+Z) at +Y."""
    from kiara.guide.unity_schema import build_guide_doc

    state = _fake_state(tmp_path)  # elbow_b#1 sits at world (50, 0, 0) = +X
    doc = build_guide_doc(state, "g")
    s2 = doc["steps"][1]
    elbow = next(
        o for o in s2["objects"] if o.get("instanceId") == "elbow_b#1" and o.get("is3DModel")
    )
    assert elbow["pos"]["x"] < 0  # +X world (operator-left) -> -X unity
    assert elbow["pos"]["z"] == 0.0
    pipe = next(
        o for o in s2["objects"] if o.get("instanceId") == "pipe_a#1" and o.get("is3DModel")
    )
    assert pipe["pos"] == {"x": -0.0, "y": 0.0, "z": -0.0}


# ── publish pipeline ──────────────────────────────────────────────────────────


def test_publish_materializes_and_links(tmp_path):
    from kiara.guides.publish import guide_id_for_project, publish_guide

    state = _fake_state(tmp_path)
    for p in state.parts:
        p.mesh_path = str(tmp_path / f"{p.id}.glb")
        (tmp_path / f"{p.id}.glb").write_bytes(b"GLB-FAKE")
    pid = uuid.uuid4()
    vid = uuid.uuid4()
    stored = publish_guide(state, project_id=pid, version_id=vid, title="Pub")
    gid = guide_id_for_project(pid)
    assert stored["guideId"] == gid
    # second publish upserts the SAME guide (project↔guide 1:1)
    stored2 = publish_guide(state, project_id=pid, version_id=uuid.uuid4(), title="Pub2")
    assert stored2["guideId"] == gid
    assert stored2["version"] >= stored["version"]
    # cad models landed under the guide tree
    from kiara.guides.paths import guide_dir

    assert (guide_dir(gid) / "cad_models" / "pipe_a.glb").is_file()


def test_needs_review_publishes_fehler(tmp_path):
    from kiara.guides.publish import publish_run_dir

    state = _fake_state(tmp_path)
    state_dir = tmp_path / "st"
    state_dir.mkdir()
    state.save(state_dir)
    r = publish_run_dir(
        state_dir, project_id=uuid.uuid4(), version_id=uuid.uuid4(), status="needs_review"
    )
    assert r is not None and r["title"].startswith("[FEHLER]")
    assert (
        publish_run_dir(
            state_dir, project_id=uuid.uuid4(), version_id=uuid.uuid4(), status="failed"
        )
        is None
    )


# ── AR visibility: accepted source version AND passed ─────────────────────────


def _version_row(**kw) -> object:
    """Insert a Version row via the repository's own SYNC session — the
    visibility join reads exactly these tables."""
    from kiara.db.models import Version
    from kiara.guides.repository import _sessionmaker

    v = Version(
        id=kw.pop("id", None) or uuid.uuid4(),
        project_id=kw.pop("project_id", None) or uuid.uuid4(),
        part_id=kw.pop("part_id", None) or uuid.uuid4(),
        number=kw.pop("number", 1),
        kind=kw.pop("kind", "guide"),
        status=kw.pop("status", "succeeded"),
        accepted_at=kw.pop("accepted_at", None),
        guide_passed_at=kw.pop("guide_passed_at", None),
        **kw,
    )
    with _sessionmaker()() as s:
        s.add(v)
        s.commit()
    return v


def test_ar_visibility_rule(tmp_path):
    """A guide shows on the glasses iff the version it was published from is
    BOTH user-accepted AND passed — succeeded, or needs_review with the
    manual passed mark. Anything else is filtered from every pull path."""
    from kiara.db.models import Version, utcnow
    from kiara.guides.publish import publish_guide
    from kiara.guides.repository import _sessionmaker, guide_repository
    from kiara.guides.sync_ops import get_guide_meta, get_single_guide

    pid, vid = uuid.uuid4(), uuid.uuid4()
    publish_guide(_fake_state(tmp_path), project_id=pid, version_id=vid, title="Vis")
    gid = f"guide-{pid}"
    _version_row(id=vid, project_id=pid, status="succeeded")

    # published but not accepted → hidden even though the run succeeded
    assert gid not in guide_repository.ar_visible_ids()

    with _sessionmaker()() as s:
        v = s.get(Version, vid)
        v.accepted_at = utcnow()
        s.commit()
    assert gid in guide_repository.ar_visible_ids()
    assert get_single_guide(gid).guideId == gid

    # a needs_review source is NOT "passed" — hidden even while accepted
    with _sessionmaker()() as s:
        v = s.get(Version, vid)
        v.status = "needs_review"
        s.commit()
    assert gid not in guide_repository.ar_visible_ids()

    # the manual passed mark restores visibility for the needs_review run
    with _sessionmaker()() as s:
        v = s.get(Version, vid)
        v.guide_passed_at = utcnow()
        s.commit()
    assert gid in guide_repository.ar_visible_ids()
    assert get_guide_meta(gid).guideId == gid

    # un-accepting hides it again — passed alone is not enough
    with _sessionmaker()() as s:
        v = s.get(Version, vid)
        v.accepted_at = None
        s.commit()
    assert gid not in guide_repository.ar_visible_ids()
    with pytest.raises(FileNotFoundError):
        get_single_guide(gid)
    with pytest.raises(FileNotFoundError):
        get_guide_meta(gid)


def test_republish_version_source_gate(tmp_path):
    """republish_version re-emits ONLY the version the guide doc was last
    published from — edits on sibling runs must not clobber the AR doc.
    And a manual passed mark republishes plainly (the [FEHLER] flag drops)."""
    from types import SimpleNamespace

    from kiara import storage
    from kiara.db.models import utcnow
    from kiara.guides.publish import publish_guide, republish_version

    pid, v1, v2 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    state = _fake_state(tmp_path)
    publish_guide(state, project_id=pid, version_id=v1, title="A")

    # a sibling run's version → nothing to republish under
    other = SimpleNamespace(id=v2, project_id=pid, status="succeeded", guide_passed_at=None)
    assert republish_version(other) is None

    # the source version's saved state republishes; needs_review + the
    # manual pass resolves to "succeeded" so the doc ships WITHOUT the flag
    vdir = storage.version_dir(pid, v1) / "guide"
    state.save(vdir)
    passed = SimpleNamespace(id=v1, project_id=pid, status="needs_review", guide_passed_at=utcnow())
    r = republish_version(passed)
    assert r is not None
    assert not str(r.get("title") or "").startswith("[FEHLER]")


def test_guide_id_and_ar_status():
    """Per-language guide identity + the passed semantics the AR gate uses."""
    from types import SimpleNamespace

    from kiara.db.models import utcnow
    from kiara.guides.publish import ar_status_of, guide_id_for_version

    base = SimpleNamespace(project_id="p1", options={}, status="succeeded", guide_passed_at=None)
    lang = SimpleNamespace(
        project_id="p1",
        options={"guide_variant_lang": "en"},
        status="succeeded",
        guide_passed_at=None,
    )
    assert guide_id_for_version(base) == "guide-p1"
    assert guide_id_for_version(lang) == "guide-p1-en"

    assert ar_status_of(base) == "succeeded"
    nr = SimpleNamespace(status="needs_review", guide_passed_at=None)
    assert ar_status_of(nr) == "needs_review"
    nr.guide_passed_at = utcnow()
    assert ar_status_of(nr) == "succeeded"
    assert ar_status_of(SimpleNamespace(status="failed", guide_passed_at=None)) == "failed"


def test_guide_passed_patch(client: TestClient):
    """PATCH guide_passed marks/unmarks a guide run manually — and the API
    rejects the field on non-guide kinds."""
    pid = uuid.uuid4()
    v = _version_row(project_id=pid, status="needs_review", kind="guide")

    r = client.patch(f"/api/versions/{v.id}", json={"guide_passed": True})
    assert r.status_code == 200, r.text
    assert r.json()["guide_passed_at"]

    r = client.patch(f"/api/versions/{v.id}", json={"guide_passed": False})
    assert r.status_code == 200, r.text
    assert r.json()["guide_passed_at"] is None

    gen = _version_row(project_id=pid, kind="generate", status="succeeded", number=2)
    r = client.patch(f"/api/versions/{gen.id}", json={"guide_passed": True})
    assert r.status_code == 422


# ── translation coverage ──────────────────────────────────────────────────────


def test_emit_role_markers_and_parts_label(tmp_path):
    """Every text object in the emitted doc carries a role marker (the
    translator maps by role), and the required-parts field localizes."""
    from kiara.guide.unity_schema import build_guide_doc

    state = _fake_state(tmp_path)
    doc = build_guide_doc(state, "g")
    texts = [o for o in doc["steps"][0]["objects"] if o.get("isTextField")]
    assert texts[0]["role"] == "instruction"
    parts = next(o for o in texts if o.get("role") == "parts")
    assert parts["text"].startswith("Teile:")

    # a translated child sets state.parts_label — the emitted field follows
    state.parts_label = "Parts"
    doc2 = build_guide_doc(state, "g")
    parts2 = next(o for o in doc2["steps"][0]["objects"] if o.get("role") == "parts")
    assert parts2["text"].startswith("Parts:")


def test_translate_unity_step_coverage():
    """_translate_unity_step maps the doc-step's translated text into EVERY
    user-facing unity field — instruction/caption, placards, arrow labels,
    safety hint and tools."""
    from kiara.guides.translate import _translate_unity_step

    ustep = {
        "display_text": "Setze Rohr",
        "internal_text": "Setze Rohr",
        "texts": [
            {"caption": True, "text": "Setze Rohr"},
            {"text": "alte Notiz"},
        ],
        "arrows": [{"label": "hier"}, {"label": "dort"}],
        "safety_hint": "Scharfe Kante",
        "tools": ["Schraubenschlüssel"],
    }
    tstep = {
        "objects": [
            {"isTextField": True, "role": "instruction", "text": "Insert pipe"},
            {"isTextField": True, "role": "parts", "text": "Parts: A"},
            {"isTextField": True, "role": "annotation", "text": "old note"},
            {"is3DModel": True, "text": "here"},
            {"is3DModel": True, "text": "there"},
        ],
        "semantic": {"safetyHint": "Sharp edge", "tools": ["wrench"]},
    }
    _translate_unity_step(ustep, tstep)
    assert ustep["display_text"] == "Insert pipe"
    assert ustep["internal_text"] == "Insert pipe"
    # caption tracks the instruction; the parts field is skipped so the
    # annotation placard lands positionally on the first non-caption text
    assert ustep["texts"][0]["text"] == "Insert pipe"
    assert ustep["texts"][1]["text"] == "old note"
    assert [a["label"] for a in ustep["arrows"]] == ["here", "there"]
    assert ustep["safety_hint"] == "Sharp edge"
    assert ustep["tools"] == ["wrench"]

    # unmarked doc (pre-role emit): no role markers — the required-parts
    # field (second isTextField by emit order) must still be skipped via
    # the slot-count rule so its label never lands on a placard
    ustep2 = {
        "display_text": "x",
        "internal_text": "x",
        "texts": [{"caption": True, "text": "x"}, {"text": "alt"}],
        "arrows": [],
        "safety_hint": "",
        "tools": [],
    }
    tstep2 = {
        "objects": [
            {"isTextField": True, "text": "Insert pipe"},
            {"isTextField": True, "text": "Teile: A"},
            {"isTextField": True, "text": "old note"},
        ],
        "semantic": {},
    }
    _translate_unity_step(ustep2, tstep2)
    assert ustep2["display_text"] == "Insert pipe"
    assert ustep2["texts"][1]["text"] == "old note"  # parts field skipped


def test_variant_apply_covers_extras(tmp_path):
    """apply_variant_payload restores the non-step fields too — title, the
    localized parts label and annotation texts/labels."""
    from kiara.guide.rewrite import apply_variant_payload

    state = _fake_state(tmp_path)
    state.annotations = [
        {"kind": "text", "text": "Notiz", "step": 1},
        {"kind": "arrow", "label": "hier", "step": 1},
    ]
    state.variants["x:en"] = [
        {
            "number": 1,
            "title": "T",
            "text": "t",
            "display_text": "d",
            "safety_hint": "sh",
            "sub_texts": [],
        }
    ]
    state.variant_extras["x:en"] = {
        "title": "English Title",
        "parts_label": "Parts",
        "annotations": [
            {"index": 0, "text": "note"},
            {"index": 1, "label": "here"},
        ],
    }
    applied = apply_variant_payload(state, "x:en")
    assert applied == 1
    assert state.title == "English Title"
    assert state.parts_label == "Parts"
    assert state.annotations[0]["text"] == "note"
    assert state.annotations[1]["label"] == "here"
    assert state.steps[0].safety_hint == "sh"


# ── eval projects never publish into the production AR store ──────────────────


def _project_row(pid, *, name: str, settings: dict | None = None) -> None:
    from kiara.db.models import Project
    from kiara.guides.repository import _sessionmaker

    with _sessionmaker()() as s:
        s.add(Project(id=pid, name=name, settings=settings or {}))
        s.commit()


def test_eval_project_never_publishes(tmp_path):
    """evalkit campaigns re-run the same eval project dozens of times — each
    publish would flip the guide to the newest unaccepted mutation (hiding
    it from headsets) and fill the store with benchmark artifacts. Projects
    carrying eval_mode (or the eval: namespace) must not publish at all."""
    from kiara.guides.publish import project_is_eval, publish_run_dir
    from kiara.guides.repository import guide_repository

    state = _fake_state(tmp_path)
    state_dir = tmp_path / "run"
    state_dir.mkdir()
    state.save(state_dir)

    # settings-stamped eval project
    pid_eval = uuid.uuid4()
    _project_row(pid_eval, name="anything", settings={"eval_mode": True})
    assert project_is_eval(pid_eval) is True
    assert (
        publish_run_dir(state_dir, project_id=pid_eval, version_id=uuid.uuid4(), status="succeeded")
        is None
    )
    assert all(g.get("guideId") != f"guide-{pid_eval}" for g in guide_repository.find_all())

    # namespace-prefix eval project (legacy rows without the settings stamp)
    pid_legacy = uuid.uuid4()
    _project_row(pid_legacy, name="eval:kiara-heatpump-guide")
    assert project_is_eval(pid_legacy) is True
    assert (
        publish_run_dir(
            state_dir, project_id=pid_legacy, version_id=uuid.uuid4(), status="succeeded"
        )
        is None
    )

    # a real production project publishes normally
    pid_prod = uuid.uuid4()
    _project_row(pid_prod, name="Wärmepumpe SHK", settings={"units": "mm"})
    assert project_is_eval(pid_prod) is False
    stored = publish_run_dir(
        state_dir, project_id=pid_prod, version_id=uuid.uuid4(), status="succeeded"
    )
    assert stored is not None and stored.get("guideId") == f"guide-{pid_prod}"

    # unknown project ids (bare test uuids) are not eval — publish proceeds
    assert project_is_eval(uuid.uuid4()) is False
