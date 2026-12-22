"""AR-sync plan Phase 1.6: pipeline part meshes in the model store, end to end.

Covers the contract the headset depends on:
- publish registers every materialized part GLB as a store asset with origin="pipeline"
  and the deterministic uuid5(guide_id, part_id) identity, and the emitted objects
  carry assetId + authoredHash;
- re-publish is stable (same ids, same hash, record untouched) while changed geometry
  keeps the id and moves the hash — that is what makes headset downloads incremental;
- instances of one part share one asset (dedupe);
- the hydration roundtrip (headset pushes modelLocation="" + assetId) reconstructs the
  store location — the model reference can no longer die on the first headset edit;
- legacy documents (no assetId, legacy URLs, the suite arrow prefab) still sync —
  the negative control — and the backfill migrates them exactly once (idempotent);
- pipeline assets never clobber foreign (user) store records;
- the new sync-surface ar_assets route serves the published files.
"""

from __future__ import annotations

import json
import struct
import uuid
from pathlib import Path

import pytest


@pytest.fixture(scope="module", autouse=True)
def _db():
    import asyncio

    from kiara.db.session import create_all

    asyncio.run(create_all())
    yield


def _write_triangle_glb(path: Path, *, size: float = 1.0) -> None:
    """Minimal valid one-triangle GLB (canonicalize refuses meshless containers)."""
    verts = struct.pack("<9f", 0, 0, 0, size, 0, 0, 0, size, 0)
    doc = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "scene": 0,
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0, 0, 0],
                "max": [size, size, 0],
            }
        ],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(verts)}],
        "buffers": [{"byteLength": len(verts)}],
    }
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    chunks = struct.pack("<II", len(js), 0x4E4F534A) + js
    bn = verts + b"\x00" * ((4 - len(verts) % 4) % 4)
    chunks += struct.pack("<II", len(bn), 0x004E4942) + bn
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + len(chunks)) + chunks)


def _fake_state(tmp_path: Path, *, two_instances: bool = False):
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
        GuideStep(number=2, display_text="Setze Bogen B", required_parts=["Bogen B"]),
    ]
    for pid in ("pipe_a", "elbow_b"):
        _write_triangle_glb(tmp_path / f"{pid}.glb")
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
    instances = [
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
    ]
    if two_instances:
        instances.append(
            AssemblyInstance(
                part_id="pipe_a",
                instance_id="pipe_a#2",
                transform=[[1, 0, 0, 9], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                placed_in_step=1,
            )
        )
    step_instances = {"1": ["pipe_a#1"], "2": ["elbow_b#1"]}
    if two_instances:
        step_instances["1"].append("pipe_a#2")
    state.assembly = AssemblyState(instances=instances, step_instances=step_instances)
    return state


def _cad_objects(doc: dict) -> list[dict]:
    return [
        o
        for s in doc.get("steps", [])
        for o in s.get("objects", [])
        if o.get("is3DModel") and not o.get("isHeroPreview")
    ]


def test_publish_registers_pipeline_assets(tmp_path):
    from kiara.guides.asset_store import get_store_asset, pipeline_asset_id
    from kiara.guides.publish import guide_id_for_project, publish_guide

    state = _fake_state(tmp_path)
    pid, vid = uuid.uuid4(), uuid.uuid4()
    stored = publish_guide(state, project_id=pid, version_id=vid, title="Pub")
    guide_id = guide_id_for_project(pid)

    for part_id in ("pipe_a", "elbow_b"):
        asset_id = pipeline_asset_id(guide_id, part_id)
        record = get_store_asset(asset_id)
        assert record["origin"] == "pipeline"
        assert record["category"] == "parts"
        assert len(record["currentHash"]) == 64

    objs = _cad_objects(stored)
    assert objs, "expected cad objects in the published document"
    for obj in objs:
        assert obj["assetId"], f"object {obj['objectId']} carries no assetId"
        assert len(obj["authoredHash"]) == 64
        assert obj["modelLocation"].startswith("/api/sync/ar_assets/")
        assert "/api/assets/" not in obj["modelLocation"]


def test_republish_stable_ids_and_hash(tmp_path):
    from kiara.guides.asset_store import pipeline_asset_id
    from kiara.guides.publish import guide_id_for_project, publish_guide

    state = _fake_state(tmp_path)
    pid, vid = uuid.uuid4(), uuid.uuid4()
    first = publish_guide(state, project_id=pid, version_id=vid, title="Pub")
    guide_id = guide_id_for_project(pid)
    ids_before = {o["objectId"]: (o["assetId"], o["authoredHash"]) for o in _cad_objects(first)}

    second = publish_guide(state, project_id=pid, version_id=vid, title="Pub")
    ids_after = {o["objectId"]: (o["assetId"], o["authoredHash"]) for o in _cad_objects(second)}
    assert ids_before == ids_after
    assert pipeline_asset_id(guide_id, "pipe_a") in {a for a, _ in ids_before.values()}


def test_changed_geometry_moves_hash_keeps_id(tmp_path):
    from kiara.guides.publish import publish_guide

    state = _fake_state(tmp_path)
    pid, vid = uuid.uuid4(), uuid.uuid4()
    first = publish_guide(state, project_id=pid, version_id=vid, title="Pub")
    before = {o["instanceId"]: (o["assetId"], o["authoredHash"]) for o in _cad_objects(first)}

    _write_triangle_glb(tmp_path / "pipe_a.glb", size=2.0)
    second = publish_guide(state, project_id=pid, version_id=vid, title="Pub")
    after = {o["instanceId"]: (o["assetId"], o["authoredHash"]) for o in _cad_objects(second)}

    assert after["pipe_a#1"][0] == before["pipe_a#1"][0], "assetId must survive a geometry change"
    assert after["pipe_a#1"][1] != before["pipe_a#1"][1], "hash must move with the geometry"
    assert after["elbow_b#1"] == before["elbow_b#1"], "untouched parts stay untouched"


def test_instances_share_one_asset(tmp_path):
    from kiara.guides.publish import publish_guide

    state = _fake_state(tmp_path, two_instances=True)
    stored = publish_guide(state, project_id=uuid.uuid4(), version_id=uuid.uuid4(), title="Pub")
    pipe_objs = [o for o in _cad_objects(stored) if o["instanceId"].startswith("pipe_a#")]
    # cumulative emission re-lists every visible instance in every later step — the
    # dedupe contract is that ALL of them, across steps and instances of one part,
    # share the part's single asset
    assert {o["instanceId"] for o in pipe_objs} == {"pipe_a#1", "pipe_a#2"}
    asset_ids = {o["assetId"] for o in pipe_objs}
    assert len(asset_ids) == 1 and "" not in asset_ids


def test_hydration_roundtrip_reconstructs_location(tmp_path):
    """The first headset edit must no longer kill the model reference: the push
    blanks modelLocation, hydration rebuilds it from the assetId."""
    from kiara.guides.asset_resolution import hydrate_missing_model_paths
    from kiara.guides.publish import publish_guide

    state = _fake_state(tmp_path)
    stored = publish_guide(state, project_id=uuid.uuid4(), version_id=uuid.uuid4(), title="Pub")
    doc = json.loads(json.dumps(stored))
    obj = _cad_objects(doc)[0]
    obj["modelLocation"] = ""  # what the headset deliberately sends

    hydrate_missing_model_paths(doc)
    rehydrated = _cad_objects(doc)[0]
    assert rehydrated["modelLocation"], "hydration reconstructed nothing"
    assert (
        "store" in rehydrated["modelLocation"]
        or rehydrated["assetId"] in rehydrated["modelLocation"]
    )


def test_pipeline_asset_never_clobbers_user_record(tmp_path):
    from kiara.guides.asset_store import pipeline_asset_id, publish_pipeline_asset
    from kiara.guides.paths import ASSET_STORE_DIR
    from kiara.guides.persistence import atomic_write_json

    guide_id = f"guide-{uuid.uuid4()}"
    asset_id = pipeline_asset_id(guide_id, "pipe_a")
    folder = ASSET_STORE_DIR / asset_id
    folder.mkdir(parents=True)
    atomic_write_json(
        folder / "asset.json",
        {
            "assetId": asset_id,
            "displayName": "user owned",
            "category": "tools",
            "currentHash": "0" * 64,
            "origin": "user",
            "createdAt": "x",
            "updatedAt": "x",
        },
    )
    glb = tmp_path / "pipe_a.glb"
    _write_triangle_glb(glb)
    result = publish_pipeline_asset(
        guide_id=guide_id, part_id="pipe_a", glb_path=glb, display_name="x"
    )
    assert result is None, "a foreign record must never be overwritten"
    assert json.loads((folder / "asset.json").read_text())["displayName"] == "user owned"


def test_backfill_migrates_legacy_guide(tmp_path):
    """Legacy published world: old URLs, the suite arrow prefab, no assetIds —
    the backfill registers + patches exactly once, then goes quiet."""
    from kiara.guide.unity_schema import build_guide_doc
    from kiara.guides import mutation
    from kiara.guides.asset_store import pipeline_asset_id
    from kiara.guides.backfill import backfill_guide
    from kiara.guides.paths import guide_dir
    from kiara.guides.publish import guide_id_for_project

    state = _fake_state(tmp_path)
    pid = uuid.uuid4()
    guide_id = guide_id_for_project(pid)

    # legacy publish world: doc WITHOUT assets, with legacy urls + arrow prefab
    doc = build_guide_doc(state, guide_id, title="Legacy")
    for step in doc["steps"]:
        for obj in step.get("objects", []):
            if obj.get("is3DModel"):
                obj["modelLocation"] = obj["modelLocation"].replace(
                    "/api/sync/ar_assets/", "/api/assets/"
                )
            if "Arrow" in str(obj.get("prefabName", "")):
                obj["prefabName"] = "P_ArrowStraight(Clone)"
    mutation.replace_guide_document(doc, project_id=pid, source_version_id=uuid.uuid4())

    # legacy materialization: the cad_models folder + the artifact mirror
    cad_dir = guide_dir(guide_id) / "cad_models"
    cad_dir.mkdir(parents=True, exist_ok=True)
    for part in state.parts:
        (cad_dir / f"{Path(part.mesh_path).stem}.glb").write_bytes(
            (tmp_path / f"{part.id}.glb").read_bytes()
        )
    artifact_dir = guide_dir(guide_id) / "output" / "ar_guide_generation"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "parts": [
            {"part_id": p.id, "model_ref": Path(p.mesh_path).name, "name": p.name, "source": "x"}
            for p in state.parts
        ]
    }
    (artifact_dir / "unity_guide.json").write_text(json.dumps(artifact))

    result = backfill_guide(guide_id)
    assert result["status"] == "patched", result
    assert result["objects_assetized"] >= 2
    assert result["urls_migrated"] >= 1
    assert result["assets_registered"] == 2

    from kiara.guides.repository import guide_repository

    migrated = guide_repository.find_by_guide_id(guide_id)
    objs = _cad_objects(migrated)
    assert all(o["assetId"] for o in objs)
    assert objs[0]["assetId"] == pipeline_asset_id(guide_id, objs[0]["instanceId"].split("#")[0])
    assert all(o["modelLocation"].startswith("/api/sync/ar_assets/") for o in objs)
    assert result.get("version") is not None

    second = backfill_guide(guide_id)
    assert second["status"] == "noop", f"backfill must be idempotent, got {second}"


def test_backfill_noop_for_unknown_guide():
    from kiara.guides.backfill import backfill_guide

    assert backfill_guide(f"guide-{uuid.uuid4()}")["status"] == "not-found"


def test_ar_assets_route_serves_published_files(tmp_path):
    """The new sync-surface route must serve what the emission references —
    both prefix shapes, and the legacy mount keeps working for old documents."""
    from fastapi.testclient import TestClient

    from kiara.guides.paths import guide_dir
    from kiara.main import app

    guide_id = f"guide-{uuid.uuid4()}"
    target = guide_dir(guide_id) / "output" / "media"
    target.mkdir(parents=True, exist_ok=True)
    (target / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")

    # no `with` — entering the lifespan twice per process breaks the app's MCP
    # session manager (StreamableHTTPSessionManager.run() runs once), and this
    # file-serving route has no lifespan dependency anyway
    client = TestClient(app)
    for prefix in ("/api/sync/ar_assets", "/sync/ar_assets", "/api/assets"):
        r = client.get(f"{prefix}/{guide_id}/output/media/photo.png")
        assert r.status_code == 200, f"{prefix}: {r.status_code}"
    # traversal stays impossible on the new surface
    r = client.get(f"/api/sync/ar_assets/{guide_id}/../../etc/passwd")
    assert r.status_code in (403, 404, 422)


def test_legacy_document_without_assetid_still_syncs(tmp_path):
    """Negative control: a document emitted before the store era (no assetId,
    legacy /api/assets locations) must pass CAS validation untouched — older
    headsets and un-migrated content are not broken by the new world."""
    from kiara.guide.unity_schema import build_guide_doc
    from kiara.guides import mutation
    from kiara.guides.schemas import GuideSchema

    state = _fake_state(tmp_path)
    doc = build_guide_doc(state, f"guide-{uuid.uuid4()}", title="Legacy")
    for step in doc["steps"]:
        for obj in step.get("objects", []):
            if obj.get("is3DModel"):
                obj["assetId"] = ""
                obj["authoredHash"] = ""
                obj["modelLocation"] = obj["modelLocation"].replace(
                    "/api/sync/ar_assets/", "/api/assets/"
                )
    # schema validation accepts it (extra fields tolerated, empty ids legal)
    validated = GuideSchema.model_validate(doc)
    assert validated.guideId == doc["guideId"]
    # and the mutation layer stores it without invention
    stored = mutation.replace_guide_document(doc)
    assert stored["guideId"] == doc["guideId"]
    cad = [o for o in stored["steps"][0]["objects"] if o.get("is3DModel")]
    # hydration must not invent assetIds for unknown meshes — but it MAY rewrite
    # locations for known ones; here nothing is in the store under these names
    assert all(not o.get("assetId") for o in cad)


# ── Phase 5: the orphan reaper ────────────────────────────────────────────────────────────────


def test_reaper_leaves_referenced_assets_alone(tmp_path):
    """A published guide pins its assets: nothing it references may appear in the report."""
    from kiara.guides.asset_store import pipeline_asset_id, reap_pipeline_orphans
    from kiara.guides.publish import guide_id_for_project, publish_guide

    state = _fake_state(tmp_path)
    pid, vid = uuid.uuid4(), uuid.uuid4()
    publish_guide(state, project_id=pid, version_id=vid, title="ReapPin")
    guide_id = guide_id_for_project(pid)
    pinned = {pipeline_asset_id(guide_id, part) for part in ("pipe_a", "elbow_b")}

    report = reap_pipeline_orphans(dry_run=True)
    reported = {o["asset_id"] for o in report["orphans"]}
    assert not (pinned & reported), "referenced assets must never read as orphans"


def test_reaper_reports_and_removes_true_orphans(tmp_path):
    """An asset whose guide never existed is the canonical orphan: dry-run names it,
    execute removes it, and a second dry-run is clean of it."""
    from kiara.guides.asset_store import (
        get_store_asset,
        pipeline_asset_id,
        publish_pipeline_asset,
        reap_pipeline_orphans,
    )

    glb = tmp_path / "orphan_part.glb"
    _write_triangle_glb(glb)
    ghost_guide = f"guide-{uuid.uuid4()}"
    record = publish_pipeline_asset(
        guide_id=ghost_guide, part_id="ghost", glb_path=glb, display_name="Ghost"
    )
    assert record is not None
    asset_id = pipeline_asset_id(ghost_guide, "ghost")

    dry = reap_pipeline_orphans(dry_run=True)
    assert asset_id in {o["asset_id"] for o in dry["orphans"]}
    assert "removed" not in dry, "dry-run must not remove"
    # the record is still there after the dry run
    assert get_store_asset(asset_id)["assetId"] == asset_id

    executed = reap_pipeline_orphans(dry_run=False)
    assert asset_id in executed["removed"]

    import pytest as _pytest

    from kiara.guides.asset_store import AssetNotFoundError

    with _pytest.raises(AssetNotFoundError):
        get_store_asset(asset_id)

    after = reap_pipeline_orphans(dry_run=True)
    assert asset_id not in {o["asset_id"] for o in after["orphans"]}


def test_reaper_never_touches_user_origin(tmp_path):
    """Negative control: the same unreferenced shape with origin=user is untouchable —
    the filter is the only thing standing between the sweep and the curated store."""
    import json as _json

    from kiara.guides.asset_store import (
        _asset_path,  # test-only: flip the record in place
        pipeline_asset_id,
        publish_pipeline_asset,
        reap_pipeline_orphans,
    )

    glb = tmp_path / "userish.glb"
    _write_triangle_glb(glb)
    ghost_guide = f"guide-{uuid.uuid4()}"
    record = publish_pipeline_asset(
        guide_id=ghost_guide, part_id="userpart", glb_path=glb, display_name="Userish"
    )
    assert record is not None
    asset_id = pipeline_asset_id(ghost_guide, "userpart")

    record_file = _asset_path(asset_id, "asset.json")
    data = _json.loads(record_file.read_text())
    data["origin"] = "user"
    record_file.write_text(_json.dumps(data))

    report = reap_pipeline_orphans(dry_run=True)
    assert asset_id not in {o["asset_id"] for o in report["orphans"]}, (
        "a user-origin record must never enter the reaper's list, referenced or not"
    )
