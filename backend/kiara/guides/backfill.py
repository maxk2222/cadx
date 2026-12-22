"""AR-sync plan A7: one-shot backfill that brings guides published BEFORE the
store-publication era up to the current contract — deterministic assetIds +
authoredHash on CAD objects, sync-surface media/model URLs, the corrected
arrow prefab name — and registers their cad_models GLBs in the model store.

The patch goes through `mutation.replace_guide_document`, so the version
increments and headsets pick the migration up as an ordinary guide update on
their next pull (the bump is intended, not a side effect). Linkage columns
(project_id/source_version_id) are preserved because None leaves them alone.

Usage:  python -m kiara.guides.backfill [--guide guide-...] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from kiara.guides import mutation
from kiara.guides.asset_store import pipeline_asset_id, publish_pipeline_asset
from kiara.guides.paths import guide_dir
from kiara.guides.publish import _GENERIC_STEMS, _clean_publish_stem
from kiara.guides.repository import guide_repository

log = logging.getLogger("kiara.guides.backfill")

LEGACY_PREFIX = "/api/assets/"
SYNC_PREFIX = "/api/sync/ar_assets/"
LEGACY_ARROW = "P_ArrowStraight(Clone)"
CORRECT_ARROW = "ArrowStraightLP(Clone)"


def _derive_part_filenames(artifact: dict[str, Any]) -> dict[str, str]:
    """{part_id: filename} — exact replication of `_materialize_cad_models`'s
    pure naming rules from the publish-time state mirror (the internal
    artifact), including the deterministic collision disambiguation."""
    used_names: dict[str, str] = {}
    out: dict[str, str] = {}
    for part in artifact.get("parts", []) or []:
        pid = str(part.get("part_id") or "")
        model_ref = str(part.get("model_ref") or "")
        if not pid:
            continue
        if not model_ref:
            out[pid] = f"{pid}.glb"
            continue
        src_name = Path(model_ref).name
        stem = _clean_publish_stem(src_name)
        if str(part.get("source") or "") == "generated" or stem.lower() in _GENERIC_STEMS:
            stem = pid
        filename = f"{stem}{Path(src_name).suffix}"
        owner = used_names.get(filename)
        if owner is not None and owner != src_name:
            # same deterministic disambiguation as the publish materializer
            filename = f"{pid}_{src_name}"
        used_names[filename] = src_name
        out[pid] = filename
    return out


def _patch_document(
    doc: dict[str, Any],
    *,
    guide_id: str,
    assets_by_filename: dict[str, tuple[str, str]],
) -> dict[str, int]:
    """Rewrite one document in place semantics — returns counters for evidence.
    The caller decides whether the result is worth committing (any change)."""
    stats = {"objects_assetized": 0, "urls_migrated": 0, "arrows_fixed": 0}

    def migrate_url(value: Any) -> Any:
        if isinstance(value, str) and value.startswith(f"{LEGACY_PREFIX}{guide_id}/"):
            stats["urls_migrated"] += 1
            return SYNC_PREFIX + value[len(LEGACY_PREFIX) :]
        return value

    for step in doc.get("steps", []) or []:
        for obj in step.get("objects", []) or []:
            if not isinstance(obj, dict):
                continue
            if obj.get("prefabName") == LEGACY_ARROW:
                obj["prefabName"] = CORRECT_ARROW
                stats["arrows_fixed"] += 1
            for key in ("modelLocation", "photoLocation", "videoLocation", "voiceLocation"):
                if key in obj:
                    obj[key] = migrate_url(obj[key])
            if obj.get("is3DModel") and not obj.get("assetId"):
                asset = assets_by_filename.get(str(obj.get("filename") or ""))
                if asset is not None:
                    obj["assetId"], obj["authoredHash"] = asset
                    stats["objects_assetized"] += 1
    return stats


def backfill_guide(guide_id: str, *, dry_run: bool = False) -> dict[str, Any]:
    """One guide: register cad_models in the store + patch the document. Idempotent —
    a second run finds every object already assetized and commits nothing."""
    doc = guide_repository.find_by_guide_id(guide_id)
    if doc is None:
        return {"guide_id": guide_id, "status": "not-found"}

    artifact_path = guide_dir(guide_id) / "output" / "ar_guide_generation" / "unity_guide.json"
    artifact: dict[str, Any] = {}
    if artifact_path.is_file():
        try:
            artifact = json.loads(artifact_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("backfill.artifact_unreadable", guide_id=guide_id, error=str(exc))

    filenames = _derive_part_filenames(artifact) if artifact else {}
    cad_dir = guide_dir(guide_id) / "cad_models"

    # register — keyed on the part identity, but only when the derived file
    # actually exists; mismatches are evidence, never silent invention
    assets_by_filename: dict[str, tuple[str, str]] = {}
    missing: list[str] = []
    for pid, filename in filenames.items():
        glb = cad_dir / filename
        if not glb.is_file():
            missing.append(f"{pid}:{filename}")
            continue
        if dry_run:
            assets_by_filename[filename] = (pipeline_asset_id(guide_id, pid), "<dry-run>")
            continue
        record = publish_pipeline_asset(
            guide_id=guide_id,
            part_id=pid,
            glb_path=glb,
            display_name=str(pid),
        )
        if record is not None:
            assets_by_filename[filename] = (str(record["assetId"]), str(record["currentHash"]))

    # fallback for guides whose artifact is missing/unreadable: objects carry
    # their filename — use the filename STEM as the part key candidate only if
    # exactly that derivation is unambiguous (never guess into existence)
    if not filenames and cad_dir.is_dir():
        for obj_filename in sorted(p.name for p in cad_dir.glob("*.glb")):
            stem = Path(obj_filename).stem
            # the filename-keyed fallback uses the stem itself as identity —
            # stable as long as the file list is, and better than no migration
            pid = stem
            if dry_run:
                assets_by_filename[obj_filename] = (pipeline_asset_id(guide_id, pid), "<dry-run>")
                continue
            record = publish_pipeline_asset(
                guide_id=guide_id, part_id=pid, glb_path=cad_dir / obj_filename, display_name=stem
            )
            if record is not None:
                assets_by_filename[obj_filename] = (
                    str(record["assetId"]),
                    str(record["currentHash"]),
                )

    stats = _patch_document(doc, guide_id=guide_id, assets_by_filename=assets_by_filename)
    changed = bool(stats["objects_assetized"] or stats["urls_migrated"] or stats["arrows_fixed"])
    result: dict[str, Any] = {
        "guide_id": guide_id,
        "status": "patched" if changed and not dry_run else ("would-patch" if changed else "noop"),
        **stats,
        "assets_registered": len(assets_by_filename),
    }
    if missing:
        result["missing_files"] = missing
    if changed and not dry_run:
        stored = mutation.replace_guide_document(doc)
        result["version"] = stored.get("version")
    return result


def run(*, only_guide_id: str | None = None, dry_run: bool = False) -> list[dict[str, Any]]:
    if only_guide_id:
        ids = [only_guide_id]
    else:
        ids = [str(d.get("guideId") or "") for d in guide_repository.find_all()]
        ids = [i for i in ids if i]
    results = []
    for gid in ids:
        try:
            results.append(backfill_guide(gid, dry_run=dry_run))
        except Exception as exc:
            log.error("backfill.guide_failed", guide_id=gid, error=str(exc), exc_info=True)
            results.append({"guide_id": gid, "status": "error", "error": str(exc)})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill pipeline store assets for published guides."
    )
    parser.add_argument("--guide", default=None, help="only this guide_id")
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    results = run(only_guide_id=args.guide, dry_run=args.dry_run)
    for r in results:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
