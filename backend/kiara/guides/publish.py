"""Publish pipeline — internal guide run → the project's stable AR Guide.

Identity model (plan §A4): project↔guide is 1:1 — every rerun upserts into
the SAME guide document so a synced headset sees one guide that moves
forward, never duplicate/phantom guides. ``guide_id`` is derived from the
project id deterministically; ``Guide.source_version_id`` points at the
version whose output was last published; ``version.params["guide_id"]``
is the backlink.

The published document is a PROJECTION of the internal GuideState — the
internal artifact (unity_guide.json with parts/placements/joints/audit)
stays under ``output/ar_guide_generation/`` as durable evidence; the
client consumes only the GuideSchema projection.

Gate: publish is only invoked for runs that produced emit artifacts. A
failed/partial run publishes NOTHING new — the last good document stays
authoritative (the ``[FEHLER]`` convention applies when a caller
explicitly chooses to publish a partial run).
"""

from __future__ import annotations

import hashlib
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

from kiara.guide.unity_schema import GUIDE_FORMAT_VERSION, build_guide_doc
from kiara.guides import mutation
from kiara.guides.media_index import media_repository
from kiara.guides.paths import guide_dir
from kiara.logging import get_logger

log = get_logger(__name__)

ERROR_TITLE_PREFIX = "[FEHLER]"


def project_is_eval(project_id: Any) -> bool:
    """True when the project belongs to the evalkit benchmark namespace
    (``eval:*``). Eval runs exercise the production spawn path on purpose,
    but they must never publish into the production AR store: a campaign
    re-runs the same project dozens of times, so the published document
    would keep flipping to unaccepted eval mutations (hiding the guide
    from headsets) and the store fills with benchmark artifacts. A missing
    project row is NOT eval (unit tests publish against bare ids)."""
    pid = str(project_id or "").strip()
    if not pid:
        return False
    try:
        from sqlmodel import select

        from kiara.db.models import Project, project_meta_is_eval
        from kiara.guides.repository import _sessionmaker

        with _sessionmaker()() as session:
            project = session.exec(select(Project).where(Project.id == project_id)).first()
        if project is None:
            return False
        return project_meta_is_eval(project.name, project.settings)
    except Exception as exc:
        log.warning("guide.publish.eval_probe_failed", project=pid, error=str(exc)[:120])
        return False


def guide_id_for_project(project_id: Any) -> str:
    """Deterministic project↔guide identity — one stable guide per project."""
    pid = str(project_id or "").strip()
    return f"guide-{pid}" if pid else f"guide-{uuid.uuid4()}"


def guide_id_for_version(v: Any) -> str:
    """Which guide entity a guide VERSION publishes under — the base
    ``guide-<project>`` for original runs, ``guide-<project>-<lang>`` for
    translated child versions (``options["guide_variant_lang"]``)."""
    base = guide_id_for_project(getattr(v, "project_id", None))
    lang = str((getattr(v, "options", None) or {}).get("guide_variant_lang") or "").strip()
    return f"{base}-{lang}" if lang else base


def ar_status_of(v: Any) -> str:
    """The publish-status a guide version maps to: a manually passed or
    succeeded run publishes plainly, needs_review stays flagged, anything
    else is unpublishable (publish_run_dir gates on it)."""
    status = str(getattr(v, "status", "") or "")
    if status == "succeeded" or getattr(v, "guide_passed_at", None) is not None:
        return "succeeded"
    return status


def _guide_tree(guide_id: str) -> Path:
    root = guide_dir(guide_id)
    for sub in (
        "cad_models",
        "images",
        "videos",
        "audio",
        "hands",
        "media",
        "output/media",
        "output/ar_guide_generation",
        "instruction",
    ):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


_STORED_MESH_NAME = re.compile(r"^(?:.+__)?(.+?)_[0-9a-fA-F]{8}_mm$")


_GENERIC_STEMS = {"model", "part", "output", "result"}


def _clean_publish_stem(raw_name: str) -> str:
    """Recover the original mesh stem from a content-store filename:
    '{asset_id}__{orig}_{hash8}_mm.glb' → 'orig'. Anything not matching
    the store decoration passes through unchanged — parts materialized
    from arbitrary paths keep their real name."""
    m = _STORED_MESH_NAME.match(Path(raw_name).stem)
    return m.group(1) if m else Path(raw_name).stem


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _materialize_cad_models(state: Any, guide_id: str) -> dict[str, str]:
    """Copy each part's Unity-loadable mesh into the guide's cad_models/.

    Returns {part_id: filename}. Missing meshes keep their deterministic
    fallback filename in the doc (``{part_id}.glb``) and are recorded as
    absent — the emit must never invent a file, and the media index marks
    the honest state."""
    out_dir = guide_dir(guide_id) / "cad_models"
    out_dir.mkdir(parents=True, exist_ok=True)
    name_by_part: dict[str, str] = {}
    used_names: dict[str, str] = {}
    for part in state.parts:
        src = getattr(part, "mesh_path", None) or getattr(part, "step_path", None) or ""
        if not src:
            name_by_part[part.id] = f"{part.id}.glb"
            continue
        src_path = Path(src)
        # publish under the ORIGINAL stem — the stored name is decorated
        # ('{asset}__{orig}_{hash}_mm.glb'); 'Casing.glb' → 'Casing(Clone)'
        # matches the suite's filename/prefabName contract, the internal
        # one only leaks storage bookkeeping into the AR document
        stem = _clean_publish_stem(src_path.name)
        if getattr(part, "source", "") == "generated" or stem.lower() in _GENERIC_STEMS:
            # codegen exports are all named 'model.*' — the generic stem
            # carries no identity (and collides across generated parts);
            # the part id is the stable semantic name the suite doc needs
            stem = str(part.id)
        filename = f"{stem}{src_path.suffix}"
        # basename collisions across different source dirs must never silently
        # overwrite — disambiguate deterministically from the part id so two
        # parts can never share one file's content
        owner = used_names.get(filename)
        if owner is not None and owner != str(src_path.resolve()):
            filename = f"{part.id}_{src_path.name}"
        used_names[filename] = str(src_path.resolve())
        dst = out_dir / filename
        try:
            if src_path.is_file():
                # content comparison, never size: parametric geometry variants can
                # share a byte length, and the store hash downstream is only as
                # honest as what lands in this tree
                if not dst.exists() or _file_sha256(dst) != _file_sha256(src_path):
                    shutil.copyfile(src_path, dst)
                name_by_part[part.id] = filename
            else:
                log.warning("guide.publish.missing_mesh", part=part.id, path=src)
                name_by_part[part.id] = filename or f"{part.id}.glb"
        except OSError as exc:
            log.warning("guide.publish.mesh_copy_failed", part=part.id, error=str(exc))
            name_by_part[part.id] = f"{part.id}.glb"
    return name_by_part


def _register_pipeline_assets(
    state: Any, guide_id: str, cad_names: dict[str, str]
) -> dict[str, tuple[str, str]]:
    """AR-sync plan A1: every materialized part mesh becomes a store asset under its
    deterministic uuid5(guide_id, part_id) identity, so the headset's existing store
    machinery (shell spawn, hash-checked incremental download, offline cache) serves
    pipeline guides with zero app changes. Parts without a materialized file and parts
    whose registration fails are simply absent from the map — the emitter then falls
    back to the modelLocation-only degradation for exactly those parts, never invents
    an assetId."""
    from kiara.guides.asset_store import publish_pipeline_asset

    assets: dict[str, tuple[str, str]] = {}
    for part in getattr(state, "parts", []) or []:
        pid = str(getattr(part, "id", "") or "")
        filename = cad_names.get(pid)
        if not pid or not filename:
            continue
        glb_path = guide_dir(guide_id) / "cad_models" / filename
        if not glb_path.is_file():
            continue
        record = publish_pipeline_asset(
            guide_id=guide_id,
            part_id=pid,
            glb_path=glb_path,
            display_name=str(getattr(part, "name", "") or pid),
        )
        if record is not None:
            assets[pid] = (str(record["assetId"]), str(record["currentHash"]))
    log.info(
        "guide.publish.pipeline_assets",
        guide_id=guide_id,
        registered=len(assets),
        parts=len(getattr(state, "parts", []) or []),
    )
    return assets


def _materialize_media(state: Any, guide_id: str) -> list[str]:
    """Copy step media images into output/media/ — the photoLocation URLs
    the emitter produced point at these names."""
    out_dir = guide_dir(guide_id) / "output" / "media"
    copied: list[str] = []
    for step in state.steps:
        src = Path(step.media_image) if step.media_image else None
        if src is None or not src.exists():
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / src.name
        try:
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                shutil.copyfile(src, dst)
            copied.append(src.name)
        except OSError as exc:
            log.warning("guide.publish.media_copy_failed", file=src.name, error=str(exc))
    return copied


def _write_internal_artifact(state: Any, guide_id: str) -> Path | None:
    """Mirror the internal unity_guide.json (parts/placements/joints/audit)
    into the guide tree — durable evidence + the file translate_unity_guide
    rewrites for language variants."""
    src = Path(state.unity_guide_path) if state.unity_guide_path else None
    if src is None or not src.is_file():
        alt = Path(state.output_dir or "") / "output" / "unity_guide.json"
        src = alt if alt.is_file() else None
    if src is None:
        return None
    dst = guide_dir(guide_id) / "output" / "ar_guide_generation" / "unity_guide.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(src, dst)
        return dst
    except OSError as exc:
        log.warning("guide.publish.artifact_copy_failed", error=str(exc))
        return None


def _update_media_index(guide_id: str, cad_names: dict[str, str], media: list[str]) -> None:
    """Register the published files so media list/delete routes and the
    attempt-commit's reference checks see them."""
    for part_id, filename in cad_names.items():
        media_repository.upsert_project_media_by_object(
            guide_id,
            f"cad_{part_id}",
            "cad_models",
            {
                "uniqueFileName": filename,
                "fileName": filename,
                "url": f"/api/sync/ar_assets/{guide_id}/cad_models/{filename}",
            },
        )
    for name in media:
        media_repository.upsert_project_media_by_object(
            guide_id,
            f"photo_{name}",
            "output",
            {
                "uniqueFileName": name,
                "fileName": name,
                "url": f"/api/sync/ar_assets/{guide_id}/output/media/{name}",
            },
        )


def publish_guide(
    state: Any,
    *,
    project_id: Any,
    version_id: Any,
    title: str = "",
    failed: bool = False,
    guide_id: str | None = None,
) -> dict[str, Any]:
    """Materialize + emit + commit the project's guide document.

    SYNC (blocking FS + DB) — callers run it via run_in_threadpool /
    asyncio.to_thread. Returns the stored document."""
    guide_id = guide_id or guide_id_for_project(project_id)
    _guide_tree(guide_id)

    cad_names = _materialize_cad_models(state, guide_id)
    pipeline_assets = _register_pipeline_assets(state, guide_id, cad_names)
    media = _materialize_media(state, guide_id)
    _write_internal_artifact(state, guide_id)
    _update_media_index(guide_id, cad_names, media)

    doc_title = title or _title_for(state)
    if failed and not doc_title.startswith(ERROR_TITLE_PREFIX):
        doc_title = f"{ERROR_TITLE_PREFIX} {doc_title}"

    doc = build_guide_doc(
        state,
        guide_id,
        title=doc_title,
        source_file_id=str(version_id or ""),
        filename_overrides=cad_names,
        pipeline_assets=pipeline_assets,
    )
    doc["formatVersion"] = GUIDE_FORMAT_VERSION

    stored = mutation.replace_guide_document(
        doc,
        project_id=project_id,
        source_version_id=version_id,
    )
    log.info(
        "guide.publish.committed",
        guide_id=guide_id,
        version=stored.get("version"),
        steps=len(stored.get("steps") or []),
        failed=failed,
    )
    return stored


def _title_for(state: Any) -> str:
    # an explicit display title (translated child versions set theirs in
    # the rewrite pass) wins over the pdf-stem default
    if str(getattr(state, "title", "") or "").strip():
        return str(state.title).strip()
    doc_name = ""
    if state.document is not None and state.document.pdf_path:
        doc_name = state.document.pdf_path.rsplit("/", 1)[-1]
    return doc_name.replace(".pdf", "") or "AR Assembly Guide"


def publish_run_dir(
    state_dir: Any,
    *,
    project_id: Any,
    version_id: Any,
    status: str,
    guide_id: str | None = None,
) -> dict[str, Any] | None:
    """Worker-side entry: load the saved GuideState from the run's state dir
    and publish it. SYNC — invoke via asyncio.to_thread/run_in_threadpool.

    ``status`` drives the honesty gate: ``succeeded`` publishes plainly,
    ``needs_review`` publishes flagged [FEHLER] (artifacts were emitted but
    the audit left blockers open — the client must see that), anything else
    returns None so the last good document stays authoritative."""
    if status not in ("succeeded", "needs_review"):
        return None
    if project_is_eval(project_id):
        log.info("guide.publish.skipped_eval_project", project=str(project_id))
        return None
    try:
        from kiara.guide.state import GuideState

        state = GuideState.load(Path(str(state_dir)))
    except Exception as exc:
        log.warning("guide.publish.state_load_failed", error=str(exc), dir=str(state_dir))
        return None
    if state is None:
        return None
    return publish_guide(
        state,
        project_id=project_id,
        version_id=version_id,
        failed=(status == "needs_review"),
        guide_id=guide_id,
    )


def republish_version(v: Any) -> dict[str, Any] | None:
    """Re-emit + republish version ``v``'s guide — ONLY when ``v`` is the
    version its guide entity was last published from. Editing another run
    of the same project must not overwrite the (possibly accepted)
    document headsets see. SYNC — invoke via to_thread/run_in_threadpool.
    """
    from kiara import storage
    from kiara.guides.repository import guide_repository

    src = guide_repository.find_by_source_version_id(v.id)
    if src is None:
        return None
    return publish_run_dir(
        storage.version_dir(v.project_id, v.id) / "guide",
        project_id=v.project_id,
        version_id=v.id,
        status=ar_status_of(v),
        guide_id=str(src.get("guideId") or "") or None,
    )
