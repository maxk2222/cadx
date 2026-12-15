"""Project CRUD."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import delete as sa_delete
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col, func, select

from kiara import storage
from kiara.api.deps import get_session
from kiara.api.schemas import ProjectCreate, ProjectOut, ProjectUpdate
from kiara.db.models import (
    AgentTrace,
    Artifact,
    Asset,
    Chat,
    ChatMessage,
    Guide,
    Job,
    Part,
    Project,
    Version,
    VersionKind,
    VersionStatus,
    project_meta_is_eval,
)

router = APIRouter(prefix="/projects", tags=["projects"])


async def _latest_meta(
    project_id: uuid.UUID, db: AsyncSession
) -> tuple[uuid.UUID | None, VersionStatus | None, str | None, uuid.UUID | None]:
    """(id, status, image url, latest successful guide id) for project cards.

    id/status describe the highest-numbered version (drives the live overlay
    via running_version_id); the image comes from the *best* version — the
    highest-scoring succeeded/needs_review version, newest as tiebreak, else
    the latest version — preferring its thumbnail, then a render, then the
    scan-based preview route which also finds unregistered render files.
    The guide id is the newest finished guide version — the basic mode's
    deep-link target when a project is opened."""
    rows = list(
        (await db.execute(select(Version).where(Version.project_id == project_id))).scalars().all()
    )
    if not rows:
        return None, None, None, None
    latest = max(rows, key=lambda v: v.created_at)
    done = [v for v in rows if v.status in (VersionStatus.succeeded, VersionStatus.needs_review)]
    guides_done = [v for v in done if v.kind == VersionKind.guide]
    latest_guide_id = max(guides_done, key=lambda v: v.created_at).id if guides_done else None
    best = (
        max(done, key=lambda v: (v.score if v.score is not None else -1, v.created_at))
        if done
        else latest
    )
    arts = await db.execute(
        select(Artifact).where(
            Artifact.version_id == best.id,
            col(Artifact.kind).in_(["thumbnail", "render", "contact_sheet"]),
        )
    )
    rank = {"thumbnail": 0, "render": 1, "contact_sheet": 2}
    picks = sorted(
        arts.scalars().all(),
        key=lambda a: (rank.get(str(a.kind), 3), 0 if a.view == "iso" else 1),
    )
    if picks:
        return latest.id, latest.status, f"/api/artifacts/{picks[0].id}/file", latest_guide_id
    # no registered image artifacts — the preview endpoint still resolves
    # render files on disk (unregistered iteration dirs etc.)
    return latest.id, latest.status, f"/api/versions/{best.id}/preview", latest_guide_id


def _out(
    p: Project,
    count: int = 0,
    parts_count: int = 0,
    latest_version_id: uuid.UUID | None = None,
    latest_status: VersionStatus | None = None,
    latest_thumbnail_url: str | None = None,
    latest_guide_version_id: uuid.UUID | None = None,
) -> ProjectOut:
    return ProjectOut(
        id=p.id,
        name=p.name,
        description=p.description,
        settings=p.settings,
        created_at=p.created_at,
        updated_at=p.updated_at,
        version_count=count,
        parts_count=parts_count,
        latest_version_status=latest_status,
        latest_thumbnail_url=latest_thumbnail_url,
        latest_version_id=latest_version_id,
        latest_guide_version_id=latest_guide_version_id,
        running_version_id=(
            latest_version_id
            if latest_status
            in (VersionStatus.queued, VersionStatus.running, VersionStatus.waiting_for_input)
            else None
        ),
    )


@router.post("", response_model=ProjectOut)
async def create_project(body: ProjectCreate, db: AsyncSession = Depends(get_session)):
    p = Project(
        name=body.name,
        description=body.description,
        settings=body.settings.model_dump() if body.settings else {},
    )
    db.add(p)
    await db.commit()
    await db.refresh(p)
    return _out(p)


@router.get("", response_model=list[ProjectOut])
async def list_projects(
    include_eval: bool = Query(default=False),
    db: AsyncSession = Depends(get_session),
):
    """Project list — evalkit benchmark projects (eval_mode / ``eval:``) are
    hidden by default so eval campaigns don't clutter the production UI;
    evalkit itself passes include_eval=true to find its durable projects."""
    rows = await db.execute(select(Project).order_by(col(Project.updated_at).desc()))
    projects = list(rows.scalars().all())
    if not include_eval:
        projects = [p for p in projects if not project_meta_is_eval(p.name, p.settings)]
    out: list[ProjectOut] = []
    for p in projects:
        c = await db.execute(
            select(func.count()).select_from(Version).where(Version.project_id == p.id)
        )
        pc = await db.execute(select(func.count()).select_from(Part).where(Part.project_id == p.id))
        vid, status, thumb, gid = await _latest_meta(p.id, db)
        out.append(
            _out(p, c.scalar_one(), pc.scalar_one(), vid, status, thumb, gid)
        )
    return out


@router.get("/{project_id}", response_model=ProjectOut)
async def get_project(project_id: uuid.UUID, db: AsyncSession = Depends(get_session)):
    p = await db.get(Project, project_id)
    if not p:
        raise HTTPException(404, "project not found")
    c = await db.execute(
        select(func.count()).select_from(Version).where(Version.project_id == p.id)
    )
    pc = await db.execute(select(func.count()).select_from(Part).where(Part.project_id == p.id))
    vid, status, thumb, gid = await _latest_meta(p.id, db)
    return _out(p, c.scalar_one(), pc.scalar_one(), vid, status, thumb, gid)


@router.patch("/{project_id}", response_model=ProjectOut)
async def update_project(
    project_id: uuid.UUID, body: ProjectUpdate, db: AsyncSession = Depends(get_session)
):
    p = await db.get(Project, project_id)
    if not p:
        raise HTTPException(404, "project not found")
    if body.name is not None:
        p.name = body.name
    if body.description is not None:
        p.description = body.description
    if body.settings is not None:
        p.settings = body.settings.model_dump()
    p.updated_at = datetime.now(UTC)
    await db.commit()
    await db.refresh(p)
    return _out(p)


@router.delete("/{project_id}")
async def delete_project(project_id: uuid.UUID, db: AsyncSession = Depends(get_session)):
    p = await db.get(Project, project_id)
    if not p:
        raise HTTPException(404, "project not found")
    vids = select(Version.id).where(col(Version.project_id) == project_id)
    jids = select(Job.id).where(col(Job.version_id).in_(vids))
    await db.execute(sa_delete(AgentTrace).where(col(AgentTrace.job_id).in_(jids)))
    await db.execute(sa_delete(Job).where(col(Job.version_id).in_(vids)))
    await db.execute(sa_delete(Artifact).where(col(Artifact.version_id).in_(vids)))
    await db.execute(sa_delete(Version).where(col(Version.project_id) == project_id))
    await db.execute(sa_delete(Part).where(col(Part.project_id) == project_id))
    await db.execute(sa_delete(Asset).where(col(Asset.project_id) == project_id))
    # chats bound to the project go too — the FK would otherwise fire
    cids = select(Chat.id).where(col(Chat.project_id) == project_id)
    await db.execute(sa_delete(ChatMessage).where(col(ChatMessage.chat_id).in_(cids)))
    await db.execute(sa_delete(Chat).where(col(Chat.project_id) == project_id))
    # the published AR guide is coupled 1:1 to the project — same lifecycle
    await db.execute(sa_delete(Guide).where(col(Guide.project_id) == project_id))
    await db.delete(p)
    await db.commit()
    storage.delete_project_dir(project_id)
    return {"ok": True}
