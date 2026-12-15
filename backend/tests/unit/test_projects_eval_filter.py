"""Project list hides evalkit benchmark projects unless explicitly included."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from kiara.db.session import create_all


@pytest.fixture(scope="module")
async def client():
    await create_all()
    from kiara.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def test_eval_projects_hidden_by_default(client):
    # production project — visible
    r = await client.post("/api/projects", json={"name": "Wärmepumpe SHK"})
    assert r.status_code in (200, 201)
    prod_id = r.json()["id"]

    # evalkit-style projects: settings-stamped and bare namespace prefix
    r = await client.post(
        "/api/projects",
        json={"name": "eval:kiara-guide-bare", "settings": {"eval_mode": True}},
    )
    eval_id = r.json()["id"]
    r = await client.post("/api/projects", json={"name": "eval:legacy-no-settings"})
    legacy_id = r.json()["id"]

    default_rows = (await client.get("/api/projects")).json()
    ids_default = {p["id"] for p in default_rows}
    assert prod_id in ids_default
    assert eval_id not in ids_default
    assert legacy_id not in ids_default

    # evalkit opts in explicitly — its durable projects must stay findable
    r = await client.get("/api/projects", params={"include_eval": "true"})
    ids_all = {p["id"] for p in r.json()}
    assert {prod_id, eval_id, legacy_id} <= ids_all

    # the eval project's settings round-trip so the filter is reproducible
    eval_row = next(p for p in r.json() if p["id"] == eval_id)
    assert eval_row["settings"]["eval_mode"] is True


async def test_latest_guide_version_id_points_at_newest_successful_guide(client):
    """Basic mode deep-links project cards straight into the newest finished
    guide — the field must ignore failed/unfinished guides and non-guide
    versions entirely."""
    import uuid as _uuid
    from datetime import UTC, datetime, timedelta

    from kiara.db.models import Version
    from kiara.db.session import session_scope

    r = await client.post("/api/projects", json={"name": "Deep-Link-Projekt"})
    pid = _uuid.UUID(r.json()["id"])

    base = datetime.now(UTC) - timedelta(hours=3)

    async def _mk(kind: str, status: str, minutes_offset: int) -> _uuid.UUID:
        vid = _uuid.uuid4()
        async with session_scope() as s:
            s.add(
                Version(
                    id=vid,
                    project_id=pid,
                    part_id=_uuid.uuid4(),
                    number=1,
                    kind=kind,
                    status=status,
                    created_at=base + timedelta(minutes=minutes_offset),
                )
            )
            await s.commit()
        return vid

    older_guide = await _mk("guide", "succeeded", 0)
    await _mk("guide", "failed", 10)  # newer but failed — must NOT win
    newest_guide = await _mk("guide", "succeeded", 20)
    await _mk("generate", "succeeded", 30)  # newest successful overall — not a guide
    assert newest_guide != older_guide

    rows = (await client.get("/api/projects")).json()
    row = next(p for p in rows if p["id"] == str(pid))
    assert row["latest_guide_version_id"] == str(newest_guide)

    # a project without any finished guide exposes null — no deep link
    r2 = await client.post("/api/projects", json={"name": "Guide-los"})
    pid2 = r2.json()["id"]
    rows = (await client.get("/api/projects")).json()
    row2 = next(p for p in rows if p["id"] == pid2)
    assert row2["latest_guide_version_id"] is None
