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
