"""Shared fixtures: isolated DATA_DIR per test session."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="kiara-test-"))
os.environ["DATA_DIR"] = str(_TMP)
os.environ.setdefault("DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("LLM_API_KEY", "test")
# auth bootstrap must not fire under tests — a default-password admin
# would flip enforcement on mid-suite and 401 every unauthenticated client
os.environ.setdefault("KIARA_AUTH_BOOTSTRAP", "off")

from kiara.config import get_settings  # noqa: E402

get_settings.cache_clear()

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
async def _enforcement_surface_isolation():
    """Teardown-scoped wipe of every row that arms an enforcement surface.

    The suite shares one session-scoped sqlite file, and both enforcement
    gates key off plain row existence: any `User` row switches login
    enforcement on for every unauthenticated client (`require_user`), any
    `SyncDevice` row arms the sync token middleware. Tests that create such
    rows would otherwise leak the armed state into every later test file —
    the failure only surfaces far from the polluter. Wiping at teardown
    (not setup) keeps the guarantee even when a test fails mid-write."""
    yield
    from sqlmodel import select

    from kiara.db.models import AuthSession, SyncDevice, User
    from kiara.db.session import create_all, session_scope

    await create_all()
    async with session_scope() as db:
        for model in (AuthSession, SyncDevice, User):
            for row in (await db.execute(select(model))).scalars().all():
                await db.delete(row)
        await db.commit()
