"""Authentication — server-side sessions, argon2id passwords, role gates.

Design (multi-user v1): all data is shared; roles only gate WHO may do
what. The cookie carries a random bearer token; the DB stores its sha256
so a database leak doesn't leak session tokens. Sessions are server-side
(rows) precisely so disabling a user or changing their role revokes
access immediately.

Public surface (no login): the AR sync contract (/api/sync/*, /api/app/*),
/api/health and the login endpoints themselves — the glasses are native
clients in trusted LANs and must not depend on a browser session.
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import UTC, datetime, timedelta

from fastapi import Depends, HTTPException, Request
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from kiara.api.deps import get_session
from kiara.db.models import AuthSession, User
from kiara.logging import get_logger

log = get_logger(__name__)

SESSION_COOKIE = "kiara_session"
SESSION_TTL = timedelta(days=14)

# argon2id with the OWASP-recommended memory cost profile; argon2-cffi
# defaults (time=3, memory=64MiB, parallelism=4) match it — keep explicit
# so a library default change can't silently weaken or inflate logins.
try:
    from argon2 import PasswordHasher
    from argon2.exceptions import VerificationError, VerifyMismatchError

    _ph = PasswordHasher()
except ImportError:  # pragma: no cover — dependency is declared, guard for dev venvs
    _ph = None  # type: ignore[assignment]


def hash_password(password: str) -> str:
    if _ph is None:
        raise RuntimeError("argon2-cffi not installed")
    return _ph.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    if _ph is None or not password_hash:
        return False
    try:
        return bool(_ph.verify(password_hash, password))
    except (VerifyMismatchError, VerificationError, ValueError):
        return False


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


async def create_session(db: AsyncSession, user: User) -> str:
    token = secrets.token_urlsafe(32)
    db.add(
        AuthSession(
            token_hash=_hash_token(token),
            user_id=user.id,
            expires_at=datetime.now(UTC) + SESSION_TTL,
        )
    )
    await db.commit()
    return token


async def destroy_session(db: AsyncSession, token: str) -> None:
    row = (
        await db.execute(select(AuthSession).where(AuthSession.token_hash == _hash_token(token)))
    ).scalar_one_or_none()
    if row is not None:
        await db.delete(row)
        await db.commit()


async def user_for_token(db: AsyncSession, token: str) -> User | None:
    if not token:
        return None
    row = (
        await db.execute(select(AuthSession).where(AuthSession.token_hash == _hash_token(token)))
    ).scalar_one_or_none()
    if row is None:
        return None
    now = datetime.now(UTC)
    exp = row.expires_at if row.expires_at.tzinfo else row.expires_at.replace(tzinfo=UTC)
    if exp <= now:
        await db.delete(row)
        await db.commit()
        return None
    user = await db.get(User, row.user_id)
    if user is None or user.disabled:
        return None
    return user


def _cookie_token(request: Request) -> str:
    return str(request.cookies.get(SESSION_COOKIE) or "")


async def require_user(
    request: Request, db: AsyncSession = Depends(get_session)
) -> User | None:
    """Any logged-in user — or None when enforcement is inactive.

    Enforcement activates once the user table has ANY row: an empty table
    means first-boot/dev/test, where login must not gate (the bootstrap
    admin is created at startup in real deployments, so production never
    sits in this state). Returns None in open mode — callers in v1 share
    all data and never depend on the identity."""
    user = await user_for_token(db, _cookie_token(request))
    if user is not None:
        return user
    if await count_users(db) == 0:
        return None
    raise HTTPException(401, "login required")


async def require_admin(user: User | None = Depends(require_user)) -> User | None:
    if user is None:
        return None  # open mode — see require_user
    if user.role != "admin":
        raise HTTPException(403, "admin role required")
    return user


async def count_users(db: AsyncSession) -> int:
    from sqlmodel import func

    return int((await db.execute(select(func.count()).select_from(User))).scalar_one())


async def ensure_bootstrap_admin(db: AsyncSession, password: str) -> User | None:
    """First-start admin: created only when the user table is empty AND a
    password is configured (env/.env KIARA_ADMIN_PASSWORD). Returns the
    created user so startup can log a single clear notice."""
    if await count_users(db) or not password:
        return None
    user = User(
        username="admin",
        password_hash=hash_password(password),
        role="admin",
    )
    db.add(user)
    await db.commit()
    return user


async def ensure_mcp_token(db: AsyncSession) -> str | None:
    """KIARA_MCP_TOKEN unset + login enforced = the MCP endpoint would sit
    open by default while everything else is gated. Generate a token once,
    persist it encrypted in AppSetting (admin-visible for client config),
    and return it so the caller can inject it into the cached process
    settings. Returns None when the env token is set (explicit wins) or no
    users exist yet (open mode — nothing to harmonize with)."""
    import os
    import secrets as _secrets

    from sqlmodel import select as _select

    from kiara.db.models import AppSetting
    from kiara.secrets_crypto import encrypt_secret

    if os.environ.get("KIARA_MCP_TOKEN"):
        return None  # explicit env token wins — nothing to do
    if await count_users(db) == 0:
        return None  # open mode — auth not enforced anywhere yet
    existing = await provisioned_mcp_token(db)
    if existing:
        return None  # already provisioned — lifespan injects it below
    token = _secrets.token_urlsafe(32)
    row = (
        await db.execute(_select(AppSetting).where(AppSetting.key == "mcp_token"))
    ).scalar_one_or_none()
    payload = {"token": encrypt_secret(token)}
    if row is None:
        db.add(AppSetting(key="mcp_token", value=payload))
    else:
        row.value = payload
        db.add(row)
    await db.commit()
    return token


async def provisioned_mcp_token(db: AsyncSession) -> str:
    """the stored auto-generated token, if any — read at startup so restarts
    keep the same token (clients don't reconfigure)."""
    from sqlmodel import select as _select

    from kiara.db.models import AppSetting
    from kiara.secrets_crypto import decrypt_secret

    row = (
        await db.execute(_select(AppSetting).where(AppSetting.key == "mcp_token"))
    ).scalar_one_or_none()
    if row is None or not isinstance(row.value, dict):
        return ""
    try:
        return decrypt_secret(str(row.value.get("token") or "")) or ""
    except Exception:
        return ""
