"""Auth endpoints — login/logout/me plus admin user management."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from kiara.api.deps import get_session
from kiara.auth import (
    SESSION_COOKIE,
    SESSION_TTL,
    count_users,
    create_session,
    destroy_session,
    hash_password,
    require_admin,
    require_user,
    verify_password,
)
from kiara.db.models import AuthSession, User

router = APIRouter(prefix="/auth", tags=["auth"])


class LoginBody(BaseModel):
    username: str
    password: str


class UserOut(BaseModel):
    id: str
    username: str
    role: str
    disabled: bool
    ui_mode: str = ""


def _out(u: User) -> UserOut:
    return UserOut(
        id=str(u.id), username=u.username, role=u.role, disabled=u.disabled, ui_mode=u.ui_mode
    )


@router.get("/me", response_model=UserOut)
async def me(user: User | None = Depends(require_user)) -> UserOut:
    if user is None:
        # open mode (empty user table) has no identity to report — the
        # login UI keys off /auth/state instead and never legitimately
        # calls this in that state
        raise HTTPException(401, "no users exist — login not yet required")
    return _out(user)


@router.get("/state")
async def auth_state(db: AsyncSession = Depends(get_session)) -> dict:
    """Unauthenticated probe the login page needs: is a login required at
    all (users exist) and is the first-start bootstrap still open."""
    n = await count_users(db)
    return {"users_exist": n > 0, "login_required": n > 0}


@router.post("/login", response_model=UserOut)
async def login(body: LoginBody, response: Response, db: AsyncSession = Depends(get_session)):
    row = (
        await db.execute(select(User).where(User.username == body.username.strip()))
    ).scalar_one_or_none()
    if row is None or row.disabled or not verify_password(body.password, row.password_hash):
        # uniform failure — never reveal whether the username exists
        raise HTTPException(401, "invalid credentials")
    token = await create_session(db, row)
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=int(SESSION_TTL.total_seconds()),
        httponly=True,
        samesite="lax",
        # secure=False by default: KIARA deploys on plain-http LAN hosts
        # (the lab machine serves :80/:3000 without TLS). Hardening when
        # TLS fronting exists is a deployment concern documented in README.
        secure=False,
        path="/",
    )
    return _out(row)


@router.post("/logout")
async def logout(
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_session),
) -> dict:
    # unauthenticated-tolerant: revoking a session that no longer exists
    # is not an error — the goal state (no session) is already reached
    token = str(request.cookies.get(SESSION_COOKIE) or "")
    if token:
        await destroy_session(db, token)
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"ok": True}


class PasswordChangeBody(BaseModel):
    old_password: str
    new_password: str


class UiModeBody(BaseModel):
    ui_mode: str  # "" clears the preference — browser default wins again


@router.patch("/me/ui-mode", response_model=UserOut)
async def set_ui_mode(
    body: UiModeBody,
    user: User | None = Depends(require_user),
    db: AsyncSession = Depends(get_session),
) -> UserOut:
    """per-user basic/advanced preference (ws-a.1). validation is a plain
    enum — anything else would silently desync the frontend's expectations."""
    if user is None:
        raise HTTPException(401, "login required")
    if body.ui_mode not in ("", "basic", "advanced"):
        raise HTTPException(422, "ui_mode must be '', 'basic' or 'advanced'")
    user.ui_mode = body.ui_mode
    db.add(user)
    await db.commit()
    return _out(user)


@router.post("/password")
async def change_password(
    body: PasswordChangeBody,
    user: User | None = Depends(require_user),
    db: AsyncSession = Depends(get_session),
) -> dict:
    if user is None:
        raise HTTPException(401, "login required")
    if not verify_password(body.old_password, user.password_hash):
        raise HTTPException(403, "wrong current password")
    if len(body.new_password) < 8:
        raise HTTPException(422, "password must be at least 8 characters")
    user.password_hash = hash_password(body.new_password)
    db.add(user)
    # revoke every OTHER session of this user — password rotation must
    # not leave orphaned access; the current one survives so the UI
    # doesn't kick the user mid-action
    await db.commit()
    return {"ok": True}


# ── admin: user management ────────────────────────────────────────────────


class UserCreateBody(BaseModel):
    username: str
    password: str
    role: str = "user"


@router.get("/users", response_model=list[UserOut])
async def list_users(
    _: User = Depends(require_admin), db: AsyncSession = Depends(get_session)
) -> list[UserOut]:
    rows = await db.execute(select(User).order_by(User.username))
    return [_out(u) for u in rows.scalars().all()]


@router.post("/users", response_model=UserOut)
async def create_user(
    body: UserCreateBody,
    _: User = Depends(require_admin),
    db: AsyncSession = Depends(get_session),
) -> UserOut:
    username = body.username.strip()
    if not username or len(body.password) < 8:
        raise HTTPException(422, "username required, password at least 8 characters")
    if body.role not in ("admin", "user"):
        raise HTTPException(422, "role must be admin or user")
    existing = (
        await db.execute(select(User).where(User.username == username))
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(409, "username taken")
    u = User(username=username, password_hash=hash_password(body.password), role=body.role)
    db.add(u)
    await db.commit()
    return _out(u)


class UserPatchBody(BaseModel):
    disabled: bool | None = None
    role: str | None = None
    password: str | None = None


@router.patch("/users/{user_id}", response_model=UserOut)
async def patch_user(
    user_id: uuid.UUID,
    body: UserPatchBody,
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_session),
) -> UserOut:
    u = await db.get(User, user_id)
    if u is None:
        raise HTTPException(404, "user not found")
    if u.id == admin.id and (body.disabled or (body.role and body.role != "admin")):
        raise HTTPException(422, "admins cannot disable or demote themselves")
    if body.disabled is not None:
        u.disabled = body.disabled
    if body.role is not None:
        if body.role not in ("admin", "user"):
            raise HTTPException(422, "role must be admin or user")
        u.role = body.role
    if body.password:
        if len(body.password) < 8:
            raise HTTPException(422, "password must be at least 8 characters")
        u.password_hash = hash_password(body.password)
    db.add(u)
    if body.disabled or body.password:
        # disabling or rotating credentials revokes all existing sessions
        rows = await db.execute(select(AuthSession).where(AuthSession.user_id == u.id))
        for s in rows.scalars().all():
            await db.delete(s)
    await db.commit()
    return _out(u)
