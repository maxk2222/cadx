"""Device pairing for the AR sync surface — the business half.

A headset generates its own device id and high-entropy token locally, registers
(pending), and an admin approves in the web UI. From then on the device token is
a sync credential next to the shared KIARA_SYNC_TOKEN — per-device revocable,
which the shared token can never be.

The trust rules that make the flow sound:

- registration is an UPSERT keyed by device_id, but a token CHANGE on a known
  device always returns it to pending. The device id is not a secret (it rides
  every status poll), so silent token replacement would otherwise be the one
  hijack vector of the whole design — re-approval is the price of a token
  change, and a reinstalling user simply approves once more;
- status answers require the device's own token: a wrong or unknown pairing of
  id+token reads exactly like a nonexistent device, so nothing about other
  devices is enumerable;
- approval/rejection/revocation are admin operations over the login surface,
  never reachable from the sync surface itself.
"""

from __future__ import annotations

import hashlib
import time
import uuid as _uuid

import structlog
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import func, select

from kiara.db.models import SyncDevice, utcnow

log = structlog.get_logger()

VALID_DEVICE_STATUSES = ("pending", "approved", "rejected")

# LAN-shape abuse guard: the pending list is admin-reviewed by hand, so an
# unbounded pile of unanswered registrations is only ever noise. Generous
# enough that no real installation ever notices.
MAX_PENDING_DEVICES = 100

# last_seen write-through is throttled per device: the auth path touches every
# request, and a row write per request is amplification the audit value of the
# timestamp does not justify. Five minutes is well inside "is this thing alive".
_LAST_SEEN_MIN_INTERVAL_S = 300.0
_last_seen_writes: dict[str, float] = {}


def hash_device_token(token: str) -> str:
    """sha256 suffices: device tokens are random 256-bit hex, not human passwords."""
    return hashlib.sha256(token.encode()).hexdigest()


def _valid_device_id(device_id: str) -> bool:
    try:
        _uuid.UUID(device_id)
    except (ValueError, AttributeError):
        return False
    return True


async def register_device(
    db: AsyncSession, *, device_id: str, name: str, token: str
) -> tuple[SyncDevice | None, str]:
    """Upsert a pairing registration. Returns (device, status) — or (None, error)
    with error in {"invalid", "pending_cap"}. Never raises on bad input; the
    endpoint is unauthenticated by construction, so every byte of it is hostile."""
    device_id = (device_id or "").strip()
    name = (name or "").strip()[:120]
    token = (token or "").strip()
    if not _valid_device_id(device_id) or len(token) < 16:
        return None, "invalid"

    row = (
        await db.execute(select(SyncDevice).where(SyncDevice.device_id == device_id))
    ).scalar_one_or_none()
    token_hash = hash_device_token(token)

    if row is None:
        pending_count = int(
            (
                await db.execute(
                    select(func.count()).select_from(SyncDevice).where(
                        SyncDevice.status == "pending"
                    )
                )
            ).scalar_one()
        )
        if pending_count >= MAX_PENDING_DEVICES:
            return None, "pending_cap"
        row = SyncDevice(
            device_id=device_id, name=name, token_hash=token_hash, status="pending"
        )
        db.add(row)
    else:
        if row.token_hash != token_hash:
            # the one non-negotiable rule — see the module docstring
            row.status = "pending"
            row.decided_at = None
        else:
            # a matching re-registration IS the device presenting itself — the
            # pairing tick drives this, so it is what makes "last seen" honest
            await touch_last_seen(db, row)
        row.name = name or row.name
        row.token_hash = token_hash
    await db.commit()
    await db.refresh(row)
    return row, row.status


async def device_status(db: AsyncSession, *, device_id: str, token: str) -> str | None:
    """The device's own status — or None when the id+token pair doesn't match,
    which is indistinguishable from a nonexistent device by design."""
    row = (
        await db.execute(select(SyncDevice).where(SyncDevice.device_id == device_id))
    ).scalar_one_or_none()
    if row is None or row.token_hash != hash_device_token((token or "").strip()):
        return None
    await touch_last_seen(db, row)
    return row.status


async def device_row_count(db: AsyncSession) -> int:
    """Any status — the enforcement arming signal. See sync_auth's docstring: once
    pairing is in use the surface stays closed for unpaired devices until every
    row is deliberately deleted."""
    return int((await db.execute(select(func.count()).select_from(SyncDevice))).scalar_one())


async def approved_token_hashes(db: AsyncSession) -> set[str]:
    rows = (
        await db.execute(select(SyncDevice.token_hash).where(SyncDevice.status == "approved"))
    ).scalars()
    return set(rows.all())


async def list_devices(db: AsyncSession) -> list[SyncDevice]:
    rows = (await db.execute(select(SyncDevice).order_by(SyncDevice.created_at))).scalars()
    return list(rows.all())


async def decide_device(
    db: AsyncSession, *, device_id: str, decision: str
) -> SyncDevice | None:
    """approve/reject/re-pend a device. Revocation is approve→reject or delete."""
    if decision not in VALID_DEVICE_STATUSES:
        raise ValueError(f"unknown decision {decision!r}")
    row = (
        await db.execute(select(SyncDevice).where(SyncDevice.device_id == device_id))
    ).scalar_one_or_none()
    if row is None:
        return None
    row.status = decision
    row.decided_at = utcnow()
    await db.commit()
    await db.refresh(row)
    log.info("sync_device.decided", device_id=device_id, decision=decision)
    return row


async def delete_device(db: AsyncSession, *, device_id: str) -> bool:
    row = (
        await db.execute(select(SyncDevice).where(SyncDevice.device_id == device_id))
    ).scalar_one_or_none()
    if row is None:
        return False
    await db.delete(row)
    await db.commit()
    log.info("sync_device.deleted", device_id=device_id)
    return True


async def touch_last_seen(db: AsyncSession, row: SyncDevice) -> None:
    now = time.monotonic()
    last = _last_seen_writes.get(row.device_id, 0.0)
    if now - last < _LAST_SEEN_MIN_INTERVAL_S:
        return
    _last_seen_writes[row.device_id] = now
    row.last_seen_at = utcnow()
    await db.commit()


def device_out(row: SyncDevice) -> dict:
    """API shape — the token hash never leaves the server."""
    return {
        "deviceId": row.device_id,
        "name": row.name,
        "status": row.status,
        "createdAt": row.created_at.isoformat() if row.created_at else None,
        "decidedAt": row.decided_at.isoformat() if row.decided_at else None,
        "lastSeenAt": row.last_seen_at.isoformat() if row.last_seen_at else None,
    }
