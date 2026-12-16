"""Device pairing for kiara-edge workstations — the auto-connect trust half.

An edge generates its own edge id and high-entropy token locally, registers
(pending), and an admin approves in the web UI. From then on the edge token is
a link credential next to the shared KIARA_EDGE_TOKEN deployment token —
per-edge revocable, which the deployment token can never be.

The trust rules are exactly those of the AR headset pairing
(kiara/sync_devices.py) — same threat model, same design:

- registration is an UPSERT keyed by edge_id, but a token CHANGE on a known
  edge always returns it to pending. The edge id is not a secret (it rides
  every status poll), so silent token replacement would otherwise be the one
  hijack vector of the whole design — re-approval is the price of a token
  change, and a reinstalling operator simply approves once more;
- status answers require the edge's own token: a wrong or unknown pairing of
  id+token reads exactly like a nonexistent edge, so nothing about other
  edges is enumerable;
- approval/rejection/revocation are admin operations over the login surface,
  never reachable from the open pairing endpoints themselves;
- machine capability data carried in registrations and hellos is display
  data for the settings UI — never an authorization input.
"""

from __future__ import annotations

import hashlib
import time
import uuid as _uuid

import structlog
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import func, select

from kiara.db.models import EdgeDevice, utcnow

log = structlog.get_logger()

VALID_EDGE_STATUSES = ("pending", "approved", "rejected")

# same abuse-guard reasoning as the headset flow: the pending list is
# admin-reviewed by hand, so an unbounded pile of unanswered registrations
# is only ever noise — generous enough that no real deployment notices.
MAX_PENDING_EDGES = 100

# throttled write-through, same reasoning as sync_devices: the link/status
# path touches every poll, and a row write per poll is amplification.
_LAST_SEEN_MIN_INTERVAL_S = 300.0
_last_seen_writes: dict[str, float] = {}

# machine payload keys the UI knows how to render — anything else an edge
# announces is kept verbatim (forward-compatible caps), just bounded.
_MAX_MACHINE_PAYLOAD_BYTES = 4096


def hash_edge_token(token: str) -> str:
    """sha256 suffices: edge tokens are random 256-bit hex, not human passwords."""
    return hashlib.sha256(token.encode()).hexdigest()


def _valid_edge_id(edge_id: str) -> bool:
    try:
        _uuid.UUID(edge_id)
    except (ValueError, AttributeError):
        return False
    return True


def _bounded_machine(machine: dict | None) -> dict:
    """display-data payload, bounded so a hostile registration cannot park a
    megabyte-sized blob in the row — it is never parsed for authorization."""
    if not isinstance(machine, dict):
        return {}
    import json

    try:
        if len(json.dumps(machine, default=str)) <= _MAX_MACHINE_PAYLOAD_BYTES:
            return machine
    except (TypeError, ValueError):
        pass
    return {}


async def register_edge(
    db: AsyncSession, *, edge_id: str, name: str, token: str, machine: dict | None = None
) -> tuple[EdgeDevice | None, str]:
    """Upsert a pairing registration. Returns (edge, status) — or (None, error)
    with error in {"invalid", "pending_cap"}. Never raises on bad input; the
    endpoint is unauthenticated by construction, so every byte of it is hostile."""
    edge_id = (edge_id or "").strip()
    name = (name or "").strip()[:120]
    token = (token or "").strip()
    if not _valid_edge_id(edge_id) or len(token) < 16:
        return None, "invalid"

    row = (
        await db.execute(select(EdgeDevice).where(EdgeDevice.edge_id == edge_id))
    ).scalar_one_or_none()
    token_hash = hash_edge_token(token)

    if row is None:
        pending_count = int(
            (
                await db.execute(
                    select(func.count()).select_from(EdgeDevice).where(
                        EdgeDevice.status == "pending"
                    )
                )
            ).scalar_one()
        )
        if pending_count >= MAX_PENDING_EDGES:
            return None, "pending_cap"
        row = EdgeDevice(
            edge_id=edge_id,
            name=name,
            token_hash=token_hash,
            status="pending",
            machine_caps=_bounded_machine(machine),
        )
        db.add(row)
    else:
        if row.token_hash != token_hash:
            # the one non-negotiable rule — see the module docstring
            row.status = "pending"
            row.decided_at = None
        else:
            # a matching re-registration IS the edge presenting itself
            await touch_last_seen(db, row)
        row.name = name or row.name
        row.token_hash = token_hash
        if machine:
            row.machine_caps = _bounded_machine(machine)
    await db.commit()
    await db.refresh(row)
    return row, row.status


async def edge_status(db: AsyncSession, *, edge_id: str, token: str) -> str | None:
    """The edge's own status — or None when the id+token pair doesn't match,
    which is indistinguishable from a nonexistent edge by design."""
    row = (
        await db.execute(select(EdgeDevice).where(EdgeDevice.edge_id == edge_id))
    ).scalar_one_or_none()
    if row is None or row.token_hash != hash_edge_token((token or "").strip()):
        return None
    await touch_last_seen(db, row)
    return row.status


async def edge_by_token(db: AsyncSession, token: str) -> EdgeDevice | None:
    """the APPROVED edge owning this exact token, if any — the websocket
    link auth path. Unlinked deployment-token connections never resolve
    here by construction (they authenticate against the shared secret)."""
    token = (token or "").strip()
    if len(token) < 16:
        return None
    row = (
        await db.execute(
            select(EdgeDevice).where(
                EdgeDevice.token_hash == hash_edge_token(token),
                EdgeDevice.status == "approved",
            )
        )
    ).scalar_one_or_none()
    return row


async def any_approved_edge(db: AsyncSession) -> bool:
    """arming signal for the link surface: with no deployment token configured,
    the first approved edge is what opens reverse-connect at all."""
    count = int(
        (
            await db.execute(
                select(func.count()).select_from(EdgeDevice).where(
                    EdgeDevice.status == "approved"
                )
            )
        ).scalar_one()
    )
    return count > 0


async def list_edges(db: AsyncSession) -> list[EdgeDevice]:
    rows = (await db.execute(select(EdgeDevice).order_by(EdgeDevice.created_at))).scalars()
    return list(rows.all())


async def decide_edge(
    db: AsyncSession, *, edge_id: str, decision: str
) -> EdgeDevice | None:
    """approve/reject/re-pend an edge. Revocation is approve→reject or delete."""
    if decision not in VALID_EDGE_STATUSES:
        raise ValueError(f"unknown decision {decision!r}")
    row = (
        await db.execute(select(EdgeDevice).where(EdgeDevice.edge_id == edge_id))
    ).scalar_one_or_none()
    if row is None:
        return None
    row.status = decision
    row.decided_at = utcnow()
    await db.commit()
    await db.refresh(row)
    log.info("edge_device.decided", edge_id=edge_id, decision=decision)
    return row


async def delete_edge(db: AsyncSession, *, edge_id: str) -> bool:
    row = (
        await db.execute(select(EdgeDevice).where(EdgeDevice.edge_id == edge_id))
    ).scalar_one_or_none()
    if row is None:
        return False
    await db.delete(row)
    await db.commit()
    log.info("edge_device.deleted", edge_id=edge_id)
    return True


async def note_machine_caps(
    db: AsyncSession, row: EdgeDevice, *, machine: dict | None, name: str = ""
) -> None:
    """the connected edge's hello/heartbeat refreshes what the settings UI
    shows — display data only, throttled like last_seen."""
    changed = False
    if machine:
        bounded = _bounded_machine(machine)
        if bounded != row.machine_caps:
            row.machine_caps = bounded
            changed = True
    if name and name != row.name:
        row.name = name[:120]
        changed = True
    if changed:
        await db.commit()
    await touch_last_seen(db, row)


async def touch_last_seen(db: AsyncSession, row: EdgeDevice) -> None:
    now = time.monotonic()
    last = _last_seen_writes.get(row.edge_id, 0.0)
    if now - last < _LAST_SEEN_MIN_INTERVAL_S:
        return
    _last_seen_writes[row.edge_id] = now
    row.last_seen_at = utcnow()
    await db.commit()


def edge_out(row: EdgeDevice, *, connected: bool = False) -> dict:
    """API shape — the token hash never leaves the server."""
    return {
        "edgeId": row.edge_id,
        "name": row.name,
        "status": row.status,
        "machine": row.machine_caps or {},
        "connected": connected,
        "createdAt": row.created_at.isoformat() if row.created_at else None,
        "decidedAt": row.decided_at.isoformat() if row.decided_at else None,
        "lastSeenAt": row.last_seen_at.isoformat() if row.last_seen_at else None,
    }
