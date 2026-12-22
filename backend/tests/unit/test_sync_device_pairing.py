"""F-026 device pairing — the trust rules end to end.

Covers the contract the headset flow depends on:
- registration creates a pending device; status is self-authed (wrong token
  reads exactly like a nonexistent device — nothing enumerable);
- approval turns the device token into a sync credential; rejection/revocation
  withdraws it, with the middleware cache invalidated on decision;
- the one non-negotiable rule: a token CHANGE on a known device returns it to
  pending — silent token replacement must never keep access;
- enforcement semantics: open when neither shared token nor approved devices
  exist, closed the moment the first device is approved;
- pairing paths stay exempt from the gate, with the path boundary honest
  (/sync/pairing-foo is NOT exempt);
- input validation on an unauthenticated endpoint: malformed ids/tokens are 422.
"""

from __future__ import annotations

import uuid

import pytest

from kiara import sync_devices
from kiara.config import get_settings
from kiara.db.session import session_scope
from kiara.sync_auth import SyncAuthMiddleware, approved_device_cache


def _make_mw():
    async def ok_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    return SyncAuthMiddleware(ok_app)


async def _call(mw, path: str, auth: str = "") -> int:
    sent = []

    async def send(m):
        sent.append(m)

    async def receive():
        return {"type": "http.request", "body": b""}

    headers = [(b"authorization", auth.encode())] if auth else []
    await mw({"type": "http", "path": path, "headers": headers}, receive, send)
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


@pytest.fixture(scope="module", autouse=True)
def _db():
    import asyncio

    from kiara.db.session import create_all

    asyncio.run(create_all())
    yield


@pytest.fixture(autouse=True)
async def _clean_devices():
    """Every test starts with an empty device table and an empty cache."""
    approved_device_cache.invalidate()
    async with session_scope() as db:
        for row in await sync_devices.list_devices(db):
            await db.delete(row)
        await db.commit()
    yield
    approved_device_cache.invalidate()
    async with session_scope() as db:
        for row in await sync_devices.list_devices(db):
            await db.delete(row)
        await db.commit()


@pytest.fixture(autouse=True)
def _no_shared_token():
    settings = get_settings()
    original = settings.sync_token
    settings.sync_token = ""
    yield
    settings.sync_token = original


DID = str(uuid.uuid4())
TOK = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"


async def test_registration_creates_pending_and_status_is_self_authed():
    async with session_scope() as db:
        row, status = await sync_devices.register_device(
            db, device_id=DID, name="ML2-Labor", token=TOK
        )
    assert status == "pending"
    assert row is not None and row.token_hash == sync_devices.hash_device_token(TOK)
    assert row.token_hash != TOK, "the raw token never persists"

    async with session_scope() as db:
        assert await sync_devices.device_status(db, device_id=DID, token=TOK) == "pending"
        # wrong token — or none — is indistinguishable from a nonexistent device
        assert await sync_devices.device_status(db, device_id=DID, token="wrong-token-0000") is None
        assert await sync_devices.device_status(db, device_id=str(uuid.uuid4()), token=TOK) is None


async def test_approved_device_token_passes_the_gate():
    async with session_scope() as db:
        await sync_devices.register_device(db, device_id=DID, name="d", token=TOK)
        await sync_devices.decide_device(db, device_id=DID, decision="approved")

    mw = _make_mw()
    assert await _call(mw, "/api/sync/guide") == 401, (
        "no credential must fail once a device is approved"
    )
    assert await _call(mw, "/api/sync/guide", f"Bearer {TOK}") == 200
    assert await _call(mw, "/sync/guide", f"Bearer {TOK}") == 200


async def test_pending_registrations_never_arm_the_surface():
    """The central invariant: ONLY AN ADMIN DECISION EVER CHANGES ACCESS.
    Registrations are unauthenticated writes — if pending rows armed the gate,
    any LAN peer could slam the surface shut for the whole fleet at zero cost,
    and the first proactive enrollment would hard-lock every legacy headset.
    So a pending pile, however large, leaves the open surface exactly as open."""
    mw = _make_mw()
    assert await _call(mw, "/api/sync/guide") == 200, "no token + no devices = documented open LAN"

    async with session_scope() as db:
        await sync_devices.register_device(db, device_id=DID, name="d", token=TOK)
        # a second, junk registration — the pile argument
        await sync_devices.register_device(
            db, device_id=str(uuid.uuid4()), name="junk", token="ab" * 32
        )
    approved_device_cache.invalidate()
    assert await _call(mw, "/api/sync/guide") == 200, "pending rows must NEVER close the surface"

    async with session_scope() as db:
        await sync_devices.decide_device(db, device_id=DID, decision="approved")
    approved_device_cache.invalidate()
    assert await _call(mw, "/api/sync/guide") == 401, "the first APPROVAL is what closes it"
    assert await _call(mw, "/api/sync/guide", f"Bearer {TOK}") == 200


async def test_open_surface_passes_even_a_garbage_token():
    """Legacy-fleet regression guard: pre-pairing, enforcement-off meant every
    request passed — including headsets carrying stale typed tokens nobody ever
    validated. Open must mean exactly that, or mixed fleets break mid-rollout."""
    mw = _make_mw()
    assert await _call(mw, "/api/sync/guide", "Bearer some-stale-typed-token") == 200
    async with session_scope() as db:
        await sync_devices.register_device(db, device_id=DID, name="d", token=TOK)
    approved_device_cache.invalidate()
    assert await _call(mw, "/api/sync/guide", "Bearer some-stale-typed-token") == 200, (
        "still open with only-pending rows — garbage passes exactly like no token"
    )


async def test_token_change_returns_device_to_pending():
    new_token = "ff" * 32
    other_id = str(uuid.uuid4())
    other_tok = "cd" * 32
    async with session_scope() as db:
        await sync_devices.register_device(db, device_id=DID, name="d", token=TOK)
        await sync_devices.decide_device(db, device_id=DID, decision="approved")
        # a second approved device keeps enforcement armed, so the assertions
        # below measure the device's own access rather than the gate dropping
        await sync_devices.register_device(db, device_id=other_id, name="other", token=other_tok)
        await sync_devices.decide_device(db, device_id=other_id, decision="approved")

    async with session_scope() as db:
        _row, status = await sync_devices.register_device(
            db, device_id=DID, name="d", token=new_token
        )
    assert status == "pending", "a changed token must never keep the old approval"
    approved_device_cache.invalidate()
    mw = _make_mw()
    assert await _call(mw, "/api/sync/guide", f"Bearer {new_token}") == 401, (
        "new token not yet approved"
    )
    assert await _call(mw, "/api/sync/guide", f"Bearer {TOK}") == 401, (
        "the old token dies with the change"
    )
    assert await _call(mw, "/api/sync/guide", f"Bearer {other_tok}") == 200, (
        "the fleet is unaffected"
    )

    async with session_scope() as db:
        await sync_devices.decide_device(db, device_id=DID, decision="approved")
    approved_device_cache.invalidate()
    assert await _call(mw, "/api/sync/guide", f"Bearer {new_token}") == 200


async def test_re_pending_every_approved_device_reopens_the_surface():
    """The consciously accepted tradeoff, encoded honestly: enforcement keys off
    approved rows, so an attacker who re-pends EVERY approved device (token-change
    re-registration, needing every device id) drops the gate open. Hollow inside
    the LAN trust model — a positioned sniffer reads plaintext bearer tokens off
    the same wire — but the behavior must be a decision, not an accident."""
    async with session_scope() as db:
        await sync_devices.register_device(db, device_id=DID, name="d", token=TOK)
        await sync_devices.decide_device(db, device_id=DID, decision="approved")
    approved_device_cache.invalidate()
    mw = _make_mw()
    assert await _call(mw, "/api/sync/guide") == 401, "armed while approved"

    async with session_scope() as db:
        _row, status = await sync_devices.register_device(
            db, device_id=DID, name="d", token="ff" * 32
        )
    assert status == "pending"
    approved_device_cache.invalidate()
    assert await _call(mw, "/api/sync/guide") == 200, (
        "zero approved rows = open — the documented tradeoff"
    )


async def test_same_token_repair_keeps_status():
    async with session_scope() as db:
        await sync_devices.register_device(db, device_id=DID, name="d", token=TOK)
        await sync_devices.decide_device(db, device_id=DID, decision="approved")
        _row, status = await sync_devices.register_device(db, device_id=DID, name="d2", token=TOK)
    assert status == "approved", "re-registering the SAME token is a harmless retry"


async def test_rejection_and_revocation_withdraw_access():
    # a second approved device keeps enforcement armed throughout — this is the
    # shape rejection semantics matter in: withdrawing one device of a fleet.
    # (Degenerate single-device case, honestly: rejecting the ONLY approved
    # device drops approved rows to zero, which IS the documented open reset —
    # exclusion-with-nothing-approved is what the shared token is for.)
    other_id = str(uuid.uuid4())
    other_tok = "cd" * 32
    async with session_scope() as db:
        await sync_devices.register_device(db, device_id=DID, name="d", token=TOK)
        await sync_devices.decide_device(db, device_id=DID, decision="approved")
        await sync_devices.register_device(db, device_id=other_id, name="other", token=other_tok)
        await sync_devices.decide_device(db, device_id=other_id, decision="approved")
    approved_device_cache.invalidate()
    mw = _make_mw()
    assert await _call(mw, "/api/sync/guide", f"Bearer {TOK}") == 200

    async with session_scope() as db:
        await sync_devices.decide_device(db, device_id=DID, decision="rejected")
    approved_device_cache.invalidate()
    assert await _call(mw, "/api/sync/guide", f"Bearer {TOK}") == 401, "rejected loses access"

    async with session_scope() as db:
        await sync_devices.decide_device(db, device_id=DID, decision="approved")
    approved_device_cache.invalidate()
    assert await _call(mw, "/api/sync/guide", f"Bearer {TOK}") == 200, "re-approval restores"

    approved_device_cache.invalidate()
    assert await _call(mw, "/api/sync/guide", f"Bearer {TOK}") == 200, (
        "approval valid before deletion"
    )
    async with session_scope() as db:
        assert await sync_devices.delete_device(db, device_id=DID) is True
    approved_device_cache.invalidate()
    assert await _call(mw, "/api/sync/guide", f"Bearer {TOK}") == 401, (
        "deleted device's token is dead"
    )
    assert await _call(mw, "/api/sync/guide") == 401, "the fleet keeps the surface closed"
    assert await _call(mw, "/api/sync/guide", f"Bearer {other_tok}") == 200, "the rest syncs on"

    async with session_scope() as db:
        assert await sync_devices.delete_device(db, device_id=other_id) is True
    approved_device_cache.invalidate()
    # the deliberate-reset semantic: with zero approved rows left and no shared
    # token, the surface is the documented open LAN again — for everyone
    assert await _call(mw, "/api/sync/guide") == 200, "deleting the last approved row is the reset"
    assert await _call(mw, "/api/sync/guide", f"Bearer {TOK}") == 200, (
        "open means open — even for stale tokens"
    )


async def test_invalid_input_is_refused():
    async with session_scope() as db:
        row, err = await sync_devices.register_device(
            db, device_id="not-a-uuid", name="x", token=TOK
        )
        assert row is None and err == "invalid"
        row, err = await sync_devices.register_device(db, device_id=DID, name="x", token="short")
        assert row is None and err == "invalid"
        row, err = await sync_devices.register_device(db, device_id="", name="x", token=TOK)
        assert row is None and err == "invalid"


async def test_pairing_paths_exempt_with_honest_boundary():
    settings = get_settings()
    original = settings.sync_token
    settings.sync_token = "shared-secret"
    try:
        mw = _make_mw()
        assert await _call(mw, "/sync/pair") == 200
        assert await _call(mw, "/api/sync/pair") == 200
        assert await _call(mw, "/api/sync/pair/some-id/status") == 200
        # boundary honesty: a lookalike prefix is NOT exempt
        assert await _call(mw, "/sync/pairing-other") == 401
        assert await _call(mw, "/sync/pairx") == 401
    finally:
        settings.sync_token = original


async def test_shared_token_still_passes_alongside_devices():
    settings = get_settings()
    original = settings.sync_token
    settings.sync_token = "shared-secret"
    try:
        async with session_scope() as db:
            await sync_devices.register_device(db, device_id=DID, name="d", token=TOK)
            await sync_devices.decide_device(db, device_id=DID, decision="approved")
        approved_device_cache.invalidate()
        mw = _make_mw()
        assert await _call(mw, "/api/sync/guide", "Bearer shared-secret") == 200
        assert await _call(mw, "/api/sync/guide", f"Bearer {TOK}") == 200
        assert await _call(mw, "/api/sync/guide", "Bearer wrong") == 401
    finally:
        settings.sync_token = original
