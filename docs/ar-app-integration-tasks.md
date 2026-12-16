# AR-app integration — contract surface and implementation status

Audience: KIARA AR-app (Unity, Magic Leap 2 / Meta Quest 3) maintainers.
This document is the exact contract surface the web suite server exposes
**today** and the concrete tasks on the AR side, in priority order.
Server-side state referenced here: branch `kiara`, December 2026.

---

## 0. Implementation status (mid-December 2026)

**Pipeline-generated guides now reach the glasses with their 3D models.**
Since the mid-December server release, publishing an accepted pipeline
guide registers every part mesh in the model store under a deterministic
asset id (`uuid5(guide_id, part_id)`, `origin: "pipeline"`), and the
emitted objects carry `assetId` + `authoredHash` exactly like
headset-authored ones. The headset's unmodified store machinery (hash
check → incremental download → glTFast import) serves them — no app
update was needed for this part. A one-shot backfill
(`python -m kiara.guides.backfill`) migrates guides published before the
release; re-publishing a guide refreshes its store assets in place, so
repeated pipeline runs cost incremental downloads only.

**Didactic colour language.** Pipeline objects carry `color` (`#RRGGBB`,
gold `#FFD700` for the part a step adds, grey `#808080` for context),
`opacity` and `isNew`. The wire types always declared them; the app now
reads, round-trips and renders them (per-instance material tinting —
two objects sharing one imported template can carry different markings).

**Media/model URLs moved onto the sync surface.** Pipeline document
URLs are now `/sync/ar_assets/<guide>/<path>` (equivalently
`/api/sync/ar_assets/...`), so a configured `KIARA_SYNC_TOKEN` gates
them uniformly with everything else. The legacy `/api/assets/...`
shape still resolves for documents written before the migration.

**AR-side status**: token support (field, header injection on every
request including app-update and file downloads, tri-state connection
test), didactic colour rendering, and server-retraction detection
(meta-poll, marked never deleted) are implemented in app version
0.26.0. The sections below remain as the contract reference.

**Device pairing (F-026).** The manual token is no longer the only way
in: a headset that knows nothing but the server address can pair. It
generates its own credential (deviceId + 256-bit token, never typed),
registers it as *pending*, and an admin approves the device in the web
UI (Settings → System → "AR headsets"). Once approved, the device token
itself passes the bearer gate — per-device revocable, server-side only
hashes stored. See section 1a for the contract.

---

## 1. Server token for the sync surface (priority: high)

### Why

The sync surface (`/sync`, `/api/sync`, media assets) is unauthenticated
by default because the headsets send no credentials — any device on the
LAN can read, overwrite and delete the whole guide store. The web suite
now ships the server half of the migration path: when the environment
variable `KIARA_SYNC_TOKEN` is set, **every** sync request must carry

```
Authorization: Bearer <token>
```

or it is rejected with `401 {"detail": "sync token required"}`.

### What stays open even with a token configured

Probe and update endpoints, so discovery and version checks keep working
and a misconfigured headset fails visibly rather than silently:

- `GET /sync/health` and `GET /api/sync/health`
- `GET /api/app/latest` and `GET /api/app/download/<platform>`

Everything else — guide pull/push, conflict checks, media upload and
download, model store, model-changes feed — requires the header.

### AR-side tasks

1. **Connection settings: add a server-token field** (optional, stored
   next to the server address). Empty token = current behavior, so old
   servers and open deployments keep working unchanged.
2. **Send the header on every sync request** when a token is configured:
   `Authorization: Bearer <token>` — including media/asset downloads
   (`UnityWebRequest` needs the header set explicitly; it is not added
   automatically).
3. **Handle 401 visibly**: if the server answers `401` on a sync request,
   surface "server requires a token / token wrong" in the connection
   settings — do not silently retry in a loop. A practical test: after
   entering address + token, the app already probes `/sync/health`; that
   probe deliberately stays open and therefore cannot validate the
   token. Validate with one authenticated read instead (e.g.
   `POST /sync/guides_from_db` or the model-changes feed) and show the
   result.
4. Token entry UX hint: the token is generated/configured by whoever
   runs the server — treat it like a Wi-Fi password, not a per-user
   credential. QR-code entry is a plausible later convenience but not
   required.

### Rollout order (no breaking step)

1. Server runs without `KIARA_SYNC_TOKEN` — everything as today.
2. App ships token support (field + header + 401 handling).
3. Server operator sets `KIARA_SYNC_TOKEN` and distributes the token —
   headsets without the update lose sync access with a visible 401,
   which is the intended enforcement moment.

---

## 1a. Device pairing — per-device credentials without typing

### Why

Typing a 64-character secret on a VR keyboard is the worst step of the
manual-token flow, and a shared token cannot be revoked per device.
Pairing replaces both: the headset generates its credential locally,
the web UI is the trust anchor that admits it.

### The contract

```
POST  /api/sync/pair                    {deviceId, name, token} → {"status": …}
GET   /api/sync/pair/{deviceId}/status  Bearer <token>          → {"status": …}
GET   /api/system/sync-devices          admin — list all devices
POST  /api/system/sync-devices/{id}/decision   admin — {decision: approved|rejected|pending}
DELETE /api/system/sync-devices/{id}    admin — remove (revokes immediately)
```

Both `/pair` routes exist under `/sync` as well and are **exempt from
the bearer gate by construction** (chicken-and-egg: pairing is how the
credential is earned). They are safe open: registration creates nothing
but an admin-reviewable pending row, the status answer is self-authed
by the device's own token (a wrong id+token pair reads exactly like a
nonexistent device — no enumeration), and pending registrations are
capped (`MAX_PENDING_DEVICES`, 503 beyond).

### The rules that matter

- **High-entropy, generated on-device.** 32 random bytes hex-encoded;
  the server stores only the SHA-256 hash. Tokens are never typed,
  displayed, or logged.
- **Re-registration is idempotent** for the same id+token and returns
  the current status, so the headset's once-per-watch-cycle tick is the
  whole flow — no separate polling endpoint needed in practice.
- **A token change re-pends the device.** Same deviceId with a
  different token flips status back to `pending` and requires fresh
  admin approval — silent credential replacement is impossible.
- **Enforcement arms on the first APPROVAL, never on registration.**
  The invariant is: only an admin decision ever changes who has access.
  Registrations are unauthenticated writes, so they are inert — were
  pending rows to arm the gate, any LAN peer could slam the surface
  shut for the whole fleet at zero cost, and the first proactive
  enrollment would hard-lock every not-yet-upgraded headset mid-rollout.
  The honestly-accepted tradeoff: an attacker who re-pends EVERY
  approved device (needs every deviceId) drops the gate open — a hollow
  profile inside the LAN trust model, where a positioned sniffer reads
  plaintext bearer tokens off the same wire anyway. Deleting every
  approved row is the deliberate reset to the open LAN model.
- **`KIARA_SYNC_TOKEN` stays valid in parallel** — the migration path
  and the recovery hatch; nothing forces a flag day. It is also the
  answer to the degenerate case: excluding everything while nothing is
  approved (enforcement is then armed regardless of device rows).
- **Rejection is sticky for the same credential** (re-registering the
  same id+token does not un-reject); deletion is the reset — the device
  re-appears as pending on its next tick, which is visible in the UI.

### AR-side flow (implemented in the app)

No pairing button exists — pairing *is* being connected. The headset
registers itself at every connection check that reaches the server:
proactively and silently while the surface is open (enrollment is how
the admin ever learns the device exists — nothing about the display
changes while everything works), and as the visible state machine once
the gate actually blocks it: `Freigabe?` (yellow) while pending,
`Abgelehnt` (red) when rejected, green the moment the admin approves.
A `404` on `/pair` means the server predates pairing — the UI falls
back to the manual-token hint. A typed manual token always wins over
the device credential (deliberate-act-wins), so the escape hatch out of
a stuck pairing is simply typing the shared token. Enrollment is
durable server-side, so the once-per-connect heartbeat needs no idle
chatter: startup auto-connect, the connect button, and every
queue-driven re-check each carry it.

### Rate of adoption

Zero-disruption by construction: headsets on ≥ 0.27.0 enroll silently
while the surface is open — nothing changes for anyone until the first
admin approval. That click is the single deliberate moment the gate
arms: approved headsets sync on, unpaired ones start their visible
pairing flow, and legacy apps (≤ 0.26.0) read as unauthorized — so the
upgrade fleet-first, then approve, is the natural rollout order. There
is no flag day and no token to type anywhere.

---

## 2. Endpoint inventory the app uses — auth status today

| Endpoint group | Auth when token unset | Notes |
|---|---|---|
| `POST /sync/guide`, `/sync/guide/check_conflict` | open | CAS push/conflict protocol — unchanged |
| `GET/POST/PUT/DELETE /sync/*` generally | open | full CRUD incl. media upload |
| `GET /sync/assets/...` media download | open | |
| `GET/POST/PUT/DELETE /sync/store*` model store | open | |
| `GET /sync/model-changes` | open | |
| `GET /sync/health`, `/api/app/*` | **always open** | probing/updates, even with token |
| `/api/instructions` (incl. delete) | **login required** | the app must NOT depend on it — it is the web management surface since Dec 2026. Everything the app needs is under `/sync` |
| `/mcp` | bearer token | not for the app at all (agent automation) |
| all other `/api/*` | login required | web UI only |

If any current app code path still calls `/instructions` or
`/api/instructions` directly: migrate it to the equivalent `/sync` call —
that surface now requires a browser session and will answer 401.

---

## 3. Server-side behaviors the app can rely on (verified Dec 2026)

These are pinned by tests in the web suite — no app action needed, but
they define what correct client behavior may assume:

- **CAS contract**: push carries the client's base version; the server
  answers 428/409 with a conflict body on mismatch and never silently
  discards either side (conflict copies). Re-upload of unchanged content
  is a cheap no-op.
- **Pull freshness**: when a guide is edited on the web, its version
  increments and the next pull selection returns the update. The inverse
  direction (headset push → visible in the web store) works the same way.
- **Deletion is total**: deleting a guide removes its media files
  server-side (the old suite leaked them). Apps may mirror-delete local
  caches without risking orphan accumulation on the server.
- **Translations are separate guides**: never nest `translations.*`
  inside a base document — the server treats each language as its own
  guide entity.
- **AR visibility gate**: pipeline-generated guides appear in pull
  selection only after web review (accepted + passed). Headset-authored
  guides are always visible. Apps cannot override this — it is a server
  trust decision, not a client hint.

---

## 4. Deliberately out of scope / no action

- **`check_conflict` and the model-changes feed stay unused by the app —
  deliberately.** The pre-push conflict question costs a round trip and
  cannot shrink the race it asks about: the push's own compare-and-swap
  (`expectedBaseVersion` + content hash) decides either way, so the
  pre-check would only ever re-ask a question the push must answer
  again. The model-changes feed is redundant for the same shape of
  reason: opening a guide polls the store records' `currentHash` per
  object already, which is the incremental freshness signal the feed
  would aggregate. Both endpoints remain available for future clients;
  skipping them is a latency decision, not a gap.

- **Global assets endpoints return 404** — intentional. Arrows/symbols
  are app-side prefab builtins; do not implement download fallback.
- **Multi-user accounts**: the web suite has admin/user logins now, but
  the AR interaction model is unchanged — headsets authenticate via the
  shared server token (section 1), not per-user credentials. Per-guide
  ownership remains a roadmap item on both sides.
- **Ports**: the server answers the sync surface on 8000 and the web UI
  on 80/3000; keep the existing probe behavior (enter `host:8000`).

---

## 5. Open questions for the app maintainers

- Does the app currently call `/instructions` anywhere (legacy code
  path)? If yes: migration needed before the next server release —
  see section 2.
- Conflict-copy UX: when a conflict copy is created server-side, does
  the app surface it distinguishably in the guide list (title suffix)?
  Worth verifying once against the current server — the protocol is
  unchanged, but the web store now shows copies explicitly.
