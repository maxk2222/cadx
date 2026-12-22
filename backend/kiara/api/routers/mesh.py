"""Mesh generator sidecar proxy: health, model list + model-management API."""

from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from kiara.agent.mesh_client import make_mesh_client
from kiara.api.deps import get_session
from kiara.api.schemas import (
    DownloadStatusOut,
    MeshHealthOut,
    MeshModelOut,
    MeshRegisterIn,
    QueueInfoOut,
)
from kiara.runtime_config import load_runtime_settings

router = APIRouter(prefix="/mesh", tags=["mesh"])


async def _client(db: AsyncSession):
    return make_mesh_client(runtime_settings=await load_runtime_settings(db))


@router.get("/health", response_model=MeshHealthOut)
async def mesh_health(db: AsyncSession = Depends(get_session)):
    client = await _client(db)
    if client is None:
        return MeshHealthOut(ok=False, error="mesh server not configured (MESH_BASE_URL)")
    h = await client.health()
    return MeshHealthOut(
        ok=h.ok,
        device=h.device,
        backend=h.backend,
        error=h.error,
        models=[MeshModelOut(**m.model_dump()) for m in h.models],
        mem_free_mb=h.mem_free_mb,
        mem_total_mb=h.mem_total_mb,
        vram_free_mb=h.vram_free_mb,
        vram_total_mb=h.vram_total_mb,
    )


def machine_fit(m: Any, h: Any) -> tuple[bool | None, str | None]:
    """Can THIS host run the model at all — memory capacity of the machine,
    not momentary pressure. The runtime's own ``fits_machine`` verdict wins
    when present (it resolves tier-aware VRAM peaks + RAM footprints itself).
    Fallback for older sidecars: ``vram_need_mb`` is the resolved VRAM peak,
    ``est_mem_mb`` the host-RAM footprint — gpu-device rows without a declared
    vram_need draw their whole footprint on VRAM. None = cannot determine —
    the model list must stay honest rather than optimistic."""
    fits = getattr(m, "fits_machine", None)
    if fits is False:
        # the verdict came from the runtime — report the binding resource
        # when we can name it (vram over ram), else stay unspecific
        vram_total = getattr(h, "vram_total_mb", None)
        need_vram = getattr(m, "vram_need_mb", None)
        dev = getattr(m, "device", "")
        need = need_vram or getattr(m, "est_mem_mb", None)
        if vram_total and need and need > vram_total and (need_vram or dev in ("cuda", "rocm")):
            return False, (f"needs ~{need / 1000:.0f} GB VRAM, host has {vram_total / 1000:.0f} GB")
        est = getattr(m, "est_mem_mb", None)
        mem_total = getattr(h, "mem_total_mb", None)
        if mem_total and est and est > mem_total:
            return False, (f"needs ~{est / 1000:.0f} GB RAM, host has {mem_total / 1000:.0f} GB")
        return False, "cannot run on this host"
    if fits is True:
        return True, None
    est = getattr(m, "est_mem_mb", None)
    need_vram = getattr(m, "vram_need_mb", None)
    if not est and not need_vram:
        return None, None
    vram_total = getattr(h, "vram_total_mb", None)
    mem_total = getattr(h, "mem_total_mb", None)
    dev = getattr(m, "device", "")
    checked = False
    # vram leg: declared need wins; a gpu-device row without one draws est
    if vram_total and (need_vram or (est and dev in ("cuda", "rocm"))):
        checked = True
        if (need_vram or est) > vram_total:
            return False, (
                f"needs ~{(need_vram or est) / 1000:.0f} GB VRAM, "
                f"host has {vram_total / 1000:.0f} GB"
            )
    # ram leg: the worker process lives in host memory on every tier
    if mem_total and est:
        checked = True
        if est > mem_total:
            return False, (f"needs ~{est / 1000:.0f} GB RAM, host has {mem_total / 1000:.0f} GB")
    return (True, None) if checked else (None, None)


@router.get("/models", response_model=list[MeshModelOut])
async def mesh_models(db: AsyncSession = Depends(get_session)):
    client = await _client(db)
    if client is None:
        return []
    h = await client.health()
    out = []
    for m in h.models:
        row = MeshModelOut(**m.model_dump())
        row.runnable, row.unavailable_reason = machine_fit(m, h)
        out.append(row)
    return out


# --------------------------------------------------------------------------- #
# model-management proxies (sidecar /v1/* — independent of mesh_backend)      #
# --------------------------------------------------------------------------- #


def _sidecar_detail(r: httpx.Response) -> Any:
    try:
        data = r.json()
        if isinstance(data, dict) and "detail" in data:
            return data["detail"]
        return data
    except Exception:
        return r.text[:500]


async def _proxy(
    db: AsyncSession,
    method: str,
    path: str,
    *,
    timeout_s: float = 15.0,
    body: dict[str, Any] | None = None,
) -> Any:
    """Forward one request to the sidecar; map its error body onto the API.
    Carries the configured Hugging Face token so model downloads/loads can
    reach gated repos."""
    settings = await load_runtime_settings(db)
    base = settings.mesh_base_url.strip().rstrip("/")
    if not base:
        raise HTTPException(503, "mesh server not configured")
    headers = {}
    if tok := settings.hf_token.get_secret_value():
        headers["X-HF-Token"] = tok
    # the LAN-exposed sidecar requires bearer auth on everything except
    # /v1/health — without this every management endpoint 401s, and the
    # passthrough used to turn that upstream misconfiguration into a
    # browser session logout (the frontend treats ANY 401 as session loss)
    if key := settings.mesh_api_key.get_secret_value():
        headers["Authorization"] = f"Bearer {key}"
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            r = await client.request(method, f"{base}{path}", json=body, headers=headers)
    except httpx.HTTPError as e:
        raise HTTPException(503, f"mesh server unreachable: {e}") from e
    if r.status_code in (401, 403):
        # the api→mesh hop is service-to-service: a 401 there means the
        # deployment's mesh key is wrong/missing — a server-internal
        # misconfiguration, NEVER a problem of the browser session. passing
        # it through as a client-facing 401 makes the frontend destroy a
        # perfectly valid user session; 502 keeps the failure honest and
        # correctly attributed
        raise HTTPException(
            502,
            detail=f"mesh server rejected the api's own credentials (mesh auth misconfigured): {_sidecar_detail(r)}",
        )
    if r.status_code >= 400:
        raise HTTPException(r.status_code, detail=_sidecar_detail(r))
    try:
        return r.json()
    except Exception:
        return {}


@router.get("/queue", response_model=QueueInfoOut)
async def mesh_queue(db: AsyncSession = Depends(get_session)):
    return QueueInfoOut(**await _proxy(db, "GET", "/v1/queue"))


@router.post("/models/{model_id:path}/download", response_model=DownloadStatusOut)
async def mesh_model_download(model_id: str, db: AsyncSession = Depends(get_session)):
    # model weights can be GBs — the POST only starts the download (202-ish),
    # but older sidecars may block until done, so allow a wider window
    return DownloadStatusOut(
        **await _proxy(db, "POST", f"/v1/models/{model_id}/download", timeout_s=30.0)
    )


@router.get("/models/{model_id:path}/download", response_model=DownloadStatusOut)
async def mesh_model_download_status(model_id: str, db: AsyncSession = Depends(get_session)):
    return DownloadStatusOut(**await _proxy(db, "GET", f"/v1/models/{model_id}/download"))


@router.delete("/models/{model_id:path}/download")
async def mesh_model_download_cancel(model_id: str, db: AsyncSession = Depends(get_session)):
    return await _proxy(db, "DELETE", f"/v1/models/{model_id}/download")


@router.delete("/models/{model_id:path}/weights")
async def mesh_model_weights_delete(model_id: str, db: AsyncSession = Depends(get_session)):
    return await _proxy(db, "DELETE", f"/v1/models/{model_id}/weights")


@router.post("/models/register", response_model=MeshModelOut)
async def mesh_model_register(body: MeshRegisterIn, db: AsyncSession = Depends(get_session)):
    return MeshModelOut(
        **await _proxy(db, "POST", "/v1/models/register", body=body.model_dump(exclude_none=True))
    )


@router.delete("/models/{model_id:path}/custom")
async def mesh_model_custom_delete(model_id: str, db: AsyncSession = Depends(get_session)):
    return await _proxy(db, "DELETE", f"/v1/models/{model_id}/custom")
