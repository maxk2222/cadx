"""GPU-lease client for edge-managed runtimes (MESH_GEN_ONLY).

When the kiara-edge client supervises this runtime, it is the single GPU
authority on the box: llm children and generation leases share one atomic
check+reserve ledger over there. This module is the runtime's side of the
wire contract:

    POST {edge}/internal/gpu/lease      {id, model, ram_mb, vram_mb, ttl_s}
        -> 200 {"lease_id": "<id>"}
        -> 503 {"error": {"message": ..., "retry_after_s": 5}}
    DELETE {edge}/internal/gpu/lease/{id}   -> 204
    GET {edge}/internal/gpu/status
        -> {vram_total_mb, vram_free_mb, committed_vram_mb, leases: [...]}

Loopback-only, sync httpx — the call sites (job admission, warm-worker
spawn) are synchronous paths on the event loop and the round trip is
sub-millisecond; an unreachable edge is an honest "cannot admit", never a
silent local fallback — a runtime that lost its supervisor must not start
racing GPU allocations on its own.
"""

from __future__ import annotations

import contextlib
from typing import Any

import httpx

from meshserver.config import ServerConfig
from meshserver.logging import get_logger

log = get_logger(__name__)

_TIMEOUT = httpx.Timeout(10.0, connect=2.0)


class EdgeUnavailableError(RuntimeError):
    """The configured edge did not answer — refuse admission honestly."""


class EdgeLeaseRefused(RuntimeError):
    """The edge answered 503 — the GPU budget is spoken for right now."""


class EdgeClient:
    """Synchronous lease client; None-safe usage via JobManager guards."""

    def __init__(self, cfg: ServerConfig) -> None:
        self._base = cfg.edge_url.rstrip("/")
        self._headers = (
            {"authorization": f"Bearer {cfg.edge_token}"} if cfg.edge_token else {}
        )
        self._client = httpx.Client(timeout=_TIMEOUT)

    def gpu_status(self) -> dict[str, Any]:
        """{vram_total_mb, vram_free_mb, committed_vram_mb, leases}."""
        try:
            r = self._client.get(f"{self._base}/internal/gpu/status", headers=self._headers)
            r.raise_for_status()
            data = r.json()
            return data if isinstance(data, dict) else {}
        except httpx.HTTPError as e:
            raise EdgeUnavailableError(f"edge gpu status unreachable: {e}") from e

    def acquire(
        self,
        entry_id: str,
        *,
        model: str,
        ram_mb: float,
        vram_mb: float,
        ttl_s: int = 3600,
    ) -> str:
        """Take a GPU lease for entry_id — returns the lease id. Raises
        EdgeLeaseRefused on 503 (budget spoken for) and EdgeUnavailableError
        on transport failure — the caller maps both to 'not admitted'."""
        try:
            r = self._client.post(
                f"{self._base}/internal/gpu/lease",
                json={
                    "id": entry_id,
                    "model": model,
                    "ram_mb": round(ram_mb, 1),
                    "vram_mb": round(vram_mb, 1),
                    "ttl_s": ttl_s,
                },
                headers=self._headers,
                # the handler may synchronously evict an idle resident
                # (vllm shutdown) before answering — a refused lease that
                # times out here burns queue budget even though the
                # eviction proceeds, so this call outlives the default 10s
                timeout=120.0,
            )
        except httpx.HTTPError as e:
            raise EdgeUnavailableError(f"edge lease request failed: {e}") from e
        if r.status_code == 503:
            raise EdgeLeaseRefused("edge: insufficient gpu memory")
        try:
            r.raise_for_status()
            data = r.json()
        except (httpx.HTTPError, ValueError) as e:
            raise EdgeUnavailableError(f"edge lease response bad: {e}") from e
        lease_id = str(data.get("lease_id") or "")
        if not lease_id:
            raise EdgeUnavailableError("edge lease response without lease_id")
        return lease_id

    def release(self, lease_id: str) -> None:
        """Idempotent — an already-expired/unknown lease is fine."""
        try:
            self._client.delete(
                f"{self._base}/internal/gpu/lease/{lease_id}",
                headers=self._headers,
            )
        except httpx.HTTPError as e:
            log.warning("edge.lease_release_failed", lease_id=lease_id, error=str(e))

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._client.close()
