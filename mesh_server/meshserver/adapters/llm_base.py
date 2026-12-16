"""Adapter interface for local OpenAI-compatible LLM servers (third family).
An LlmAdapter wraps a *managed server subprocess* — mlx_lm.server or
llama.cpp's llama-server — that speaks the OpenAI /v1/chat/completions
protocol on a loopback port. The registry treats it like the other families
(one heavy model resident at a time) and llm_proxy.py forwards client
requests to the subprocess verbatim.

Weight management is separate from the runtime: ``downloaded()`` only probes
the local cache and ``download_weights()`` is a classmethod, so a weights
fetch never needs the model — or the GPU — loaded.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from abc import ABC
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

from meshserver.logging import get_logger

log = get_logger(__name__)

# download progress callback: (bytes_done, bytes_total_or_None_when_unknown)
DownloadProgressFn = Callable[[int, int | None], None]

# grace period between SIGTERM and SIGKILL on the server process group
_TERM_GRACE_S = 15.0  # llama.cpp dies in a second; a 27-GB vllm teardown (CUDA graphs, engine-core workers) needs the slack — SIGKILL stays the fallback either way


class DownloadCancelled(RuntimeError):
    """Raised inside download_weights when the manager's cancel event fires.

    HF downloads are resumable, so a cancelled job simply drops back to
    'idle' — the next start() picks up where it left off.
    """


def free_port() -> int:
    """OS-assigned free TCP port on loopback (bind(0))."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def hf_repo_cache_dir(repo: str) -> Path:
    """HF cache snapshot dir for a repo id: <HF_HUB_CACHE>/models--org--name."""
    from huggingface_hub.constants import HF_HUB_CACHE

    return Path(HF_HUB_CACHE) / ("models--" + repo.strip("/").replace("/", "--"))


def dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for p in path.rglob("*"):
            if p.is_file() and not p.is_symlink():
                with contextlib.suppress(OSError):
                    total += p.stat().st_size
    except OSError:
        pass
    return total


def progress_tqdm(
    progress_cb: DownloadProgressFn | None,
    cancel_flag: threading.Event | None,
    what: str = "",
) -> type | None:
    """tqdm subclass that bridges HF download progress into our callback and
    aborts the transfer when the cancel event fires (raising inside update()
    propagates through huggingface_hub's chunked copy loop).

    Returns None when no callback is needed or tqdm can't be imported —
    huggingface_hub then uses its own default bar.
    """
    if progress_cb is None and cancel_flag is None:
        return None
    try:
        from tqdm.auto import tqdm as _tqdm
    except Exception:
        return None

    class _CbTqdm(_tqdm):
        def update(self, n: int | float = 1):  # noqa: D102
            if cancel_flag is not None and cancel_flag.is_set():
                raise DownloadCancelled(f"download cancelled: {what}")
            out = super().update(n)
            if progress_cb is not None:
                progress_cb(int(self.n), int(self.total) if self.total else None)
            return out

        def close(self):  # noqa: D102
            if progress_cb is not None:
                with contextlib.suppress(Exception):
                    progress_cb(int(self.n), int(self.total) if self.total else None)
            super().close()

    return _CbTqdm


def _accepts_kwarg(fn: Any, name: str) -> bool:
    """huggingface_hub moves fast — only pass tqdm_class when the installed
    version actually accepts it."""
    try:
        import inspect

        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


class _CacheGrowthWatcher(threading.Thread):
    """Fallback progress source: polls the HF cache dir while a snapshot
    download runs (older huggingface_hub has no tqdm_class hook)."""

    def __init__(self, repo: str, progress_cb: DownloadProgressFn) -> None:
        super().__init__(daemon=True, name=f"llm-dl-watch-{repo}")
        self._dir = hf_repo_cache_dir(repo)
        self._cb = progress_cb
        self._stop = threading.Event()
        self._baseline = dir_size_bytes(self._dir)

    def run(self) -> None:
        while not self._stop.wait(2.0):
            self._cb(dir_size_bytes(self._dir) - self._baseline, None)

    def stop(self) -> None:
        self._stop.set()


# -- managed-server flag probing --------------------------------------------- #
# `<prefix> --help` flag sets, cached per resolved argv prefix — an unknown
# flag crashes the spawn, so newer knobs (unified KV pool, cache types,
# tool-call parsers…) are only emitted when the binary advertises them.
# None = probe failed (treat as "only classic flags").
_FLAG_RE = re.compile(r"-{1,2}[a-zA-Z][a-zA-Z0-9_-]*")
_HELP_CACHE: dict[str, set[str] | None] = {}
_HELP_TEXT_CACHE: dict[str, str] = {}


def _server_flags(
    prefix: list[str], probe_args: list[list[str]] | None = None
) -> set[str] | None:
    """Flag set from `<prefix> --help`; None when the probe itself failed.

    `probe_args`: alternative help invocations tried in order — the first
    one yielding a rich flag set (>8 matches) wins. Needed because vLLM
    ≥0.34's plain `serve --help` prints only a config-group summary
    (flags live behind `--help=all`); older builds dump everything under
    `--help`. A thin summary would silently zero every gated flag."""
    key = " ".join(prefix)
    if key in _HELP_CACHE:
        return _HELP_CACHE[key]
    flags: set[str] | None = None
    for args in probe_args or [["--help"]]:
        try:
            r = subprocess.run(
                prefix + args,
                capture_output=True,
                text=True,
                # python -m vllm/llama_cpp.server imports heavy stacks — cold
                # probes can exceed the usual instant --help; cached afterwards
                timeout=60,
                check=False,
            )
            text = r.stdout + r.stderr
            found = set(_FLAG_RE.findall(text))
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
        if flags is None or len(found) > len(flags):
            flags, _HELP_TEXT_CACHE[key] = found, text
        if len(found) > 8:
            break
    _HELP_CACHE[key] = flags
    if flags is None:
        log.warning("llm.flag_probe_failed", argv=key)
    return flags


def _flag_takes_value(prefix: list[str], flag: str) -> bool:
    """Whether `flag` is documented as value-taking (`--flag [x|y]` or
    `--flag <x>`) rather than a bare boolean. llama.cpp changed e.g.
    --flash-attn from a switch to an on|off|auto enum — emitting it bare
    crashes the spawn on new builds."""
    help_text = _HELP_TEXT_CACHE.get(" ".join(prefix), "")
    return bool(re.search(re.escape(flag) + r"\s+[\[<]", help_text))


_MODULE_IMPORT_CACHE: dict[tuple[str, str], bool] = {}


def _module_importable(python: str, module: str) -> bool:
    """`import <module>` probe in `python` — a subprocess because the
    module may only exist in a dedicated venv, and because importing a
    heavy stack (torch/triton) into THIS process would pin its memory
    and a CUDA context just to answer 'is it installed'."""
    key = (python, module)
    cached = _MODULE_IMPORT_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        rc = subprocess.run(
            [python, "-c", f"import {module}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        ).returncode
        ok = rc == 0
    except Exception:
        ok = False
    _MODULE_IMPORT_CACHE[key] = ok
    return ok




def _children_registry_path(job_dir: Any) -> Path:
    """live llm child process groups, one json object {pidstr: {...}} — the
    supervision contract with the external watchdog: grandchildren (vllm
    engine cores) survive even a pdeathsig-armed direct child, and nothing
    in a SIGKILLed process can clean up. the watchdog kills these groups
    when it finds the meshserver dead."""
    return Path(job_dir) / "llm-children.json"


def _registry_update(job_dir: Any, pid: int, model: str, *, remove: bool = False) -> None:
    path = _children_registry_path(job_dir)
    try:
        try:
            data = json.loads(path.read_text())
            if not isinstance(data, dict):
                data = {}
        except Exception:
            data = {}
        if remove:
            data.pop(str(pid), None)
        else:
            data[str(pid)] = {"model": model, "ts": int(time.time())}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    except Exception as e:
        # registry failure must never break load/unload — worst case is
        # the v0 behavior (orphan), not a new failure class
        log.warning("llm.children_registry.failed", error=str(e))

def _orphan_guard_preexec() -> Any:
    """preexec_fn for the server child: on Linux arm PR_SET_PDEATHSIG so the
    kernel SIGKILLs the child when the parent process dies — even when the
    parent itself is SIGKILLed and no atexit/finally ever runs. Without this
    a dead meshserver leaves llama-server/vllm holding gigabytes of VRAM and
    the next load collides with the zombie (observed in production: 5 GiB
    pinned by an orphan, vLLM KV pool starved to 0.26 GiB). The child is in
    its own process group already (start_new_session) — the signal hits the
    direct child, and well-behaved servers (vllm engine cores watch their
    control pipe, llama.cpp has no children) cascade on their own. SIGKILL
    not SIGTERM: the parent is already gone, nothing waits for grace, and
    the driver reclaims device memory on process death either way. Inert on
    non-Linux — macOS dev lanes keep the theoretical orphan risk, but the
    VRAM-pinning backends (cuda vllm/gguf) are linux lanes."""
    if not sys.platform.startswith("linux"):
        return None

    def _arm() -> None:
        import ctypes

        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            PR_SET_PDEATHSIG = 1
            libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
        except Exception:
            # never let a guard failure abort the actual spawn
            pass

    return _arm

class LlmAdapter(ABC):
    """One local LLM backend. Instances hold a managed server subprocess."""

    id: str = "?"
    name: str = "?"
    device: str = "?"  # mlx | cpu | cuda | ...
    backend: str = "?"  # mlx-lm | llama.cpp
    kind: ClassVar[str] = "llm"
    # static platform affinity for catalog filtering — see MeshAdapter.
    platforms: ClassVar[tuple[str, ...] | None] = None
    license_note: str = ""
    hf_repo: str = ""  # HF repo id the weights come from
    gguf_files: list[str] = []  # llama.cpp: weight files inside hf_repo
    gguf_mmproj: str | None = None  # llama.cpp: vision projector file in hf_repo
    supports_vision: bool = False
    supports_tools: bool = True
    # chat template pre-opens the think block in the generation prompt —
    # output then STARTS mid-reasoning and only the closing </think> tag
    # ever appears (qwen3.x hybrid family). the reasoning splitter must
    # treat stream position 0 as inside-think instead of waiting for an
    # opening tag that never comes
    implicit_think_open: bool = False
    est_mem_mb: int | None = None  # estimated resident footprint
    context_len: int = 16384
    custom: bool = False  # user-registered via /v1/models/register
    # bytes of KV cache per token per sequence (0 = unknown; hybrid models
    # count only their full-attention layers — used for kv-budget logging)
    kv_bytes_per_token: int = 0
    supports_audio: bool = False  # accepts input_audio/audio_url parts

    # -- class-level probes ------------------------------------------------ #

    @classmethod
    def available(cls, cfg: Any) -> bool:
        """Can a server for this backend be spawned in this environment?"""
        return False

    @classmethod
    def downloaded(cls, cfg: Any) -> bool:
        """Weights present in the local cache. Must never trigger a download."""
        return False

    @classmethod
    def download_weights(
        cls,
        cfg: Any,
        progress_cb: DownloadProgressFn | None = None,
        cancel_flag: threading.Event | None = None,
    ) -> int:
        """Fetch weights into the local cache; returns bytes on disk.

        Classmethod on purpose: the download manager calls it without loading
        the model (no GPU held while gigabytes stream in).
        """
        raise NotImplementedError

    @classmethod
    def create(cls, cfg: Any) -> "LlmAdapter":
        return cls(cfg)  # type: ignore[call-arg]

    @classmethod
    def admission_mem_mb(cls, cfg: Any) -> float:
        """Residency estimate for admission: declared weights PLUS the KV
        pool the managed server allocates at serve time.

        `est_mem_mb` alone undercounts — the KV pool scales with the
        effective ctx (cfg.llm_ctx or the catalog context_len) times
        `kv_bytes_per_token`, quantized by `llm_kv_cache_type` (llama.cpp)
        or `llm_kv_bits` (mlx). Parallel slots share/split that same pool,
        so total stays ≈ ctx either way.
        """
        base = float(cls.est_mem_mb or 0)
        kv_bpt = int(getattr(cls, "kv_bytes_per_token", 0) or 0)
        if not kv_bpt:
            return base
        eff = getattr(cfg, "effective", None)

        def _get(name: str, d: Any = None) -> Any:
            if callable(eff):
                try:
                    return eff(name)
                except Exception:
                    return d
            return getattr(cfg, name, d)

        ctx = int(_get("llm_ctx", 0) or cls.context_len or 0)
        ctype = str(_get("llm_kv_cache_type", "") or "").lower()
        bits = int(_get("llm_kv_bits", 0) or 0)
        if ctype.startswith("q4") or ctype.startswith("iq4") or ctype == "mxfp4":
            q = 0.25
        elif ctype == "q8_0":
            q = 0.5
        elif bits:
            q = bits / 16.0
        else:
            q = 1.0
        return base + ctx * kv_bpt * q / 1e6

    @classmethod
    def vram_need_mb(cls, cfg: Any) -> float:
        """VRAM peak for queue admission: the managed server parks weights
        plus the KV pool on the GPU (llama.cpp -ngl / MLX full residency),
        so the host-RAM admission estimate doubles as the VRAM need."""
        return cls.admission_mem_mb(cfg)

    @classmethod
    def per_request_ctx(cls, cfg: Any, served: int) -> int:
        """The completion budget a single request may rely on — what
        ``/v1/models`` reports as context_len and what the proxy clamps an
        uncapped ``max_tokens`` to.

        Default: the served window itself (vLLM's --max-model-len is a
        real per-request bound — the engine preempts/reshares KV
        dynamically instead of slicing). llama.cpp overrides: its -c is a
        shared/statically-split pool, so the guarantee is ctx//parallel."""
        return served

    # -- instance lifecycle ------------------------------------------------ #

    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg
        self._loaded = False
        self._proc: subprocess.Popen | None = None
        self._log_fp: Any = None
        self._served_id: str = ""
        self.port: int | None = None

    @property
    def loaded(self) -> bool:
        return self._loaded and self._proc is not None and self._proc.poll() is None

    def server_argv(self, port: int) -> list[str]:
        """Command line that starts the OpenAI-compatible server on `port`."""
        raise NotImplementedError

    def server_env(self) -> dict[str, str]:
        """Extra env vars for the managed subprocess (merged over os.environ
        in load()). Default: none — adapters override for backend-specific
        env knobs (e.g. mlx_vlm's APC_ENABLED)."""
        return {}

    def ready_paths(self) -> tuple[str, ...]:
        """Endpoints polled until one responds (any status < 500 = up)."""
        return ("/v1/models", "/health")

    def load(self) -> None:
        """Spawn the server subprocess and wait for readiness (bounded by
        cfg.llm_load_timeout_s). Failure kills the child before raising —
        except the one transient class worth retrying in place: the child
        dying early inside a memory-contention window (typically a restart
        race — the predecessor's VRAM is still being reclaimed while the new
        server already spawns). Genuine load failures (bad flags, missing
        weights, wrong binary) fail fast as before; the retry gate below
        requires BOTH the structural evidence (child exited) and the memory
        signature in the child's own log tail, so no honest failure is ever
        delayed by the backoff."""
        if self.loaded:
            return
        retries = int(getattr(self.cfg, "llm_load_transient_retries", 2) or 0)
        log_path = Path(self.cfg.job_dir) / f"llm-{self.id}.log"
        for attempt in range(retries + 1):
            try:
                self._spawn_once(log_path)
                return
            except Exception:
                if attempt < retries and self._died_in_memory_contention(log_path):
                    delay = 10.0 * (attempt + 1)
                    log.warning(
                        "llm.load.transient_retry",
                        model=self.id,
                        attempt=attempt + 1,
                        delay_s=delay,
                    )
                    time.sleep(delay)
                    continue
                raise

    @staticmethod
    def _died_in_memory_contention(log_path: Path) -> bool:
        """The contention signature: the child's own log tail carries a
        memory-pressure line. This gate is reached on early-exit AND on
        readiness-timeout — both are worth exactly one bounded retry when
        memory is the evidenced cause, and both correctly refuse it when the
        log says anything else (a slow box is not a contention window). The
        torch/vllm wording has been stable for years; ggml says the same in
        fewer bytes."""
        try:
            with open(log_path, "rb") as fh:
                fh.seek(0, 2)
                size = fh.tell()
                fh.seek(max(0, size - 8192))
                tail = fh.read().decode(errors="replace").lower()
        except Exception:
            return False
        return "out of memory" in tail or "insufficient memory" in tail

    def _spawn_once(self, log_path: Path) -> None:
        """One spawn+wait cycle. Failure kills the child before raising."""
        port = free_port()
        argv = self.server_argv(port)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log.info("llm.load.start", model=self.id, port=port, argv=" ".join(argv))
        # the handle must outlive load() — closed in unload(), no ctx manager
        self._log_fp = log_path.open("ab")
        try:
            self._proc = subprocess.Popen(
                argv,
                stdout=self._log_fp,
                stderr=subprocess.STDOUT,
                env={**os.environ, **self.server_env()},
                start_new_session=True,  # own process group → killpg on unload
                preexec_fn=_orphan_guard_preexec(),
            )
        except Exception:
            with contextlib.suppress(Exception):
                self._log_fp.close()
            self._log_fp = None
            raise
        self.port = port
        _registry_update(self.cfg.job_dir, self._proc.pid, self.id)
        try:
            self._wait_ready(log_path)
        except Exception:
            self.unload()
            raise
        self._loaded = True
        log.info("llm.load.ready", model=self.id, port=port, served=self._served_id)

    def _wait_ready(self, log_path: Path) -> None:
        timeout = float(getattr(self.cfg, "llm_load_timeout_s", 300) or 300)
        deadline = time.monotonic() + timeout
        assert self._proc is not None and self.port is not None
        while time.monotonic() < deadline:
            rc = self._proc.poll()
            if rc is not None:
                raise RuntimeError(
                    f"llm '{self.id}' server exited early (rc={rc}); see {log_path}"
                )
            if self._probe_ready():
                return
            time.sleep(0.5)
        raise TimeoutError(
            f"llm '{self.id}' not ready within {timeout:.0f}s; see {log_path}"
        )

    def _probe_ready(self) -> bool:
        """One poll round over ready_paths(). Any HTTP response (even 4xx)
        proves the server is up; connection refused means keep waiting.
        A parseable /v1/models body also captures the served model id."""
        assert self.port is not None
        for path in self.ready_paths():
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}")
                with urllib.request.urlopen(req, timeout=2) as r:
                    if path == "/v1/models" and r.status == 200:
                        with contextlib.suppress(Exception):
                            items = json.loads(r.read().decode()).get("data") or []
                            ids = [
                                str(m["id"])
                                for m in items
                                if isinstance(m, dict) and m.get("id")
                            ]
                            if ids:
                                # mlx_vlm lists every cached HF repo, not just
                                # the served one — prefer the id matching this
                                # adapter's repo, else fall back to the first
                                # (llama.cpp derives its id from the .gguf path)
                                self._served_id = (
                                    self.hf_repo if self.hf_repo in ids else ids[0]
                                )
                    if r.status < 500:
                        return True
            except urllib.error.HTTPError as e:
                if e.code < 500:  # endpoint missing/method odd — still alive
                    return True
            except Exception:
                continue
        return False

    def unload(self) -> None:
        """Terminate the server process group: SIGTERM, SIGKILL after grace."""
        proc = self._proc
        self._loaded = False
        self._proc = None
        self.port = None
        self._served_id = ""
        if proc is not None:
            _registry_update(self.cfg.job_dir, proc.pid, self.id, remove=True)
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)  # start_new_session → pgid == pid
            except (ProcessLookupError, PermissionError, OSError):
                with contextlib.suppress(Exception):
                    proc.terminate()
            try:
                proc.wait(timeout=_TERM_GRACE_S)
            except subprocess.TimeoutExpired:
                log.warning("llm.unload.kill", model=self.id, pid=proc.pid)
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    with contextlib.suppress(Exception):
                        proc.kill()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=_TERM_GRACE_S)
        if self._log_fp is not None:
            with contextlib.suppress(Exception):
                self._log_fp.close()
            self._log_fp = None
        log.info("llm.unload", model=self.id)

    def base_url(self) -> str:
        """OpenAI API root of the managed server (…/v1)."""
        if self.port is None:
            raise RuntimeError(f"llm '{self.id}' is not loaded")
        return f"http://127.0.0.1:{self.port}/v1"

    def served_model_id(self) -> str:
        """Model name the inner server expects in request bodies.

        Prefer the id the live server reported via GET /v1/models (llama.cpp
        in particular derives it from the .gguf path); fall back to the HF
        repo / adapter id for servers that don't list one.
        """
        return self._served_id or self.hf_repo or self.id
