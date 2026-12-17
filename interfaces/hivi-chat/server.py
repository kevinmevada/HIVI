"""HIVI control + chat UI. Routes models to Colibrì or llama.cpp automatically.

Model router: a chat request whose ``model`` names a role or alias from
configs/model_roles.yaml (or a registry id) makes HIVI load that model first,
after in-flight requests finish. Embedding and rerank requests go to their own
side services (aux_services.py) and never disturb the chat model.
"""
from __future__ import annotations

import argparse
import asyncio
import codecs
import json
import os
import re
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import auto_context
import aux_services
import backups
import chat_history
import chat_recovery
import cloud_chat
import context_budget
import gpu_doctor
import httpx
import image_gen
import image_server
import key_vault
import long_answers
import memory_consolidation
import memory_engine
import model_router
import pasted
import skill_finder
import personal_memory as pm
import skills
import soul
import sqlite_safety
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from haie import plan_request
from haie.adapters import consistent_thinking
from hivi_paths import paths
from registry import (
    EMBEDDING,
    RERANKER,
    ModelEntry,
    get_model,
    is_uncensored,
    models_as_dicts,
    set_engine_pin,
)
from runtime import (
    BACKEND_BASE,
    STATE,
    SWITCH_LOCK,
    backend_model_name,
    context_for,
    note_speed,
    note_switch_wait,
    select_model,
    slot_for,
    status_dict,
    stop_runtime,
)

from routing import select_model as route_model

HERE = Path(__file__).resolve().parent


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    backups.start_scheduler()
    _wire_consolidator()
    if os.environ.get("HIVI_CONSOLIDATE", "1") != "0":
        memory_consolidation.CONSOLIDATOR.start()
    yield
    memory_engine.EXTRACTOR.cancel()
    await memory_consolidation.CONSOLIDATOR.stop()
    await _close_backend_client()
    await asyncio.to_thread(image_server.SERVER.stop)
    # Side services are HIVI-owned processes; don't leave them running.
    await asyncio.to_thread(aux_services.stop_all)


app = FastAPI(title="HIVI", lifespan=_lifespan)


class _MemoryEditsRefreshProfiles:
    """Edits on the memory screen reach open chats on their next message.

    Plain ASGI (not @app.middleware) so streamed chat replies pass straight through.
    """

    def __init__(self, inner) -> None:
        self.inner = inner

    async def __call__(self, scope, receive, send) -> None:
        if (scope["type"] == "http" and scope.get("method") != "GET"
                and str(scope.get("path", "")).startswith("/api/memory")):
            _PROFILES.clear()
        await self.inner(scope, receive, send)


app.add_middleware(_MemoryEditsRefreshProfiles)

_LOOPBACK = ("127.0.0.1", "localhost", "[::1]", "::1")


def _host_name(value: str) -> str:
    """'127.0.0.1:7860' -> '127.0.0.1'; '[::1]:7860' -> '[::1]'."""
    value = value.strip().lower()
    if value.startswith("["):
        return value[: value.find("]") + 1] if "]" in value else value
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def _allowed_hosts() -> set[str]:
    extra = os.environ.get("HIVI_ALLOWED_HOSTS", "")
    return set(_LOOPBACK) | {h.strip().lower() for h in extra.split(",") if h.strip()}


class _LocalOnly:
    """Only this PC's own pages and programs may use HIVI.

    Any website the user visits can send requests to 127.0.0.1. Without this, a
    page could add or wipe memories, delete chats, run the GPU, or, through DNS
    rebinding (a hostile domain that resolves to 127.0.0.1), read everything HIVI
    stores. So: the Host header must name this machine (stops rebinding), and a
    request that changes anything is refused when a browser says it comes from
    another site (Origin / Sec-Fetch-Site). Programs that send no Origin (curl,
    editors, other local tools using the OpenAI endpoint) keep working.
    HIVI_ALLOWED_HOSTS adds names, e.g. a LAN address when serving with --host.
    """

    def __init__(self, inner) -> None:
        self.inner = inner

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.inner(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        allowed = _allowed_hosts()
        reason = None
        if _host_name(headers.get("host", "")) not in allowed:
            reason = "unknown Host"
        elif scope.get("method") not in ("GET", "HEAD", "OPTIONS"):
            origin = headers.get("origin")
            if origin is not None:
                host = origin.split("://", 1)[-1] if "://" in origin else ""
                if origin == "null" or _host_name(host) not in allowed:
                    reason = "cross-site request"
            elif headers.get("sec-fetch-site") == "cross-site":
                reason = "cross-site request"
        if reason is None:
            await self.inner(scope, receive, send)
            return
        body = json.dumps({"detail": f"refused: {reason}"}).encode("utf-8")
        await send({"type": "http.response.start", "status": 403,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


app.add_middleware(_LocalOnly)
_TIMEOUT = httpx.Timeout(600.0, connect=30.0)

# One pooled client for every call to the local backend. A new client per request
# cost ~7 ms to build (TLS context, transport) plus a fresh TCP connect, on every
# chat message, read-ahead and memory call. Connections are kept alive briefly and
# dropped by httpcore if the backend restarted. Bound to the running event loop.
_BACKEND_CLIENT: dict[str, Any] = {"key": None, "client": None}


def _backend_client() -> httpx.AsyncClient:
    key = (asyncio.get_running_loop(), httpx.AsyncClient)
    client = _BACKEND_CLIENT["client"]
    if client is None or _BACKEND_CLIENT["key"] != key or getattr(client, "is_closed", False):
        client = httpx.AsyncClient(
            timeout=_TIMEOUT,
            # No cap on open connections (as before: long streams never queue);
            # only the idle ones kept for reuse are limited.
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=8,
                                keepalive_expiry=5.0),
        )
        _BACKEND_CLIENT.update(key=key, client=client)
    return client


async def _close_backend_client() -> None:
    client, _BACKEND_CLIENT["client"] = _BACKEND_CLIENT["client"], None
    _BACKEND_CLIENT["key"] = None
    if client is not None and hasattr(client, "aclose"):
        try:
            await client.aclose()
        except Exception:  # noqa: BLE001 - shutting down
            pass


_HAIE_EXPOSE = (
    "X-HIVI-HAIE-Path, X-HIVI-HAIE-Intents, X-HIVI-HAIE-Complexity, "
    "X-HIVI-HAIE-Deliverable, X-HIVI-HAIE-Reasoning, X-HIVI-HAIE-Length, "
    "X-HIVI-HAIE-Temp, X-HIVI-HAIE-Max-Tokens, X-HIVI-HAIE-Think, "
    "X-HIVI-Adaptive-Bucket, X-HIVI-Adaptive-Temp, "
    "X-HIVI-Adaptive-Max-Tokens, X-HIVI-Adaptive-Think, "
    "X-HIVI-Memory, X-HIVI-Mood, X-HIVI-Recalled, X-HIVI-Context, "
    "X-HIVI-Context-Dropped, X-HIVI-Context-Thinking, X-HIVI-Context-Too-Long, "
    "X-HIVI-Context-Slid"
)
# How long a memory (Hindsight) request may wait for a model switch to finish,
# and how long a switch waits for in-flight memory requests before proceeding.
_MEMORY_WAIT_S = float(os.environ.get("HIVI_MEMORY_WAIT_S", "600"))
_MEMORY_DRAIN_S = float(os.environ.get("HIVI_MEMORY_DRAIN_S", "120"))
# Router-triggered switches: how long a request may wait for its model, and how
# long a switch waits for other agents' in-flight generations to finish.
_SWITCH_WAIT_S = float(os.environ.get("HIVI_SWITCH_WAIT_S", "900"))
_SWITCH_DRAIN_S = float(os.environ.get("HIVI_SWITCH_DRAIN_S", "600"))
# A memory call cut off by a switch is resent this many times.
_MEMORY_RETRIES = int(os.environ.get("HIVI_MEMORY_RETRIES", "2"))

# Live GPU readings: a fresh nvidia-smi sample at most every 1.5 s. A request never
# waits behind a probe once there is a reading: it gets the last one (with its age)
# while the refresh runs in the background.
_FAST_PROBE_TTL = 1.5
_SLOW_PROBE_TTL = 60.0
_FAST_PROBE_TIMEOUT = 6.0
_SLOW_PROBE_TIMEOUT = 75.0
# The first slow probe (llama-server --list-devices) gets this long before the
# response goes out without its warnings; they appear on a later poll.
_SLOW_FIRST_WAIT = 2.0
# A GPU reading this old is still shown if nvidia-smi hiccups, marked stale.
_GPU_KEEP_S = 30.0
_FAST_WAIT = 1.2
_FAST_CACHE = {"at": 0.0, "value": None, "gpu_at": 0.0, "gpu_wall": None}
_SLOW_CACHE = {"at": 0.0, "key": None, "value": None}
_PROBE_TASKS: dict[str, asyncio.Task] = {}
_IMAGE_ID = re.compile(r"^[A-Za-z0-9_-]{16,64}\.png$")


class BackendGate:
    """Keeps memory traffic and model switches from stepping on each other.

    Hindsight shares the one local backend with chat. Without coordination a
    model switch kills the backend mid-extraction and the retain fails. With the
    gate, requests that arrive during a switch wait for the new model instead of
    hitting a dead port.

    Foreground requests (chat, agents) are waited for. Background requests
    (Hindsight memory) are not: a switch cuts them off and the memory proxy
    retries them on the new model, so a click on "Load" never sits behind a
    minute of memory extraction. ``generation`` changes on every switch, which is
    how a failed background request knows it was cut off rather than broken.
    """

    def __init__(self) -> None:
        self._open = asyncio.Event()
        self._open.set()
        self._idle = asyncio.Event()  # no foreground requests in flight
        self._idle.set()
        self._fg = 0
        self._bg = 0
        self.generation = 0

    @property
    def inflight(self) -> int:
        return self._fg + self._bg

    @property
    def foreground(self) -> int:
        return self._fg

    @property
    def background(self) -> int:
        return self._bg

    @property
    def is_open(self) -> bool:
        return self._open.is_set()

    def close(self) -> None:
        self.generation += 1
        self._open.clear()

    def open(self) -> None:
        self._open.set()

    async def wait_idle(self, timeout: float) -> bool:
        """Wait for foreground requests only; background ones are retried later."""
        try:
            await asyncio.wait_for(self._idle.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def enter(self, timeout: float, *, background: bool = False) -> bool:
        try:
            await asyncio.wait_for(self._open.wait(), timeout)
        except asyncio.TimeoutError:
            return False
        if background:
            self._bg += 1
        else:
            self._fg += 1
            self._idle.clear()
        return True

    def leave(self, *, background: bool = False) -> None:
        if background:
            self._bg = max(0, self._bg - 1)
            return
        self._fg = max(0, self._fg - 1)
        if self._fg == 0:
            self._idle.set()


GATE = BackendGate()


def _current_is_uncensored() -> bool:
    """Loaded model is an uncensored build (abliterated / heretic / HauhauCS)."""
    if not STATE.model_id:
        return False
    try:
        entry = get_model(STATE.model_id)
    except Exception:
        entry = None
    if entry is not None:
        return bool(entry.uncensored)
    return is_uncensored(STATE.model_id)


def _adapt_chat_body(raw: bytes, *, log: bool = True) -> tuple[bytes, dict[str, str]]:
    # Blocking (may call the backend for semantic classify) — run via to_thread.
    """HAIE: fast-path or semantic classify, then inject dynamic sampling params."""
    extra: dict[str, str] = {}
    try:
        body = json.loads(raw.decode("utf-8"))
    except Exception:
        return raw, extra
    if not isinstance(body, dict):
        return raw, extra
    adapted, meta = plan_request(
        body,
        engine=STATE.engine,
        backend_base=BACKEND_BASE,
        model_id=STATE.model_id,
        uncensored=_current_is_uncensored(),
        log=log,
    )
    extra = meta.to_headers()
    return json.dumps(adapted).encode("utf-8"), extra


# The UI files change with every HIVI update. Without this header, the desktop app's window
# (which keeps a cache between launches) can keep showing an old home page. "no-cache" still
# lets it reuse a file when the server confirms it hasn't changed, so this costs almost nothing.
_NO_CACHE = {"Cache-Control": "no-cache"}



@app.get("/")
def index():
    return FileResponse(HERE / "index.html", headers=_NO_CACHE)


_ZIP_MAX_BYTES = 50 * 1024 * 1024


def _safe_zip_name(name: str) -> str | None:
    """A relative path inside the zip; None for anything that could escape it."""
    parts = [p for p in str(name or "").replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts or any(p == ".." or ":" in p for p in parts):
        return None
    return "/".join(parts)[:200]


@app.post("/api/files/zip")
async def api_files_zip(request: Request):
    """The files of one answer as a .zip (the "Download all" button)."""
    import io
    import zipfile

    try:
        data = await request.json()
    except ValueError as e:
        raise HTTPException(400, "expected JSON") from e
    files = data.get("files") if isinstance(data, dict) else None
    if not isinstance(files, list) or not files:
        raise HTTPException(400, "no files")
    buf = io.BytesIO()
    total = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files[:200]:
            if not isinstance(f, dict):
                continue
            name = _safe_zip_name(f.get("name", ""))
            content = f.get("content")
            if not name or not isinstance(content, str):
                continue
            raw = content.encode("utf-8")
            total += len(raw)
            if total > _ZIP_MAX_BYTES:
                raise HTTPException(413, "files too large")
            zf.writestr(name, raw)
    if not total:
        raise HTTPException(400, "no valid files")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="hivi-files.zip"'})


@app.get("/api/models")
def api_models(kind: str = "chat"):
    """Chat models by default; ?kind=embedding|reranker|all for the rest.

    Each model also says the window HIVI runs it with (run_ctx, from runtime.context_for).
    """
    out = models_as_dicts(None if kind == "all" else kind)
    for m in out:
        entry = get_model(m["id"])
        m["run_ctx"] = context_for(entry) if entry else None
    return {"models": out}


@app.get("/api/roles")
async def api_roles():
    """What each agent role / alias in configs/model_roles.yaml resolves to."""
    return await asyncio.to_thread(model_router.describe)


@app.get("/api/gpu")
async def api_gpu():
    """GPU health: CUDA build, power, throttling, who holds VRAM (see gpu_doctor.py)."""
    return (await asyncio.to_thread(gpu_doctor.collect)).to_dict()


@app.get("/api/aux")
async def api_aux():
    return aux_services.status_all()


@app.post("/api/aux/stop")
async def api_aux_stop():
    await asyncio.to_thread(aux_services.stop_all)
    return aux_services.status_all()


@app.post("/api/route")
async def api_route(request: Request):
    body = await request.json()
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise HTTPException(400, "prompt must be a non-empty string")
    has_image = bool(body.get("has_image"))
    decision = await asyncio.to_thread(route_model, prompt, has_image=has_image)
    return {
        "model": None if decision.model is None else {
            "id": decision.model.id,
            "name": decision.model.name,
            "engine": decision.model.engine,
            "params": decision.model.params,
            "quant": decision.model.quant,
        },
        "task": decision.classification.task,
        "complexity": decision.classification.complexity,
        "score": decision.score,
        "reason": decision.reason,
    }


# --------------------------------------------------------------------------- #
# Image generation: GPU handoff between the chat model and the image model
# --------------------------------------------------------------------------- #
#
# One 8 GB card holds either the chat model or the image model. For a render the
# chat model is *parked*: stopped while SWITCH_LOCK is held for the whole render,
# so no chat request, agent or picker click can load a model onto the GPU under
# sd-cli (that collision is what froze chat after images). The lock is released
# when the render ends, the image is shown at once, and the chat model reloads in
# the background after a short delay (a quick Regenerate skips the reload) or
# immediately when a chat message needs it.

class _ImageGpu:
    def __init__(self) -> None:
        self.busy = False                 # a render owns the GPU
        self.parked: str | None = None    # chat model to bring back
        self.reload_at: float | None = None
        self.reloading = False
        self.reload_error: str | None = None
        self._timer: asyncio.Task | None = None
        self._reload_task: asyncio.Task | None = None

    def cancel_timer(self) -> None:
        if self._timer and not self._timer.done():
            self._timer.cancel()
        self._timer = None
        self.reload_at = None

    def schedule_reload(self, delay: float) -> None:
        self.cancel_timer()
        if not self.parked:
            return
        self.reload_at = time.monotonic() + delay

        async def later() -> None:
            await asyncio.sleep(delay)
            await self.reload_now()

        self._timer = asyncio.get_running_loop().create_task(later())

    async def reload_now(self) -> None:
        """Bring the parked chat model back (shared by the timer and chat requests)."""
        self.cancel_timer()
        if self._reload_task and not self._reload_task.done():
            await asyncio.shield(self._reload_task)
            return
        if not self.parked or self.busy:
            return
        self._reload_task = asyncio.get_running_loop().create_task(self._reload())
        await asyncio.shield(self._reload_task)

    async def _reload(self) -> None:
        model_id = self.parked
        model = await asyncio.to_thread(get_model, model_id) if model_id else None
        if model is None:
            self.parked = None
            return
        if _is_loaded(model):
            self.parked = None
            return
        self.reloading = True
        self.reload_error = None
        try:
            acquired = await asyncio.to_thread(SWITCH_LOCK.acquire, True, 300)
            if not acquired:
                self.reload_error = "timed out waiting for the GPU"
                return
            try:
                if _is_loaded(model):
                    self.parked = None
                    return
                # The image weights leave RAM and VRAM before the chat model returns.
                await asyncio.to_thread(image_server.SERVER.stop)
                GATE.close()
                try:
                    await GATE.wait_idle(_SWITCH_DRAIN_S)
                    state = await asyncio.to_thread(select_model, model)
                finally:
                    GATE.open()
            finally:
                SWITCH_LOCK.release()
            if state.status == "ready":
                self.parked = None
            else:
                self.reload_error = state.detail or "reload failed"
                self.parked = None  # don't loop; the UI shows the error and Load works as usual
        finally:
            self.reloading = False

    def status(self) -> dict[str, Any]:
        left = None if self.reload_at is None else max(0, round(self.reload_at - time.monotonic()))
        return {"busy": self.busy, "parked": self.parked, "reload_in_s": left,
                "reloading": self.reloading, "reload_error": self.reload_error}


IMAGE_GPU = _ImageGpu()


async def _enhance_prompt(job: image_gen.Job) -> None:
    """Turn a short request into a detailed prompt: the chat model when it is up,
    simple rules otherwise (it may be parked from the previous image)."""
    if not image_gen.enhance_enabled() or not image_gen.needs_enhancing(job.prompt):
        job.prompt_source = "as typed"
        return
    job._set("enhancing", "Writing a detailed prompt", 4)
    t0 = time.perf_counter()
    better = None
    if STATE.status == "ready" and STATE.model_id and not IMAGE_GPU.parked:
        if await GATE.enter(10):
            try:
                payload = {
                    "model": backend_model_name() or "local",
                    "messages": [{"role": "system", "content": image_gen.ENHANCE_SYSTEM},
                                 {"role": "user", "content": job.prompt}],
                    "temperature": 0.7, "max_tokens": 600, "stream": False,
                    # Thinking off on both engines: Colibrì reads the top-level flag,
                    # llama.cpp the template kwarg. Thinking would eat the token budget.
                    "enable_thinking": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "reasoning_effort": "low",
                }
                payload = _fix_thinking_obj(payload)
                async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=3.0)) as client:
                    r = await client.post(f"{BACKEND_BASE}/v1/chat/completions", json=payload)
                if r.status_code < 400:
                    msg = ((r.json().get("choices") or [{}])[0].get("message") or {})
                    text = msg.get("content") or ""
                    better = image_gen.clean_enhanced(text if isinstance(text, str) else "", job.prompt)
                else:
                    print(f"HIVI image: prompt rewrite failed: HTTP {r.status_code} {r.text[:200]}")
            except (httpx.HTTPError, ValueError) as e:
                print(f"HIVI image: prompt rewrite failed: {e}")
            finally:
                GATE.leave()
    if better:
        job.prompt_used, job.prompt_source = better, "chat model"
    else:
        job.prompt_used, job.prompt_source = image_gen.polish_prompt(job.prompt), "rules"
    job.timings["prompt_s"] = time.perf_counter() - t0


def _park_chat_model() -> None:
    """Stop the chat model; caller holds SWITCH_LOCK."""
    if STATE.model_id and IMAGE_GPU.parked is None:
        IMAGE_GPU.parked = STATE.model_id
    if STATE.model_id:
        stop_runtime()


async def _run_image_job(job: image_gen.Job) -> None:
    IMAGE_GPU.cancel_timer()
    job.started_at = time.time()
    await _enhance_prompt(job)
    if job._cancel:
        job._set("cancelled", "Cancelled", 0)
        job.finished_at = time.time()
        return
    setup = await asyncio.to_thread(image_gen.discover)
    job._set("preparing", "Preparing the GPU", 8)
    t0 = time.perf_counter()
    acquired = await asyncio.to_thread(SWITCH_LOCK.acquire, True, 300)
    if not acquired:
        job.error = "the GPU is busy loading a model; try again in a moment"
        job._set("failed", "Failed", 0)
        job.finished_at = time.time()
        return
    IMAGE_GPU.busy = True
    GATE.close()
    try:
        await GATE.wait_idle(_SWITCH_DRAIN_S)
        if setup.unload_chat:
            await asyncio.to_thread(_park_chat_model)
        job.timings["prepare_s"] = time.perf_counter() - t0
        await asyncio.to_thread(image_gen.run_job, job)
    finally:
        IMAGE_GPU.busy = False
        GATE.open()
        SWITCH_LOCK.release()
        if IMAGE_GPU.parked:
            IMAGE_GPU.schedule_reload(image_gen.reload_delay_s())


@app.get("/api/images/status")
async def api_images_status():
    out = await asyncio.to_thread(image_gen.status)
    setup = await asyncio.to_thread(image_gen.discover)
    binary = image_server.server_binary(setup)
    out["server"] = {**image_server.SERVER.status(), "available": bool(binary and image_server.enabled()),
                     "binary": str(binary) if binary else None}
    out["low_vram_mode"] = image_gen.learned_low_vram()
    return out


@app.get("/api/images/gallery")
async def api_images_gallery(limit: int = 60):
    return {"images": await asyncio.to_thread(image_gen.list_images, max(1, min(500, limit)))}


@app.post("/api/images/generate")
async def api_images_generate(request: Request):
    body = await request.json()
    prompt = body.get("prompt") if isinstance(body, dict) else None
    if not isinstance(prompt, str) or not prompt.strip():
        raise HTTPException(400, "prompt must be a non-empty string")
    try:
        setup = image_gen.discover()
        prof = image_gen.profile_for(setup.model, setup.lora)
        aspect = str(body.get("aspect") or "")
        default_w, default_h = image_gen.ASPECTS.get(aspect, prof.size)
        width = int(body.get("width") or default_w)
        height = int(body.get("height") or default_h)
        steps = int(body.get("steps") or prof.steps)
        seed = body.get("seed")
        seed = int(seed) if seed not in (None, "") else None
    except (TypeError, ValueError):
        raise HTTPException(400, "width, height, steps and seed must be numeric") from None
    if not image_gen.valid_size(width, height):
        raise HTTPException(400, "width and height must be multiples of 32 between 512 and 1536 "
                                 "(at most 1536×1024 pixels)")
    if steps < 1 or steps > image_gen.MAX_STEPS:
        raise HTTPException(400, f"steps must be between 1 and {image_gen.MAX_STEPS}")
    if len(prompt.strip()) > 2000:
        raise HTTPException(400, "prompt must be 2000 characters or fewer")
    setup = await asyncio.to_thread(image_gen.status)
    if not setup["ready"]:
        raise HTTPException(503, "; ".join(setup["missing"]))
    job = image_gen.new_job(prompt.strip(), width=width, height=height, steps=steps, seed=seed,
                            aspect=aspect)
    asyncio.get_running_loop().create_task(_run_image_job(job))
    return job.to_dict()


@app.get("/api/images/jobs/{job_id}")
async def api_images_job(job_id: str):
    job = image_gen.get_job(job_id)
    if job is None:
        raise HTTPException(404, "no such job")
    return job.to_dict()


@app.post("/api/images/jobs/{job_id}/cancel")
async def api_images_job_cancel(job_id: str):
    job = image_gen.get_job(job_id)
    if job is None:
        raise HTTPException(404, "no such job")
    job.cancel()
    return job.to_dict()


@app.get("/api/images/{filename}")
async def api_image(filename: str):
    if not _IMAGE_ID.fullmatch(filename):
        raise HTTPException(404, "image not found")
    image = paths.data_root() / "images" / filename
    if not image.is_file():
        raise HTTPException(404, "image not found")
    return FileResponse(image, media_type="image/png", headers=_NO_CACHE)


@app.get("/api/status")
async def api_status():
    out = await asyncio.to_thread(status_dict)
    out["memory_inflight"] = GATE.background
    out["chat_inflight"] = GATE.foreground
    img = IMAGE_GPU.status()
    out["image"] = img
    if img["busy"]:
        out["status"] = "drawing"
        out["detail"] = "Drawing an image · chat resumes when it finishes"
    elif img["parked"] and not out.get("model_id"):
        model = await asyncio.to_thread(get_model, img["parked"])
        name = model.name if model else img["parked"]
        out["model_id"] = img["parked"]       # keeps the picker and Send working
        if img["reloading"]:
            out["status"] = "loading"
            out["detail"] = f"Bringing {name} back"
        else:
            out["status"] = "paused"
            secs = img["reload_in_s"]
            out["detail"] = f"{name} paused for images" + (f" · back in {secs}s" if secs else "")
    elif img["reload_error"] and not out.get("model_id"):
        out["detail"] = f"Chat model did not come back after the image: {img['reload_error']}"
    return out


def _probe_task(name: str, make) -> asyncio.Task:
    """One running probe per kind, shared by every request that needs it."""
    task = _PROBE_TASKS.get(name)
    if task is None or task.done() or task.get_loop() is not asyncio.get_running_loop():
        task = asyncio.get_running_loop().create_task(make())
        _PROBE_TASKS[name] = task
    return task


async def _run_fast_probe() -> None:
    try:
        value = await asyncio.wait_for(
            asyncio.to_thread(gpu_doctor.collect_fast),
            timeout=_FAST_PROBE_TIMEOUT,
        )
    except Exception:  # noqa: BLE001 - a failed probe must not fail /api/health
        value = None
    now = time.monotonic()
    previous = _FAST_CACHE["value"] or {}
    if value is None or not value.get("gpu"):
        # nvidia-smi can miss a beat under heavy load: keep the last GPU reading for
        # a while (marked stale) instead of blanking the chip.
        kept = previous.get("gpu")
        gpu_at = _FAST_CACHE.get("gpu_at", 0.0)
        if kept and now - gpu_at < _GPU_KEEP_S:
            value = dict(value or {})
            value["gpu"] = kept
            value.setdefault("processes", previous.get("processes") or [])
            value.setdefault("system", previous.get("system") or {})
            _FAST_CACHE.update(at=now, value=value, gpu_wall=_FAST_CACHE.get("gpu_wall"))
            return
        _FAST_CACHE.update(at=now, value=value, gpu_at=0.0, gpu_wall=None)
        return
    _FAST_CACHE.update(at=now, value=value, gpu_at=now, gpu_wall=time.time())


async def _cached_fast_probe() -> dict | None:
    fresh = time.monotonic() - _FAST_CACHE["at"] < _FAST_PROBE_TTL
    if fresh:
        return _FAST_CACHE["value"]
    task = _probe_task("fast", _run_fast_probe)
    if _FAST_CACHE["at"] == 0.0:
        # Nothing to show yet: wait for the first reading.
        await asyncio.shield(task)
    else:
        # A normal reading takes well under a second; if nvidia-smi is slow right
        # now, answer with the last reading and let the probe finish on its own.
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=_FAST_WAIT)
        except TimeoutError:
            pass
    return _FAST_CACHE["value"]


async def _run_slow_probe(key) -> None:
    try:
        value = await asyncio.wait_for(
            asyncio.to_thread(gpu_doctor.collect_slow),
            timeout=_SLOW_PROBE_TIMEOUT,
        )
    except Exception:  # noqa: BLE001 - a failed probe must not fail /api/health
        value = None
    _SLOW_CACHE.update(at=time.monotonic(), key=key, value=value)


async def _cached_slow_probe() -> dict | None:
    key = (STATE.model_id, STATE.engine)
    if (_SLOW_CACHE["key"] == key
            and time.monotonic() - _SLOW_CACHE["at"] < _SLOW_PROBE_TTL):
        return _SLOW_CACHE["value"]
    # Slow probes (llama-server --list-devices, power APIs) refresh in the
    # background; the live GPU readings never wait for them.
    task = _probe_task("slow", lambda: _run_slow_probe(key))
    if _SLOW_CACHE["at"] == 0.0:
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=_SLOW_FIRST_WAIT)
        except TimeoutError:
            pass
    return _SLOW_CACHE["value"]


def _warning_text(finding: dict) -> tuple[str, str] | None:
    text = str(finding.get("text", ""))
    lower = text.lower()
    if "nvidia-smi did not answer" in lower:
        return None
    if "not found at" in lower:
        return None
    if "not a cuda build" in lower or "no gpu at all" in lower:
        return "red", "This llama.cpp build is CPU-only"
    if "on battery" in lower:
        return "amber", "On battery"
    if "power limit is" in lower:
        return "amber", "GPU is power-limited"
    if "held back right now" in lower:
        return "amber", "GPU is being throttled"
    if "gpu at" in lower:
        return "red", "GPU is too hot"
    if "windows power mode" in lower:
        return "amber", "Windows power mode may limit performance"
    if "other programs are on" in lower:
        return "amber", "Other programs are using GPU memory"
    if "vram is unused" in lower:
        return "amber", text.split(". ", 1)[0]
    if finding.get("level") in ("bad", "warn"):
        return ("red" if finding["level"] == "bad" else "amber"), text
    return None


def _health_warnings(fast: dict, slow: dict, model: dict, speed: dict | None) -> list[dict]:
    gpu = fast.get("gpu")
    devices = slow.get("devices") or []
    report = gpu_doctor.Report(
        llama_server=slow.get("llama_server", ""),
        devices=devices,
        gpu=gpu,
        processes=fast.get("processes") or [],
        battery=slow.get("battery"),
        power_plan=slow.get("power_plan"),
    )
    findings = gpu_doctor.diagnose(
        report,
        llama_found=bool(slow.get("llama_found")),
        devices_ran=bool(slow.get("devices_ran")),
    )
    warnings: list[dict] = []
    for finding in findings:
        item = _warning_text(finding)
        if item:
            level, text = item
            if not any(w["text"] == text for w in warnings):
                warnings.append({"level": level, "text": text})

    if gpu:
        total = gpu.get("vram_total_mib") or 0
        used = gpu.get("vram_used_mib") or 0
        if total and used / total >= 0.95:
            warnings.append({"level": "red", "text": "VRAM is at least 95% full"})
        elif total and used / total >= 0.85:
            warnings.append({"level": "amber", "text": "VRAM is at least 85% full"})
        temp = gpu.get("temp_c") or 0
        if temp >= 87 and not any(w["text"] == "GPU is too hot" for w in warnings):
            warnings.append({"level": "red", "text": "GPU is too hot"})
        elif temp >= 80 and not any(w["text"] == "GPU is too hot" for w in warnings):
            warnings.append({"level": "amber", "text": "GPU temperature is high"})

    if model.get("status") == "unhealthy":
        warnings.append({"level": "red", "text": "Backend is unhealthy"})
    priority = {"red": 0, "amber": 1}
    return sorted(warnings, key=lambda w: priority[w["level"]])


def _health_model(status: dict) -> dict:
    raw_status = status.get("status")
    if raw_status == "ready" and status.get("healthy"):
        model_status = "ready"
    elif raw_status in ("starting", "loading"):
        model_status = "loading"
    elif status.get("model_id") or raw_status in ("error", "unhealthy"):
        model_status = "unhealthy"
    else:
        model_status = "idle"
    return {
        "name": status.get("name"),
        "engine": status.get("engine"),
        "router": bool(status.get("router")),
        "context_size": status.get("context_size"),
        "status": model_status,
        "timings": status.get("timings") or {},
    }


@app.get("/api/health")
async def api_health():
    fast, slow, status = await asyncio.gather(
        _cached_fast_probe(),
        _cached_slow_probe(),
        asyncio.to_thread(status_dict),
    )
    fast = fast or {}
    slow = slow or {}
    model = _health_model(status)
    speed = status.get("speed")
    gpu = fast.get("gpu")
    gpu_wall = _FAST_CACHE.get("gpu_wall")
    gpu_age = None if gpu is None or gpu_wall is None else max(0.0, time.time() - gpu_wall)
    if gpu is not None:
        gpu = dict(gpu)
        gpu["age_s"] = None if gpu_age is None else round(gpu_age, 1)
        gpu["stale"] = gpu_age is not None and gpu_age > 10
        total = gpu.get("vram_total_mib")
        used = gpu.get("vram_used_mib")
        gpu["vram_free_mib"] = (
            max(0.0, total - used) if total is not None and used is not None else None
        )
        gpu["throttle_reasons"] = gpu_doctor.throttle_reasons(gpu.get("throttle_mask"))
        gpu["processes"] = fast.get("processes") or []
    warnings = _health_warnings(fast, slow, model, speed)
    level = "red" if any(w["level"] == "red" for w in warnings) else (
        "amber" if warnings else "ok"
    )
    return {
        "gpu": gpu,
        "system": fast.get("system") or {},
        "model": model,
        "speed": speed,
        "warnings": warnings,
        "level": level,
        "sampled_at": time.time(),
        "storage_recovered": sqlite_safety.recoveries(),
    }


@app.get("/api/download/status")
def api_download_status():
    """In-progress Hugging Face downloads anywhere under the models root."""
    root = paths.models_root()
    now = time.time()
    files = []
    incomplete_bytes = 0
    completed_bytes = 0
    if root.exists():
        for path in root.rglob("*"):
            if not path.is_file() or ".cache" not in path.parts:
                continue
            st = path.stat()
            is_incomplete = path.name.endswith(".incomplete")
            if is_incomplete:
                incomplete_bytes += st.st_size
            else:
                completed_bytes += st.st_size
            files.append(
                {
                    "name": str(path.relative_to(root)),
                    "bytes": st.st_size,
                    "incomplete": is_incomplete,
                    "modified": st.st_mtime,
                }
            )
    active = any(now - item["modified"] < 60 for item in files if item["incomplete"])
    return {
        "models_root": str(root),
        "active": active,
        "incomplete_bytes": incomplete_bytes,
        "completed_bytes": completed_bytes,
        "files": sorted(files, key=lambda item: item["name"]),
    }


@app.post("/api/select")
async def api_select(request: Request):
    body = await request.json()
    mid = body.get("id")
    if not mid:
        raise HTTPException(400, "id required")
    model = await asyncio.to_thread(get_model, mid)
    if not model:
        raise HTTPException(404, f"unknown model id: {mid}")
    if IMAGE_GPU.busy:
        raise HTTPException(409, "HIVI is drawing an image; load the model when it finishes")
    IMAGE_GPU.cancel_timer()
    IMAGE_GPU.parked = None  # an explicit choice replaces the parked model
    await asyncio.to_thread(image_server.SERVER.stop)
    if not SWITCH_LOCK.acquire(blocking=False):
        raise HTTPException(409, "a model switch is already in progress")
    GATE.close()
    try:
        # Only chat replies are waited for; memory calls are retried after the switch.
        t0 = time.perf_counter()
        drained = await GATE.wait_idle(_MEMORY_DRAIN_S)
        waited = time.perf_counter() - t0
        if not drained:
            print(f"HIVI: switching with {GATE.foreground} chat request(s) still running")
        # Model loads take minutes; keep the event loop free for /api/status etc.
        note_switch_wait(waited)
        state = await asyncio.to_thread(select_model, model)
    finally:
        GATE.open()
        SWITCH_LOCK.release()
    code = 200 if state.status == "ready" else 500
    # status_dict probes the backend over HTTP (up to seconds): never on the event loop.
    return JSONResponse(await asyncio.to_thread(status_dict), status_code=code)


@app.post("/api/engine")
async def api_engine(request: Request):
    """Pin a model to llama.cpp or Colibrì ({"id": ..., "engine": "llama"|"colibri"|"auto"}).

    Takes effect on the next load of that model.
    """
    body = await request.json()
    mid, engine = body.get("id"), body.get("engine")
    if not mid:
        raise HTTPException(400, "id required")
    if not await asyncio.to_thread(get_model, mid):
        raise HTTPException(404, f"unknown model id: {mid}")
    try:
        pins = await asyncio.to_thread(set_engine_pin, mid, engine)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    model = await asyncio.to_thread(get_model, mid)
    return {"id": mid, "engine": model.engine, "reason": model.engine_reason, "pins": pins}


@app.post("/api/stop")
async def api_stop():
    IMAGE_GPU.cancel_timer()
    IMAGE_GPU.parked = None  # Stop means stay stopped, also after an image
    if IMAGE_GPU.busy:
        raise HTTPException(409, "HIVI is drawing an image")
    await asyncio.to_thread(image_server.SERVER.stop)
    if not SWITCH_LOCK.acquire(blocking=False):
        raise HTTPException(409, "a model switch is in progress")
    GATE.close()
    try:
        await GATE.wait_idle(_MEMORY_DRAIN_S)
        await asyncio.to_thread(stop_runtime)
    finally:
        GATE.open()
        SWITCH_LOCK.release()
    return await asyncio.to_thread(status_dict)


def _fix_thinking_obj(body: Any) -> Any:
    """consistent_thinking for the loaded llama.cpp model (see haie.adapters)."""
    if STATE.engine != "llama" or not STATE.model_id or not isinstance(body, dict) \
            or body.get("reasoning_effort") is None:
        return body
    try:
        entry = get_model(STATE.model_id)
    except Exception:
        entry = None
    if entry is None:
        return body
    return consistent_thinking(body, toggle=entry.thinking == "toggle", efforts=entry.efforts)


def _fix_thinking(path: str, body: bytes | None) -> bytes | None:
    """Same, on raw request bytes; skips parsing when no effort is set."""
    if not body or not path.endswith("chat/completions") or STATE.engine != "llama" \
            or b"reasoning_effort" not in body:
        return body
    try:
        obj = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return body
    before = obj.get("reasoning_effort") if isinstance(obj, dict) else None
    obj = _fix_thinking_obj(obj)
    if not isinstance(obj, dict) or obj.get("reasoning_effort") == before:
        return body
    return json.dumps(obj).encode("utf-8")


def _forward_headers(request: Request) -> dict[str, str]:
    return {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length", "accept-encoding")
    }


async def _proxy_buffered(
    request: Request,
    path: str,
    body: bytes | None = None,
    extra_headers: dict[str, str] | None = None,
    *,
    base: str = BACKEND_BASE,
) -> Response:
    url = f"{base}/{path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"
    if body is None:
        body = await request.body()
    if base == BACKEND_BASE:
        body = _fix_thinking(path, body)
    try:
        upstream = await _backend_client().request(
            request.method,
            url,
            content=body,
            headers=_forward_headers(request),
        )
    except httpx.RequestError as e:
        raise HTTPException(502, f"backend unreachable: {e}") from e
    excluded = {"content-encoding", "transfer-encoding", "content-length", "connection"}
    out_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in excluded}
    if extra_headers:
        out_headers.update(extra_headers)
    return Response(content=upstream.content, status_code=upstream.status_code, headers=out_headers)


class _SpeedTracker:
    def __init__(self, started: float, model: str | None, engine: str | None) -> None:
        self.started = started
        self.model = model
        self.engine = engine
        self.buffer = ""
        self.first_content: float | None = None
        self.last_content: float | None = None
        self.content_chunks = 0
        self.server_tps: float | None = None
        self.server_tokens: int | None = None
        self.text: list[str] = []   # reply content, for the memory pass
        self._text_len = 0
        # Network chunks can split a multi-byte character (Hindi, emoji): decode
        # incrementally, or the memory pass learns from U+FFFD garbage.
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def _event(self, data: str) -> None:
        if not data or data == "[DONE]":
            return
        try:
            obj = json.loads(data)
        except (TypeError, ValueError):
            return
        usage = obj.get("usage") or {}
        if usage.get("completion_tokens") is not None:
            try:
                self.server_tokens = int(usage["completion_tokens"])
            except (TypeError, ValueError):
                pass
        timings = obj.get("timings") or {}
        if timings.get("predicted_per_second") is not None:
            try:
                self.server_tps = float(timings["predicted_per_second"])
            except (TypeError, ValueError):
                pass
        if timings.get("predicted_n") is not None:
            try:
                self.server_tokens = int(timings["predicted_n"])
            except (TypeError, ValueError):
                pass
        delta = (obj.get("choices") or [{}])[0].get("delta") or {}
        piece = delta.get("content")
        if isinstance(piece, str) and piece:
            now = time.perf_counter()
            if self.first_content is None:
                self.first_content = now
            self.last_content = now
            self.content_chunks += 1
            if self._text_len < 20000:
                self.text.append(piece)
                self._text_len += len(piece)

    @property
    def reply_text(self) -> str:
        return "".join(self.text)

    def feed(self, chunk: bytes) -> None:
        self.buffer += self._decoder.decode(chunk)
        lines = self.buffer.splitlines()
        self.buffer = "" if self.buffer.endswith(("\n", "\r")) else lines.pop() if lines else self.buffer
        for line in lines:
            if line.startswith("data:"):
                self._event(line[5:].strip())

    def finish(self) -> None:
        if self.buffer.startswith("data:"):
            self._event(self.buffer[5:].strip())
        finished = time.time()
        end = self.last_content or time.perf_counter()
        first = self.first_content or end
        tokens = self.server_tokens if self.server_tokens is not None else self.content_chunks
        tps = self.server_tps
        approx = tps is None
        if tps is None:
            tps = tokens / max(end - first, 0.001) if tokens else None
        note_speed({
            "model": self.model,
            "engine": self.engine,
            "ttft_s": None if self.first_content is None else round(
                self.first_content - self.started, 4
            ),
            "tok_s": None if tps is None else round(tps, 3),
            "tokens": tokens,
            "approx": approx,
            "finished_at": finished,
        })


def _record_buffered_speed(response: Response, started: float,
                           model: str | None, engine: str | None) -> None:
    try:
        body = json.loads(response.body)
    except (TypeError, ValueError, UnicodeDecodeError):
        return
    usage = body.get("usage") or {}
    timings = body.get("timings") or {}
    try:
        tokens = int(timings.get("predicted_n", usage.get("completion_tokens", 0)))
    except (TypeError, ValueError):
        tokens = 0
    try:
        tps = float(timings["predicted_per_second"])
    except (KeyError, TypeError, ValueError):
        tps = None
    note_speed({
        "model": model,
        "engine": engine,
        "ttft_s": round(time.perf_counter() - started, 4),
        "tok_s": None if tps is None else round(tps, 3),
        "tokens": tokens,
        "approx": tps is None,
        "finished_at": time.time(),
    })


async def _proxy_stream(
    request: Request,
    path: str,
    body: bytes,
    extra_headers: dict[str, str] | None = None,
    on_close: Callable[[], None] | None = None,
    speed_started: float | None = None,
    speed_model: str | None = None,
    speed_engine: str | None = None,
    on_reply: Callable[[str], None] | None = None,
) -> StreamingResponse:
    """Pass through SSE / chunked bodies without buffering the full reply.

    ``on_close`` runs once when the stream ends (or fails to start), so the
    caller can hold the backend gate for the whole generation.
    """
    url = f"{BACKEND_BASE}/{path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"
    client = _backend_client()
    body = _fix_thinking(path, body) or body

    try:
        req = client.build_request(
            request.method,
            url,
            content=body,
            headers=_forward_headers(request),
        )
        upstream = await client.send(req, stream=True)
    except httpx.RequestError as e:
        if on_close:
            on_close()
        raise HTTPException(502, f"backend unreachable: {e}") from e

    media = upstream.headers.get("content-type", "text/event-stream")

    tracker = (
        _SpeedTracker(speed_started, speed_model, speed_engine)
        if speed_started is not None else None
    )

    async def byte_iter():
        try:
            async for chunk in upstream.aiter_raw():
                if chunk:
                    # Yield first: parsing metrics must never delay bytes reaching
                    # the client.
                    yield chunk
                    if tracker:
                        tracker.feed(chunk)
        finally:
            # A reply cut short (Stop, closed tab) closes its connection here, which
            # is what makes llama.cpp stop generating; a finished one is pooled.
            await upstream.aclose()
            if tracker:
                tracker.finish()
            if on_close:
                on_close()
            if on_reply and tracker:
                on_reply(tracker.reply_text)

    out_headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
        "Access-Control-Expose-Headers": _HAIE_EXPOSE,
    }
    if extra_headers:
        out_headers.update(extra_headers)
    return StreamingResponse(
        byte_iter(),
        status_code=upstream.status_code,
        media_type=media,
        headers=out_headers,
    )


# --------------------------------------------------------------------------- #
# Retrieval side services (must be registered before the /v1 catch-all)
# --------------------------------------------------------------------------- #

async def _aux_proxy(kind: str, request: Request, path: str) -> Response:
    svc = aux_services.SERVICES[kind]
    raw = await request.body()
    try:
        await asyncio.to_thread(svc.ensure)
    except RuntimeError as e:
        raise HTTPException(503, f"{kind} service unavailable: {e}") from e
    svc.enter()
    try:
        return await _proxy_buffered(request, path, raw, base=svc.base)
    finally:
        svc.leave()


@app.post("/v1/embeddings")
async def embeddings_proxy(request: Request):
    return await _aux_proxy(EMBEDDING, request, "v1/embeddings")


@app.post("/v1/rerank")
@app.post("/v1/reranking")
@app.post("/rerank")
async def rerank_proxy(request: Request):
    return await _aux_proxy(RERANKER, request, "v1/rerank")




# --------------------------------------------------------------------------- #
# Personal memory, mood and character around each HIVI chat (MEM / SOUL)
# --------------------------------------------------------------------------- #

def _last_user_text(body: dict) -> str:
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        return ""
    for m in reversed(msgs):
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, list):
            return " ".join(str(p.get("text") or "") for p in c if isinstance(p, dict)).strip()
        return str(c or "").strip()
    return ""


def _chat_context(request: Request) -> dict[str, Any]:
    h = request.headers
    return {
        "hivi_chat": h.get("x-hivi-chat") is not None,
        "chat_id": (h.get("x-hivi-chat") or "").strip()[:64] or None,
        "title": (h.get("x-hivi-chat-title") or "").strip()[:120] or None,
        "temporary": h.get("x-hivi-temporary", "").strip() in ("1", "true", "yes"),
        "internal": bool(h.get("x-hivi-internal")),
        "web": (h.get("x-hivi-web") or "auto").strip().lower()[:10],
    }


def request_web_mode(ctx: dict[str, Any]) -> str:
    return ctx.get("web") or "auto"


def _command_reply(kind: str, result: dict[str, Any], user_name: str) -> str:
    if kind == "remember":
        status = result.get("status")
        if status == "added":
            return "Noted, I'll remember that."
        if status == "duplicate":
            return "I already have that one."
        if status == "sensitive":
            return ("I don't keep passwords, card or ID numbers or keys, even when asked. "
                    "That one stays out of memory.")
        if status == "disabled":
            return "Memory is off right now. Turn it on in Settings and I'll keep it."
        return "I couldn't make a memory out of that. Try a plain sentence about you."
    removed = result.get("removed") or []
    if removed:
        lines = "\n".join(f"- {m['text']}" for m in removed)
        return f"Forgotten:\n{lines}"
    return "I couldn't find a memory that matches. Settings → Memory lists everything I have."


def _sse_text(text: str, model: str | None, extra: dict[str, str] | None = None) -> StreamingResponse:
    """A streamed reply HIVI writes itself (memory commands), in OpenAI's SSE shape."""
    cid = f"hivi-{int(time.time() * 1000)}"
    created = int(time.time())

    def chunk(delta: dict, finish: str | None = None) -> bytes:
        obj = {"id": cid, "object": "chat.completion.chunk", "created": created,
               "model": model or "hivi",
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        return f"data: {json.dumps(obj)}\n\n".encode()

    async def gen():
        yield chunk({"role": "assistant", "content": ""})
        yield chunk({"content": text})
        yield chunk({}, "stop")
        yield b"data: [DONE]\n\n"

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
               "Access-Control-Expose-Headers": _HAIE_EXPOSE, "X-HIVI-HAIE-Path": "memory"}
    headers.update(extra or {})
    return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)


def _json_reply(text: str, model: str | None) -> JSONResponse:
    return JSONResponse({
        "id": f"hivi-{int(time.time() * 1000)}", "object": "chat.completion",
        "created": int(time.time()), "model": model or "hivi",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }, headers={"X-HIVI-HAIE-Path": "memory"})


async def _memory_command(kind: str, fact: str, ctx: dict[str, Any]) -> dict[str, Any]:
    _PROFILES.clear()   # an explicit change shows up in the very next reply
    store = pm.store()
    if not store.setting("memory_enabled"):
        return {"status": "disabled"}
    batch = store.new_batch()
    if kind == "remember":
        status, mem = await asyncio.to_thread(
            store.add, fact, origin="manual", chat_id=ctx["chat_id"], chat_title=ctx["title"],
            batch=batch)
        event = memory_engine.MemoryEvent(batch=batch, added=[mem] if status == "added" else [])
        if event.changed and ctx["chat_id"]:
            memory_engine.EXTRACTOR.events[ctx["chat_id"]] = event
        return {"status": status, "memory": mem, "event": event.to_dict() if event.changed else None}
    removed = await asyncio.to_thread(store.forget, fact, batch=batch)
    event = memory_engine.MemoryEvent(batch=batch, removed=removed)
    if removed and ctx["chat_id"]:
        memory_engine.EXTRACTOR.events[ctx["chat_id"]] = event
    return {"status": "forgot" if removed else "none", "removed": removed,
            "event": event.to_dict() if removed else None}


# The profile block in the system prompt is frozen per chat: a system prompt that
# stays identical lets llama.cpp reuse everything it already read (history, long
# pastes) instead of reading the whole conversation again on every message. New
# facts learned mid-chat still reach the model through recall (the turn note).
# Explicit memory edits (commands, the memory screen) clear this.
_PROFILES: dict[str, str] = {}
_PROFILES_MAX = 64


def _chat_profile(chat_id: str | None, build: Callable[[], str]) -> str:
    if not chat_id:
        return build()
    if chat_id not in _PROFILES:
        if len(_PROFILES) >= _PROFILES_MAX:
            _PROFILES.pop(next(iter(_PROFILES)))
        _PROFILES[chat_id] = build()
    return _PROFILES[chat_id]


# What memory each chat's last message saw, and why (GET /api/memory/trace).
_TRACES: dict[str, dict[str, Any]] = {}
_BACKGROUND: set[asyncio.Task] = set()


def _background(coro) -> None:
    task = asyncio.get_running_loop().create_task(coro)
    _BACKGROUND.add(task)
    task.add_done_callback(_BACKGROUND.discard)


def _remember_trace(chat_id: str | None, query: str, res: Any, profile: str) -> None:
    key = chat_id or "_"
    _TRACES[key] = {"at": time.time(), "query": query[:300], "profile_tokens": (len(profile) + 3) // 4,
                    "note_tokens": res.tokens, **res.to_dict()}
    while len(_TRACES) > 100:
        _TRACES.pop(next(iter(_TRACES)))


def _project_display(lower: str) -> str:
    """A project name as the user's memories spell it ("Ledgerly", not "ledgerly")."""
    for m in pm.store().active():
        if m.get("project") and m["project"].lower() == lower:
            return m["project"]
    return lower


def _forget_traces(memory_id: int | None = None, chat_id: str | None = None) -> None:
    """A deleted memory or chat leaves no copy in the explain view."""
    for key in list(_TRACES):
        t = _TRACES[key]
        if chat_id and (key == chat_id or any(e.get("chat_id") == chat_id for e in t.get("episodes", []))):
            _TRACES.pop(key, None)
        elif memory_id is not None and any(m.get("memory_id") == memory_id
                                           for m in [*t.get("memories", []), *t.get("tasks", [])]):
            _TRACES.pop(key, None)


# Activity: idle-time memory work waits for HIVI to be quiet for a while.
_ACTIVITY = {"at": 0.0}


def _note_activity() -> None:
    _ACTIVITY["at"] = time.time()
    memory_consolidation.CONSOLIDATOR.cancel_inflight()


def _memory_idle() -> bool:
    if time.time() - _ACTIVITY["at"] < memory_consolidation.IDLE_S:
        return False
    if GATE.foreground or not GATE.is_open or memory_engine.EXTRACTOR.busy() or IMAGE_GPU.busy:
        return False
    return STATE.status in ("ready", "idle")


def _local_model() -> str | None:
    return STATE.model_id if STATE.status == "ready" and STATE.model_id else None


def _wire_consolidator() -> None:
    c = memory_consolidation.CONSOLIDATOR
    c.is_idle = _memory_idle
    c.local_model = _local_model
    c.backend_base = lambda: f"http://127.0.0.1:{_own_port()}"
    c.bg_enter = lambda: GATE.enter(30.0, background=True)
    c.bg_leave = lambda: GATE.leave(background=True)


def _persist_arrival(ctx: dict[str, Any], convo: list[dict[str, Any]], model: str | None) -> None:
    """Save the conversation the moment a message arrives: a crash mid-reply
    no longer loses the user's message."""
    try:
        chat_history.store().save(ctx["chat_id"], convo, model=model, title=ctx.get("title"), source="server")
    except Exception as e:  # never fail a chat because history could not be written
        print(f"[hivi] could not save chat {ctx['chat_id']}: {e}", flush=True)


def _persist_reply(ctx: dict[str, Any], convo: list[dict[str, Any]], reply_text: str,
                   model: str | None) -> None:
    text = re.sub(r"<think>[\s\S]*?</think>", "", reply_text or "").strip()
    if not text:
        return
    try:
        chat_history.store().append_reply(ctx["chat_id"], convo, {"role": "assistant", "content": text},
                                          model=model)
    except Exception as e:
        print(f"[hivi] could not save reply for {ctx['chat_id']}: {e}", flush=True)


def _after_reply(user_text: str, reply_text: str, ctx: dict[str, Any],
                 convo: list[dict[str, Any]] | None, model: str | None) -> None:
    if convo and ctx.get("chat_id"):
        try:
            _background(asyncio.to_thread(_persist_reply, ctx, convo, reply_text, model))
        except RuntimeError:
            _persist_reply(ctx, convo, reply_text, model)
    _schedule_extraction(user_text, reply_text, ctx, start=len(convo) - 1 if convo else None)


def _with_turn_note(msgs: list[Any], note: str) -> list[Any]:
    """Put the note at the end of the newest user message, after the user's own words.

    Everything before it (documents, then the words) is exactly what the read-ahead
    sent while the user typed, so llama.cpp reuses all of it. The note depends on
    the finished message (recall, mood) and can only be read after Send."""
    if not note or not msgs:
        return msgs
    for i in range(len(msgs) - 1, -1, -1):
        m = msgs[i]
        if not (isinstance(m, dict) and m.get("role") == "user"):
            continue
        c = m.get("content")
        if isinstance(c, str):
            content: Any = f"{c}\n\n{note}" if c else note
        elif isinstance(c, list):
            content = [*c, {"type": "text", "text": note}]
        else:
            return msgs
        out = list(msgs)
        out[i] = {**m, "content": content}
        return out
    return msgs


async def _prepare_chat(body: dict[str, Any], ctx: dict[str, Any], *,
                        note: bool = True) -> tuple[dict[str, Any], dict[str, str]]:
    """Build HIVI's real system prompt (character, loyalty, profile: identical every
    turn) and a short note for this turn (recall, mood) inside the newest message."""
    store = pm.store()
    settings = await asyncio.to_thread(store.settings)
    user_text = _last_user_text(body)
    # Mood and recall read the user's own words, not what they pasted.
    signal_text = context_budget.trim_for_signals(user_text)
    headers: dict[str, str] = {}
    # Cloud models see memory only when the user allowed it (Settings → Memory).
    use_memory = (bool(settings["memory_enabled"]) and not ctx["temporary"]
                  and not (ctx.get("cloud") and not settings.get("cloud_memory")))
    profile = ""
    recalled = ""
    if use_memory:
        items = await asyncio.to_thread(store.active)
        never = settings.get("never_mention") or []
        items = [m for m in items if not pm.blocked_by(m["text"], never)]
        chosen = pm.profile_memories(items)
        rules = pm.instruction_memories(items)

        def build_profile() -> str:
            return pm.profile_block(chosen, settings.get("user_name") or "", instructions=rules)

        profile = _chat_profile(ctx["chat_id"], build_profile)
        if note:
            skip = {m["id"] for m in chosen} | {m["id"] for m in rules}
            res = await memory_engine.RECALL.context(signal_text, chat_id=ctx["chat_id"], exclude_ids=skip)
            res.memories = [h for h in res.memories if h.text not in profile]
            recalled = res.note()
            q = res.query
            if (q is not None and ctx["chat_id"] and not q.project and len(q.named_projects) == 1
                    and not q.all_projects):
                # The chat is about this project from now on: recall stays inside it.
                _background(asyncio.to_thread(chat_history.store().set_project, ctx["chat_id"],
                                              _project_display(next(iter(q.named_projects)))))
            if res.memories:
                headers["X-HIVI-Recalled"] = str(len(res.memories))
            if res.episodes:
                headers["X-HIVI-Recalled-Episodes"] = str(len(res.episodes))
            _remember_trace(ctx["chat_id"], signal_text, res, profile)
            used = [h.memory_id for h in [*res.memories, *res.tasks] if h.memory_id]
            if used:
                _background(asyncio.to_thread(store.touch, used))
    elif settings.get("user_name") and not ctx["temporary"]:
        profile = pm.profile_block([], settings["user_name"])
    mood = soul.read_mood(signal_text) if settings["mood_enabled"] and note else None
    if mood is not None and mood.label != "neutral":
        headers["X-HIVI-Mood"] = f"{mood.label} {mood.intensity}"
    client_system = next((m.get("content") for m in body.get("messages", [])
                          if isinstance(m, dict) and m.get("role") == "system"), None)
    base = client_system if isinstance(client_system, str) and client_system.strip() else soul.BASE
    system = soul.build_system_prompt(profile=profile, personality=bool(settings["personality"]),
                                      base=base)
    if auto_context.web_allowed(None):
        system = f"{system}\n\n{auto_context.SYSTEM_NOTE}"
    skill_block = await asyncio.to_thread(skills.system_block)
    if skill_block:
        system = f"{system}\n\n{skill_block}"
    msgs = [m for m in body.get("messages", []) if not (isinstance(m, dict) and m.get("role") == "system")]
    turn = soul.build_turn_note(recalled=recalled, mood=mood)
    if note:
        skill_note, named = await asyncio.to_thread(skills.turn_note, signal_text)
        if skill_note:
            turn = f"{turn}\n\n{skill_note}" if turn else skill_note
            headers["X-HIVI-Skills"] = ",".join(named)[:200]
    msgs = _with_turn_note(msgs, turn)
    out = dict(body)
    out["messages"] = [{"role": "system", "content": system}, *msgs]
    if use_memory:
        headers["X-HIVI-Memory"] = "on"
    elif ctx["temporary"]:
        headers["X-HIVI-Memory"] = "temporary"
    else:
        headers["X-HIVI-Memory"] = "off"
    return out, headers


def _schedule_extraction(user_text: str, reply_text: str, ctx: dict[str, Any], *,
                         start: int | None = None) -> None:
    """Learn from one finished exchange. ``start``: index of its user message in the
    saved chat, to move the chat's learning watermark when the pass succeeds."""
    if ctx["temporary"] or not user_text or not reply_text.strip():
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return

    async def wait_idle() -> None:
        # Let the GPU go quiet: no chat in flight, and a short pause so a follow-up
        # message (which cancels this pass) gets priority.
        await asyncio.sleep(1.5)
        for _ in range(600):
            if GATE.foreground == 0 and GATE.is_open:
                return
            await asyncio.sleep(0.5)

    async def run() -> None:
        # Read off the event loop: this ran (a SQLite read) inside the reply
        # stream's last step, on every chat message.
        settings = await asyncio.to_thread(pm.store().settings)
        if not (settings["memory_enabled"] and settings["auto_memory"]):
            return
        # Explicit statements ("from now on…", "my name is…") are learned at once, no GPU.
        ev = await asyncio.to_thread(memory_engine.learn_by_rules, pm.store(), user_text,
                                     chat_id=ctx["chat_id"], chat_title=ctx["title"])
        memory_engine.EXTRACTOR.note(ctx["chat_id"], ev)
        if not STATE.model_id:
            return      # a cloud reply: the background pass needs a local model (catches up later)
        if not await GATE.enter(30.0, background=True):
            return

        def learned() -> None:
            cid = ctx["chat_id"]
            if not cid or start is None:
                return
            st = chat_history.store()
            chat = st.get(cid)
            # Only move the watermark if everything before this exchange was read.
            if chat and chat["learned_upto"] >= start:
                st.mark(cid, learned_upto=min(chat["message_count"], start + 2))

        try:
            await memory_engine.EXTRACTOR.run(
                backend_base=f"http://127.0.0.1:{_own_port()}", model=STATE.model_id or "local",
                user_text=user_text, reply_text=reply_text, chat_id=ctx["chat_id"],
                chat_title=ctx["title"], user_name=settings.get("user_name") or "",
                wait_idle=wait_idle, on_done=learned,
            )
        finally:
            GATE.leave(background=True)

    loop.call_soon(lambda: memory_engine.EXTRACTOR.schedule(run()))


_OWN_PORT = {"value": 7860}


def _own_port() -> int:
    return _OWN_PORT["value"]


def _memory_view(m: dict[str, Any]) -> dict[str, Any]:
    """A memory as the UI shows it: why HIVI has it and where it came from."""
    out = dict(m)
    chats = chat_history.store()
    srcs = []
    for src in m.get("sources") or ([{"chat": m.get("source_chat"), "title": m.get("source_title"),
                                      "at": m.get("created_at")}] if m.get("source_chat") else []):
        cid = src.get("chat")
        srcs.append({**src, "exists": bool(cid) and chats.get(cid) is not None})
    out["sources"] = srcs
    return out


@app.get("/api/memory")
async def api_memory(q: str = "", status: str = "visible", category: str = "", kind: str = ""):
    store = pm.store()
    if status not in ("visible", "all", *pm.STATUSES):
        raise HTTPException(400, "unknown status")
    items = await asyncio.to_thread(store.all, q, status=None if status == "all" else status,
                                    category=category or None, kind=kind or None)
    items = await asyncio.to_thread(lambda: [_memory_view(m) for m in items])
    settings = await asyncio.to_thread(store.settings)
    return {"memories": items, "count": len(items), "settings": settings,
            "categories": list(pm.CATEGORIES), "kinds": list(pm.KINDS), "statuses": list(pm.STATUSES),
            "topics": list(pm.TOPICS),
            "counts": await asyncio.to_thread(store.counts), "feedback": store.feedback_stats(),
            "learning": memory_engine.EXTRACTOR.busy()}


@app.post("/api/memory/{memory_id}/status")
async def api_memory_status(memory_id: int, request: Request):
    body = await request.json()
    status = str(body.get("status") or "")
    if status not in pm.STATUSES:
        raise HTTPException(400, f"status must be one of {', '.join(pm.STATUSES)}")
    mem = await asyncio.to_thread(pm.store().set_status, memory_id, status)
    if mem is None:
        raise HTTPException(404, "no such memory")
    return {"status": "ok", "memory": mem}


@app.post("/api/memory/{memory_id}/pin")
async def api_memory_pin(memory_id: int, request: Request):
    body = await request.json() if int(request.headers.get("content-length") or 0) else {}
    mem = await asyncio.to_thread(pm.store().pin, memory_id, bool((body or {}).get("pinned", True)))
    if mem is None:
        raise HTTPException(404, "no such memory")
    _PROFILES.clear()       # the profile changes on the next message of every chat
    return {"status": "ok", "memory": mem}


@app.post("/api/memory/{memory_id}/task")
async def api_memory_task(memory_id: int, request: Request):
    """Prospective memory: mark a task done, dropped or open again, or move its due date."""
    body = await request.json()
    state = str(body.get("state") or "")
    if state not in pm.TASK_STATES:
        raise HTTPException(400, f"state must be one of {', '.join(pm.TASK_STATES)}")
    due = body.get("due_at")
    try:
        due = float(due) if due not in (None, "") else None
    except (TypeError, ValueError):
        raise HTTPException(400, "due_at must be a unix time") from None
    mem = await asyncio.to_thread(pm.store().set_task, memory_id, state, due_at=due)
    if mem is None:
        raise HTTPException(404, "no such task")
    return {"status": "ok", "memory": mem}


@app.get("/api/memory/tasks")
async def api_memory_tasks(state: str = "open"):
    if state not in ("all", *pm.TASK_STATES):
        raise HTTPException(400, "unknown state")
    items = await asyncio.to_thread(pm.store().tasks, None if state == "all" else state)
    return {"tasks": items, "scheduler": False,
            "note": "HIVI keeps these as memory and mentions them when relevant; it does not send reminders."}


@app.post("/api/chats/{chat_id}/project")
async def api_chat_project(chat_id: str, request: Request):
    """Tie a chat to a project (recall then stays inside it) or untie it."""
    body = await request.json()
    ok = await asyncio.to_thread(chat_history.store().set_project, chat_id, body.get("project") or None)
    if not ok:
        raise HTTPException(404, "no such chat")
    return {"status": "ok", "project": await asyncio.to_thread(chat_history.store().project_of, chat_id)}


@app.get("/api/memory/trace")
async def api_memory_trace(chat: str = ""):
    """What the last message of a chat was given from memory, and why."""
    return {"trace": _TRACES.get(chat or "_")}


@app.get("/api/memory/search")
async def api_memory_search(q: str = "", chat: str = ""):
    """Everything HIVI would recall for ``q``: facts and past conversations."""
    if not q.strip():
        return {"memories": [], "episodes": []}
    res = await memory_engine.RECALL.context(q, chat_id=chat or None)
    return res.to_dict()


@app.get("/api/memory/status")
async def api_memory_status_all():
    return await asyncio.to_thread(memory_consolidation.CONSOLIDATOR.status)


@app.post("/api/memory/consolidate")
async def api_memory_consolidate(request: Request):
    """Run one consolidation pass now (cheap jobs always; model work only when idle)."""
    body = await request.json() if int(request.headers.get("content-length") or 0) else {}
    c = memory_consolidation.CONSOLIDATOR
    if c.running:
        return {"status": "busy"}
    done = await c.tick(model_jobs=bool((body or {}).get("model", True)) and _memory_idle(),
                        embed_jobs=bool((body or {}).get("embed", True)))
    return {"status": "done", "done": done, **await asyncio.to_thread(c.status)}


@app.post("/api/memory")
async def api_memory_add(request: Request):
    body = await request.json()
    text = str(body.get("text") or "")
    status, mem = await asyncio.to_thread(pm.store().add, text, category=body.get("category"),
                                          origin="manual")
    if status == "sensitive":
        raise HTTPException(400, "HIVI never stores passwords, card or ID numbers or keys")
    if status == "empty":
        raise HTTPException(400, "write one short sentence")
    return {"status": status, "memory": mem}


@app.patch("/api/memory/{memory_id}")
async def api_memory_update(memory_id: int, request: Request):
    body = await request.json()
    status, mem = await asyncio.to_thread(pm.store().update, memory_id, body.get("text"),
                                          body.get("category"))
    if status == "missing":
        raise HTTPException(404, "no such memory")
    if status == "sensitive":
        raise HTTPException(400, "HIVI never stores passwords, card or ID numbers or keys")
    if status == "empty":
        raise HTTPException(400, "write one short sentence")
    return {"status": status, "memory": mem}


@app.delete("/api/memory/{memory_id}")
async def api_memory_delete(memory_id: int, purge: int = 0):
    """Delete a memory: its row, search entry and vector. ``purge=1`` also erases
    its undo trail and keeps HIVI from learning it again from old chats."""
    old = await asyncio.to_thread(pm.store().delete, memory_id, purge=bool(purge))
    if old is None:
        raise HTTPException(404, "no such memory")
    _forget_traces(memory_id=memory_id)
    for cid, ev in list(memory_engine.EXTRACTOR.events.items()):
        if any(m.get("id") == memory_id for m in ev.added + ev.updated):
            del memory_engine.EXTRACTOR.events[cid]
    return {"status": "deleted", "memory": old, "purged": bool(purge)}


@app.post("/api/memory/delete-all")
async def api_memory_delete_all(request: Request):
    body = await request.json()
    if body.get("confirm") != "DELETE":
        raise HTTPException(400, "send {\"confirm\": \"DELETE\"}")
    n = await asyncio.to_thread(pm.store().delete_all)
    memory_engine.EXTRACTOR.events.clear()
    _TRACES.clear()
    return {"status": "deleted", "count": n}


@app.post("/api/memory/undo")
async def api_memory_undo(request: Request):
    body = await request.json()
    batch = str(body.get("batch") or "")
    if not batch:
        raise HTTPException(400, "batch required")
    n = await asyncio.to_thread(pm.store().undo, batch)
    for cid, ev in list(memory_engine.EXTRACTOR.events.items()):
        if ev.batch == batch:
            del memory_engine.EXTRACTOR.events[cid]
    return {"status": "undone", "count": n}


@app.get("/api/memory/events")
async def api_memory_events(chat: str = ""):
    ev = memory_engine.EXTRACTOR.events.get(chat) if chat else memory_engine.EXTRACTOR.last_event
    return {"event": ev.to_dict() if ev else None, "learning": memory_engine.EXTRACTOR.busy()}


@app.post("/api/memory/settings")
async def api_memory_settings(request: Request):
    body = await request.json()
    return {"settings": await asyncio.to_thread(pm.store().update_settings, body)}


@app.get("/api/memory/export")
async def api_memory_export(format: str = "json"):
    store = pm.store()
    stamp = time.strftime("%Y%m%d")
    if format == "md":
        return PlainTextResponse(
            await asyncio.to_thread(store.export_markdown), media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="hivi-memory-{stamp}.md"'})
    return JSONResponse(
        await asyncio.to_thread(store.export_json),
        headers={"Content-Disposition": f'attachment; filename="hivi-memory-{stamp}.json"'})


@app.post("/api/memory/import")
async def api_memory_import(request: Request):
    raw = (await request.body()).decode("utf-8", errors="replace")
    ctype = request.headers.get("content-type", "")
    if ctype.startswith("application/json"):
        try:
            body = json.loads(raw)
        except ValueError:
            body = {}
        if isinstance(body, dict) and isinstance(body.get("content"), str):
            raw = body["content"]
    items = pm.parse_import(raw)
    if not items:
        raise HTTPException(400, "no memories found in that file")
    counts = await asyncio.to_thread(pm.store().import_items, items)
    return {"status": "imported", **counts}


@app.post("/api/feedback")
async def api_feedback(request: Request):
    body = await request.json()
    try:
        rating = int(body.get("rating"))
    except (TypeError, ValueError) as e:
        raise HTTPException(400, "rating must be 1 or -1") from e
    fid = await asyncio.to_thread(
        pm.store().add_feedback, rating=rating, prompt=str(body.get("prompt") or ""),
        reply=str(body.get("reply") or ""), better=str(body.get("better") or ""),
        chat_id=body.get("chat_id"), model=STATE.model_id)
    return {"status": "saved", "id": fid, "stats": pm.store().feedback_stats()}


@app.get("/api/feedback/export")
async def api_feedback_export():
    rows = await asyncio.to_thread(pm.store().feedback_rows)
    lines = [json.dumps({"prompt": r["prompt"], "reply": r["reply"], "rating": r["rating"],
                         "better": r["better"], "model": r["model"], "at": r["at"]})
             for r in rows]
    return PlainTextResponse("\n".join(lines), media_type="application/jsonl",
                             headers={"Content-Disposition": 'attachment; filename="hivi-feedback.jsonl"'})


@app.delete("/api/feedback")
async def api_feedback_delete():
    return {"status": "deleted", "count": await asyncio.to_thread(pm.store().delete_feedback)}


@app.get("/api/backups")
async def api_backups():
    return {"snapshots": await asyncio.to_thread(backups.list_snapshots),
            **await asyncio.to_thread(backups.last_backup)}


@app.post("/api/backups")
async def api_backups_create(request: Request):
    body = await request.json() if int(request.headers.get("content-length") or 0) else {}
    reason = str((body or {}).get("reason") or "manual")[:24]
    try:
        snap = await asyncio.to_thread(backups.create_snapshot, reason)
    except OSError as e:
        raise HTTPException(500, f"could not write the backup: {e}") from e
    return {"status": "created", "snapshot": snap, **backups.last_backup()}


@app.post("/api/backups/restore")
async def api_backups_restore(request: Request):
    body = await request.json()
    name = str(body.get("name") or "")
    if body.get("confirm") != "RESTORE":
        raise HTTPException(400, "send {\"confirm\": \"RESTORE\"}")
    try:
        result = await asyncio.to_thread(backups.restore_snapshot, name)
    except FileNotFoundError as e:
        raise HTTPException(404, "no such snapshot") from e
    memory_engine.EXTRACTOR.events.clear()
    return {"status": "restored", **result}


@app.get("/api/chats")
async def api_chats(q: str = "", limit: int = 100, offset: int = 0):
    st = chat_history.store()
    limit = max(1, min(500, limit))
    if q.strip():
        chats = await asyncio.to_thread(st.search, q, limit)
    else:
        chats = await asyncio.to_thread(st.list, limit, max(0, offset))
    count = await asyncio.to_thread(st.count)
    return {"chats": chats, "count": count, "offset": offset,
            "more": (not q.strip()) and offset + len(chats) < count}


@app.post("/api/chats/recover")
async def api_chats_recover(request: Request):
    """Look for conversations lost from history (backups, WAL) and, with
    {"apply": true}, add them back as new chats marked "recovered"."""
    body = await request.json() if int(request.headers.get("content-length") or 0) else {}
    report = await asyncio.to_thread(chat_recovery.recover, chat_history.store(),
                                     apply=bool((body or {}).get("apply")))
    return report


@app.get("/api/chats/{chat_id}/versions")
async def api_chat_versions(chat_id: str):
    return {"versions": await asyncio.to_thread(chat_history.store().versions, chat_id)}


@app.post("/api/chats/{chat_id}/versions/{version_id}/restore")
async def api_chat_version_restore(chat_id: str, version_id: int):
    """Bring an earlier version back as its own chat (the current one stays)."""
    st = chat_history.store()
    v = await asyncio.to_thread(st.version_messages, version_id)
    if v is None or v["chat_id"] != chat_id:
        raise HTTPException(404, "no such version")
    new_id = f"{chat_id[:40]}-v{version_id}"
    ok = await asyncio.to_thread(st.import_chat, new_id, v["messages"], title=v.get("title"), model=None,
                                 created_at=v["saved_at"], updated_at=v["saved_at"],
                                 recovered=f"earlier version of chat {chat_id}")
    if not ok:
        raise HTTPException(409, "already restored")
    return {"status": "restored", "id": new_id}


@app.get("/api/chats/{chat_id}")
async def api_chat_get(chat_id: str):
    st = chat_history.store()
    chat = await asyncio.to_thread(st.get, chat_id)
    if chat is None:
        raise HTTPException(404, "no such chat")
    _background(asyncio.to_thread(st.touch_opened, chat_id))
    return chat


@app.put("/api/chats/{chat_id}")
async def api_chat_save(chat_id: str, request: Request):
    body = await request.json()
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise HTTPException(400, "messages required")
    try:
        return await asyncio.to_thread(chat_history.store().save, chat_id, messages,
                                       model=body.get("model") or STATE.model_id, title=body.get("title"))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.patch("/api/chats/{chat_id}")
async def api_chat_patch(chat_id: str, request: Request):
    body = await request.json()
    st = chat_history.store()
    ok = True
    if "title" in body:
        ok = await asyncio.to_thread(st.rename, chat_id, str(body["title"]))
    if "pinned" in body:
        ok = await asyncio.to_thread(st.pin, chat_id, bool(body["pinned"])) and ok
    if not ok:
        raise HTTPException(404, "no such chat")
    return {"status": "ok"}


@app.delete("/api/chats/{chat_id}")
async def api_chat_delete(chat_id: str, forget_learned: int = 0):
    """Delete a chat everywhere (messages, search index, vectors, versions). With
    ``forget_learned=1`` memories learned only from it go too."""
    if not await asyncio.to_thread(chat_history.store().delete, chat_id):
        raise HTTPException(404, "no such chat")
    forgotten = []
    if forget_learned:
        forgotten = await asyncio.to_thread(pm.store().forget_chat, chat_id)
        _PROFILES.clear()
    _PROFILES.pop(chat_id, None)
    memory_engine.EXTRACTOR.events.pop(chat_id, None)
    _forget_traces(chat_id=chat_id)
    return {"status": "deleted", "forgotten": len(forgotten)}


@app.post("/api/chats/delete-all")
async def api_chats_delete_all(request: Request):
    body = await request.json()
    if body.get("confirm") != "DELETE":
        raise HTTPException(400, "send {\"confirm\": \"DELETE\"}")
    n = await asyncio.to_thread(chat_history.store().delete_all)
    _TRACES.clear()
    return {"status": "deleted", "count": n}


@app.get("/api/skills")
async def api_skills(refresh: int = 0):
    found = await asyncio.to_thread(skills.all_skills, bool(refresh))
    on = set(skills.enabled_ids())
    used = sum(s.chars for s in found if s.id in on)
    return {"root": str(skills.root()), "budget": skills.BUDGET_CHARS, "used": used,
            "skills": [{"id": s.id, "pack": s.pack, "name": s.name, "description": s.description,
                        "chars": s.chars, "enabled": s.id in on} for s in found]}


@app.post("/api/skills/toggle")
async def api_skills_toggle(request: Request):
    data = await request.json()
    try:
        ids = await asyncio.to_thread(skills.set_enabled, str(data.get("id") or ""), bool(data.get("enabled")))
    except KeyError:
        raise HTTPException(404, "No such skill") from None
    return {"enabled": ids}


@app.get("/api/skills/suggestions/{token}")
async def api_skill_suggestions(token: str):
    found = await skill_finder.result(token[:32])
    if found is None:
        raise HTTPException(404, "No such search")
    return found


@app.post("/api/skills/install")
async def api_skill_install(request: Request):
    data = await request.json()
    try:
        return await skill_finder.install(str(data.get("repo") or ""))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"GitHub: {type(exc).__name__}") from None


@app.get("/api/keys")
async def api_keys():
    return {"providers": await asyncio.to_thread(key_vault.listing),
            "web": os.environ.get("HIVI_WEB", "1").strip().lower() not in ("0", "false", "off", "no")}


@app.put("/api/keys/{provider}")
async def api_keys_put(provider: str, request: Request):
    data = await request.json()
    try:
        await asyncio.to_thread(key_vault.put, provider, data.get("key"))
    except KeyError:
        raise HTTPException(404, "Unknown provider") from None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    cloud_chat._MODELS.pop(provider, None)
    return {"ok": True}


@app.delete("/api/keys/{provider}")
async def api_keys_delete(provider: str):
    cloud_chat._MODELS.pop(provider, None)
    return {"deleted": await asyncio.to_thread(key_vault.delete, provider)}


@app.get("/api/cloud/models")
async def api_cloud_models(refresh: int = 0):
    out, errors = {}, {}
    for p in key_vault.PROVIDERS.values():
        if p.kind != "chat" or not key_vault.has(p.id):
            continue
        try:
            out[p.id] = await cloud_chat.list_models(p.id, refresh=bool(refresh))
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            errors[p.id] = f"HTTP {status}" if status else type(exc).__name__
    return {"models": out, "errors": errors}


@app.get("/api/soul/mood")
async def api_soul_mood(text: str = ""):
    return soul.read_mood(text).to_dict()


# --------------------------------------------------------------------------- #
# Chat model router
# --------------------------------------------------------------------------- #

def _is_loaded(model: ModelEntry) -> bool:
    return STATE.model_id == model.id and STATE.status == "ready"


async def _enter_with_model(target: ModelEntry | None) -> None:
    """Hold the backend gate with ``target`` loaded (any model when None).

    Swaps wait for in-flight requests to drain and are serialised by
    SWITCH_LOCK, so one agent's switch never cuts off another agent's reply.
    """
    deadline = time.monotonic() + _SWITCH_WAIT_S
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise HTTPException(503, "timed out waiting for a model switch")
        if target is None or _is_loaded(target):
            if not await GATE.enter(remaining):
                raise HTTPException(503, "backend switching; request timed out waiting")
            if target is None or _is_loaded(target):
                return
            GATE.leave()  # another switch won the race; try again
            continue
        acquired = await asyncio.to_thread(SWITCH_LOCK.acquire, True, remaining)
        if not acquired:
            raise HTTPException(503, f"timed out waiting to load {target.name}")
        try:
            if _is_loaded(target):
                continue  # someone else loaded it while we waited
            GATE.close()
            t0 = time.perf_counter()
            drained = await GATE.wait_idle(_SWITCH_DRAIN_S)
            waited = time.perf_counter() - t0
            if not drained:
                print(f"HIVI: switching with {GATE.foreground} chat request(s) still running")
            note_switch_wait(waited)
            state = await asyncio.to_thread(select_model, target)
            ok, detail = state.status == "ready", state.detail
        finally:
            GATE.open()
            SWITCH_LOCK.release()
        if not ok:
            raise HTTPException(502, f"could not load {target.name}: {detail}")


def _wants_stream(raw: bytes) -> bool:
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return False
    return isinstance(body, dict) and bool(body.get("stream"))


# Token calibration. HIVI estimates tokens without the model (fast, errs high). If
# llama.cpp still reports a prompt bigger than the window (an unusual tokenizer),
# the real ratio is learned per model and the budget shrinks to match from then on.
_TOKEN_SCALE: dict[str, float] = {}


def _too_long_text(fit: Any) -> str:
    return context_budget.too_long_reply(
        fit, STATE.name, window=STATE.context_size,
        scale=_TOKEN_SCALE.get(STATE.model_id or "", 1.0))


def _fit_window() -> int | None:
    ctx = STATE.context_size
    if not ctx:
        return None
    return int(ctx / _TOKEN_SCALE.get(STATE.model_id or "", 1.0))


def _calibrate(body: dict[str, Any], real_prompt: int) -> None:
    est = context_budget.prompt_tokens(body.get("messages") or [])
    if est <= 0 or real_prompt <= 0:
        return
    key = STATE.model_id or ""
    scale = max(1.0, real_prompt / est) * 1.08
    _TOKEN_SCALE[key] = max(_TOKEN_SCALE.get(key, 1.0), min(scale, 4.0))
    print(f"HIVI context: {key} counts {real_prompt} tokens where HIVI estimated {est}; "
          f"budget scaled by {_TOKEN_SCALE[key]:.2f}")


# Answers that are code or long writing get the whole free window (see fit_request).
_FILL_INTENTS = ("coding", "writing", "architecture")


def _fills_window(extra: dict[str, str], request: Request) -> bool:
    if request.headers.get("x-hivi-continue") == "1":
        return True
    if request.headers.get("x-hivi-think") == "on":
        return True   # thinking forced on from the UI: room for the reasoning and the answer
    intents = (extra.get("X-HIVI-HAIE-Intents") or "").split(",")
    return any(i.strip() in _FILL_INTENTS for i in intents)


def _fit_context(raw: bytes, fill: bool = False,
                 continuing: bool = False) -> tuple[bytes, context_budget.Fit | None]:
    """Fit the request inside the loaded model's window (see context_budget)."""
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return raw, None
    if not isinstance(body, dict):
        return raw, None
    fit = context_budget.fit_request(body, _fit_window(), fill=fill, continuing=continuing)
    if fit is None:
        return raw, None
    if fit.dropped or fit.thinking_off:
        print(f"HIVI context: {fit.prompt}/{fit.ctx} tokens; " + "; ".join(fit.notes))
    return json.dumps(body).encode("utf-8"), fit


# One read-ahead at a time. The UI holds back a newer draft until the last one is
# answered and then sends only the latest, so a busy answer here loses nothing.
_PREFILLING = False


def _read_ahead_enabled() -> bool:
    return os.environ.get("HIVI_READ_AHEAD", "1").strip().lower() not in ("0", "false", "no", "off")


async def _prefill(raw: bytes, ctx: dict[str, Any], request: Request) -> Response:
    """Read ahead: have llama.cpp read the message while the user is still writing it.

    The UI sends the conversation as it will be once sent (history, any attachment,
    and the words typed so far) after the user attaches something or pauses typing.
    llama.cpp keeps what it read in its prompt cache, so when the real message
    arrives only what changed since is new and the answer starts almost at once.
    No reply is ever generated here (llama.cpp only reads: n_predict 0), the draft is
    not logged or stored, and the read is skipped when another is still running.

    Always answers 204; best effort. Skipped when no llama.cpp model is ready, while
    an image is drawing, when it would not fit the window, or when HIVI_READ_AHEAD=0.
    """
    global _PREFILLING
    if not _read_ahead_enabled():
        return Response(status_code=204, headers={"X-HIVI-Prefill": "off"})
    if (STATE.engine != "llama" or STATE.status != "ready" or not STATE.model_id
            or IMAGE_GPU.busy or IMAGE_GPU.parked):
        return Response(status_code=204, headers={"X-HIVI-Prefill": "skipped"})
    if _PREFILLING:
        return Response(status_code=204, headers={"X-HIVI-Prefill": "busy"})
    _PREFILLING = True
    try:
        return await _prefill_once(raw, ctx)
    finally:
        _PREFILLING = False


_CUT = "\u2063HIVI-READ-AHEAD-END\u2063"   # marks where the read-ahead stops in the template


def _settled_part(content: str) -> str:
    """The start of a draft that the sent message will begin with, token for token.

    Attachments up to their closing tag, then the words typed so far minus the last
    one (it may still grow: "the" can become "there"). Each cut sits just before a
    spot the tokenizer always splits at ("</documents>", or a space before a letter),
    so llama.cpp sees the same tokens for the draft and for the finished message.
    """
    cut = pasted.block_end(content)
    if cut:
        docs = content[:cut]
        end = docs.rfind("</documents>")
        words = content[cut:]
    else:
        docs, end, words = "", -1, content
    for i in range(len(words) - 1, 0, -1):
        if words[i] == " " and words[i - 1].isalnum() and words[i + 1:i + 2].isalpha():
            return docs + words[:i]
    return docs[:end] if end >= 0 else ""


async def _read_ahead_prompt(body: dict[str, Any]) -> str | None:
    """The chat as llama.cpp will see it, cut at the end of what is settled.

    Hybrid and recurrent models (Qwen3.5+, Qwen4 35B-A3B) can only reuse a cached
    prompt the next one continues to the end, or rewind to a checkpoint (8192
    tokens apart). A read-ahead through the chat endpoint ends in the template's
    end-of-turn and assistant markers, which the sent message does not have there,
    so it was thrown away (measured: 0 of 548 tokens reused). Cut before them, the
    sent message continues it exactly and only its new words are read (0.39 s).
    None when the template cannot be rendered here (then the chat endpoint is used).
    """
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs or not isinstance(msgs[-1], dict) \
            or msgs[-1].get("role") != "user":
        return None
    if any(not isinstance(m, dict) or not isinstance(m.get("content", ""), str) for m in msgs):
        return None   # images: the raw prompt would lose them
    marked = [*msgs[:-1], {**msgs[-1], "content": _settled_part(msgs[-1]["content"]) + _CUT}]
    keys = ("model", "chat_template_kwargs", "reasoning_effort", "enable_thinking")
    req = {"messages": marked, **{k: body[k] for k in keys if k in body}}
    try:
        r = await _backend_client().post(f"{BACKEND_BASE}/apply-template", json=req)
        prompt = r.json().get("prompt") if r.status_code < 400 else None
    except (httpx.HTTPError, ValueError):
        return None
    if not isinstance(prompt, str) or prompt.count(_CUT) != 1:
        return None
    return prompt[:prompt.index(_CUT)]


async def _prefill_once(raw: bytes, ctx: dict[str, Any]) -> Response:
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return Response(status_code=204, headers={"X-HIVI-Prefill": "skipped"})
    if not isinstance(body, dict):
        return Response(status_code=204, headers={"X-HIVI-Prefill": "skipped"})
    if pasted.block_end(_last_user_text(body)):
        # A long attachment: the GPU is better spent reading it. A typed draft leaves
        # memory learning running (it has its own slot): typing is not a reason to
        # forget what the last reply taught.
        memory_engine.EXTRACTOR.cancel()
    auto: dict[str, str] = {}
    if ctx["hivi_chat"]:
        body, _ = await _prepare_chat(body, ctx, note=False)
        draft = context_budget.trim_for_signals(_last_user_text(body))
        if memory_engine.EMBEDDER.ready() and not ctx["temporary"]:
            _background(memory_engine.RECALL.prefetch(draft))
        body, auto = await auto_context.apply(body, ctx["chat_id"], draft,
                                              web_mode=request_web_mode(ctx), draft=True)
    # Same HAIE pass as the real message. Templates like Qwen4 write the thinking
    # switch and effort at the very top of the prompt: a read-ahead with other
    # thinking fields than the message that follows is a different prompt, and
    # llama.cpp then re-reads the whole chat for that message (measured: 0 of 412
    # tokens reused, 5.6 s instead of 0.4 s to the first token).
    adapted, _ = await asyncio.to_thread(
        lambda: _adapt_chat_body(json.dumps(body).encode("utf-8"), log=False))
    body = json.loads(adapted)
    fit = context_budget.fit_request(body, STATE.context_size)
    if fit is None or fit.too_long:
        return Response(status_code=204, headers={"X-HIVI-Prefill": "skipped"})
    current = await asyncio.to_thread(_current_backend_model)
    body.update({"model": current or body.get("model") or "local", "stream": False,
                 "max_tokens": 1, "temperature": 0.0, "cache_prompt": True})
    slot = slot_for(background=False)
    if slot is not None:
        body["id_slot"] = slot   # the slot the real message will use
    body.pop("stream_options", None)
    body = _fix_thinking_obj(body)
    # Background: a model switch never waits for a read-ahead.
    if not await GATE.enter(5.0, background=True):
        return Response(status_code=204, headers={"X-HIVI-Prefill": "skipped"})
    t0 = time.perf_counter()
    try:
        prompt = await _read_ahead_prompt(body)
        if prompt is not None:
            # Read only (n_predict 0): nothing is generated, so nothing has to be undone.
            read = {"model": body["model"], "prompt": prompt, "n_predict": 0,
                    "cache_prompt": True}
            if "id_slot" in body:
                read["id_slot"] = body["id_slot"]
            r = await _backend_client().post(f"{BACKEND_BASE}/completion", json=read)
        else:
            r = await _backend_client().post(f"{BACKEND_BASE}/v1/chat/completions", json=body)
        ok = r.status_code < 400
    except httpx.HTTPError:
        ok = False
    finally:
        GATE.leave(background=True)
    secs = time.perf_counter() - t0
    return Response(status_code=204, headers={"X-HIVI-Prefill": "read" if ok else "failed",
                                              "X-HIVI-Prefill-Seconds": f"{secs:.1f}",
                                              "X-HIVI-Prefill-Tokens": str(fit.prompt),
                                              **({"X-HIVI-Auto": auto["X-HIVI-Auto"]}
                                                 if "X-HIVI-Auto" in auto else {})})


def _requested_model(raw: bytes) -> str | None:
    try:
        body = json.loads(raw.decode("utf-8"))
    except Exception:
        return None
    model = body.get("model") if isinstance(body, dict) else None
    return model if isinstance(model, str) else None


def _with_slot(raw: bytes, slot: int | None) -> bytes:
    """Pin a llama.cpp request to its slot (runtime.slot_for); a client's own id_slot wins."""
    if slot is None:
        return raw
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return raw
    if not isinstance(body, dict) or "id_slot" in body:
        return raw
    body["id_slot"] = slot
    return json.dumps(body).encode("utf-8")


def _with_backend_model(raw: bytes, current: str | None) -> bytes:
    """Colibrì 404s on unknown model names, so send the loaded model's own id."""
    if not current:
        return raw
    try:
        body = json.loads(raw.decode("utf-8"))
    except Exception:
        return raw
    if not isinstance(body, dict):
        return raw
    body["model"] = current
    return json.dumps(body).encode("utf-8")


@app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
async def openai_proxy(path: str, request: Request):
    # Covers both /v1/chat/completions and /v1/completions.
    is_generation = request.method == "POST" and path.endswith("completions")
    if not is_generation:
        if request.method == "GET" and path.rstrip("/") == "models" and backend_model_name():
            return await _active_models_only(request)
        return await _proxy_buffered(request, f"v1/{path}")

    speed_started = time.perf_counter()
    raw = await request.body()
    ctx = _chat_context(request)
    if not ctx["internal"]:
        _note_activity()
    if request.headers.get("x-hivi-prefill") == "1" and path.endswith("chat/completions"):
        return await _prefill(raw, ctx, request)
    user_text = ""
    convo: list[dict[str, Any]] | None = None
    memory_headers: dict[str, str] = {}
    if ctx["hivi_chat"] and path.endswith("chat/completions"):
        try:
            body_obj = json.loads(raw.decode("utf-8"))
        except ValueError:
            body_obj = None
        if isinstance(body_obj, dict):
            continuing = request.headers.get("x-hivi-continue") == "1"
            user_text = "" if continuing else _last_user_text(body_obj)
            if not continuing and not ctx["temporary"] and ctx["chat_id"] and not ctx["internal"]:
                convo = [m for m in body_obj.get("messages", [])
                         if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
                if convo and convo[-1].get("role") == "user":
                    cloud_name = request.headers.get("x-hivi-cloud")
                    _background(asyncio.to_thread(_persist_arrival, ctx, convo,
                                                  (cloud_name or STATE.model_id or None)))
                else:
                    convo = None
            command = pm.parse_command(user_text) if not ctx["temporary"] and user_text else None
            if command:
                memory_engine.EXTRACTOR.cancel()
                result = await _memory_command(command[0], command[1], ctx)
                reply = _command_reply(command[0], result, "")
                if body_obj.get("stream"):
                    return _sse_text(reply, STATE.model_id, {"X-HIVI-Memory": "command"})
                return _json_reply(reply, STATE.model_id)
            memory_engine.EXTRACTOR.cancel()   # a new message outranks learning from the last one
            target = cloud_chat.parse_target(request.headers.get("x-hivi-cloud"))
            body_obj, memory_headers = await _prepare_chat(body_obj, {**ctx, "cloud": target is not None})
            if user_text:
                body_obj, auto_headers = await auto_context.apply(
                    body_obj, ctx["chat_id"], context_budget.trim_for_signals(user_text),
                    web_mode=request.headers.get("x-hivi-web"), draft=False)
                memory_headers.update(auto_headers)
            raw = json.dumps(body_obj).encode("utf-8")
            if target is not None:
                on_cloud_reply = None
                if user_text:
                    def on_cloud_reply(reply_text: str, _u=user_text, _c=ctx, _cv=convo,
                                       _m=request.headers.get("x-hivi-cloud")) -> None:
                        _after_reply(_u, reply_text, _c, _cv, _m)
                return await cloud_chat.respond(body_obj, target[0], target[1], memory_headers,
                                                on_reply=on_cloud_reply)
    resolved = await asyncio.to_thread(model_router.resolve, _requested_model(raw))
    if IMAGE_GPU.parked and not STATE.model_id:
        if resolved is None:
            await IMAGE_GPU.reload_now()   # a chat message wakes the parked chat model now
        else:
            IMAGE_GPU.cancel_timer()       # this request loads its own model
            IMAGE_GPU.parked = None
            await asyncio.to_thread(image_server.SERVER.stop)
    await _enter_with_model(resolved.model if resolved else None)
    released = False
    handed_off = False  # True once a streaming response owns the release

    def release() -> None:
        nonlocal released
        if not released:
            released = True
            GATE.leave()

    try:
        if resolved is not None or backend_model_name():
            # Router mode needs a real preset name even for "local" / unknown names.
            current = await asyncio.to_thread(_current_backend_model)
            raw = _with_backend_model(raw, current)
        # Before HAIE and fitting, so continuation parts (built from this body) keep it.
        raw = _with_slot(raw, slot_for(request.headers.get("x-hivi-internal") == "memory"))
        extra: dict[str, str] = {}
        adapted = raw
        if path.endswith("chat/completions"):
            # Internal / tooling can skip HAIE with this header (semantic classify already
            # talks to BACKEND_BASE directly; this is for any HIVI-level callers).
            skip = request.headers.get("x-hivi-haie-skip", "").strip() in ("1", "true", "yes")
            if not skip:
                adapted, extra = await asyncio.to_thread(_adapt_chat_body, raw)
        pre_fit = adapted
        fills = _fills_window(extra, request)
        continuing_req = request.headers.get("x-hivi-continue") == "1"
        if path.endswith("chat/completions"):
            adapted, fit = await asyncio.to_thread(_fit_context, adapted, fills, continuing_req)
            if fit is not None:
                extra.update(fit.headers())
                if fit.max_tokens:
                    extra["X-HIVI-HAIE-Max-Tokens"] = str(fit.max_tokens)
                if fit.thinking_off:
                    extra["X-HIVI-HAIE-Thinking"] = "off"
                if fit.too_long:
                    reply = _too_long_text(fit)
                    if _wants_stream(adapted):
                        return _sse_text(reply, STATE.model_id, {**extra, "X-HIVI-HAIE-Path": "context"})
                    return _json_reply(reply, STATE.model_id)
        if resolved is not None:
            extra["X-HIVI-Model"] = resolved.model.id
            extra["X-HIVI-Model-Via"] = resolved.via
        extra.update(memory_headers)
        on_reply = None
        if ctx["hivi_chat"] and user_text:
            def on_reply(reply_text: str, _u=user_text, _c=ctx, _cv=convo, _m=STATE.model_id) -> None:
                _after_reply(_u, reply_text, _c, _cv, _m)

        async def receive():
            return {"type": "http.request", "body": adapted, "more_body": False}

        request = Request(request.scope, receive)
        try:
            wants_stream = bool(json.loads(adapted.decode("utf-8")).get("stream"))
        except Exception:
            wants_stream = False
        # Keep going past the length limit unless the client capped the answer itself.
        go_on = (path.endswith("chat/completions") and not _client_capped(raw)
                 and request.headers.get("x-hivi-no-continue") != "1")
        if go_on:
            try:
                base = json.loads(pre_fit.decode("utf-8"))
            except ValueError:
                base = None
            if isinstance(base, dict):
                extra["X-HIVI-Continues"] = "server"
                if wants_stream:
                    response = await _stream_chat(
                        request, f"v1/{path}", base, adapted, extra, on_close=release,
                        speed_started=speed_started,
                        speed_model=STATE.name or STATE.model_id or _requested_model(raw),
                        on_reply=on_reply, fills=fills)
                    handed_off = True
                    return response
                return await _buffered_chat(request, f"v1/{path}", base, adapted, extra,
                                            on_reply=on_reply, fills=fills)
        if wants_stream:
            # The stream releases the gate when the last chunk is sent.
            response = await _proxy_stream(
                request, f"v1/{path}", adapted, extra, on_close=release,
                speed_started=speed_started,
                speed_model=STATE.name or STATE.model_id or _requested_model(raw),
                speed_engine=STATE.engine,
                on_reply=on_reply,
            )
            handed_off = True
            return response
        response = await _proxy_buffered(request, f"v1/{path}", adapted, extra)
        _record_buffered_speed(
            response,
            speed_started,
            STATE.name or STATE.model_id or _requested_model(raw),
            STATE.engine,
        )
        if on_reply:
            try:
                data = json.loads(response.body)
                on_reply(str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""))
            except (ValueError, AttributeError):
                pass
        return response
    finally:
        if not handed_off:
            release()  # idempotent: safe if the stream already released on failure


def _client_capped(raw: bytes) -> bool:
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return True
    return not isinstance(body, dict) or body.get("max_tokens") is not None \
        or body.get("max_completion_tokens") is not None


def _refit(base: dict[str, Any], *, fills: bool, continuing: bool) -> tuple[dict[str, Any], Any]:
    body = json.loads(json.dumps(base))   # a fresh copy: fit trims in place
    fit = context_budget.fit_request(body, _fit_window(), fill=fills or continuing,
                                     continuing=continuing)
    return body, fit


async def _body_of(resp: Response) -> bytes:
    it = getattr(resp, "body_iterator", None)
    if it is None:
        return bytes(resp.body or b"")
    return b"".join([c async for c in it])


async def _send_fitted(request: Request, path: str, base: dict[str, Any], first: bytes | None,
                       *, fills: bool, continuing: bool, stream: bool) -> Response | None:
    """Send a chat request (through _proxy_stream / _proxy_buffered). If llama.cpp says
    the prompt is bigger than the window, learn the real token ratio, fit again and
    resend (twice at most). None when it cannot fit at all."""
    payload = first
    sent: dict[str, Any] | None = json.loads(first) if first else None
    for _ in range(3):
        if payload is None:
            sent, fit = await asyncio.to_thread(_refit, base, fills=fills, continuing=continuing)
            if fit is not None and fit.too_long:
                return None
            sent["stream"] = stream
            payload = json.dumps(sent).encode("utf-8")
        resp = await (_proxy_stream(request, path, payload) if stream
                      else _proxy_buffered(request, path, payload))
        if resp.status_code != 400:
            return resp
        raw = await _body_of(resp)
        over = long_answers.context_exceeded(400, raw)
        if not over or sent is None:
            return Response(raw, status_code=400, media_type="application/json")
        _calibrate(sent, over[0])
        payload = None
    return None


def _event_bytes(obj: Any) -> bytes:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()


async def _stream_chat(request: Request, path: str, base: dict[str, Any], first: bytes,
                       extra_headers: dict[str, str], *, on_close: Callable[[], None],
                       speed_started: float, speed_model: str | None,
                       on_reply: Callable[[str], None] | None, fills: bool) -> Response:
    """Stream a chat reply and keep it going until the model ends it (long_answers)."""
    try:
        upstream = await _send_fitted(request, path, base, first, fills=fills,
                                      continuing=False, stream=True)
    except BaseException:
        on_close()
        raise
    if upstream is None:
        # Bigger than the window even after measuring the real token count.
        on_close()
        _, fit = await asyncio.to_thread(_refit, base, fills=fills, continuing=False)
        if fit is None:
            raise HTTPException(502, "prompt does not fit the context window")
        h = {**extra_headers, **fit.headers(), "X-HIVI-HAIE-Path": "context"}
        return _sse_text(_too_long_text(fit), STATE.model_id, h)
    if upstream.status_code >= 400:
        detail = await _body_of(upstream)
        on_close()
        return Response(detail, status_code=upstream.status_code,
                        media_type="application/json", headers=extra_headers)
    tracker = _SpeedTracker(speed_started, speed_model, STATE.engine)
    mode = "prefill" if STATE.engine == "llama" else "ask"

    async def chunks_of(resp: Response):
        it = getattr(resp, "body_iterator", None)
        if it is None:
            yield bytes(resp.body or b"")
            return
        try:
            async for c in it:
                yield c if isinstance(c, bytes) else str(c).encode("utf-8")
        finally:
            closer = getattr(it, "aclose", None)
            if closer:
                await closer()

    async def events():
        nonlocal upstream, mode
        answer = ""
        parts = 0
        try:
            while True:
                got = ""
                finish = None
                # "ask" mode: hold the first characters of a part until a code fence the
                # model reopened can be seen (and dropped).
                holding = bool(parts) and mode == "ask"
                pending = ""
                template: dict | None = None
                parser = long_answers.SSEEvents()

                def out(obj: dict) -> bytes:
                    data = _event_bytes(obj)
                    tracker.feed(data)
                    return data

                async for chunk in chunks_of(upstream):
                    for data in [*parser.feed(chunk)]:
                        if data == "[DONE]":
                            continue
                        try:
                            obj = json.loads(data)
                        except ValueError:
                            continue
                        if not isinstance(obj, dict):
                            continue
                        choice = (obj.get("choices") or [{}])[0]
                        if not isinstance(choice, dict):
                            choice = {}
                        delta = choice.get("delta") or {}
                        piece = delta.get("content") if isinstance(delta, dict) else None
                        if isinstance(piece, str) and piece:
                            got += piece
                        fr = choice.get("finish_reason")
                        if fr:
                            finish = fr
                            choice["finish_reason"] = None   # decided once the answer is whole
                        if holding and isinstance(piece, str) and piece:
                            template = template or obj
                            pending += piece
                            if len(pending) < 60 and "\n" not in pending:
                                continue
                            delta["content"] = long_answers.join(answer, pending, "ask")[len(answer):]
                            holding = False
                            pending = ""
                        yield out(obj)
                for data in parser.rest():
                    if data != "[DONE]":
                        try:
                            yield out(json.loads(data))
                        except ValueError:
                            pass
                if holding and pending and template is not None:
                    t = json.loads(json.dumps(template))
                    t["choices"][0]["delta"] = {"content": long_answers.join(answer, pending, "ask")[len(answer):]}
                    yield out(t)
                answer = long_answers.join(answer, got, mode)
                go_on = (finish == "length" and bool(got.strip()) and parts < long_answers.MAX_PARTS
                         and not long_answers.looping(answer))
                end = {"object": "chat.completion.chunk", "model": STATE.model_id or "hivi",
                       "choices": [{"index": 0, "delta": {}, "finish_reason": finish or "stop"}]}
                if not go_on:
                    yield out(end)
                    yield b"data: [DONE]\n\n"
                    return
                parts += 1
                print(f"HIVI long answer: part {parts + 1} ({len(answer):,} characters so far, {mode})")
                nxt = None
                for attempt in ([mode, "ask"] if mode == "prefill" else [mode]):
                    cbase = long_answers.continuation_body(base, answer, attempt)
                    resp = await _send_fitted(request, path, cbase, None, fills=True,
                                              continuing=True, stream=True)
                    if resp is not None and resp.status_code < 400:
                        nxt, mode = resp, attempt
                        break
                    raw = b"" if resp is None else await _body_of(resp)
                    if resp is None or not long_answers.prefill_refused(resp.status_code, raw):
                        break
                if nxt is None:
                    end["choices"][0]["finish_reason"] = "length"
                    yield out(end)
                    yield b"data: [DONE]\n\n"
                    return
                upstream = nxt
        finally:
            tracker.finish()
            on_close()
            if on_reply:
                on_reply(answer)

    headers = {"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no",
               "Access-Control-Expose-Headers": _HAIE_EXPOSE, **extra_headers}
    return StreamingResponse(events(), media_type="text/event-stream", headers=headers)


async def _buffered_chat(request: Request, path: str, base: dict[str, Any], first: bytes,
                         extra_headers: dict[str, str], *,
                         on_reply: Callable[[str], None] | None, fills: bool) -> Response:
    """Non-streaming version: the parts are joined before the reply is returned."""
    resp = await _send_fitted(request, path, base, first, fills=fills, continuing=False,
                              stream=False)
    if resp is None:
        _, fit = await asyncio.to_thread(_refit, base, fills=fills, continuing=False)
        if fit is None:
            return JSONResponse({"error": "prompt does not fit the context window"}, 502)
        return _json_reply(_too_long_text(fit), STATE.model_id)
    raw = await _body_of(resp)
    if resp.status_code >= 400:
        return Response(raw, status_code=resp.status_code, media_type="application/json",
                        headers=extra_headers)
    try:
        data = json.loads(raw)
    except ValueError:
        return Response(raw, status_code=resp.status_code, headers=extra_headers)
    answer = ""
    mode = "prefill" if STATE.engine == "llama" else "ask"
    for part in range(long_answers.MAX_PARTS + 1):
        choice = (data.get("choices") or [{}])[0]
        got = str((choice.get("message") or {}).get("content") or "")
        answer = long_answers.join(answer, got, mode)
        if (choice.get("finish_reason") != "length" or not got.strip()
                or part == long_answers.MAX_PARTS or long_answers.looping(answer)):
            break
        nxt_data = None
        for attempt in ([mode, "ask"] if mode == "prefill" else [mode]):
            cbase = long_answers.continuation_body(base, answer, attempt)
            cbase["stream"] = False
            nxt = await _send_fitted(request, path, cbase, None, fills=True, continuing=True,
                                     stream=False)
            body = b"" if nxt is None else await _body_of(nxt)
            if nxt is not None and nxt.status_code < 400:
                nxt_data, mode = json.loads(body), attempt
                break
            if nxt is None or not long_answers.prefill_refused(nxt.status_code, body):
                break
        if nxt_data is None:
            break
        data = nxt_data
    choice = (data.get("choices") or [{}])[0]
    choice.setdefault("message", {})["content"] = answer
    data["choices"] = [choice]
    if on_reply:
        on_reply(answer)
    return JSONResponse(data, headers=extra_headers)


async def _active_models_only(request: Request) -> Response:
    """Router mode lists every preset in /v1/models; clients that take data[0]
    (the chat UI, many OpenAI tools) must see only the model that is active."""
    resp = await _proxy_buffered(request, "v1/models")
    active = backend_model_name()
    try:
        body = json.loads(resp.body)
        rows = [r for r in body.get("data") or [] if isinstance(r, dict) and r.get("id") == active]
        body["data"] = rows or [{"id": active, "object": "model", "owned_by": "hivi"}]
        if isinstance(body.get("models"), list):
            body["models"] = [m for m in body["models"]
                              if isinstance(m, dict) and active in (m.get("name"), m.get("model"))]
    except Exception:
        return resp
    return JSONResponse(body, status_code=resp.status_code)


def _current_backend_model() -> str | None:
    """The id the running backend advertises (model names change on every switch)."""
    routed = backend_model_name()  # router mode: /v1/models lists every preset
    if routed:
        return routed
    # One backend process serves one model under one name: ask once per process
    # instead of an extra HTTP round trip before every chat and memory request.
    key = (STATE.pid, STATE.model_id)
    cacheable = STATE.pid is not None and STATE.status == "ready"
    if cacheable and _BACKEND_ID["key"] == key:
        return _BACKEND_ID["id"]
    try:
        with httpx.Client(timeout=3.0) as client:
            r = client.get(f"{BACKEND_BASE}/v1/models")
            rows = r.json().get("data") or []
            if rows and isinstance(rows[0], dict) and rows[0].get("id"):
                name = str(rows[0]["id"])
                if cacheable:
                    _BACKEND_ID.update(key=key, id=name)
                return name
    except Exception:
        return None
    return None


_BACKEND_ID: dict[str, Any] = {"key": None, "id": None}


@app.api_route("/memory/v1/{path:path}", methods=["GET", "POST"])
async def memory_proxy(path: str, request: Request):
    """OpenAI-compatible endpoint for Hindsight (point its LLM base URL here).

    No HAIE param injection, the model name is rewritten to whatever is loaded
    now, and requests wait out model switches instead of failing. Memory calls
    are background work: a switch does not wait for them. If one is cut off by a
    switch it is sent again, unchanged, once the new model is up.
    """
    original = await request.body()
    for attempt in range(1 + _MEMORY_RETRIES):
        if not await GATE.enter(_MEMORY_WAIT_S, background=True):
            raise HTTPException(503, "backend switching; memory request timed out waiting")
        generation = GATE.generation
        try:
            raw = original
            if request.method == "POST" and raw:
                try:
                    body = json.loads(raw.decode("utf-8"))
                    if isinstance(body, dict) and "model" in body:
                        current = await asyncio.to_thread(_current_backend_model)
                        if current:
                            body["model"] = current
                        raw = json.dumps(body).encode("utf-8")
                except Exception:
                    pass
                if path.endswith("completions"):
                    raw = _with_slot(raw, slot_for(background=True))
            try:
                resp = await _proxy_buffered(request, f"v1/{path}", raw)
            except HTTPException:
                if GATE.generation != generation and attempt < _MEMORY_RETRIES:
                    continue  # cut off by a switch: retry on the new model
                raise
            if resp.status_code >= 500 and GATE.generation != generation \
                    and attempt < _MEMORY_RETRIES:
                continue
            return resp
        finally:
            GATE.leave(background=True)
    raise HTTPException(503, "memory request kept being cut off by model switches")


@app.get("/health")
async def health_proxy(request: Request):
    return await _proxy_buffered(request, "health")


class _NoCacheStaticFiles(StaticFiles):
    """Static UI files (brand images, styles) with the same no-cache rule as the home page."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers.update(_NO_CACHE)
        return response


if (HERE / "static").exists():
    app.mount("/static", _NoCacheStaticFiles(directory=str(HERE / "static")), name="static")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    _OWN_PORT["value"] = args.port
    if _host_name(args.host) not in _LOOPBACK and args.host not in ("0.0.0.0", "::"):
        # Serving on a named address: requests will carry it as their Host.
        os.environ["HIVI_ALLOWED_HOSTS"] = ",".join(
            filter(None, [os.environ.get("HIVI_ALLOWED_HOSTS", ""), args.host]))
    print(f"HIVI UI  http://{args.host}:{args.port}")
    print("API      /api/models  /api/select  /api/status  /api/engine")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
