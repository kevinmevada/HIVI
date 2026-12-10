"""Regression tests for the 2026-12 performance and stability audit."""
from __future__ import annotations

import subprocess
import sys
import threading
import time

import httpx
import pytest

import aux_services
import runtime
import server


# --------------------------------------------------------------------------- #
# Backend log handles are not leaked on every model switch
# --------------------------------------------------------------------------- #

def test_spawn_logged_closes_our_copy_of_the_log(monkeypatch, tmp_path):
    seen = {}
    real_popen = subprocess.Popen

    def spy(args, **kw):
        seen["file"] = kw["stdout"]
        return real_popen(args, **kw)

    monkeypatch.setattr(runtime.subprocess, "Popen", spy)
    log = tmp_path / "backend.log"
    proc = runtime.spawn_logged([sys.executable, "-c", "print('backend up')"], cwd=tmp_path, log=log)
    assert seen["file"].closed, "the parent kept the log handle open (one leak per switch)"
    proc.wait(timeout=30)
    assert "backend up" in log.read_text(encoding="utf-8")
    log.unlink()   # Windows refuses this while any handle is still open


def test_launch_records_the_backend_and_closes_the_log(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "_pidfile", lambda: tmp_path / "pid.json")
    log = tmp_path / "llama.log"
    runtime._launch_raw([sys.executable, "-c", "pass"], cwd=tmp_path, log=log,
                        engine="llama", tag="m1")
    try:
        assert runtime.STATE.pid == runtime.STATE.proc.pid
        assert runtime.STATE.log_path == str(log)
        runtime.STATE.proc.wait(timeout=30)
        log.unlink()
    finally:
        runtime.STATE.proc = None
        runtime.STATE.pid = None


def test_aux_service_spawns_through_spawn_logged(monkeypatch, tmp_path):
    called = {}

    class Proc:
        pid = 4242

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    def fake_spawn(args, *, cwd, log):
        called["log"] = log
        return Proc()

    llama = tmp_path / "llama-server.exe"
    llama.write_bytes(b"")
    model = type("M", (), {"id": "emb", "name": "Emb", "path": str(tmp_path / "e.gguf"),
                           "kind": aux_services.EMBEDDING, "size_gb": 1.0})()
    svc = aux_services.AuxService(aux_services.EMBEDDING)
    monkeypatch.setattr(svc, "pick_model", lambda: model)
    monkeypatch.setattr(svc, "healthy", lambda timeout_s=3.0: True)
    monkeypatch.setattr(svc, "_pidfile", lambda: tmp_path / "aux.json")
    monkeypatch.setattr(svc, "_owned_pids", lambda: set())
    monkeypatch.setattr(aux_services.runtime, "spawn_logged", fake_spawn)
    monkeypatch.setattr(aux_services.runtime, "_port_owner_pid", lambda port: None)
    monkeypatch.setattr(aux_services.paths, "llama_server", lambda: llama)
    monkeypatch.setattr(aux_services.runtime, "_log_dir", lambda: tmp_path)
    monkeypatch.setattr(aux_services, "_start_reaper", lambda: None)
    svc.ensure()
    assert svc.status == "ready" and called["log"].name == "hivi_aux_embedding.log"


# --------------------------------------------------------------------------- #
# CPU threads follow the measured optimum
# --------------------------------------------------------------------------- #

def test_threads_are_physical_cores_minus_two(monkeypatch):
    monkeypatch.delenv("HIVI_THREADS", raising=False)
    monkeypatch.setattr(runtime, "_physical_cores", lambda: 24)
    assert runtime._cpu_threads() == 22      # was capped at 16 (~19% slower generation)
    monkeypatch.setattr(runtime, "_physical_cores", lambda: 4)
    assert runtime._cpu_threads() == 4       # never below 4


def test_threads_env_override_wins(monkeypatch):
    monkeypatch.setenv("HIVI_THREADS", "8")
    monkeypatch.setattr(runtime, "_physical_cores", lambda: 24)
    assert runtime._cpu_threads() == 8


def test_physical_cores_ignores_hyperthreads(monkeypatch):
    class PS:
        @staticmethod
        def cpu_count(logical=True):
            return 16 if logical else 8

    monkeypatch.setattr(runtime, "_psutil", lambda: PS)
    assert runtime._physical_cores() == 8


# --------------------------------------------------------------------------- #
# Streaming: split UTF-8 characters, and the speed tracker's bookkeeping
# --------------------------------------------------------------------------- #

def test_speed_tracker_keeps_characters_split_across_chunks(monkeypatch):
    monkeypatch.setattr(server, "note_speed", lambda result: None)
    event = 'data: {"choices":[{"delta":{"content":"नमस्ते 🙂 hello"}}]}\n\n'.encode()
    cut = event.index("🙂".encode()) + 2          # in the middle of the emoji's 4 bytes
    t = server._SpeedTracker(time.perf_counter(), "m", "llama")
    t.feed(event[:cut])
    t.feed(event[cut:])
    t.finish()
    assert t.reply_text == "नमस्ते 🙂 hello"
    assert "�" not in t.reply_text


def test_speed_tracker_caps_memory_text(monkeypatch):
    monkeypatch.setattr(server, "note_speed", lambda result: None)
    t = server._SpeedTracker(time.perf_counter(), "m", "llama")
    piece = "x" * 1000
    for _ in range(50):
        t.feed(f'data: {{"choices":[{{"delta":{{"content":"{piece}"}}}}]}}\n\n'.encode())
    assert 20000 <= len(t.reply_text) < 21000
    assert t.content_chunks == 50


# --------------------------------------------------------------------------- #
# One pooled client for the backend
# --------------------------------------------------------------------------- #

async def test_backend_client_is_shared_and_recreated_after_close():
    a = server._backend_client()
    assert server._backend_client() is a
    await server._close_backend_client()
    b = server._backend_client()
    assert b is not a and not b.is_closed
    await server._close_backend_client()


async def test_backend_client_follows_a_patched_factory(monkeypatch):
    server._BACKEND_CLIENT.update(key=None, client=None)
    real = server._backend_client()

    class Fake:
        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(server.httpx, "AsyncClient", Fake)
    assert isinstance(server._backend_client(), Fake)
    await real.aclose()
    server._BACKEND_CLIENT.update(key=None, client=None)


# --------------------------------------------------------------------------- #
# The backend's model name is asked once per backend process
# --------------------------------------------------------------------------- #

def test_backend_model_name_cached_per_process(monkeypatch):
    calls = []

    class Client:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url):
            calls.append(url)
            return httpx.Response(200, json={"data": [{"id": f"name-{len(calls)}"}]})

    monkeypatch.setattr(server.httpx, "Client", Client)
    monkeypatch.setattr(server, "backend_model_name", lambda: None)
    monkeypatch.setattr(server, "_BACKEND_ID", {"key": None, "id": None})
    server.STATE.pid, server.STATE.model_id, server.STATE.status = 111, "m1", "ready"
    assert server._current_backend_model() == "name-1"
    assert server._current_backend_model() == "name-1"
    assert len(calls) == 1
    server.STATE.pid = 222                 # a new backend process: ask again
    assert server._current_backend_model() == "name-2"
    server.STATE.status = "starting"       # never cache while a switch is under way
    server._current_backend_model()
    server._current_backend_model()
    assert len(calls) == 4


# --------------------------------------------------------------------------- #
# /api/select and /api/stop never probe the backend on the event loop
# --------------------------------------------------------------------------- #

@pytest.fixture()
def off_loop_status(monkeypatch):
    threads: list[int] = []

    def status():
        threads.append(threading.get_ident())
        return {"status": server.STATE.status}

    def select(model):
        server.STATE.status = "ready"
        return server.STATE

    entry = type("E", (), {"id": "m1", "name": "M1", "engine": "llama"})()
    monkeypatch.setattr(server, "select_model", select)
    monkeypatch.setattr(server, "stop_runtime", lambda: None)
    monkeypatch.setattr(server, "get_model", lambda mid: entry if mid == "m1" else None)
    monkeypatch.setattr(server, "status_dict", status)
    monkeypatch.setattr(server.image_server.SERVER, "stop", lambda: None)
    return threads


async def test_select_and_stop_read_status_off_the_event_loop(off_loop_status):
    loop_thread = threading.get_ident()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),
                                 base_url="http://hivi") as c:
        assert (await c.post("/api/select", json={"id": "m1"})).status_code == 200
        assert (await c.post("/api/stop")).status_code == 200
    assert len(off_loop_status) == 2
    assert loop_thread not in off_loop_status, "status_dict ran on the event loop"


# --------------------------------------------------------------------------- #
# Two llama.cpp slots over one KV pool (chat cache survives background calls)
# --------------------------------------------------------------------------- #

def test_llama_runs_two_slots_on_one_shared_kv_pool(tmp_path):
    from registry import ModelEntry

    m = ModelEntry(id="m", name="M", path=str(tmp_path / "m.gguf"), quant="Q4_K_M", params="9B",
                   size_gb=5.0, engine="llama", engine_reason="")
    args = runtime.build_llama_args(m, llama=tmp_path / "llama-server.exe", threads=8)
    assert args[args.index("-np") + 1] == "2" and "--kv-unified" in args
    preset = runtime.build_llama_preset([m], llama=tmp_path / "llama-server.exe", threads=8)
    assert "np = 2" in preset and "kv-unified = true" in preset


def test_slots_only_for_a_ready_llama_backend(monkeypatch):
    monkeypatch.setattr(runtime.STATE, "engine", "llama")
    monkeypatch.setattr(runtime.STATE, "status", "ready")
    assert runtime.slot_for(False) == 0 and runtime.slot_for(True) == 1
    monkeypatch.setattr(runtime.STATE, "engine", "colibri")
    assert runtime.slot_for(False) is None
