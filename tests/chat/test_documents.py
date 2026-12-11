"""Long pastes as documents (Claude.ai style), a cacheable prompt, and read-ahead."""
from __future__ import annotations

import json

import chat_history
import context_budget as cb
import httpx
import memory_engine
import pasted
import personal_memory as pm
import pytest
import runtime
import server
from fastapi.responses import Response
from haie import plan_request

RealClient = httpx.AsyncClient   # the tests patch httpx.AsyncClient for the backend
REAL_ADAPT = server._adapt_chat_body   # llama_ready swaps HAIE for a pass-through
CODE = "def handler(event):\n    raise ValueError('bad')\n" * 400
LOG = "2026-11-18 ERROR worker failed, connection refused!!!\n" * 300


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HIVI_DATA_ROOT", str(tmp_path / "data"))
    st = pm.MemoryStore(tmp_path / "data" / "memory" / "memory.db")
    pm.set_store(st)
    monkeypatch.setattr(memory_engine, "EXTRACTOR", memory_engine.Extractor())
    monkeypatch.setattr(memory_engine, "RECALL", memory_engine.Recall())
    server._PROFILES.clear()
    yield st
    st.close()
    pm.set_store(None)


def test_wrap_and_split_round_trip():
    docs = [pasted.Doc("Pasted text", LOG), pasted.Doc("app.py", CODE)]
    text = pasted.wrap(docs, "why does it fail?")
    assert text.startswith("<documents>\n<document index=\"1\">\n<source>Pasted text</source>")
    back, question = pasted.split(text)
    assert [d.name for d in back] == ["Pasted text", "app.py"]
    assert back[0].text == LOG and back[1].text == CODE and question == "why does it fail?"
    only = pasted.wrap(docs[:1])
    assert pasted.split(only)[1] == "" and len(pasted.split(only)[0]) == 1
    assert pasted.split("just a question") == ([], "just a question")
    # the read-ahead text is an exact prefix of the real message
    assert text.startswith(pasted.wrap(docs)) and pasted.block_end(text) == len(pasted.wrap(docs))


def test_haie_reads_the_question_not_the_attachment():
    body = {"messages": [{"role": "user", "content": pasted.wrap(
        [pasted.Doc("Pasted text", CODE)], "summarize this in two lines")}]}
    _, meta = plan_request(body, engine="llama", backend_base="http://127.0.0.1:9", model_id=None)
    assert "writing" in meta.intents and "coding" not in meta.intents
    doc_only = {"messages": [{"role": "user", "content": pasted.wrap([pasted.Doc("a.py", CODE)])}]}
    _, meta = plan_request(doc_only, engine="llama", backend_base="http://127.0.0.1:9", model_id=None)
    assert "coding" in meta.intents and meta.length != "short"


def test_mood_memory_and_titles_ignore_the_attachment():
    msg = pasted.wrap([pasted.Doc("Pasted text", LOG)], "what does this log mean")
    assert "ERROR" not in cb.trim_for_signals(msg)
    assert chat_history.make_title([{"role": "user", "content": msg}]) == "what does this log mean"
    assert chat_history.make_title([{"role": "user", "content": pasted.wrap(
        [pasted.Doc("server.log", LOG)])}]) == "server.log"


async def test_a_bare_attachment_is_not_mined_for_personal_facts(store):
    calls = []

    class Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            pass

        async def post(self, *a, **k):
            calls.append(k)
            raise httpx.ConnectError("no")

    memory_engine.httpx.AsyncClient, real = Client, memory_engine.httpx.AsyncClient
    try:
        ev = await memory_engine.EXTRACTOR.run(
            backend_base="http://x", model="m", user_text=pasted.wrap([pasted.Doc("Pasted text", LOG)]),
            reply_text="It is a log.", chat_id="c", chat_title="t")
    finally:
        memory_engine.httpx.AsyncClient = real
    assert ev is None and calls == []


CTX = {"hivi_chat": True, "chat_id": "c1", "title": None, "temporary": False, "internal": False}


async def test_system_prompt_stays_identical_turn_to_turn(store):
    store.update_settings({"user_name": "Lakshya"})
    store.add("Roommate is Ayush", category="people")
    store.add("Deadline for the gait paper is Friday", category="projects")
    first = {"messages": [{"role": "user", "content": pasted.wrap(
        [pasted.Doc("Pasted text", LOG)], "deadline friday hai, what is broken? im stressed")}]}
    out1, h1 = await server._prepare_chat(first, CTX)
    turn = out1["messages"][1]["content"]
    # documents, then the user's own words (both read ahead while typing), then HIVI's note
    assert turn.startswith(first["messages"][0]["content"] + "\n\n<hivi_context>")
    assert "Right now:" in turn and h1["X-HIVI-Mood"].startswith("stressed")
    # a fact learned in the background mid-chat does not change this chat's system prompt
    store.add("Prefers PowerShell one-liners", category="preferences", origin="auto")
    second = {"messages": [*first["messages"], {"role": "assistant", "content": "The db is down."},
                           {"role": "user", "content": "ok thanks"}]}
    out2, _ = await server._prepare_chat(second, CTX)
    assert out2["messages"][0]["content"] == out1["messages"][0]["content"]
    # and the earlier turn goes out exactly as stored (no note), so it stays cached
    assert out2["messages"][1]["content"] == first["messages"][0]["content"]
    # an explicit edit on the memory screen does show up on the next message
    async with RealClient(transport=httpx.ASGITransport(app=server.app), base_url="http://h") as c:
        await c.post("/api/memory", json={"text": "Lives in Chicago"})
    out3, _ = await server._prepare_chat(second, CTX)
    assert "Lives in Chicago" in out3["messages"][0]["content"]


# ------------------------------------------------------------- read-ahead -- #

@pytest.fixture()
def llama_ready(monkeypatch):
    monkeypatch.setattr(server.STATE, "engine", "llama")
    monkeypatch.setattr(server.STATE, "status", "ready")
    monkeypatch.setattr(server.STATE, "model_id", "m")
    monkeypatch.setattr(server.STATE, "name", "Test 8B")
    monkeypatch.setattr(server.STATE, "context_size", 16384)
    monkeypatch.setattr(server, "_current_backend_model", lambda: "m")
    monkeypatch.setattr(server.model_router, "resolve", lambda name: None)
    monkeypatch.setattr(server, "backend_model_name", lambda: None)
    monkeypatch.setattr(server, "_adapt_chat_body", lambda raw, **k: (raw, {}))
    # prefill: what the read-ahead rendered (messages, thinking fields); read: what
    # llama.cpp was asked to read; chat: the real messages.
    sent = {"prefill": [], "read": [], "chat": []}

    class Backend:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            pass

        async def post(self, url, json=None, **k):
            if url.endswith("/apply-template"):
                msgs = json["messages"]
                last = {**msgs[-1], "content": msgs[-1]["content"].replace(server._CUT, "")}
                sent["prefill"].append({**json, "messages": [*msgs[:-1], last]})
                prompt = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in msgs)
                return httpx.Response(200, json={"prompt": prompt + "<assistant>"})
            if url.endswith("/completion"):
                sent["read"].append(json)
                return httpx.Response(200, json={"content": ""})
            sent["prefill"].append(json)    # the chat-endpoint fallback
            return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})

    async def stream(request, path, body, extra=None, on_close=None, **kw):
        sent["chat"].append(json.loads(body))
        if on_close:
            on_close()
        return Response(content=b"data: [DONE]\n\n", media_type="text/event-stream")

    monkeypatch.setattr(server.httpx, "AsyncClient", Backend)
    monkeypatch.setattr(server, "_proxy_stream", stream)
    return sent


HEADERS = {"X-HIVI-Chat": "c1", "X-HIVI-Chat-Title": "t"}


async def test_read_ahead_shares_its_prefix_with_the_real_message(store, llama_ready):
    store.add("Roommate is Ayush", category="people")
    history = [{"role": "system", "content": "You are HIVI."},
               {"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hey."}]
    docs = [pasted.Doc("Pasted text", LOG)]
    async with RealClient(transport=httpx.ASGITransport(app=server.app), base_url="http://h") as c:
        r = await c.post("/v1/chat/completions", headers={**HEADERS, "X-HIVI-Prefill": "1"}, json={
            "model": "m", "stream": True, "messages": [*history, {"role": "user", "content": pasted.wrap(docs)}]})
        assert r.status_code == 204 and r.headers["X-HIVI-Prefill"] == "read"
        await c.post("/v1/chat/completions", headers=HEADERS, json={
            "model": "m", "stream": True,
            "messages": [*history, {"role": "user", "content": pasted.wrap(docs, "why is the worker failing")}]})
    pre, real = llama_ready["prefill"][0], llama_ready["chat"][0]
    read = llama_ready["read"][0]
    # read only, nothing generated, and it stops before the end-of-turn markers
    assert read["n_predict"] == 0 and read["cache_prompt"] is True
    assert read["prompt"].endswith(pre["messages"][-1]["content"])
    # identical system prompt and history, and the real message extends the read-ahead one
    assert pre["messages"][:-1] == real["messages"][:-1]
    assert real["messages"][-1]["content"].startswith(pre["messages"][-1]["content"])
    assert server.GATE.background == 0


async def test_read_ahead_skipped_when_it_cannot_help(store, llama_ready, monkeypatch):
    body = {"model": "m", "messages": [{"role": "user", "content": pasted.wrap([pasted.Doc("p", LOG)])}]}
    monkeypatch.setattr(server.STATE, "engine", "colibri")   # no shared prompt cache to warm
    async with RealClient(transport=httpx.ASGITransport(app=server.app), base_url="http://h") as c:
        r = await c.post("/v1/chat/completions", headers={**HEADERS, "X-HIVI-Prefill": "1"}, json=body)
        assert r.status_code == 204 and r.headers["X-HIVI-Prefill"] == "skipped"
        monkeypatch.setattr(server.STATE, "engine", "llama")
        monkeypatch.setattr(server.STATE, "context_size", 4096)
        huge = {"model": "m", "messages": [{"role": "user", "content": pasted.wrap([pasted.Doc("p", LOG * 20)])}]}
        r = await c.post("/v1/chat/completions", headers={**HEADERS, "X-HIVI-Prefill": "1"}, json=huge)
        assert r.headers["X-HIVI-Prefill"] == "skipped"
    assert llama_ready["prefill"] == []


# ------------------------------------------------ warm-up and llama slots -- #

async def test_warm_up_after_load_is_the_first_message_minus_its_words(store, llama_ready):
    """The UI warms a freshly loaded model with an empty turn: the first real message
    must reuse all of it (same system prompt, same slot) and only add its own words."""
    store.add("Roommate is Ayush", category="people")
    system = {"role": "system", "content": "You are HIVI."}
    async with RealClient(transport=httpx.ASGITransport(app=server.app), base_url="http://h") as c:
        r = await c.post("/v1/chat/completions", headers={**HEADERS, "X-HIVI-Prefill": "1"}, json={
            "model": "m", "stream": True, "messages": [system, {"role": "user", "content": ""}]})
        assert r.status_code == 204 and r.headers["X-HIVI-Prefill"] == "read"
        await c.post("/v1/chat/completions", headers=HEADERS, json={
            "model": "m", "stream": True, "messages": [system, {"role": "user", "content": "hey"}]})
    pre, real = llama_ready["prefill"][0], llama_ready["chat"][0]
    assert pre["messages"][0] == real["messages"][0]           # the expensive part, read once
    assert "Ayush" in pre["messages"][0]["content"]
    assert llama_ready["read"][0]["id_slot"] == real["id_slot"] == runtime.CHAT_SLOT == 0


async def test_warm_up_sends_the_real_message_thinking_fields(store, llama_ready, monkeypatch):
    """Qwen4's template writes the thinking switch and effort at the top of the prompt.
    A warm-up whose thinking fields differ from the message that follows is a different
    prompt from token 0, and llama.cpp re-reads the whole chat for that message."""
    monkeypatch.setattr(server, "_adapt_chat_body", REAL_ADAPT)
    monkeypatch.setattr(server, "_current_is_uncensored", lambda: True)   # HAIE sets thinking
    system = {"role": "system", "content": "You are HIVI."}
    body = {"model": "m", "stream": True, "reasoning_effort": "low"}
    async with RealClient(transport=httpx.ASGITransport(app=server.app), base_url="http://h") as c:
        await c.post("/v1/chat/completions", headers={**HEADERS, "X-HIVI-Prefill": "1"},
                     json={**body, "messages": [system, {"role": "user", "content": ""}]})
        await c.post("/v1/chat/completions", headers=HEADERS,
                     json={**body, "messages": [system, {"role": "user", "content": "hey"}]})
    pre, real = llama_ready["prefill"][0], llama_ready["chat"][0]
    keys = ("chat_template_kwargs", "enable_thinking", "reasoning_effort")
    assert real.get("chat_template_kwargs") is not None
    assert {k: pre.get(k) for k in keys} == {k: real.get(k) for k in keys}


# --------------------------------------------------- read while typing -- #

def test_read_ahead_stops_where_the_draft_is_settled():
    """An unfinished last word can still change ("the" -> "there"), and a hybrid model
    cannot rewind one token: the read stops before it, at a space before a letter."""
    assert server._settled_part("how do I fix this bu") == "how do I fix this"
    assert server._settled_part("hello") == ""
    assert server._settled_part("") == ""
    docs = pasted.wrap([pasted.Doc("p", "x")])
    assert server._settled_part(docs).endswith("</document>\n")      # before </documents>
    assert server._settled_part(docs + "why is it fai") == docs + "why is it"


async def test_read_ahead_falls_back_to_the_chat_endpoint(store, llama_ready, monkeypatch):
    async def no_template(body):
        return None
    monkeypatch.setattr(server, "_read_ahead_prompt", no_template)
    async with RealClient(transport=httpx.ASGITransport(app=server.app), base_url="http://h") as c:
        r = await c.post("/v1/chat/completions", headers={**HEADERS, "X-HIVI-Prefill": "1"}, json={
            "model": "m", "messages": [{"role": "user", "content": "a question typed so far"}]})
    assert r.headers["X-HIVI-Prefill"] == "read" and llama_ready["read"] == []
    assert llama_ready["prefill"][0]["max_tokens"] == 1

async def test_typed_draft_is_an_exact_prefix_of_the_sent_message(store, llama_ready):
    """With recall and mood in play, everything the draft read-ahead sent (system prompt,
    history, the words typed so far) is still the start of the real message: HIVI's
    note goes after the words, not before them."""
    store.add("Deadline for the gait paper is Friday", category="projects")
    system = {"role": "system", "content": "You are HIVI."}
    words = "the gait paper deadline is friday and im stressed, how do I split the work"
    async with RealClient(transport=httpx.ASGITransport(app=server.app), base_url="http://h") as c:
        r = await c.post("/v1/chat/completions", headers={**HEADERS, "X-HIVI-Prefill": "1"}, json={
            "model": "m", "stream": True, "messages": [system, {"role": "user", "content": words[:50]}]})
        assert r.headers["X-HIVI-Prefill"] == "read"
        await c.post("/v1/chat/completions", headers=HEADERS, json={
            "model": "m", "stream": True, "messages": [system, {"role": "user", "content": words}]})
    pre, real = llama_ready["prefill"][0], llama_ready["chat"][0]
    sent_turn = real["messages"][-1]["content"]
    assert "<hivi_context>" in sent_turn and "<hivi_context>" not in pre["messages"][-1]["content"]
    assert pre["messages"][:-1] == real["messages"][:-1]
    assert sent_turn.startswith(pre["messages"][-1]["content"])


async def test_draft_read_ahead_is_never_logged(store, llama_ready, monkeypatch, tmp_path):
    import haie.eval_store as eval_store

    monkeypatch.setattr(eval_store, "EVAL_DIR", tmp_path / "haie")
    monkeypatch.setattr(eval_store, "EVAL_PATH", tmp_path / "haie" / "eval.jsonl")
    monkeypatch.setattr(server, "_adapt_chat_body", REAL_ADAPT)
    async with RealClient(transport=httpx.ASGITransport(app=server.app), base_url="http://h") as c:
        r = await c.post("/v1/chat/completions", headers={**HEADERS, "X-HIVI-Prefill": "1"}, json={
            "model": "m", "messages": [{"role": "user", "content": "my private half-written draft"}]})
        assert r.headers["X-HIVI-Prefill"] == "read"
    assert not (tmp_path / "haie" / "eval.jsonl").exists()


async def test_one_read_ahead_at_a_time_and_it_can_be_turned_off(store, llama_ready, monkeypatch):
    body = {"model": "m", "messages": [{"role": "user", "content": "a draft that is long enough"}]}
    async with RealClient(transport=httpx.ASGITransport(app=server.app), base_url="http://h") as c:
        monkeypatch.setattr(server, "_PREFILLING", True)          # another read is running
        r = await c.post("/v1/chat/completions", headers={**HEADERS, "X-HIVI-Prefill": "1"}, json=body)
        assert r.status_code == 204 and r.headers["X-HIVI-Prefill"] == "busy"
        monkeypatch.setattr(server, "_PREFILLING", False)
        monkeypatch.setenv("HIVI_READ_AHEAD", "0")
        r = await c.post("/v1/chat/completions", headers={**HEADERS, "X-HIVI-Prefill": "1"}, json=body)
        assert r.headers["X-HIVI-Prefill"] == "off"
        monkeypatch.delenv("HIVI_READ_AHEAD")
        r = await c.post("/v1/chat/completions", headers={**HEADERS, "X-HIVI-Prefill": "1"}, json=body)
        assert r.headers["X-HIVI-Prefill"] == "read" and server._PREFILLING is False
    assert len(llama_ready["prefill"]) == 1


async def test_typing_does_not_cancel_memory_learning_but_an_attachment_does(
        store, llama_ready, monkeypatch):
    cancels = []
    monkeypatch.setattr(memory_engine.EXTRACTOR, "cancel", lambda: cancels.append(1))
    async with RealClient(transport=httpx.ASGITransport(app=server.app), base_url="http://h") as c:
        await c.post("/v1/chat/completions", headers={**HEADERS, "X-HIVI-Prefill": "1"}, json={
            "model": "m", "messages": [{"role": "user", "content": "just typing a question here"}]})
        assert cancels == []
        await c.post("/v1/chat/completions", headers={**HEADERS, "X-HIVI-Prefill": "1"}, json={
            "model": "m", "messages": [{"role": "user", "content": pasted.wrap([pasted.Doc("p", LOG)])}]})
        assert cancels == [1]


async def test_memory_learning_never_takes_the_chat_slot(store, llama_ready, monkeypatch):
    seen = []

    async def buffered(request, path, body=None, extra_headers=None, **kw):
        seen.append(json.loads(body))
        return Response(content=json.dumps({"choices": [{"message": {"content": "{}"},
                                                          "finish_reason": "stop"}]}).encode(),
                        media_type="application/json")

    monkeypatch.setattr(server, "_proxy_buffered", buffered)
    async with RealClient(transport=httpx.ASGITransport(app=server.app), base_url="http://h") as c:
        await c.post("/v1/chat/completions",
                     headers={"X-HIVI-Internal": "memory", "X-HIVI-HAIE-Skip": "1"},
                     json={"model": "m", "messages": [{"role": "user", "content": "facts?"}]})
        await c.post("/memory/v1/chat/completions",
                     json={"model": "m", "messages": [{"role": "user", "content": "retain"}]})
    assert [b["id_slot"] for b in seen] == [1, 1]


async def test_colibri_requests_carry_no_slot(store, llama_ready, monkeypatch):
    monkeypatch.setattr(server.STATE, "engine", "colibri")
    async with RealClient(transport=httpx.ASGITransport(app=server.app), base_url="http://h") as c:
        await c.post("/v1/chat/completions", headers=HEADERS, json={
            "model": "m", "stream": True, "messages": [{"role": "user", "content": "hey"}]})
    assert "id_slot" not in llama_ready["chat"][0]


def test_a_client_slot_is_kept():
    raw = json.dumps({"id_slot": 3, "messages": []}).encode()
    assert json.loads(server._with_slot(raw, 0))["id_slot"] == 3
