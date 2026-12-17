"""The memory system end to end: history persistence and recovery, long-term memory,
learning, hybrid retrieval, consolidation, deletion and privacy."""
from __future__ import annotations

import asyncio
import json
import shutil
import sqlite3
import threading
import time
from pathlib import Path

import chat_history
import chat_recovery
import httpx
import memory_consolidation
import memory_engine
import memory_retrieval
import personal_memory as pm
import pytest
import server
import sqlite_safety
from fastapi import Response


@pytest.fixture()
def stores(tmp_path, monkeypatch):
    monkeypatch.setenv("HIVI_DATA_ROOT", str(tmp_path / "data"))
    mem = pm.MemoryStore(tmp_path / "data" / "memory" / "memory.db")
    chats = chat_history.ChatStore(tmp_path / "data" / "memory" / "chats.db")
    pm.set_store(mem)
    chat_history.set_store(chats)
    monkeypatch.setattr(memory_engine, "EXTRACTOR", memory_engine.Extractor())
    monkeypatch.setattr(memory_engine, "RECALL", memory_engine.Recall())
    server._PROFILES.clear()
    server._TRACES.clear()
    yield mem, chats
    chat_history.set_store(None)
    pm.set_store(None)
    mem.close()
    chats.close()


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://hivi")


def _convo(*texts: str) -> list[dict]:
    roles = ("user", "assistant")
    return [{"role": roles[i % 2], "content": t} for i, t in enumerate(texts)]


# ------------------------------------------------------------ persistence -- #

def test_conversation_survives_restart_with_times_titles_and_order(stores, tmp_path):
    _, chats = stores
    msgs = _convo("hey", "Hi!", "help me plan the Orion database migration", "Sure: step one…")
    chats.save("c_restart1", msgs, model="qwen")
    first = chats.get("c_restart1")
    chats.close()
    again = chat_history.ChatStore(chats.path)          # a fresh process opening the file
    got = again.get("c_restart1")
    assert got["messages"] == msgs                       # exact order and content
    assert got["title"] == "help me plan the Orion database migration"   # not "hey"
    assert len(got["times"]) == 4 and got["times"] == first["times"]
    assert got["created_at"] <= got["updated_at"]
    assert again.integrity() == "ok"
    again.close()


def test_stale_save_never_cuts_a_chat_and_replacements_keep_a_version(stores):
    _, chats = stores
    long = _convo("question one about Kafka", "a1", "question two", "a2")
    chats.save("c_stale01", long)
    r = chats.save("c_stale01", long[:2])                # a late save from an older snapshot
    assert r["status"] == "stale" and chats.get("c_stale01")["message_count"] == 4
    other = _convo("a completely different conversation", "b1")
    chats.save("c_stale01", other, source="server")      # the old model-switch overwrite
    assert chats.get("c_stale01")["messages"] == other
    versions = chats.versions("c_stale01")
    assert versions and versions[0]["message_count"] == 4   # nothing was lost
    assert chats.version_messages(versions[0]["id"])["messages"] == long


def test_oversized_chat_drops_images_not_text(stores, monkeypatch):
    _, chats = stores
    monkeypatch.setattr(chat_history, "_MAX_MESSAGES_BYTES", 2000)
    img = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 3000}}
    msgs = [{"role": "user", "content": [{"type": "text", "text": "look at this"}, img]},
            {"role": "assistant", "content": "a cat"}, *_convo("what colour?", "orange")]
    chats.save("c_big0001", msgs)
    got = chats.get("c_big0001")["messages"]
    assert len(got) == 4 and got[3]["content"] == "orange"
    assert all(p.get("type") != "image_url" for p in got[0]["content"])


async def test_server_saves_on_arrival_and_after_the_reply(stores, monkeypatch):
    _, chats = stores
    seen = []

    async def stream(request, path, body, extra=None, on_close=None, on_reply=None, **kw):
        seen.append(chats.get("c_arrive01"))             # saved before the model answers
        if on_close:
            on_close()
        if on_reply:
            on_reply("<think>hmm</think>Use FTS5.")
        return Response(content=b"data: [DONE]\n\n", media_type="text/event-stream")

    monkeypatch.setattr(server, "_proxy_stream", stream)
    monkeypatch.setattr(server, "_adapt_chat_body", lambda raw: (raw, {}))
    monkeypatch.setattr(server.model_router, "resolve", lambda name: None)
    monkeypatch.setattr(server, "backend_model_name", lambda: None)
    monkeypatch.setattr(server, "_schedule_extraction", lambda *a, **k: None)
    body = {"model": "m", "stream": True, "max_tokens": 64,
            "messages": [{"role": "system", "content": "x"}, {"role": "user", "content": "how should I index chats?"}]}
    async with _client() as c:
        r = await c.post("/v1/chat/completions", json=body, headers={"X-HIVI-Chat": "c_arrive01"})
        assert r.status_code == 200
        await asyncio.sleep(0.2)
    assert seen[0] is not None and seen[0]["messages"] == [{"role": "user", "content": "how should I index chats?"}]
    saved = chats.get("c_arrive01")["messages"]
    assert saved[-1] == {"role": "assistant", "content": "Use FTS5."}
    # temporary chats are never written
    async with _client() as c:
        await c.post("/v1/chat/completions", json=body,
                     headers={"X-HIVI-Chat": "c_temp0001", "X-HIVI-Temporary": "1"})
    assert chats.get("c_temp0001") is None


# --------------------------------------------------------------- recovery -- #

def test_recovery_from_backups_restores_overwritten_chats_but_not_deleted_ones(stores, tmp_path):
    _, chats = stores
    backup = tmp_path / "data" / "backups" / "hivi-20261118-000000-daily"
    old = chat_history.ChatStore(tmp_path / "old.db")
    lost = _convo("Hey", "Hi Kevin", "explain rust lifetimes", "Lifetimes are…")
    old.save("c_over0001", lost)
    old.save("c_gone0001", _convo("my secret diary", "noted"))
    old.close()
    backup.mkdir(parents=True)
    shutil.copy2(tmp_path / "old.db", backup / "chats.db")
    (backup / "manifest.json").write_text(json.dumps({"at": time.time() - 86400}))
    # now: the chat id was reused by a different conversation, and one chat was deleted
    chats.save("c_over0001", _convo("Hey", "Hello again", "what's the weather"), source="server")
    chats.save("c_gone0001", _convo("my secret diary", "noted"))
    chats.delete("c_gone0001")
    report = chat_recovery.recover(chats, backup_root=tmp_path / "data" / "backups", include_wal=False)
    assert [f["messages"] for f in report["found"]] == [4] and not report["applied"]
    report = chat_recovery.recover(chats, backup_root=tmp_path / "data" / "backups", include_wal=False,
                                   apply=True)
    rid = report["found"][0]["id"]
    got = chats.get(rid)
    assert got["messages"] == lost and got["recovered"] and got["title"] == "explain rust lifetimes"
    # running it again finds nothing new
    assert chat_recovery.recover(chats, backup_root=tmp_path / "data" / "backups",
                                 include_wal=False)["found"] == []


def test_recovery_reads_overwritten_versions_from_the_wal(tmp_path):
    db = tmp_path / "live" / "chats.db"
    st = chat_history.ChatStore(db)
    st._conn.execute("PRAGMA wal_autocheckpoint=0")       # keep every frame in the WAL
    first = _convo("tell me about the Atlas project", "Atlas is…", "and its budget?", "About 2M")
    st.save("c_walchat1", first)
    st.save("c_walchat1", _convo("unrelated new chat", "ok"), source="server")
    copy = chat_recovery.copy_for_inspection(db, tmp_path / "inspect")   # bytes only, never opened
    st.close()
    cands = chat_recovery.from_wal(copy)
    assert any(c.messages == first for c in cands)


def test_corrupt_database_is_moved_aside_and_rows_are_salvaged(tmp_path):
    db = tmp_path / "c" / "chats.db"
    st = chat_history.ChatStore(db)
    for i in range(40):
        st.save(f"c_corrupt{i:02d}", _convo(f"question {i} " + "x" * 300, f"answer {i}"))
    st._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    st.close()
    raw = bytearray(db.read_bytes())
    page = 4096
    raw[page * 3: page * 3 + 200] = b"\xff" * 200          # damage one b-tree page
    db.write_bytes(bytes(raw))
    again = chat_history.ChatStore(db)
    rec = sqlite_safety.RECOVERIES[str(db)]
    assert rec["problem"] and Path(rec["moved_to"]).is_dir()   # the damaged file is kept
    assert again.integrity() == "ok"
    assert 0 < again.count() <= 40
    again.close()


# ------------------------------------------------------- recall & learning -- #

async def test_cross_conversation_recall_finds_an_old_decision(stores):
    mem, chats = stores
    chats.save("c_orion001", _convo(
        "For the Orion project we decided to move the database from MySQL to Postgres 16",
        "Good call: Postgres 16 gives you logical replication."))
    chats.save("c_other001", _convo("what's a good pasta recipe", "Try cacio e pepe."))
    res = await memory_engine.RECALL.context("what database did we pick for Orion?", chat_id="c_now00001")
    assert res.episodes and res.episodes[0].chat_id == "c_orion001"
    assert "Postgres 16" in res.note()
    assert all(e.chat_id != "c_other001" for e in res.episodes)
    # the current chat is never "recalled" back to itself
    res = await memory_engine.RECALL.context("what database did we pick for Orion?", chat_id="c_orion001")
    assert all(e.chat_id != "c_orion001" for e in res.episodes)
    # small talk pulls nothing from the past
    assert (await memory_engine.RECALL.context("hey")).note() == ""


def test_learns_preferences_and_instructions_from_plain_words(stores):
    mem, _ = stores
    ev = memory_engine.learn_by_rules(mem, "From now on, answer in short bullet points.",
                                      chat_id="c_pref0001", chat_title="t")
    ev2 = memory_engine.learn_by_rules(mem, "My name is Kevin and I live in Austin.",
                                       chat_id="c_pref0001", chat_title="t")
    texts = {m["text"]: m for m in mem.all()}
    assert texts["Answer in short bullet points"]["kind"] == "procedural"
    assert "Name is Kevin" in texts and "Lives in Austin" in texts
    assert ev.changed and ev2.changed
    block = pm.profile_block(pm.profile_memories(mem.active()), instructions=pm.instruction_memories(mem.active()))
    assert "How the user has asked you to work" in block and "Answer in short bullet points" in block
    # a question is never a fact
    assert memory_engine.rule_candidates("why do you always answer in bullet points?") == []


def test_repeated_instruction_gains_confidence_and_then_applies(stores):
    mem, _ = stores
    memory_engine.learn_by_rules(mem, "Don't use emojis in replies.", chat_id="c_rep00001", chat_title="a")
    m = mem.all()[0]
    assert m["confidence"] < pm.INSTRUCTION_MIN_CONFIDENCE
    assert pm.instruction_memories(mem.active()) == []          # said once: not yet a rule
    memory_engine.learn_by_rules(mem, "please don't use emojis in replies", chat_id="c_rep00002", chat_title="b")
    m = mem.get(m["id"])
    assert m["evidence"] == 2 and m["confidence"] >= pm.INSTRUCTION_MIN_CONFIDENCE
    assert [x["id"] for x in pm.instruction_memories(mem.active())] == [m["id"]]


def test_outdated_facts_are_updated_not_accumulated(stores):
    mem, _ = stores
    mem.add("Lives in Chicago", category="about you", origin="auto", chat_id="c_old00001")
    cands = memory_engine.parse_candidates(json.dumps({"memories": [
        {"text": "Lives in Seattle", "category": "about you"}]}))
    ev = memory_engine.apply_candidates(mem, cands, chat_id="c_new00001", chat_title="moving")
    assert [m["text"] for m in mem.active()] == ["Lives in Seattle"]
    assert ev.updated[0]["previous"] == "Lives in Chicago"
    # Two conflicting rows already stored (from before): consolidation keeps the newest.
    a = mem.add("Works at Acme", category="about you", origin="auto")[1]
    time.sleep(0.01)
    b = mem.add("Works at Globex", category="about you", origin="auto")[1]
    c = memory_consolidation.Consolidator()
    assert c.resolve_slots() == 1
    assert mem.get(a["id"])["status"] == "superseded" and mem.get(a["id"])["superseded_by"] == b["id"]
    assert mem.get(b["id"])["status"] == "active"
    # two roommates are both true
    mem.add("Roommate is Ayush", category="people")
    mem.add("Roommate is Rahul", category="people")
    assert c.resolve_slots() == 0


def test_the_same_value_twice_keeps_what_the_user_typed(stores):
    mem, _ = stores
    typed = mem.add("My name is Kevin", category="about you", origin="manual")[1]
    time.sleep(0.01)
    guess = mem.add("User is named Kevin", category="about you", origin="auto")[1]
    mem._conn.execute("UPDATE memories SET slot = NULL WHERE id = ?", (guess["id"],))   # older rules
    assert memory_consolidation.Consolidator().resolve_slots() == 1
    assert mem.get(typed["id"])["status"] == "active"
    assert mem.get(guess["id"])["status"] == "superseded"


def test_a_narrower_statement_never_overwrites_a_general_fact(stores):
    mem, _ = stores
    win = mem.add("Uses Windows", category="about you", origin="auto")[1]
    py = mem.add("Prefers tabs for indentation", category="preferences", origin="auto")[1]
    cands = memory_engine.parse_candidates(json.dumps({"memories": [
        {"text": "Prefers using Windows for WiFi scanning tasks", "category": "preferences",
         "replaces": win["id"]},
        {"text": "Prefers spaces for indentation", "category": "preferences", "replaces": py["id"]}]}))
    ev = memory_engine.apply_candidates(mem, cands, chat_id="c_new00002", chat_title="t")
    texts = {m["text"] for m in mem.active()}
    assert "Uses Windows" in texts and "Prefers using Windows for WiFi scanning tasks" in texts
    assert "Prefers tabs for indentation" not in texts and "Prefers spaces for indentation" in texts
    assert len(ev.added) == 1 and len(ev.updated) == 1


def test_model_guesses_rewordings_and_typed_facts_are_handled_safely(stores):
    mem, _ = stores
    mem.update_settings({"user_name": "Kevin"})
    typed = mem.add("My name is Kevin", category="about you", origin="manual")[1]
    home = mem.add("Lives in Denver", category="about you", origin="auto")[1]
    cands = memory_engine.parse_candidates(json.dumps({"memories": [
        {"text": "Kevin's name is Kevin", "category": "about you", "replaces": typed["id"]},
        {"text": "Kevin is in Denver", "category": "about you", "replaces": home["id"]},
        {"text": "Kevin is building Ledgerly, a budgeting app", "category": "projects", "project": "Ledgerly"},
        {"text": "Has a cat named Miso", "category": "about you"},           # only the reply said so
    ]}))
    said = "My name is Kevin, I'm in Denver, and I'm building a budgeting app called Ledgerly."
    ev = memory_engine.apply_candidates(mem, cands, chat_id="c_guess001", chat_title="t", user_said=said)
    assert mem.get(typed["id"])["text"] == "My name is Kevin"          # typed fact never reworded
    assert mem.get(home["id"])["text"] == "Lives in Denver"            # rewording only reinforces
    texts = {m["text"] for m in mem.active()}
    assert "Is building Ledgerly, a budgeting app" in texts           # the user's name is dropped
    assert not any("Miso" in t for t in texts) and ev.ungrounded == 1


def test_learning_backlog_starts_with_the_newest_chat(stores):
    _, chats = stores
    for i in range(3):
        chats.save(f"c_order{i:04d}", _convo(f"question number {i} about databases", "answer"))
        chats._conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (1000 + i, f"c_order{i:04d}"))
    assert [r["id"] for r in chats.learning_backlog(quiet_s=0)][:3] == ["c_order0002", "c_order0001",
                                                                       "c_order0000"]


async def test_project_memory_keeps_continuity(stores):
    mem, _ = stores
    cands = memory_engine.parse_candidates(json.dumps({"memories": [
        {"text": "Decided to store HIVI chat history in SQLite with FTS5", "category": "projects",
         "project": "HIVI"},
        {"text": "Open task: add idle-time memory consolidation", "category": "projects", "project": "HIVI"},
        {"text": "Prefers tea over coffee", "category": "preferences"}]}))
    memory_engine.apply_candidates(mem, cands, chat_id="c_proj0001", chat_title="HIVI work")
    assert {m["project"] for m in mem.all(kind="project")} == {"HIVI"}
    res = await memory_engine.RECALL.context("how is HIVI storing chat history?")
    texts = [h.text for h in res.memories]
    assert texts[0].startswith("Decided to store HIVI chat history")
    assert "Open task: add idle-time memory consolidation" in texts    # same project comes along
    assert "Prefers tea over coffee" not in texts


async def test_model_switch_keeps_memory_and_never_mixes_embedding_models(stores, monkeypatch):
    mem, chats = stores
    _, m = mem.add("Favourite editor is Neovim", category="preferences")
    mem.set_vector(m["id"], [1.0, 0.0, 0.0], "embed-A")
    monkeypatch.setattr(server.STATE, "model_id", "chat-model-1")
    r1 = await memory_engine.RECALL.context("which editor do I like")
    monkeypatch.setattr(server.STATE, "model_id", "chat-model-2")
    r2 = await memory_engine.RECALL.context("which editor do I like")
    assert [h.text for h in r1.memories] == [h.text for h in r2.memories] == ["Favourite editor is Neovim"]
    ret = memory_retrieval.Retriever()
    # a query vector from another embedding model never scores against embed-A vectors
    res = ret.retrieve("zzz unrelated words", qvec=[1.0, 0.0, 0.0], embed_model="embed-B")
    assert not res.vectors and res.memories == []
    res = ret.retrieve("zzz unrelated words", qvec=[1.0, 0.0, 0.0], embed_model="embed-A")
    assert res.vectors and res.memories[0].text == "Favourite editor is Neovim"


# ------------------------------------------------------ deletion & privacy -- #

def _bytes_contain(db: Path, needle: bytes) -> bool:
    return any(needle in p.read_bytes() for p in db.parent.glob(db.name + "*") if p.is_file())


async def test_deleting_a_memory_removes_it_everywhere_and_it_is_not_relearned(stores):
    mem, _ = stores
    _, m = mem.add("Allergic to penicillin", category="about you", origin="auto", chat_id="c_med00001")
    mem.set_vector(m["id"], [0.1, 0.2], "e")
    await memory_engine.RECALL.context("am I allergic to penicillin")
    server._remember_trace("c_med00001", "q", (await memory_engine.RECALL.context("penicillin allergy")), "")
    async with _client() as c:
        r = await c.delete(f"/api/memory/{m['id']}?purge=1")
        assert r.status_code == 200
        assert (await c.get("/api/memory/trace?chat=c_med00001")).json()["trace"] is None
    assert mem.get(m["id"]) is None and mem.fts_search("penicillin") == []
    assert mem._conn.execute("SELECT COUNT(*) FROM history WHERE memory_id = ?", (m["id"],)).fetchone()[0] == 0
    assert (await memory_engine.RECALL.context("am I allergic to penicillin")).memories == []
    assert not _bytes_contain(mem.path, b"penicillin")      # not left in free pages or the WAL
    ev = memory_engine.apply_candidates(mem, [{"text": "Allergic to penicillin", "category": "about you"}],
                                        chat_id="c_med00001", chat_title="t")
    assert not ev.changed and mem.count(status=None) == 0   # old chats can't teach it back
    assert mem.add("Allergic to penicillin")[0] == "added"   # the user can still say it again


def test_deleting_a_chat_removes_history_search_vectors_and_what_was_learned(stores):
    mem, chats = stores
    chats.save("c_del00001", _convo("my bank pin hint is the dog's birthday zebra42", "noted"))
    chats.save("c_del00001", _convo("my bank pin hint is the dog's birthday zebra42", "noted",
                                     "different", "ok"), source="server")
    tid = chats.turns_without_vectors("e", 10)[0]["id"]
    chats.set_turn_vectors([(tid, "h", pm.pack_vector([0.1]))], "e")
    mem.add("Has a dog", category="other", origin="auto", chat_id="c_del00001", chat_title="x")
    mem.add("Prefers dark mode", category="preferences", origin="manual", chat_id="c_del00001")
    assert chats.delete("c_del00001")
    gone = mem.forget_chat("c_del00001")
    assert [m["text"] for m in gone] == ["Has a dog"]            # what you told it yourself stays
    assert chats.get("c_del00001") is None and chats.search("zebra42") == []
    assert chats.search_turns("zebra42") == [] and chats.versions("c_del00001") == []
    assert chats._conn.execute("SELECT COUNT(*) FROM turn_vectors").fetchone()[0] == 0
    assert not _bytes_contain(chats.path, b"zebra42")
    assert chats.is_deleted("c_del00001")


# ---------------------------------------------------- concurrency & scale -- #

def test_concurrent_conversations_never_corrupt_or_lose_messages(stores):
    _, chats = stores
    errors = []

    def writer(k: int) -> None:
        try:
            msgs = []
            for i in range(15):
                msgs += _convo(f"chat {k} question {i}", f"chat {k} answer {i}")
                chats.save(f"c_conc{k:04d}", msgs, source="server")
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert chats.count() == 8 and all(chats.get(f"c_conc{k:04d}")["message_count"] == 30 for k in range(8))
    assert chats.integrity() == "ok"
    assert chats._conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0] == 8 * 30


def test_retrieval_stays_fast_with_thousands_of_memories_and_messages(stores):
    mem, chats = stores
    for i in range(1500):
        mem.add(f"Note {i}: subscription zeta{i} renews in month {i % 12}", category="other", origin="import")
    for k in range(200):
        msgs = []
        for i in range(5):
            msgs += _convo(f"ticket {k}-{i} about invoice routing for vendor v{k}", f"resolved {k}-{i}")
        chats.save(f"c_scale{k:04d}", msgs, source="server")
    ret = memory_retrieval.Retriever()
    ret.retrieve("warm the caches")
    t = time.perf_counter()
    for _ in range(5):
        res = ret.retrieve("when does subscription zeta777 renew? and the invoice routing for vendor v42")
    per_query = (time.perf_counter() - t) / 5
    assert res.memories[0].text.startswith("Note 777:")
    assert any(e.chat_id == "c_scale0042" for e in res.episodes)
    assert per_query < 0.5, per_query
    assert len(res.note()) <= memory_retrieval.MEMORY_BUDGET + memory_retrieval.EPISODE_BUDGET + 200


# -------------------------------------------------------- consolidation -- #

async def test_consolidator_catches_up_on_learning_summaries_and_duplicates(stores, monkeypatch):
    mem, chats = stores
    chats.save("c_back0001", _convo("I'm training for the Chicago marathon in October", "Nice!",
                                    "my coach is Priya", "Great."))
    chats._conn.execute("UPDATE chats SET updated_at = updated_at - 3600")
    calls = []

    async def fake_call(*, backend_base, model, messages, max_tokens=400, skip_headers=None):
        calls.append(messages[0]["content"][:20])
        if "history-list entry" in messages[0]["content"]:
            return json.dumps({"title": "Marathon training plan", "summary": "The user is training."})
        return json.dumps({"memories": [{"text": "Training for the Chicago marathon in October",
                                         "category": "about you", "temporary": False},
                                        {"text": "Running coach is Priya", "category": "people"}]})

    c = memory_consolidation.Consolidator()
    monkeypatch.setattr(c.extractor, "call_model", fake_call)
    c.local_model = lambda: "local-model"
    await c.tick(embed_jobs=False)
    assert chats.get("c_back0001")["learned_upto"] == 4
    assert {"Training for the Chicago marathon in October", "Running coach is Priya"} <= {m["text"] for m in mem.all()}
    await c.tick(embed_jobs=False)
    got = chats.get("c_back0001")
    assert got["title"] == "Marathon training plan" and got["summary"] == "The user is training."
    n = len(calls)
    await c.tick(embed_jobs=False)
    assert len(calls) == n                       # nothing new: no model call at all
    mem.add("Prefers concise answers", category="preferences")
    mem._conn.execute("INSERT INTO memories(text, category, origin, created_at, updated_at, kind, confidence,"
                      " importance, status, evidence, sources, entities) VALUES('Prefers concise answers.',"
                      " 'preferences', 'auto', 1, 1, 'semantic', 0.6, 0.5, 'active', 1, '[]', '')")
    mem.version += 1
    assert c.merge_duplicates() == 1
    assert len([m for m in mem.active() if "concise" in m["text"]]) == 1


async def test_consolidator_expires_temporary_facts_and_embeds_incrementally(stores, monkeypatch):
    mem, chats = stores
    cands = [{"text": "Travelling to Pune this week", "category": "other", "temporary": True}]
    memory_engine.apply_candidates(mem, cands, chat_id="c_tmp00001", chat_title="t")
    m = mem.all()[0]
    assert m["expires_at"] and m["expires_at"] > time.time()
    mem._conn.execute("UPDATE memories SET expires_at = 1 WHERE id = ?", (m["id"],))
    c = memory_consolidation.Consolidator(embedder=memory_engine.Embedder())
    assert c.decay() == (1, 0) and mem.get(m["id"])["status"] == "archived"
    chats.save("c_emb00001", _convo("how do I tune postgres autovacuum", "Lower the scale factor."))
    mem.add("Uses Postgres at work", category="about you")
    embedded = []

    async def fake_vectors(texts, *, query=False, timeout=None):
        embedded.extend(texts)
        return [[float(len(t)), 1.0] for t in texts], "embed-test"

    c.embedder.base = "http://fake"
    c.embedder.model = "embed-test"
    monkeypatch.setattr(c.embedder, "vectors", fake_vectors)
    first = await c.embed_missing()
    assert first >= 2 and chats.vector_coverage("embed-test")[0] == 1
    embedded.clear()
    assert await c.embed_missing() == 0 and embedded == []       # unchanged data is not re-embedded


# ----------------------------------------------------- restore & migration -- #

async def test_restore_never_rolls_back_newer_chats(stores, tmp_path):
    import backups
    mem, chats = stores
    chats.save("c_before01", _convo("before the snapshot", "ok"))
    snap = backups.create_snapshot("test", mem)
    chats.save("c_after001", _convo("written after the snapshot", "ok"))
    chats.save("c_before01", _convo("before the snapshot", "ok", "and continued later", "sure"), source="server")
    backups.restore_snapshot(snap["name"], mem)
    now = chat_history.store()
    assert now.get("c_after001") is not None
    assert now.get("c_before01")["message_count"] == 4


def test_v1_databases_migrate_in_place(tmp_path):
    db = tmp_path / "v1" / "chats.db"
    db.parent.mkdir()
    old = sqlite3.connect(db)
    old.executescript("""
        CREATE TABLE chats (id TEXT PRIMARY KEY, title TEXT NOT NULL, model TEXT, created_at REAL NOT NULL,
            updated_at REAL NOT NULL, messages TEXT NOT NULL, message_count INTEGER NOT NULL DEFAULT 0,
            pinned INTEGER NOT NULL DEFAULT 0);
        CREATE VIRTUAL TABLE chats_fts USING fts5(id UNINDEXED, title, body);""")
    msgs = _convo("hi", "hello", "draft a cover letter for a data role", "Here it is")
    old.execute("INSERT INTO chats VALUES('c_v1chat01', 'hi', 'm', 100, 200, ?, 4, 0)", (json.dumps(msgs),))
    old.execute("INSERT INTO chats VALUES('c_v1chat02', 'My renamed chat', 'm', 100, 200, ?, 2, 1)",
                (json.dumps(msgs[:2]),))
    old.commit()
    old.close()
    st = chat_history.ChatStore(db)
    a, b = st.get("c_v1chat01"), st.get("c_v1chat02")
    assert a["title"] == "draft a cover letter for a data role" and a["title_source"] == "auto"
    assert b["title"] == "My renamed chat" and b["title_source"] == "user" and b["pinned"]
    assert len(a["times"]) == 4 and a["times"][0] == 100 and a["times"][-1] == 200
    assert st.search_turns("cover letter")[0]["chat_id"] == "c_v1chat01"
    st.close()
    mdb = tmp_path / "v1" / "memory.db"
    m = sqlite3.connect(mdb)
    m.executescript("""CREATE TABLE memories (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL,
        category TEXT NOT NULL DEFAULT 'other', origin TEXT NOT NULL DEFAULT 'manual', source_chat TEXT,
        source_title TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL, embedding BLOB, embed_model TEXT);""")
    m.execute("INSERT INTO memories(text, category, origin, source_chat, source_title, created_at, updated_at) "
              "VALUES('Lives in Oregon', 'about you', 'auto', 'c_v1chat01', 'hi', 5, 5)")
    m.commit()
    m.close()
    ms = pm.MemoryStore(mdb)
    got = ms.all()[0]
    assert got["kind"] == "semantic" and got["slot"] == "home" and got["sources"][0]["chat"] == "c_v1chat01"
    assert ms.fts_search("oregon")[0][0] == got["id"]
    ms.close()


def test_upgrade_keeps_the_old_wal_so_overwritten_chats_stay_recoverable(tmp_path):
    # A v1 install whose WAL still holds a chat that the model-switch bug overwrote.
    src = tmp_path / "src" / "chats.db"
    src.parent.mkdir()
    old = sqlite3.connect(src)
    old.execute("PRAGMA journal_mode=WAL")
    old.execute("PRAGMA wal_autocheckpoint=0")
    old.executescript("""
        CREATE TABLE chats (id TEXT PRIMARY KEY, title TEXT NOT NULL, model TEXT, created_at REAL NOT NULL,
            updated_at REAL NOT NULL, messages TEXT NOT NULL, message_count INTEGER NOT NULL DEFAULT 0,
            pinned INTEGER NOT NULL DEFAULT 0);
        CREATE VIRTUAL TABLE chats_fts USING fts5(id UNINDEXED, title, body);""")
    lost = _convo("plan the Orion launch checklist", "1. Freeze scope…", "who signs off?", "Maya and Raj")
    old.execute("INSERT INTO chats VALUES('c_orion001', 'plan', 'm', 100, 200, ?, 4, 0)", (json.dumps(lost),))
    old.commit()
    old.execute("UPDATE chats SET messages = ?, message_count = 2 WHERE id = 'c_orion001'",
                (json.dumps(_convo("hey", "hi")),))
    old.commit()
    app = tmp_path / "app" / "chats.db"          # the files as HIVI left them (WAL not checkpointed)
    chat_recovery.copy_for_inspection(src, app.parent)
    old.close()
    st = chat_history.ChatStore(app)
    assert st.upgrade_snapshot is not None and (st.upgrade_snapshot / "chats.db-wal").exists()
    assert st.get("c_orion001")["messages"] == _convo("hey", "hi")
    st.close()
    st = chat_history.ChatStore(app)             # reopened: already upgraded, no second copy
    assert st.upgrade_snapshot is None
    report = chat_recovery.recover(st, backup_root=app.parent / "backups", include_wal=True, apply=True)
    assert any(f["messages"] == 4 and f["from_chat"] == "c_orion001" for f in report["found"])
    restored = [c for c in st.list() if c["id"].startswith("rec-")]
    assert len(restored) == 1 and st.get(restored[0]["id"])["messages"] == lost
    st.close()


# --------------------------------------------------------------------- API -- #

async def test_memory_and_history_api(stores):
    mem, chats = stores
    for i in range(5):
        chats.save(f"c_api{i:05d}", _convo(f"topic {i} about gardening", "answer"))
    _, a = mem.add("Grows tomatoes on the balcony", category="other", chat_id="c_api00001", chat_title="g")
    _, b = mem.add("Always answer in metric units", category="instructions")
    async with _client() as c:
        d = (await c.get("/api/chats?limit=2&offset=0")).json()
        assert len(d["chats"]) == 2 and d["more"] and d["count"] == 5
        d2 = (await c.get("/api/chats?limit=2&offset=4")).json()
        assert len(d2["chats"]) == 1 and not d2["more"]
        lst = (await c.get("/api/memory?category=instructions")).json()
        assert [m["text"] for m in lst["memories"]] == ["Always answer in metric units"]
        assert lst["memories"][0]["kind"] == "procedural"
        r = await c.post(f"/api/memory/{a['id']}/status", json={"status": "disabled"})
        assert r.json()["memory"]["status"] == "disabled"
        assert (await c.get("/api/memory?status=active")).json()["count"] == 1
        src = (await c.get("/api/memory?status=disabled")).json()["memories"][0]["sources"][0]
        assert src["chat"] == "c_api00001" and src["exists"] is True
        hits = (await c.get("/api/memory/search?q=gardening topic 3")).json()
        assert hits["episodes"] and hits["episodes"][0]["chat_id"] == "c_api00003"
        st = (await c.get("/api/memory/status")).json()
        assert st["chats"]["chats"] == 5 and "learning_backlog" in st
        assert (await c.post("/api/chats/recover")).json()["found"] == []
        assert (await c.delete("/api/chats/c_api00001?forget_learned=1")).json()["forgotten"] == 0
