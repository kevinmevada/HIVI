"""Skills, web access, the API-key vault and cloud chat."""
from __future__ import annotations

import asyncio
import json
import sys

import auto_context
import cloud_chat
import httpx
import key_vault
import personal_memory as pm
import pytest
import server
import skills
import web_access


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    root = tmp_path / "data"
    monkeypatch.setenv("HIVI_DATA_ROOT", str(root))
    pm.set_store(pm.MemoryStore(root / "memory" / "memory.db"))
    skills._cache.clear()
    cloud_chat._MODELS.clear()
    yield root
    skills._cache.clear()


def write_skill(root, rel, text):
    p = root / "skills" / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://127.0.0.1:7860")


# --- skills -------------------------------------------------------------------

def test_skills_are_found_named_and_deduplicated(data):
    write_skill(data, "packA/skills/tdd/SKILL.md",
                "---\nname: tdd\ndescription: >\n  Write the test\n  first.\n---\n# TDD\nRed, green, refactor.")
    write_skill(data, "packA/.claude/skills/tdd/SKILL.md", "---\nname: tdd\n---\ncopy for another agent")
    write_skill(data, "packA/template/SKILL.md", "---\nname: template\n---\nskip me")
    write_skill(data, "packB/skills/Plain Folder/SKILL.md", "No front matter here.\n\nMore.")
    found = skills.scan()
    assert [s.id for s in found] == ["packA/tdd", "packB/plain-folder"]
    assert found[0].description == "Write the test first."
    assert "copy" not in skills.body_of(found[0])
    assert found[1].description == "No front matter here."


def test_turned_on_skills_join_the_system_prompt_within_budget(data, monkeypatch):
    write_skill(data, "p/skills/small/SKILL.md", "---\nname: small\ndescription: d\n---\nBe brief.")
    write_skill(data, "p/skills/huge/SKILL.md", "---\nname: huge\ndescription: big one\n---\n" + "x" * 50)
    monkeypatch.setattr(skills, "BUDGET_CHARS", 30)
    skills.set_enabled("p/small", True)
    skills.set_enabled("p/huge", True)
    block = skills.system_block()
    assert '<skill name="small">\nBe brief.\n</skill>' in block
    assert "- huge: big one" in block and "x" * 50 not in block
    skills.set_enabled("p/huge", False)
    assert skills.enabled_ids() == ["p/small"]
    with pytest.raises(KeyError):
        skills.set_enabled("p/nope", True)


def test_slash_name_brings_a_skill_for_one_turn(data):
    write_skill(data, "p/skills/grill-me/SKILL.md", "---\nname: grill-me\n---\nAsk hard questions.")
    note, named = skills.turn_note("please /grill-me on this plan, see a/b/c paths")
    assert named == ["grill-me"] and "Ask hard questions." in note
    assert skills.turn_note("no skill here") == ("", [])


async def test_skills_api_lists_and_toggles(data):
    write_skill(data, "p/skills/tdd/SKILL.md", "---\nname: tdd\ndescription: tests first\n---\nbody")
    async with client() as c:
        r = await c.get("/api/skills?refresh=1")
        assert r.json()["skills"][0] == {"id": "p/tdd", "pack": "p", "name": "tdd",
                                         "description": "tests first", "chars": 4, "enabled": False}
        assert (await c.post("/api/skills/toggle", json={"id": "p/tdd", "enabled": True})).json() == {
            "enabled": ["p/tdd"]}
        assert (await c.post("/api/skills/toggle", json={"id": "x/y", "enabled": True})).status_code == 404


# --- key vault ----------------------------------------------------------------

def test_keys_are_encrypted_at_rest_and_round_trip(data):
    key_vault.put("openai", "sk-test-1234567890abcd")
    stored = (data / "secrets" / "keys.json").read_text(encoding="utf-8")
    assert "sk-test" not in stored and "abcd" in stored          # only the last four in clear
    if sys.platform == "win32":
        assert '"dpapi"' in stored
    assert key_vault.get("openai") == "sk-test-1234567890abcd"
    with pytest.raises(ValueError):
        key_vault.put("openai", "has a space in it")
    with pytest.raises(KeyError):
        key_vault.put("nobody", "sk-test-1234567890")
    assert key_vault.delete("openai") and key_vault.get("openai") is None


async def test_keys_api_never_returns_a_key(data):
    async with client() as c:
        assert (await c.put("/api/keys/openai", json={"key": "sk-secret-0000000000wxyz"})).status_code == 200
        assert (await c.put("/api/keys/openai", json={"key": "bad key"})).status_code == 400
        r = await c.get("/api/keys")
        assert "sk-secret" not in r.text
        openai = next(p for p in r.json()["providers"] if p["id"] == "openai")
        assert openai["set"] and openai["last4"] == "wxyz"
        # Another website can't plant a key.
        r = await c.put("/api/keys/openai", json={"key": "sk-evil-00000000000"},
                        headers={"Origin": "https://evil.example"})
        assert r.status_code == 403
    assert key_vault.get("openai") == "sk-secret-0000000000wxyz"


# --- web ----------------------------------------------------------------------

@pytest.mark.parametrize("url", ["http://127.0.0.1:8080/props", "http://10.0.0.5/", "http://192.168.1.1/",
                                 "http://localhost:7860/api/memory", "file:///C:/Windows/win.ini",
                                 "http://[::1]/", "http://169.254.169.254/latest/meta-data",
                                 "http://printer.local/"])
async def test_web_reader_refuses_local_addresses(url):
    with pytest.raises(web_access.Blocked):
        await web_access.check_url(url)


def test_duckduckgo_results_and_page_text_are_parsed():
    html = ('<div class="result results_links"><a rel="nofollow" class="result__a" '
            'href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fa&amp;rut=x">Example <b>A</b></a>'
            '<a class="result__snippet" href="#">Snippet &amp; more</a></div>'
            '<div class="result result--ad"><a class="result__a" href="https://duckduckgo.com/y.js?ad">Ad</a></div>')
    [r] = web_access._ddg_results(html)
    assert (r.title, r.url, r.snippet) == ("Example A", "https://example.org/a", "Snippet & more")
    text, title = web_access.html_to_text(
        "<html><head><title>T</title><style>x{}</style></head><body><nav>menu</nav>"
        "<p>First para.</p><script>evil()</script><p>Second</p></body></html>")
    assert title == "T" and text == "First para.\nSecond"
    assert web_access.query_from("what's new in python 3.14 https://x.y/z <documents>d</documents>") == \
        "what's new in python 3.14"


def _chat_setup(monkeypatch, sent):
    monkeypatch.setattr(server.STATE, "engine", "llama")
    monkeypatch.setattr(server.STATE, "status", "ready")
    monkeypatch.setattr(server.STATE, "model_id", "m")
    monkeypatch.setattr(server, "_current_backend_model", lambda: "m")
    monkeypatch.setattr(server.model_router, "resolve", lambda name: None)
    monkeypatch.setattr(server, "backend_model_name", lambda: None)
    monkeypatch.setattr(server, "_adapt_chat_body", lambda raw, **k: (raw, {}))

    async def buffered(request, path, body=None, extra=None):
        sent.append(json.loads(body))
        return server.Response(content=b'{"choices":[{"message":{"content":"ok"}}]}',
                               media_type="application/json", headers=extra or {})
    monkeypatch.setattr(server, "_proxy_buffered", buffered)


async def test_web_is_used_on_its_own_and_kept_apart_from_the_users_words(monkeypatch):
    sent = []
    _chat_setup(monkeypatch, sent)
    calls = []

    async def gather(text, home=""):
        calls.append(text)
        return "Web results for this message ... [1] Page", [web_access.Source("Page", "https://e.org")], ""
    monkeypatch.setattr(web_access, "gather", gather)
    async with client() as c:
        body = {"model": "m", "stream": False,
                "messages": [{"role": "user", "content": "who won the f1 championship this year?"}]}
        r = await c.post("/v1/chat/completions", json=body, headers={"X-HIVI-Chat": "c1", "X-HIVI-No-Continue": "1"})
        assert r.headers["X-HIVI-Web"] == "1" and "e.org" in r.headers["X-HIVI-Web-Sources"]
        assert r.headers["X-HIVI-Auto"] == "web"
        # Off in settings, or a message that doesn't need it: no search.
        r = await c.post("/v1/chat/completions", json=body,
                         headers={"X-HIVI-Chat": "c2", "X-HIVI-Web": "off", "X-HIVI-No-Continue": "1"})
        assert "X-HIVI-Web" not in r.headers
        plain = {**body, "messages": [{"role": "user", "content": "explain recursion simply"}]}
        r = await c.post("/v1/chat/completions", json=plain, headers={"X-HIVI-Chat": "c3", "X-HIVI-No-Continue": "1"})
        assert "X-HIVI-Web" not in r.headers
    assert len(calls) == 1
    msgs = sent[0]["messages"]
    assert msgs[-2]["role"] == "user" and msgs[-2]["content"].startswith(auto_context.INTRO)
    assert "[1] Page" in msgs[-2]["content"]
    assert msgs[-1]["content"].startswith("who won the f1 championship this year?")
    assert "Web results" not in msgs[-1]["content"]


async def test_a_search_started_while_typing_is_reused_on_send(monkeypatch):
    calls = []

    async def gather(text, home=""):
        calls.append(text)
        await asyncio.sleep(0.05)
        return "Web results ... [1] P", [web_access.Source("P", "https://p.org")], ""
    monkeypatch.setattr(web_access, "gather", gather)
    auto_context._CACHE.clear()
    draft = {"messages": [{"role": "user", "content": "what is the latest python release"}]}
    final = {"messages": [{"role": "user", "content": "what is the latest python release?"}]}
    other = {"messages": [{"role": "user", "content": "what is the weather in mumbai tomorrow?"}]}
    b1, h1 = await auto_context.apply(draft, "chat", draft["messages"][0]["content"], web_mode="auto", draft=True)
    b2, h2 = await auto_context.apply(final, "chat", final["messages"][0]["content"], web_mode="auto", draft=False)
    assert len(calls) == 1 and h1["X-HIVI-Auto"] == h2["X-HIVI-Auto"] == "web"
    assert b1["messages"][0] == b2["messages"][0]          # identical context: the read-ahead's cache holds
    await auto_context.apply(other, "chat", other["messages"][0]["content"], web_mode="auto", draft=False)
    assert len(calls) == 2                                  # a different question searches again


async def test_a_draft_cut_mid_word_never_answers_the_sent_message(monkeypatch):
    queries = []

    async def gather(text, home=""):
        queries.append(web_access.query_from(text))
        return f"Web results for {text}", [web_access.Source("P", "https://p.org")], ""
    monkeypatch.setattr(web_access, "gather", gather)
    auto_context._CACHE.clear()
    for text, draft in (("lol what was the weather today in chi", True),
                        ("lol what was the weather today in chicago", False)):
        body, _ = await auto_context.apply({"messages": [{"role": "user", "content": text}]}, "c", text,
                                           web_mode="auto", draft=draft)
    assert queries == ["what was the weather today in chi", "what was the weather today in chicago"]
    assert "chicago" in body["messages"][0]["content"]


async def test_a_fitting_skill_is_added_and_a_missing_one_is_looked_up(data, monkeypatch):
    write_skill(data, "p/skills/brainstorming/SKILL.md",
                "---\nname: brainstorming\ndescription: Brainstorm ideas and features before building.\n---\n"
                "Ask one question at a time.")
    monkeypatch.setattr(skills, "PICK_MIN_SCORE", 1.0)   # word weights are tiny in a one-skill library
    auto_context._CACHE.clear()
    msg = {"messages": [{"role": "user", "content": "brainstorm features for my todo app idea"}]}
    body, headers = await auto_context.apply(msg, "c", msg["messages"][0]["content"], web_mode="auto", draft=False)
    assert headers["X-HIVI-Skills"] == "brainstorming"
    assert "Ask one question at a time." in body["messages"][0]["content"]
    started = []
    monkeypatch.setattr(auto_context.skill_finder, "start", lambda token, text: started.append(text) or True)
    msg = {"messages": [{"role": "user", "content": "design a logo for my bakery shop"}]}
    body, headers = await auto_context.apply(msg, "c", msg["messages"][0]["content"], web_mode="auto", draft=False)
    assert "X-HIVI-Skill-Search" in headers and started == ["design a logo for my bakery shop"]
    assert body == msg


@pytest.mark.parametrize(("text", "why"), [
    ("who won the f1 championship this year", "live"), ("bitcoin price right now", "live"),
    ("what's in the news today", "recent"), ("search for budget laptops", "asked"),
    ("summarize https://example.com/post", "link"), ("explain recursion simply", ""),
    ("what is the current directory in bash", ""), ("write a poem about rain", ""),
    ("fix the bug in this function", ""), ("hi", "")])
def test_internet_is_needed_only_for_fresh_facts(text, why):
    assert web_access.needs_web(text) == why


def test_installs_take_only_skill_markdown():
    from pathlib import PurePosixPath as P

    import skill_finder
    dirs = [P("skills/logo"), P(".claude/skills/x")]
    assert skill_finder._wanted("skills/logo/SKILL.md", dirs)
    assert skill_finder._wanted("skills/logo/refs/colors.md", dirs)
    assert skill_finder._wanted(".claude/skills/x/SKILL.md", dirs)
    assert skill_finder._wanted("LICENSE", dirs)
    assert not skill_finder._wanted("skills/logo/run.py", dirs)
    assert not skill_finder._wanted("README.md", dirs)
    assert not skill_finder._wanted("skills/logo/../../evil.md", dirs)


# --- cloud chat ---------------------------------------------------------------

async def test_cloud_chat_uses_the_key_and_drops_llama_fields(monkeypatch):
    key_vault.put("openai", "sk-cloud-11112222")
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"] = str(req.url)
        seen["auth"] = req.headers.get("authorization")
        seen["body"] = json.loads(req.content)
        sse = ('data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
               'data: {"choices":[{"delta":{"content":"lo"}}]}\n\ndata: [DONE]\n\n')
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    real = httpx.AsyncClient
    monkeypatch.setattr(cloud_chat.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    learned = []
    monkeypatch.setattr(server, "_schedule_extraction", lambda u, r, c, **kw: learned.append((u, r)))
    body = {"model": "local", "stream": True, "id_slot": 0, "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "hi"}]}
    async with real(transport=httpx.ASGITransport(app=server.app), base_url="http://127.0.0.1:7860") as c:
        r = await c.post("/v1/chat/completions", json=body,
                         headers={"X-HIVI-Chat": "c1", "X-HIVI-Cloud": "openai/gpt-test"})
    assert r.headers["X-HIVI-Cloud"] == "openai/gpt-test"
    assert '"Hel"' in r.text and r.text.rstrip().endswith("[DONE]")
    assert seen["url"] == "https://api.openai.com/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-cloud-11112222"
    assert set(seen["body"]) == {"model", "messages", "stream"} and seen["body"]["model"] == "gpt-test"
    assert seen["body"]["messages"][0]["role"] == "system"      # HIVI's character still goes along
    assert learned == [("hi", "Hello")]


async def test_cloud_errors_come_back_as_a_readable_reply(monkeypatch):
    key_vault.put("anthropic", "sk-ant-bad-key-000")
    real = httpx.AsyncClient
    monkeypatch.setattr(cloud_chat.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(
        lambda req: httpx.Response(401, json={"error": {"message": "invalid x-api-key"}})), **kw))
    resp = await cloud_chat.respond({"messages": [{"role": "user", "content": "x"}], "stream": False},
                                    "anthropic", "claude-x", {})
    text = json.loads(resp.body)["choices"][0]["message"]["content"]
    assert "401" in text and "invalid x-api-key" in text and "sk-ant" not in text
    assert cloud_chat.parse_target("brave/x") is None and cloud_chat.parse_target("openrouter/a/b") == (
        "openrouter", "a/b")


def test_only_the_passages_that_match_the_question_are_kept():
    page = "Python Release 3.14.11\nIntro line.\n" + "\n".join(f"Unrelated filler paragraph {i} " * 8 for i in range(40)) \
        + "\nPython 3.14.11 was released on 8 December 2026 with 362 bugfixes.\n" + "More filler text here. " * 50
    part = web_access.relevant_part(page, "latest python 3.14 patch release date", limit=500)
    assert len(part) <= 520
    assert part.startswith("Python Release 3.14.11")
    assert "released on 8 December 2026" in part
    assert web_access.relevant_part("short page", "q") == "short page"


@pytest.mark.parametrize(("text", "place"), [
    ("lol what was the weather today in chicago", "chicago"), ("weather in New York tomorrow?", "New York"),
    ("is it going to rain in Pune this week", "Pune"), ("what's the forecast for San Francisco", "San Francisco"),
    ("bitcoin price right now", ""), ("weather today", "")])
def test_weather_place_is_read_from_the_message(text, place):
    assert web_access.weather_place(text) == place


@pytest.mark.parametrize(("prev", "text", "meant"), [
    ("whats weather today", "chicago", "weather today in chicago"),
    ("lol what was the weather today in chi", "chicago", "lol what was the weather today in chicago"),
    ("weather in pune today", "and tomorrow?", "weather in pune today and tomorrow"),
    ("who won the f1 championship this year", "and in 2025?", "who won the f1 championship this year and in 2025"),
    ("weather in pune today", "thanks!", "thanks!"), ("explain recursion", "chicago", "chicago")])
def test_short_follow_ups_continue_the_last_web_question(prev, text, meant):
    assert auto_context.follow_up(prev, text) == meant


async def test_weather_without_a_place_uses_where_the_user_lives(monkeypatch):
    pm.store().add("Lives in Chicago")
    assert auto_context.home_place() == "Chicago"
    seen = {}

    async def weather(client, place):
        seen["place"] = place
        return web_access.Source("Open-Meteo weather: " + place, "https://open-meteo.com", text="Now: clear")
    monkeypatch.setattr(web_access, "weather", weather)
    block, _, _ = await web_access.gather("whats weather today", home="Chicago")
    assert seen["place"] == "Chicago" and "Now: clear" in block


@pytest.mark.parametrize(("text", "why"), [
    ("any footbal matches right now ?", "live"), ("arsenal score", "live"), ("usd to inr", "live"),
    ("bitcoin price", "live"), ("apple stock price", "live"), ("ipl score", "live"),
    ("write a football game in python", ""), ("explain the rules of cricket", ""),
    ("my favourite game is chess", "")])
def test_live_data_questions_need_the_web(text, why):
    assert web_access.needs_web(text) == why


async def test_live_data_answers_before_any_web_search(monkeypatch):
    import live_data

    async def lookup(client, text):
        return [live_data.Source("ESPN football scoreboard", "https://www.espn.com/soccer/scoreboard",
                                 "LIVE NOW:\n- Pumas UNAM 1 - 1 America - HT")]

    async def search(*a, **k):
        raise AssertionError("no web search when a data service answered")
    monkeypatch.setattr(live_data, "lookup", lookup)
    monkeypatch.setattr(web_access, "search", search)
    block, sources, problem = await web_access.gather("any football matches right now?")
    assert "Pumas UNAM 1 - 1 America" in block and sources[0].url.startswith("https://www.espn.com")
    assert "Do NOT tell the user to check other" in block and not problem


def test_scoreboard_lines_read_like_a_score():
    import live_data
    live = {"status": {"type": {"state": "in", "shortDetail": "75'"}}, "season": {"slug": "laliga"},
            "competitions": [{"competitors": [
                {"homeAway": "home", "score": "2", "team": {"displayName": "Elche"}},
                {"homeAway": "away", "score": "1", "team": {"displayName": "Sevilla"}}]}]}
    assert live_data._event_line(live) == ("in", "Elche 2 - 1 Sevilla — 75' [laliga]")
