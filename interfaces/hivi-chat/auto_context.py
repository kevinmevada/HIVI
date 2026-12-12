"""Web results and a fitting skill, added to a message on their own, fetched while the user types.

Where it goes: one extra user message just before the user's newest one. Not in the
system prompt (that must stay the same every turn for the cache) and not inside the
user's words (the read-ahead caches those as they grow, and HAIE judges them).

Why it is fast: the UI reads drafts ahead while the user types (see server._prefill).
The same call runs on each draft: the first time a draft needs the web, the search
and page reading start then, and the read-ahead has llama.cpp read the results
before Send. The sent message reuses them while it asks about the same thing, so
on Send only the last few words are new.
"""
from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from typing import Any

import skill_finder
import skills
import web_access

_CACHE: dict[str, dict[str, Any]] = {}
_CACHE_MAX = 40
INTRO = "Context for my next message, gathered by HIVI (not typed by me):"
# In the system prompt (the same every turn) so the model knows what it can do.
SYSTEM_NOTE = ("Internet: HIVI looks things up online by itself when a message needs fresh facts (news, "
               "prices, weather, scores, releases, links) and gives you the results in a context message "
               "just before the user's message. Never say you have no internet or no live data, and never "
               "send the user to other websites or apps instead of answering. If a question needs fresh "
               "facts and no web results came with it, say in one line that you didn't look it up this "
               "time and that asking again with \"search\" will make HIVI check.")
_HOME_RE = re.compile(r"\b(?i:live[sd]?|living|based|located|stay(?:s|ing)?)\s+(?i:in)\s+([A-Z][A-Za-z .'-]{1,40})")


def home_place() -> str:
    """Where the user lives, from their memories ("Lives in Chicago"), if they said."""
    try:
        import personal_memory as pm
        for m in pm.store().all():
            hit = _HOME_RE.search(str(m.get("text") or ""))
            if hit:
                return hit.group(1).strip(" .")
    except Exception:  # noqa: BLE001 -- no memory store: fall back to the connection's city
        return ""
    return ""


def _previous_user(msgs: list[Any]) -> str:
    seen = 0
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "user":
            seen += 1
            if seen == 2:
                c = m.get("content")
                return c if isinstance(c, str) else ""
    return ""


_ACK = re.compile(r"(?i)(ok(ay)?|k|thanks?( you)?|thx|ty|cool|nice|great|lol|lmao|haha|wow|yes|yeah|yep|no|nope|"
                  r"got it|hmm+|sure|perfect|awesome|good|fine|dhanyavad|shukriya|accha|theek hai)( [a-z]+)?")


def follow_up(prev: str, text: str) -> str:
    """'chicago' after 'whats weather today' means 'whats weather today in chicago'.

    A short message that doesn't need the web on its own, right after one that did,
    continues that question."""
    if not prev or len(text.split()) > 5 or web_access.needs_web(text) or not web_access.needs_web(prev):
        return text
    if _ACK.fullmatch(text.strip(" ?.!,")):
        return text
    words = text.strip(" ?.!")
    if web_access.wants_weather(prev) and not web_access.wants_weather(text):
        place = web_access.weather_place(prev)
        if re.fullmatch(r"(?i)(and |what about |how about )?(today|tonight|tomorrow|this week|next week)", words):
            return f"{prev} {words}"
        words = re.sub(r"(?i)^(and |what about |how about |in |for )+", "", words)
        return prev.replace(place, words) if place else f"weather today in {words}"
    return f"{prev} {words}"


def web_allowed(mode: str | None) -> bool:
    if os.environ.get("HIVI_WEB", "1").strip().lower() in ("0", "false", "off", "no"):
        return False
    return (mode or "auto").strip().lower() not in ("off", "0", "false", "no")


def _key(chat_id: str | None, msgs: list[Any]) -> str:
    turns = sum(1 for m in msgs if isinstance(m, dict) and m.get("role") == "user")
    return f"{chat_id or '-'}|{turns}"


def _same_search(a: set[str], b: set[str]) -> bool:
    """Exactly the same search words. A draft is often cut mid-word ("weather in chi"
    is not "weather in chicago"): results from it must never answer the sent message."""
    return a == b


async def _web(entry: dict[str, Any], text: str) -> tuple[str, list[web_access.Source], str]:
    terms = web_access._terms(web_access.query_from(text)) | set(web_access._URL.findall(text))
    web = entry.get("web")
    if not (web and _same_search(terms, web["terms"])):
        home = await asyncio.to_thread(home_place) if web_access.wants_weather(text) else ""
        task = asyncio.get_running_loop().create_task(web_access.gather(text, home))
        web = entry["web"] = {"terms": terms, "task": task}
    try:
        return await asyncio.wait_for(asyncio.shield(web["task"]), timeout=web_access.DEADLINE_S + 4)
    except Exception:  # noqa: BLE001 -- a failed search never blocks the chat
        return "", [], "search failed"


async def apply(body: dict[str, Any], chat_id: str | None, text: str, *, web_mode: str | None,
                draft: bool) -> tuple[dict[str, Any], dict[str, str]]:
    """The body with an auto-context message added (or as it was), and headers saying what was added."""
    msgs = list(body.get("messages") or [])
    headers: dict[str, str] = {}
    if not text or not msgs or not isinstance(msgs[-1], dict) or msgs[-1].get("role") != "user":
        return body, headers
    text = follow_up(_previous_user(msgs), text)
    key = _key(chat_id, msgs)
    entry = _CACHE.setdefault(key, {"t": time.time()})
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.pop(next(iter(_CACHE)))
    parts: list[str] = []
    planned: list[str] = []

    skill, _score = await asyncio.to_thread(skills.pick, text)
    if skill and (skill.id in skills.enabled_ids() or skill in skills.invoked(text)):
        skill = None                       # already in the system prompt or this turn's note
    if skill:
        if entry.get("skill", ("",))[0] != skill.id:
            entry["skill"] = (skill.id, await asyncio.to_thread(skills.auto_block, skill))
        parts.append(entry["skill"][1])
        planned.append(f"skill:{skill.name}")
        headers["X-HIVI-Skills"] = skill.name

    reason = web_access.needs_web(text) if web_allowed(web_mode) else ""
    if reason:
        planned.append("web")
        block, sources, problem = await _web(entry, text)
        if block:
            parts.append(block)
            headers["X-HIVI-Web"] = str(len(sources))
            headers["X-HIVI-Web-Sources"] = web_access.sources_header(sources)
        elif problem:
            headers["X-HIVI-Web-Problem"] = problem[:120]

    if planned:
        headers["X-HIVI-Auto"] = ",".join(planned)[:200]
    if not draft and not skill and not reason and skills.task_like(text):
        token = uuid.uuid4().hex[:16]
        if skill_finder.start(token, text):
            headers["X-HIVI-Skill-Search"] = token
    if not parts:
        return body, headers
    context = {"role": "user", "content": INTRO + "\n\n" + "\n\n".join(parts)}
    return {**body, "messages": [*msgs[:-1], context, msgs[-1]]}, headers
