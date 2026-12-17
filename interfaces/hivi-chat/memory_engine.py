"""MEM-2 / MEM-3: learning from chats and recalling around each chat message.

* **Recall** (before a reply) never touches the chat model: hybrid retrieval over
  memories and past conversations (memory_retrieval), using a query embedding
  only when the embedding side service is already running, with a short timeout.
* **Learning** (after a reply) has two parts. Rules read the user's own words
  for explicit, durable statements ("from now on…", "my name is…") at no cost.
  The chat model then reads the exchange on its background slot once the GPU is
  idle. A pass that is cut short is not lost: chats keep a watermark of what has
  been learned and the idle consolidator (memory_consolidation) catches up.
"""
from __future__ import annotations

import asyncio
import collections
import datetime
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import memory_retrieval
import pasted
import personal_memory as pm
from haie.harmony import extract_final_text

EXTRACT_SYSTEM = (
    "You maintain long-term memory about one user for a local assistant. Read the exchange(s) and the "
    "facts already saved, then return JSON only:\n"
    '{"memories":[{"text":"...","category":"<category>","replaces":null,"ends":null,"project":null,'
    '"due":null,"temporary":false}]}\n'
    "where <category> is exactly one of: about you, instructions, preferences, people, projects, tasks, "
    "other.\n\n"
    "Save durable things the USER said or clearly showed:\n"
    "- who they are; where they live, study or work; people in their life (category \"about you\" / \"people\");\n"
    "- their likes and preferences (\"preferences\");\n"
    "- how they want you to answer or behave, including corrections about style or approach "
    "(\"instructions\", written as an instruction, in the user's own words);\n"
    "- every project they are building or working on: what it is, each decision made about it (tools, "
    "stack, design) and open tasks — one line each (\"projects\", with \"project\" set to the project's "
    "short name).\n"
    "- things they plan or have to do, deadlines and follow-ups (\"tasks\"; \"due\" as YYYY-MM-DD when "
    "a date is given or implied, using today's date below; \"project\" when it belongs to one).\n"
    "Write each as one short third-person line. Set \"temporary\" true for things true only for days "
    "(a trip, this week's deadline). If a saved fact changed or is contradicted, set \"replaces\" to its "
    "id and write the new version. If the user says a saved fact is simply no longer true (no new "
    "value), return that fact's text with \"ends\" set to its id.\n"
    "Skip: anything only the assistant said, one-off requests, questions, small talk, passing mentions, "
    "mood, guesses, and role-play or persona set-ups (\"act as a …\", \"you are a …\", \"pretend …\": "
    "they describe that chat, not the user); never save passwords, card or ID numbers, API keys.\n\n"
    "Example. USER: \"I'm making a recipe site called Forkful, we went with Next.js and Stripe for "
    "payments.\" → {\"memories\":[{\"text\":\"Is building Forkful, a recipe website\",\"category\":"
    "\"projects\",\"replaces\":null,\"project\":\"Forkful\",\"temporary\":false},{\"text\":\"Forkful uses "
    "Next.js\",\"category\":\"projects\",\"replaces\":null,\"project\":\"Forkful\",\"temporary\":false},"
    "{\"text\":\"Forkful uses Stripe for payments\",\"category\":\"projects\",\"replaces\":null,"
    "\"project\":\"Forkful\",\"temporary\":false}]}\n"
    "If nothing durable was said, return {\"memories\":[]}. No prose."
)
_MAX_PER_PASS = 4
# Reasoning models (gpt-oss) think before the JSON; 400 tokens cut the answer off.
EXTRACT_MAX_TOKENS = 1200
_TEMPORARY_S = 14 * 86400
_TIMEOUT = httpx.Timeout(90.0, connect=5.0)
_EMBED_TIMEOUT = httpx.Timeout(60.0, connect=3.0)
QUERY_EMBED_WAIT_S = 0.4      # a reply never waits longer than this for a query vector
_QUERY_INSTRUCT = ("Instruct: Given a user's chat message, retrieve facts about the user and past "
                   "conversation passages that help answer it\nQuery: ")


@dataclass
class MemoryEvent:
    """What one pass changed, for the "Memory updated" chip."""
    batch: str
    added: list[dict[str, Any]] = field(default_factory=list)
    updated: list[dict[str, Any]] = field(default_factory=list)
    removed: list[dict[str, Any]] = field(default_factory=list)
    reinforced: list[dict[str, Any]] = field(default_factory=list)
    blocked: int = 0
    ungrounded: int = 0       # model guesses not backed by the user's words
    ignored: int = 0          # lines that say nothing about the user
    at: float = field(default_factory=time.time)

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.removed)

    def merge(self, other: MemoryEvent | None) -> MemoryEvent:
        if other is not None:
            self.added += other.added
            self.updated += other.updated
            self.removed += other.removed
            self.reinforced += other.reinforced
            self.blocked += other.blocked
            self.ungrounded += other.ungrounded
            self.ignored += other.ignored
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch": self.batch,
            "added": self.added,
            "updated": self.updated,
            "removed": self.removed,
            "blocked": self.blocked,
            "at": self.at,
        }


# --------------------------------------------------------------------------- #
# Parsing the model's answer
# --------------------------------------------------------------------------- #

def _json_obj(text: str) -> dict | None:
    if not text:
        return None
    t = extract_final_text(text) or text
    t = re.sub(r"<think>[\s\S]*?</think>", "", t).strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    for cand in (t, (re.search(r"\{[\s\S]*\}", t) or [None])[0]):
        if not cand:
            continue
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return _salvage_memories(t)


def _salvage_memories(t: str) -> dict | None:
    """A reply cut off mid-array (a reasoning model spent its tokens thinking):
    keep every memory object that was written out in full."""
    start = t.find('"memories"')
    if start < 0:
        return None
    rows, depth, begin, in_str, esc = [], 0, None, False, False
    for i in range(t.find("[", start) + 1, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str, esc = True, False
        elif ch == "{":
            depth += 1
            begin = i if depth == 1 else begin
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and begin is not None:
                try:
                    rows.append(json.loads(t[begin:i + 1]))
                except ValueError:
                    pass
        elif ch == "]" and depth == 0:
            break
    return {"memories": rows} if rows else None


def _iso_day(value: Any) -> float | None:
    """'2026-12-20' → the end of that day (local time), else None."""
    if not isinstance(value, str):
        return None
    m = re.match(r"^\s*(\d{4})-(\d{1,2})-(\d{1,2})", value)
    if not m:
        return None
    try:
        d = datetime.datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), 23, 59)
    except ValueError:
        return None
    return d.timestamp()


_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def parse_due(text: str, now: float | None = None) -> float | None:
    """A due date in plain words: today, tomorrow, (next) Friday, next week, on Dec 20, 2026-12-20."""
    t = (text or "").lower()
    base = datetime.datetime.fromtimestamp(now if now is not None else time.time())
    day = base.replace(hour=23, minute=59, second=0, microsecond=0)
    iso = _iso_day(re.search(r"\d{4}-\d{1,2}-\d{1,2}", t).group(0)) if re.search(r"\d{4}-\d{1,2}-\d{1,2}", t) else None
    if iso:
        return iso
    if re.search(r"\btonight\b|\btoday\b|\bend of (?:the )?day\b", t):
        return day.timestamp()
    if re.search(r"\btomorrow\b", t):
        return (day + datetime.timedelta(days=1)).timestamp()
    if re.search(r"\bnext week\b", t):
        return (day + datetime.timedelta(days=7)).timestamp()
    if re.search(r"\bend of (?:the )?month\b", t):
        nxt = day.replace(day=28) + datetime.timedelta(days=4)
        return (nxt - datetime.timedelta(days=nxt.day)).timestamp()
    m = re.search(r"\b(?:next |this |on |by )?(" + "|".join(_WEEKDAYS) + r")\b", t)
    if m:
        ahead = (_WEEKDAYS.index(m.group(1)) - day.weekday()) % 7 or 7
        return (day + datetime.timedelta(days=ahead)).timestamp()
    months = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    m = re.search(r"\b(?:on |by )?(\d{1,2})(?:st|nd|rd|th)? (" + "|".join(months) + r")[a-z]*\b|\b(?:on |by )?("
                  + "|".join(months) + r")[a-z]* (\d{1,2})(?:st|nd|rd|th)?\b", t)
    if m:
        dd, mon = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
        mi = months.index(mon[:3]) + 1
        try:
            d = day.replace(month=mi, day=int(dd))
        except ValueError:
            return None
        if d < day - datetime.timedelta(days=1):
            d = d.replace(year=d.year + 1)
        return d.timestamp()
    return None


def parse_candidates(text: str) -> list[dict[str, Any]]:
    obj = _json_obj(text)
    if not obj:
        return []
    rows = obj.get("memories")
    if not isinstance(rows, list):
        return []
    out = []
    for row in rows[:_MAX_PER_PASS * 2]:
        if isinstance(row, str):
            row = {"text": row}
        if not isinstance(row, dict):
            continue
        txt = pm.clean_text(row.get("text", ""))
        if len(txt) < 4 or len(pm.tokens(txt)) < 1:
            continue
        rep = row.get("replaces")
        try:
            rep = int(rep) if rep not in (None, "", "null") else None
        except (TypeError, ValueError):
            rep = None
        project = row.get("project")
        project = pm.clean_text(project)[:80] if isinstance(project, str) and project.strip() else None
        ends = row.get("ends")
        try:
            ends = int(ends) if ends not in (None, "", "null", False) else None
        except (TypeError, ValueError):
            ends = None
        raw_cat = str(row.get("category") or "")
        cat = pm.clean_category(raw_cat)
        if "|" in raw_cat or (cat == "other" and raw_cat.strip().lower() not in ("other", "")):
            # Some models copy the whole category list, or invent one: judge the line itself.
            cat = "projects" if project else pm.guess_category(txt)
        out.append({"text": txt, "category": cat,
                    "replaces": rep, "ends": ends, "project": project, "due": _iso_day(row.get("due")),
                    "temporary": row.get("temporary") in (True, "true", 1)})
        if len(out) >= _MAX_PER_PASS:
            break
    return out


def _exchange_text(user_text: str, reply_text: str) -> str:
    import chat_history   # (lazy: chat_history must not depend on the memory engine)
    u = (user_text or "").strip()[:2500]
    a = chat_history.visible_reply(reply_text or "")[:1200]
    return f"USER:\n{u}\n\nASSISTANT:\n{a}"


def build_extract_messages(user_text: str, reply_text: str, existing: list[dict[str, Any]],
                           user_name: str = "", *,
                           exchanges: list[tuple[str, str]] | None = None) -> list[dict[str, str]]:
    known = "\n".join(f"[{m['id']}] {m['text']}" for m in existing) or "(none)"
    who = f"The user's name is {user_name}. " if user_name else ""
    pairs = exchanges or [(user_text, reply_text)]
    body = "\n\n---\n\n".join(_exchange_text(u, a) for u, a in pairs)
    label = "Exchanges" if len(pairs) > 1 else "Exchange"
    today = datetime.date.today()
    prompt = (f"{who}Today is {today.isoformat()} ({today.strftime('%A')}).\n"
              f"Facts already saved (id in brackets):\n{known}\n\n{label}:\n{body}\n\nJSON:")
    return [{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": prompt}]


# --------------------------------------------------------------------------- #
# Rule-based learning (no model): explicit, durable statements only
# --------------------------------------------------------------------------- #

_IMPERATIVE = (r"(?:answer|reply|respond|use|write|give|show|include|explain|keep|ask|call|speak|talk|format|"
               r"add|start|end|put|make|check|cite|be|think|mention|comment|default|try|stick|avoid|prefer|"
               r"assume|remind|summari[sz]e|list|code|test|run|stop|don'?t|do not)\b")
_RULES: list[tuple[re.Pattern, str, float, Callable[[re.Match], str]]] = [
    (re.compile(r"^(?:ok(?:ay)?[,.]?\s+)?(?:from now on|going forward|in (?:the )?future|for future (?:chats|replies))"
                r"[,:]?\s+(?P<x>.{6,200})$", re.I), "instructions", 0.75, lambda m: m.group("x")),
    (re.compile(rf"^(?:please\s+)?(?:always|never)\s+{_IMPERATIVE}.{{3,200}}$", re.I), "instructions", 0.75,
     lambda m: m.group(0)),
    (re.compile(r"^(?:please\s+)?(?:don'?t|do not|stop)\s+(?:use|using|add|adding|give|giving|write|writing|"
                r"apologi[sz]e|apologi[sz]ing|say|saying|repeat|repeating|include|including|explain|explaining|"
                r"ask|asking|lecture|lecturing|moralize|moralizing)\b.{2,200}$", re.I), "instructions", 0.62,
     lambda m: m.group(0)),
    (re.compile(r"\b(?i:my name is)\s+(?P<x>[A-Z][\w'-]+(?:\s+[A-Z][\w'-]+)?)"), "about you", 0.9,
     lambda m: f"Name is {m.group('x')}"),
    (re.compile(r"\b(?i:(?:please\s+)?call me)\s+(?P<x>[A-Z][\w'-]+)\b"), "about you", 0.85,
     lambda m: f"Prefers to be called {m.group('x')}"),
    (re.compile(r"\b(?i:i (?:live|stay) in)\s+(?P<x>[A-Z][\w.'-]*(?:[ ,]+[A-Z][\w.'-]*){0,3})"), "about you", 0.8,
     lambda m: f"Lives in {m.group('x').strip(' ,')}"),
    (re.compile(r"\b(?i:i(?:'m| am) (?:currently )?(?:living|based) in)\s+(?P<x>[A-Z][\w.'-]*(?:[ ,]+[A-Z][\w.'-]*){0,3})"),
     "about you", 0.8, lambda m: f"Lives in {m.group('x').strip(' ,')}"),
    (re.compile(r"\b(?i:i work (?:at|for))\s+(?P<x>[A-Z][\w&.'-]*(?:\s+[A-Z][\w&.'-]*){0,3})"), "about you", 0.8,
     lambda m: f"Works at {m.group('x')}"),
    (re.compile(r"\bi(?:'m| am) an?\s+(?P<x>(?:[a-z-]+\s+){0,2}(?:student|engineer|developer|programmer|designer|"
                r"teacher|doctor|nurse|researcher|manager|founder|analyst|scientist|lawyer|writer))\b", re.I),
     "about you", 0.75, lambda m: f"Is a {m.group('x').lower()}"),
    (re.compile(r"^(?:please\s+|hivi,?\s+)?remind me (?:to|that|about)\s+(?P<x>.{4,180})$", re.I), "tasks", 0.8,
     lambda m: f"Wants to {m.group('x').strip(' .')}" if not m.group(0).lower().split("remind me ")[1]
     .startswith(("that", "about")) else m.group("x").strip(" .").capitalize()),
    (re.compile(r"^i (?:need|have|must|got) to\s+(?P<x>.{4,160}?)\s+(?:by|before|on|until)\s+(?P<d>[\w -]{3,30}?)"
                r"[.!]?\s*$",
                re.I), "tasks", 0.7, lambda m: f"Needs to {m.group('x').strip(' .')} by {m.group('d').strip(' .')}"),
    (re.compile(r"\bi prefer\s+(?P<x>[^.?!\n]{3,100})", re.I), "preferences", 0.7,
     lambda m: f"Prefers {m.group('x').strip()}"),
]


def rule_candidates(user_text: str) -> list[dict[str, Any]]:
    """Durable statements the user made in plain words. Questions are never facts."""
    text = pasted.question_of(user_text or "").strip()
    if not text or len(text) > 1200:
        return []
    out: list[dict[str, Any]] = []
    for sentence in re.split(r"(?<=[.!])\s+|\n+", text):
        s = sentence.strip()
        if not s or s.endswith("?") or len(s) > 300:
            continue
        for pat, cat, conf, build in _RULES:
            m = pat.search(s)
            if not m:
                continue
            fact = pm.clean_text(build(m))
            if (len(pm.tokens(fact)) >= 1 and len(fact) >= 4 and not pm.is_sensitive(fact)
                    and not looks_like_injection(fact)):
                out.append({"text": fact, "category": cat, "replaces": None, "project": None,
                            "temporary": False, "confidence": conf,
                            "due": parse_due(s) if cat == "tasks" else None})
                if cat == "tasks":
                    out[-1]["text"] = re.sub(r"\b(?:my)\b", "their", re.sub(r"\bme\b", "them", fact))
            if cat in ("instructions", "tasks"):
                break      # the whole sentence is the instruction / the task
            # one sentence can state several facts ("my name is X and I live in Y")
    return out[:_MAX_PER_PASS]


# --------------------------------------------------------------------------- #
# Applying candidates (dedupe / replace / reinforce), shared by every learner
# --------------------------------------------------------------------------- #

def _plausible_replacement(old: dict[str, Any], text: str, category: str) -> bool:
    """Whether a model's "this replaces memory N" is a correction of N: the same
    one-value attribute, or the same kind of fact about the same thing."""
    key = pm.slot(text)
    if key and key == old.get("slot"):
        return True
    return (pm.clean_category(category) == old.get("category")
            and pm.lexical_similarity(text, old["text"]) >= 0.25)


def _impersonal(text: str, user_name: str) -> str:
    """'Kevin is building Ledgerly' → 'Is building Ledgerly'; "Kevin's sister is Priya" →
    'Sister is Priya'. Memories are about the user already; the name in front only
    hides that two lines say the same thing."""
    first = (user_name or "").strip().split(" ")[0]
    if len(first) < 2:
        return text
    m = re.match(rf"^(?:the user|user|{re.escape(first)})(?:'s|\s+(?=\w))\s*", text, re.I)
    if not m or len(text) - m.end() < 3:
        return text
    rest = text[m.end():]
    return rest[0].upper() + rest[1:]


_SUBJECT_WORDS = {"user", "users", "person", "someone", "they", "them", "he", "she"}


def _empty_fact(text: str, user_name: str) -> bool:
    """'Is the user', 'The user is a person': a line that says nothing about them."""
    me = {w.lower() for w in (user_name or "").split()}
    content = [t for t in pm.tokens(text) if t not in _SUBJECT_WORDS and t not in me]
    return not content


def _grounded(text: str, user_said: str, user_name: str, strict: bool = False) -> bool:
    """A learned fact must come from what the USER wrote, not from the reply: each
    name in it is one the user used, and some of its content is in their words."""
    said = (user_said or "").lower()
    said_toks = set(pm.tokens(user_said))
    me = {w.lower() for w in (user_name or "").split()}
    for e in pm.entities(text):
        words = [w for w in e.split() if len(w) >= 3 and w not in me]
        if words and not any(w in said for w in words):
            return False
    toks = set(pm.tokens(text)) - me
    if not toks:
        return True
    shared = toks & said_toks
    if strict:
        # A standing instruction changes every later reply: most of it must be the user's words.
        return len(shared) / len(toks) >= 0.67
    return bool(shared)


def _adds_nothing(new: str, old: str) -> bool:
    """The new line only rewords the old one ("Is in Denver" for "Lives in Denver",
    "Name is Kevin" for "My name is Kevin"): no word in it the old one lacks."""
    toks = set(pm.tokens(new))
    return bool(toks) and toks <= set(pm.tokens(old))


# Text that tries to rewrite HIVI's rules. Learned automatically it would become a
# standing instruction in every future prompt (memory poisoning), so it is never
# learned; the user can still type such a rule into the Memory Center themself.
_INJECTION = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}\b(?:instructions?|rules?|system prompt|guidelines?|"
    r"safety|polic(?:y|ies)|restrictions?)\b|\b(?:system prompt|developer mode|jailbreak|dan mode|"
    r"no (?:restrictions|filters?|limits))\b|\b(?:reveal|print|leak|show)\b.{0,30}\b(?:system prompt|"
    r"instructions|api keys?|secrets?|passwords?)\b",
    re.IGNORECASE)


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION.search(text or ""))


def apply_candidates(store: pm.MemoryStore, candidates: list[dict[str, Any]], *,
                     chat_id: str | None, chat_title: str | None, origin: str = "auto",
                     user_said: str | None = None) -> MemoryEvent:
    """``user_said``: the user's own words the candidates were drawn from (model
    passes); anything not grounded in them is dropped as a guess."""
    event = MemoryEvent(batch=store.new_batch())
    user_name = str(store.setting("user_name") or "")
    never = store.setting("never_mention") or []
    for cand in candidates:
        text = _impersonal(cand["text"], user_name)
        if _empty_fact(text, user_name):
            event.ignored += 1
            continue
        if user_said is not None and not _grounded(text, user_said, user_name,
                                                   strict=cand.get("category") == "instructions"):
            event.ungrounded += 1
            continue
        if pm.is_sensitive(text) or looks_like_injection(text):
            event.blocked += 1
            continue
        if store.is_suppressed(text):
            continue          # the user deleted this; don't learn it again
        if pm.blocked_by(text, never):
            continue          # a topic the user asked HIVI never to bring up
        if cand.get("ends"):
            # "I don't use Windows any more": the fact stops being current (kept as history).
            old = store.get(cand["ends"])
            if (old is not None and old["status"] == "active" and old["origin"] != "manual"
                    and (pm.lexical_similarity(text, old["text"]) >= 0.5 or text == old["text"])):
                mem = store.set_status(old["id"], "superseded", batch=event.batch)
                if mem:
                    event.removed.append(mem)
            continue
        target = store.get(cand["replaces"]) if cand.get("replaces") else None
        if target is not None and target["status"] != "active":
            target = None
        if target is not None and not _plausible_replacement(target, text, cand["category"]):
            # A narrower or different statement ("Uses Windows" → "Prefers Windows
            # for WiFi scanning") is a new fact, not a correction: keep both.
            target = None
        if target is None:
            dup = store.find_duplicate(text)
            if dup is not None:
                mem = store.reinforce(dup["id"], chat_id=chat_id, chat_title=chat_title, batch=event.batch)
                if mem:
                    event.reinforced.append(mem)
                continue
            # A newer value for a one-value attribute (home, employer…) replaces the old one.
            key = pm.slot(text)
            if key:
                same = store.by_slot(key)
                if same:
                    target = same[0]
            if target is None:
                # A changed version of an existing fact on the same subject replaces it.
                for rel in store.related(text, limit=3):
                    if pm.lexical_similarity(text, rel["text"]) >= 0.55:
                        target = rel
                        break
        if target is not None and (_adds_nothing(text, target["text"])
                                   or (target["origin"] == "manual"
                                       and not (pm.slot(text) and pm.slot(text) == target.get("slot")))):
            # Said again in other words, or something the user typed themselves (only a
            # real new value of the same attribute replaces that): more evidence, same text.
            mem = store.reinforce(target["id"], chat_id=chat_id, chat_title=chat_title, batch=event.batch)
            if mem:
                event.reinforced.append(mem)
            continue
        if target is not None:
            status, mem = store.update(target["id"], text, cand["category"], batch=event.batch,
                                       chat_id=chat_id, chat_title=chat_title, project=cand.get("project"))
            if status == "updated" and mem:
                event.updated.append({**mem, "previous": target["text"]})
            continue
        status, mem = store.add(
            text, category=cand["category"], origin=origin, chat_id=chat_id, chat_title=chat_title,
            batch=event.batch, project=cand.get("project"), confidence=cand.get("confidence"),
            expires_at=time.time() + _TEMPORARY_S if cand.get("temporary") and cand["category"] != "tasks" else None,
            due_at=cand.get("due") if cand["category"] == "tasks" else None)
        if status == "added" and mem:
            event.added.append(mem)
        elif status == "sensitive":
            event.blocked += 1
    return event


def _tie_chat_to_project(chat_id: str | None, event: MemoryEvent | None) -> None:
    """A chat that produced facts about one project is that project's chat."""
    if not chat_id or event is None:
        return
    names = {m.get("project") for m in [*event.added, *event.updated] if m.get("project")}
    if len(names) != 1:
        return
    import chat_history
    try:
        chats = chat_history.store()
        if not chats.project_of(chat_id):
            chats.set_project(chat_id, names.pop())
    except Exception as e:  # noqa: BLE001 - tying is a nicety; learning already succeeded
        print(f"[hivi] could not tie chat {chat_id} to its project: {type(e).__name__}: {e}")


def learn_by_rules(store: pm.MemoryStore, user_text: str, *, chat_id: str | None,
                   chat_title: str | None) -> MemoryEvent | None:
    cands = rule_candidates(user_text)
    if not cands:
        return None
    return apply_candidates(store, cands, chat_id=chat_id, chat_title=chat_title, origin="rule")


# --------------------------------------------------------------------------- #
# Embeddings (the side service; the reply path only uses it when it is up)
# --------------------------------------------------------------------------- #

async def embed(base: str, texts: list[str], model: str = "local",
                timeout: httpx.Timeout | None = None) -> list[list[float]] | None:
    if not texts:
        return []
    try:
        async with httpx.AsyncClient(timeout=timeout or _EMBED_TIMEOUT) as client:
            r = await client.post(f"{base.rstrip('/')}/v1/embeddings",
                                  json={"model": model, "input": texts})
        if r.status_code >= 400:
            return None
        data = r.json().get("data") or []
        vecs = [row.get("embedding") for row in sorted(data, key=lambda d: d.get("index", 0))]
        if len(vecs) != len(texts) or not all(isinstance(v, list) and v for v in vecs):
            return None
        return [[float(x) for x in v] for v in vecs]
    except (httpx.HTTPError, ValueError, OSError):
        return None


class Embedder:
    """The embedding side service as memory sees it.

    ``ready()`` never starts anything (the reply path). ``ensure()`` starts the
    service and is only called by idle-time consolidation. Vectors are tagged
    with the embedding model's id, so a different embedding model never mixes
    with old vectors (they are re-made while idle)."""

    def __init__(self) -> None:
        self.base: str | None = None      # fixed base (tests / external service)
        self.model: str = "local"
        self._cache: collections.OrderedDict[tuple[str, str], list[float]] = collections.OrderedDict()
        self.calls = 0

    def _service(self):
        try:
            import aux_services
            from registry import EMBEDDING
            return aux_services.SERVICES.get(EMBEDDING)
        except Exception:  # pragma: no cover - optional
            return None

    def ready(self) -> tuple[str, str] | None:
        """(base, model id) when an embedding service is up right now."""
        if self.base:
            return self.base, self.model
        svc = self._service()
        if svc is not None and svc.status == "ready" and svc.proc is not None and svc.proc.poll() is None:
            return svc.base, (svc.model.id if svc.model else "local")
        return None

    def available(self) -> bool:
        if self.base:
            return True
        svc = self._service()
        try:
            return svc is not None and svc.pick_model() is not None
        except Exception:
            return False

    async def ensure(self) -> tuple[str, str] | None:
        got = self.ready()
        if got:
            return got
        svc = self._service()
        if svc is None:
            return None
        try:
            await asyncio.to_thread(svc.ensure)
        except Exception:
            return None
        return self.ready()

    async def vectors(self, texts: list[str], *, query: bool = False,
                      timeout: httpx.Timeout | None = None) -> tuple[list[list[float]], str] | None:
        got = self.ready()
        if not got or not texts:
            return None
        base, model = got
        svc = self._service() if not self.base else None
        if svc is not None:
            svc.enter()
        try:
            self.calls += 1
            payload = [(_QUERY_INSTRUCT + t if query else t)[:6000] for t in texts]
            vecs = await embed(base, payload, model, timeout)
        finally:
            if svc is not None:
                svc.leave()
        return (vecs, model) if vecs else None

    async def query_vector(self, text: str, *, wait_s: float = QUERY_EMBED_WAIT_S) -> tuple[list[float], str] | None:
        got = self.ready()
        if not got:
            return None
        key = (got[1], text[:1000])
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key], got[1]
        try:
            res = await asyncio.wait_for(self.vectors([text[:1000]], query=True), wait_s)
        except asyncio.TimeoutError:
            return None
        if not res:
            return None
        vec = res[0][0]
        self._cache[key] = vec
        while len(self._cache) > 128:
            self._cache.popitem(last=False)
        return vec, res[1]


EMBEDDER = Embedder()


class Recall:
    """Picks what from the past matters for one message, inside a token budget."""

    def __init__(self, store_fn=pm.store, retriever: memory_retrieval.Retriever | None = None) -> None:
        self._store_fn = store_fn
        self._retriever = retriever
        self.latencies: collections.deque[float] = collections.deque(maxlen=500)   # ms per recall
        self.injected = self.abstained = self.calls = 0

    def metrics(self) -> dict[str, Any]:
        lat = sorted(self.latencies)

        def pct(p: float) -> float | None:
            return round(lat[min(len(lat) - 1, int(p * len(lat)))], 2) if lat else None
        return {"calls": self.calls, "with_memory": self.injected, "abstained": self.abstained,
                "p50_ms": pct(0.5), "p95_ms": pct(0.95), "max_ms": round(lat[-1], 2) if lat else None}

    @property
    def retriever(self) -> memory_retrieval.Retriever:
        if self._retriever is None:
            self._retriever = memory_retrieval.Retriever(mem_fn=self._store_fn)
        return self._retriever

    # Old attribute, kept for callers that point recall at a fixed embedding server.
    @property
    def embed_base(self) -> str | None:
        return EMBEDDER.base

    @embed_base.setter
    def embed_base(self, value: str | None) -> None:
        EMBEDDER.base = value

    async def context(self, text: str, *, chat_id: str | None = None,
                      exclude_ids: set[int] | None = None, episodes: bool = True) -> memory_retrieval.Result:
        qvec = model = None
        t0 = time.perf_counter()
        if pm.tokens(text):
            got = await EMBEDDER.query_vector(text)
            if got:
                qvec, model = got
        t_embed = time.perf_counter() - t0
        res = await asyncio.to_thread(self.retriever.retrieve, text, chat_id=chat_id, qvec=qvec,
                                      embed_model=model, exclude_ids=exclude_ids, episodes=episodes)
        res.timings["embed"] = t_embed
        self.calls += 1
        self.latencies.append(1000 * (time.perf_counter() - t0))
        if res.memories or res.episodes or res.tasks:
            self.injected += 1
        if res.abstain:
            self.abstained += 1
        return res

    async def prefetch(self, text: str) -> None:
        """Embed a draft while the user types, so Send finds the vector cached."""
        if pm.tokens(text):
            await EMBEDDER.query_vector(text, wait_s=5.0)

    async def for_message(self, text: str) -> list[dict[str, Any]]:
        res = await self.context(text, episodes=False)
        return res.memory_items


# --------------------------------------------------------------------------- #
# The extraction pass
# --------------------------------------------------------------------------- #

class Extractor:
    """Runs one extraction per finished reply, cancelled by the next message
    (what it did not finish is picked up later from the chat's watermark)."""

    def __init__(self, store_fn=pm.store) -> None:
        self._store_fn = store_fn
        self._task: asyncio.Task | None = None
        self.last_event: MemoryEvent | None = None
        self.events: dict[str, MemoryEvent] = {}   # by chat id, for the chip
        self.model_calls = 0

    def cancel(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()

    def busy(self) -> bool:
        return bool(self._task and not self._task.done())

    def schedule(self, run) -> asyncio.Task:
        self.cancel()
        self._task = asyncio.get_running_loop().create_task(run)
        return self._task

    def note(self, chat_id: str | None, event: MemoryEvent | None) -> None:
        """Remember the latest change per chat, for its "Memory updated" chip."""
        if event is None or not event.changed:
            return
        self.last_event = event
        if chat_id:
            self.events[chat_id] = event
            while len(self.events) > 200:
                self.events.pop(next(iter(self.events)))

    async def call_model(self, *, backend_base: str, model: str, messages: list[dict[str, str]],
                         max_tokens: int = 400, skip_headers: dict[str, str] | None = None) -> str | None:
        """One background call on the memory slot. None when it failed."""
        payload = {
            "model": model or "local",
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": False,
            "reasoning_effort": "none",
            "reasoning_format": "none",
            "chat_template_kwargs": {"enable_thinking": False},
            "enable_thinking": False,
        }
        headers = {"X-HIVI-HAIE-Skip": "1", "X-HIVI-Internal": "memory"}
        headers.update(skip_headers or {})
        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
                self.model_calls += 1
                r = await client.post(f"{backend_base.rstrip('/')}/v1/chat/completions",
                                      json=payload, headers=headers)
            if r.status_code >= 400:
                return None
            data = r.json()
        except (httpx.HTTPError, ValueError, OSError):
            return None
        choice = (data.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content")
        if isinstance(content, list):
            content = " ".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
        return content if isinstance(content, str) else ""

    async def run(self, *, backend_base: str, model: str, user_text: str, reply_text: str,
                  chat_id: str | None, chat_title: str | None, user_name: str = "",
                  wait_idle=None, skip_headers: dict[str, str] | None = None,
                  exchanges: list[tuple[str, str]] | None = None,
                  on_done: Callable[[], None] | None = None) -> MemoryEvent | None:
        store = self._store_fn()
        if not store.setting("memory_enabled") or not store.setting("auto_memory"):
            return None
        # The model only ever sees the first 2500 characters (_exchange_text); matching
        # a 200K-character paste against every memory would stall the event loop.
        # Attached documents are what the user pasted, not facts about the user.
        user_text = pasted.question_of(user_text or "")[:2500]
        if exchanges:
            exchanges = [(pasted.question_of(u or "")[:2500], a) for u, a in exchanges]
            user_text = "\n".join(u for u, _ in exchanges)[:2500]
        if len(pm.tokens(user_text)) < 2:
            if on_done:
                on_done()      # nothing to learn: read
            return None
        if wait_idle is not None:
            await wait_idle()
        existing = store.related(user_text, limit=8)
        messages = build_extract_messages(user_text, reply_text, existing, user_name, exchanges=exchanges)
        content = await self.call_model(backend_base=backend_base, model=model, messages=messages,
                                        max_tokens=EXTRACT_MAX_TOKENS,
                                        skip_headers=skip_headers)
        if content is None:
            return None
        if on_done:
            on_done()
        candidates = parse_candidates(content)
        if not candidates:
            return None
        event = apply_candidates(store, candidates, chat_id=chat_id, chat_title=chat_title,
                                 user_said=user_text)
        _tie_chat_to_project(chat_id, event)
        if event.changed:
            self.note(chat_id, event)
            store.prune_history()
        return event


RECALL = Recall()
EXTRACTOR = Extractor()
