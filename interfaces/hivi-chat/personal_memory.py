"""Personal memory (MEM-1 to MEM-3): what HIVI knows about the user, kept on this PC.

One SQLite file, ``<data_root>/memory/memory.db``:

* ``memories``  one short fact per row, with category, dates, the chat it came from
                and (when the embedding side service has run) a vector for recall.
* ``history``   every add / update / delete, grouped in batches, so one click undoes
                what a "remember", a "forget" or an automatic pass changed.
* ``settings``  memory on/off, auto-learn, the user's name, personality, mood, backups.
* ``feedback``  thumbs up / down and "say it like this instead" (SOUL-2).

This is separate from Hindsight (project memory for agents): saving here is instant
and never runs the chat model in the reply path.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import struct
import threading
import time
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import sqlite_safety as sq
from hivi_paths import paths

CATEGORIES = ("about you", "instructions", "preferences", "people", "projects", "tasks", "other")
_CATEGORY_ORDER = {c: i for i, c in enumerate(CATEGORIES)}
MAX_TEXT = 300

DEFAULT_SETTINGS: dict[str, Any] = {
    "memory_enabled": True,      # read and write memories at all
    "auto_memory": True,         # learn from chats after replies (MEM-2)
    "user_name": "",
    "personality": True,         # HIVI's character sheet in the system prompt
    "mood_enabled": True,        # SOUL-1 mood reading (never stored)
    "backup_enabled": True,      # BAK-1 daily snapshots
    "backup_dir": "",            # empty = <data_root>/backups
    "backup_keep": 14,
    "consolidate": True,         # idle-time learning backlog, merging, summaries
    "embed_memories": True,      # start the embedding side service while idle
    "cloud_memory": False,       # send profile and recalled memory to cloud models (off: local only)
    "never_mention": [],         # words/topics HIVI must never bring up from memory
}


def blocked_by(text: str, terms: list[str] | None) -> bool:
    """Does ``text`` touch a never-mention word or phrase?"""
    if not terms or not text:
        return False
    low = text.lower()
    return any(t and re.search(rf"(?<!\w){re.escape(t.lower())}", low) for t in terms)


def db_path() -> Path:
    return paths.data_root() / "memory" / "memory.db"


# --------------------------------------------------------------------------- #
# Never stored: passwords, card / bank / ID numbers, API keys
# --------------------------------------------------------------------------- #

_SECRET_PATTERNS = [
    re.compile(r"\b(?:password|passwd|pwd|passcode|pin|otp|cvv|cvc)\b\s*(?:is|=|:|was)?\s*\S+", re.IGNORECASE),
    re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}"),            # OpenAI / Anthropic style keys
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{10,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}", re.IGNORECASE),  # GitHub tokens
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),                        # AWS access keys
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"),                    # Google API keys
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),              # Slack tokens
    re.compile(r"\bhf_[A-Za-z0-9]{20,}", re.IGNORECASE),         # Hugging Face tokens
    re.compile(r"\b(?:api|secret|access|private)[ _-]?key\b\s*(?:is|=|:)\s*\S+", re.IGNORECASE),
    re.compile(r"\b(?:token|bearer)\s*(?:is|=|:)\s*[A-Za-z0-9._-]{12,}", re.IGNORECASE),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),                       # US SSN
    re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b(?=.*\b(?:aadhaar|aadhar|uid)\b)", re.IGNORECASE),
    re.compile(r"\b(?:aadhaar|aadhar)\b\D{0,12}\d{4}\s?\d{4}\s?\d{4}\b", re.IGNORECASE),
    re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),                      # Indian PAN
    re.compile(r"\b(?:passport|license|licence|ssn|social security)\s*(?:no\.?|number|#)?\s*(?:is|=|:)?\s*[A-Z0-9-]{6,}", re.IGNORECASE),
    re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),            # IBAN
    re.compile(r"\b(?:account|acct|a/c|routing|ifsc|sort code)\s*(?:no\.?|number|#)?\s*(?:is|=|:)?\s*[A-Z0-9]{6,}", re.IGNORECASE),
]
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def is_sensitive(text: str) -> bool:
    """True when the text holds something HIVI never keeps (secrets, card / ID numbers)."""
    if not text:
        return False
    if any(p.search(text) for p in _SECRET_PATTERNS):
        return True
    for m in _CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            return True
    return False


# --------------------------------------------------------------------------- #
# Text similarity (works with no embedding model at all)
# --------------------------------------------------------------------------- #

_STOP_WORDS = """
a an the and or but if then so of to in on at for from by with about as is are was were be been
being am do does did have has had i me my mine myself you your yours we our us it its this that
these those there here what which who whom when where why how not no yes very really just also
too can could should would will shall may might must let lets i'm im i've ive i'd id i'll ill
user user's hivi please ki ka ke ko hai hain tha thi mai main mera meri mere mujhe hum
humara aur bhi toh ye yeh woh wo se
"""
_STOP = frozenset(_STOP_WORDS.split())
_WORD = re.compile(r"[a-z0-9\u0900-\u097f][a-z0-9\u0900-\u097f+#.'_-]*", re.IGNORECASE)


def tokens(text: str) -> list[str]:
    out = []
    for w in _WORD.findall((text or "").lower()):
        w = w.strip("._'-")
        if w.endswith("'s"):
            w = w[:-2]      # possessive: "Arjun's" is about Arjun
        if not w or w in _STOP:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]  # plural → singular, enough for matching
        out.append(w)
    return out


def lexical_similarity(a: str, b: str) -> float:
    """Overlap of content words (0..1), symmetric."""
    ta, tb = set(tokens(a)), set(tokens(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / math.sqrt(len(ta) * len(tb))


def coverage(query: str, text: str) -> float:
    """Share of the query's content words found in ``text`` (for "forget X")."""
    tq, tt = set(tokens(query)), set(tokens(text))
    if not tq:
        return 0.0
    return len(tq & tt) / len(tq)


def normalize(text: str) -> str:
    return " ".join(tokens(text))


def pack_vector(vec: Iterable[float]) -> bytes:
    vals = list(vec)
    return struct.pack(f"<{len(vals)}f", *vals)


def unpack_vector(blob: bytes | None) -> list[float] | None:
    if not blob:
        return None
    n = len(blob) // 4
    return list(struct.unpack(f"<{n}f", blob))


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# --------------------------------------------------------------------------- #
# Categories (for "remember" commands; automatic memories get theirs from the model)
# --------------------------------------------------------------------------- #

_PEOPLE = re.compile(
    r"\b(?:mom|mum|mother|dad|father|mummy|papa|maa|brother|sister|bhai|didi|wife|husband|"
    r"partner|girlfriend|boyfriend|friend|roommate|son|daughter|boss|manager|professor|"
    r"teacher|colleague|coworker|uncle|aunt|cousin)\b",
    re.IGNORECASE,
)
_PREF = re.compile(
    r"\b(?:prefer|prefers|like|likes|love|loves|hate|hates|dislike|always|never|don't|dont|"
    r"rather|favou?rite|want|wants|pasand|nahi chahiye|chahiye)\b",
    re.IGNORECASE,
)
_PROJECT = re.compile(
    r"\b(?:project|building|working on|startup|app|repo|thesis|assignment|course|class|"
    r"exam|deadline|job search|internship)\b",
    re.IGNORECASE,
)
# Standing instructions to HIVI: how to answer, not facts about the user.
_INSTRUCTION = re.compile(
    r"^(?:from now on|going forward|in future|always|never|don'?t|do not|stop|please|when (?:you|i)|"
    r"(?:reply|respond|answer|write|explain|keep|use|avoid|talk|speak)\b)|"
    r"\b(?:you should|hivi should|answer in|reply in|respond in|answers? (?:short|brief|in)|"
    r"(?:no|without) (?:emojis?|bullet points|disclaimers))\b",
    re.IGNORECASE,
)
_ABOUT = re.compile(
    r"\b(?:my name|call me|i am|i'm|im|i live|i work|i study|student|years old|born|from|"
    r"based in|mera naam|main\s+\w+\s+hoon)\b",
    re.IGNORECASE,
)


# Facts written in the third person ("Is a backend developer", "Likes jazz").
_ABOUT_3RD = re.compile(r"^(?:is|works|lives|studies|grew up|was born|speaks|has been|comes from|"
                        r"writes|codes|uses)\b", re.IGNORECASE)
_PREF_3RD = re.compile(r"^(?:likes|loves|prefers|enjoys|hates|dislikes|is into|is a fan of)\b", re.IGNORECASE)


def guess_category(text: str) -> str:
    if _INSTRUCTION.search(text) and not _ABOUT.search(text):
        return "instructions"
    if _PREF_3RD.search(text):
        return "preferences"
    if _PEOPLE.search(text):
        return "people"
    if _ABOUT.search(text) or _ABOUT_3RD.search(text):
        return "about you"
    if _PREF.search(text):
        return "preferences"
    if _PROJECT.search(text):
        return "projects"
    return "other"


def clean_category(value: Any) -> str:
    v = str(value or "").strip().lower()
    aliases = {"about": "about you", "identity": "about you", "profile": "about you",
               "preference": "preferences", "person": "people", "project": "projects",
               "work": "projects", "tools": "preferences", "tool": "preferences",
               "instruction": "instructions", "procedural": "instructions", "procedure": "instructions",
               "style": "instructions", "workflow": "instructions", "rules": "instructions",
               "task": "tasks", "todo": "tasks", "todos": "tasks", "deadline": "tasks", "deadlines": "tasks",
               "reminder": "tasks", "plan": "tasks", "plans": "tasks", "prospective": "tasks"}
    v = aliases.get(v, v)
    return v if v in CATEGORIES else "other"


def clean_text(text: str) -> str:
    t = re.sub(r"\s+", " ", str(text or "")).strip().strip("\"'“”‘’").strip()
    t = t.rstrip(" .")
    if t and t[0].islower():
        t = t[0].upper() + t[1:]
    return t[:MAX_TEXT]


# --------------------------------------------------------------------------- #
# "Remember …" / "Forget …" (English and Hinglish)
# --------------------------------------------------------------------------- #

_REMEMBER = [
    re.compile(r"^(?:hey\s+hivi[,!]?\s+|hivi[,!]?\s+)?(?:please\s+|pls\s+|can you\s+|could you\s+)?"
               r"(?:remember|note down|make a note|save to (?:your )?memory|add to (?:your )?memory|"
               r"keep in mind|don'?t forget)\s*(?:that|this|:|-|,)?\s+(?P<fact>.+)$", re.IGNORECASE | re.DOTALL),
    re.compile(r"^(?:hivi[,!]?\s+)?(?:yaad\s+rakh(?:o|na|ega|egi|iyo)?|yad\s+rakh(?:o|na)?)"
               r"\s*(?:ki|ke|:|-|,)?\s+(?P<fact>.+)$", re.IGNORECASE | re.DOTALL),
    re.compile(r"^(?P<fact>.+?)[,.]?\s+(?:ye(?:h)?\s+|isko\s+|ise\s+)?(?:yaad\s+rakh(?:o|na|ega|egi|iyo)?|"
               r"yad\s+rakh(?:o|na)?)[.!]*$", re.IGNORECASE | re.DOTALL),
]
_FORGET = [
    re.compile(r"^(?:hey\s+hivi[,!]?\s+|hivi[,!]?\s+)?(?:please\s+|pls\s+|can you\s+|could you\s+)?"
               r"(?:forget|remove from (?:your )?memory|delete (?:the )?memory (?:about|of|that)|"
               r"stop remembering|erase (?:the )?memory (?:about|of|that))\s*(?:that|about|:|-|,)?\s+"
               r"(?P<fact>.+)$", re.IGNORECASE | re.DOTALL),
    re.compile(r"^(?:hivi[,!]?\s+)?bhool\s+ja(?:o|na|iye)?\s*(?:ki|ke|:|-|,)?\s+(?P<fact>.+)$", re.IGNORECASE | re.DOTALL),
    re.compile(r"^(?P<fact>.+?)[,.]?\s+(?:wali baat\s+|waali baat\s+|ye(?:h)?\s+)?bhool\s+ja(?:o|na|iye)?[.!]*$",
               re.IGNORECASE | re.DOTALL),
]
# "remember when we…", "do you remember…", "forget it" are conversation, not commands.
_NOT_A_COMMAND = re.compile(
    r"^(?:when|how|what|where|why|who|the time|me\b|us\b|it\b|it\.|about it|that\.?$|this\.?$)",
    re.IGNORECASE,
)


def parse_command(text: str) -> tuple[str, str] | None:
    """("remember", fact) / ("forget", what) for an explicit memory command, else None."""
    t = (text or "").strip()
    if not t or len(t) > 600 or "\n\n" in t:
        return None
    first = t.splitlines()[0].strip()
    if first.endswith("?"):
        return None
    for kind, patterns in (("forget", _FORGET), ("remember", _REMEMBER)):
        for pat in patterns:
            m = pat.match(first)
            if not m:
                continue
            fact = clean_text(m.group("fact"))
            if len(fact) < 3 or _NOT_A_COMMAND.match(fact):
                return None
            return kind, fact
    return None


# --------------------------------------------------------------------------- #
# Entities and "slots" (what a fact is about, for contradiction checks)
# --------------------------------------------------------------------------- #

_ENTITY = re.compile(r"(?<![\w.])(?:[A-Z][\w+#.-]*[A-Za-z0-9+#]|[A-Z]{2,}\d*|\w+\d+\w*)(?:\s+[A-Z][\w+#.-]*)*")
_SUBJECT = re.compile(r"^(?:the\s+)?(?:user|i|i'm|i am|my|he|she|they)\s+(?:is\s+|am\s+|are\s+)?", re.IGNORECASE)


def entities(text: str) -> list[str]:
    """Names, products, places, course codes: capitalised or digit-bearing words."""
    out: list[str] = []
    words = (text or "").split()
    first = words[0] if words else ""
    for m in _ENTITY.finditer(text or ""):
        e = m.group(0).strip(" .,'-")
        if not e or (e == first and " " not in e and not any(ch.isdigit() for ch in e) and not e.isupper()):
            continue
        low = e.lower()
        if low in _STOP or len(low) < 2:
            continue
        if low not in out:
            out.append(low)
    return out[:12]


# Facts that can only have one current value: a newer one replaces the older.
_SLOTS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"^(?:(?:the\s+)?user(?:'s)?\s+)?(?:name is|is named|named(?=\s+(?-i:[A-Z])[\w'-]+(?:\s+(?-i:[A-Z])[\w'-]+)?\s*\.?$)|is called|goes by|call (?:me|them|him|her))\b",
                re.I), "name"),
    (re.compile(r"^(?:lives?|living|based|resides?|stays?)\s+(?:in|at|near)\b", re.I), "home"),
    (re.compile(r"^(?:moved|relocated)\s+to\b", re.I), "home"),
    (re.compile(r"^(?:works?|working)\s+(?:at|for)\b|^(?:employed|job)\s+at\b", re.I), "employer"),
    (re.compile(r"^(?:studies|studying|student)\s+(?:at|in)\b", re.I), "school"),
    (re.compile(r"^(?:is\s+)?(\d{1,3})\s+years old\b|^age is\b", re.I), "age"),
    (re.compile(r"^(?:birthday|born on)\b", re.I), "birthday"),
    (re.compile(r"^time ?zone is\b", re.I), "timezone"),
    (re.compile(r"^(?:primary|main|default)\s+(os|editor|ide|shell|language|browser|laptop|phone|gpu)\b", re.I),
     "tool:{0}"),
    (re.compile(r"^(?:uses|prefers)\s+[\w.+#-]+\s+(?:as|for)\s+(?:the\s+|their\s+|his\s+|her\s+)?"
                r"(os|editor|ide|shell|language|browser|terminal)\b", re.I), "tool:{0}"),
    (re.compile(r"^favou?rite\s+([a-z]+(?:\s+[a-z]+)?)\s+is\b", re.I), "favorite:{0}"),
]
# People are deliberately not slots: two roommates are both true.


def slot(text: str) -> str | None:
    """The one-value attribute a fact sets ("home", "employer", "tool:editor"), if any."""
    t = _SUBJECT.sub("", clean_text(text))
    for pat, key in _SLOTS:
        m = pat.search(t)
        if m:
            return key.format(*(g.lower() for g in m.groups() if g)) if "{0}" in key else key
    return None


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #

SCHEMA_VERSION = 3
KINDS = ("semantic", "procedural", "project", "prospective")
STATUSES = ("active", "disabled", "archived", "superseded")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'other',
    origin TEXT NOT NULL DEFAULT 'manual',
    source_chat TEXT,
    source_title TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    embedding BLOB,
    embed_model TEXT
);
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch TEXT NOT NULL,
    action TEXT NOT NULL,
    memory_id INTEGER NOT NULL,
    old_text TEXT,
    new_text TEXT,
    old_category TEXT,
    new_category TEXT,
    snapshot TEXT,
    at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS history_batch ON history(batch);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT,
    rating INTEGER NOT NULL,
    prompt TEXT,
    reply TEXT,
    better TEXT,
    model TEXT,
    at REAL NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(text, entities, tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS suppressed (
    hash TEXT PRIMARY KEY,
    tokens TEXT NOT NULL,
    at REAL NOT NULL
);
"""
_V2_COLUMNS = {
    "kind": "TEXT NOT NULL DEFAULT 'semantic'",
    "project": "TEXT",
    "confidence": "REAL NOT NULL DEFAULT 0.8",
    "importance": "REAL NOT NULL DEFAULT 0.5",
    "status": "TEXT NOT NULL DEFAULT 'active'",
    "evidence": "INTEGER NOT NULL DEFAULT 1",
    "hits": "INTEGER NOT NULL DEFAULT 0",
    "last_used": "REAL",
    "last_seen": "REAL",
    "expires_at": "REAL",
    "superseded_by": "INTEGER",
    "sources": "TEXT",          # JSON list of {"chat", "title", "at"}
    "entities": "TEXT",
    "slot": "TEXT",
}
_V3_COLUMNS = {
    "pinned": "INTEGER NOT NULL DEFAULT 0",   # always available, never decays
    "topic": "TEXT",                          # derived grouping (identity, career, technical…)
    "valid_until": "REAL",                    # when it stopped being current (superseded / archived)
    "due_at": "REAL",                         # prospective memory: when it is due
    "task_state": "TEXT",                     # prospective memory: open | done | dropped
}
TASK_STATES = ("open", "done", "dropped")
TOPICS = ("identity", "communication", "career", "education", "technical", "health", "people",
          "interests", "goals", "routines", "projects", "tasks", "other")
_TECH = re.compile(r"\b(?:code|coding|python|rust|go(?:lang)?|java(?:script)?|typescript|c\+\+|linux|windows|macos|"
                   r"gpu|cpu|vram|model|llm|framework|library|editor|ide|vs ?code|git|docker|api|database|sql|"
                   r"postgres|sqlite|backend|frontend|server|tabs|spaces|indent)\w*", re.I)
_CAREER = re.compile(r"\b(?:work|works|job|developer|engineer|company|employer|career|manager|founder|"
                     r"designer|analyst|freelanc|startup|team lead|backend|frontend)\w*", re.I)
_EDU = re.compile(r"\b(?:study|studies|student|school|universit|college|degree|course|exam|semester|"
                  r"class|major)\w*", re.I)
_HEALTH = re.compile(r"\b(?:allerg|diet|vegetarian|vegan|medic|illness|injur|sleep|fitness|gym|"
                     r"asthma|diabet)\w*", re.I)
_GOAL = re.compile(r"\b(?:goal|wants? to|plans? to|hoping|dream|aim|aspire|trying to)\b", re.I)
_ROUTINE = re.compile(r"\b(?:every (?:day|morning|evening|night|week)|daily|weekly|usually|routine|each "
                      r"(?:morning|evening))\b", re.I)


def topic_of(text: str, category: str) -> str:
    """A stable topic for grouping the profile. Derived, so it can be recomputed."""
    if category == "projects":
        return "projects"
    if category == "tasks":
        return "tasks"
    if category == "people":
        return "people"
    if category == "instructions":
        return "technical" if _TECH.search(text) else "communication"
    if _HEALTH.search(text):
        return "health"
    if _EDU.search(text):
        return "education"
    if category == "about you":
        return "career" if _CAREER.search(text) else "identity"
    if category == "preferences":
        return "technical" if _TECH.search(text) else "interests"
    if _GOAL.search(text):
        return "goals"
    if _ROUTINE.search(text):
        return "routines"
    if _TECH.search(text):
        return "technical"
    return "other"


# How a memory came to be known (Phase 5 "source_type"), derived from its origin.
SOURCE_TYPES = {"manual": "user_confirmed", "rule": "explicit_user_statement", "auto": "inferred_from_chat",
                "import": "imported", "consolidated": "merged_from_memories"}
_COLUMNS = ("id", "text", "category", "origin", "source_chat", "source_title",
            "created_at", "updated_at", "kind", "project", "confidence", "importance", "status",
            "evidence", "hits", "last_used", "last_seen", "expires_at", "superseded_by", "sources",
            "entities", "slot", "pinned", "topic", "valid_until", "due_at", "task_state")
# A new fact this close to an existing one is the same fact.
DUPLICATE_AT = 0.86
_ORIGIN_CONFIDENCE = {"manual": 0.95, "import": 0.85, "auto": 0.65, "rule": 0.6, "consolidated": 0.7}
_CATEGORY_IMPORTANCE = {"about you": 0.8, "instructions": 0.85, "preferences": 0.65, "people": 0.6,
                        "projects": 0.6, "tasks": 0.7, "other": 0.4}


def kind_of(category: str) -> str:
    return {"instructions": "procedural", "projects": "project", "tasks": "prospective"}.get(category, "semantic")


def _hash_token(tok: str) -> str:
    return hashlib.sha1(tok.encode()).hexdigest()[:8]


def _suppress_key(text: str) -> tuple[str, list[str]]:
    toks = sorted(set(tokens(text)))
    return hashlib.sha256(" ".join(toks).encode()).hexdigest(), [_hash_token(t) for t in toks]


class MemoryStore:
    """Thread-safe; every public write is one atomic transaction."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.version = 0          # bumps on every change to memories: caches key on it
        self._conn = self._open()

    def _open(self) -> sqlite3.Connection:
        root = (paths.data_root() / "backups" if self.path.resolve() == db_path().resolve()
                else self.path.parent / "backups")
        self.upgrade_snapshot = sq.snapshot_before_upgrade(self.path, SCHEMA_VERSION, root)
        conn = sq.connect(self.path, _SCHEMA)
        self._migrate(conn)
        return conn

    def _migrate(self, conn: sqlite3.Connection) -> None:
        v = sq.user_version(conn)
        if v >= SCHEMA_VERSION:
            return
        if v < 2:
            self._migrate_v2(conn)
        with sq.tx(conn):
            for col, decl in _V3_COLUMNS.items():
                sq.add_column(conn, "memories", col, decl)
            for r in conn.execute("SELECT id, text, category, status, updated_at FROM memories").fetchall():
                conn.execute(
                    "UPDATE memories SET topic = ?, valid_until = CASE WHEN ? IN ('superseded', 'archived') "
                    "THEN ? ELSE NULL END WHERE id = ?",
                    (topic_of(r["text"], r["category"]), r["status"], r["updated_at"], r["id"]))
            sq.set_user_version(conn, SCHEMA_VERSION)

    def _migrate_v2(self, conn: sqlite3.Connection) -> None:
        with sq.tx(conn):
            for col, decl in _V2_COLUMNS.items():
                sq.add_column(conn, "memories", col, decl)
            rows = conn.execute("SELECT id, text, category, origin, source_chat, source_title, created_at "
                                "FROM memories").fetchall()
            conn.execute("DELETE FROM memories_fts")
            for r in rows:
                cat = clean_category(r["category"])
                src = [{"chat": r["source_chat"], "title": r["source_title"], "at": r["created_at"]}] \
                    if r["source_chat"] or r["source_title"] else []
                conn.execute(
                    "UPDATE memories SET kind = ?, confidence = ?, importance = ?, sources = ?, entities = ?, "
                    "slot = ?, last_seen = created_at WHERE id = ?",
                    (kind_of(cat), _ORIGIN_CONFIDENCE.get(r["origin"], 0.7),
                     _CATEGORY_IMPORTANCE.get(cat, 0.5), json.dumps(src), " ".join(entities(r["text"])),
                     slot(r["text"]), r["id"]))
                conn.execute("INSERT INTO memories_fts(rowid, text, entities) VALUES(?, ?, ?)",
                             (r["id"], r["text"], " ".join(entities(r["text"]))))
            sq.set_user_version(conn, 2)

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    def reopen(self) -> None:
        """After a restore replaced the file on disk."""
        with self._lock:
            self.close()
            self._conn = self._open()
            self.version += 1

    def backup_to(self, target: Path) -> None:
        """Consistent copy even mid-write (SQLite online backup)."""
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            dest = sqlite3.connect(str(target))
            try:
                self._conn.backup(dest)
            finally:
                dest.close()

    def integrity(self) -> str:
        with self._lock:
            return sq._check(self._conn)

    # -- settings ---------------------------------------------------------- #

    def settings(self) -> dict[str, Any]:
        out = dict(DEFAULT_SETTINGS)
        with self._lock:
            for row in self._conn.execute("SELECT key, value FROM settings"):
                try:
                    out[row["key"]] = json.loads(row["value"])
                except ValueError:
                    continue
        return out

    def setting(self, key: str) -> Any:
        return self.settings().get(key, DEFAULT_SETTINGS.get(key))

    def update_settings(self, values: dict[str, Any]) -> dict[str, Any]:
        clean: dict[str, Any] = {}
        for key, value in values.items():
            if key not in DEFAULT_SETTINGS:
                continue
            default = DEFAULT_SETTINGS[key]
            if isinstance(default, bool):
                value = bool(value)
            elif isinstance(default, list):
                items = value if isinstance(value, list) else str(value or "").split(",")
                value = []
                for it in items:
                    it = re.sub(r"\s+", " ", str(it or "")).strip()[:60]
                    if len(it) >= 2 and it.lower() not in (v.lower() for v in value):
                        value.append(it)
                value = value[:40]
            elif isinstance(default, int):
                try:
                    value = max(1, min(365, int(value)))
                except (TypeError, ValueError):
                    continue
            else:
                value = str(value or "").strip()[:200]
            clean[key] = value
        with self._lock, sq.tx(self._conn):
            for key, value in clean.items():
                self._conn.execute(
                    "INSERT INTO settings(key, value) VALUES(?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, json.dumps(value)),
                )
        return self.settings()

    # -- reading ----------------------------------------------------------- #

    @staticmethod
    def _row(row: sqlite3.Row) -> dict[str, Any]:
        out = {k: row[k] for k in _COLUMNS}
        try:
            out["sources"] = json.loads(out["sources"]) if out["sources"] else []
        except ValueError:
            out["sources"] = []
        out["pinned"] = bool(out.get("pinned"))
        out["source_type"] = SOURCE_TYPES.get(out["origin"], "unknown")
        return out

    def get(self, memory_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {', '.join(_COLUMNS)} FROM memories WHERE id = ?", (memory_id,)
            ).fetchone()
        return self._row(row) if row else None

    def all(self, query: str = "", *, status: str | None = "visible", category: str | None = None,
            kind: str | None = None) -> list[dict[str, Any]]:
        """Memories, newest first. ``status``: "visible" (active and disabled, the
        default), "active", a single status, or None for every row."""
        where, args = [], []
        if status == "visible":
            where.append("status IN ('active', 'disabled')")
        elif status:
            where.append("status = ?")
            args.append(status)
        if category:
            where.append("category = ?")
            args.append(category)
        if kind:
            where.append("kind = ?")
            args.append(kind)
        sql = f"SELECT {', '.join(_COLUMNS)} FROM memories"
        if where:
            sql += " WHERE " + " AND ".join(where)
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY updated_at DESC, id DESC", args).fetchall()
        items = [self._row(r) for r in rows]
        q = (query or "").strip().lower()
        if q:
            ids = {i for i, _ in self.fts_search(q, limit=200)}
            items = [m for m in items
                     if m["id"] in ids or q in m["text"].lower() or q in m["category"]
                     or coverage(q, m["text"]) >= 0.5]
        return items

    def active(self) -> list[dict[str, Any]]:
        """What recall and the profile may use: active and not expired."""
        now = time.time()
        return [m for m in self.all(status="active") if not m["expires_at"] or m["expires_at"] > now]

    def count(self, status: str | None = "visible") -> int:
        return len(self.all(status=status)) if status else self._count_all()

    def _count_all(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute("SELECT status, COUNT(*) FROM memories GROUP BY status").fetchall()
        return {r[0]: r[1] for r in rows}

    def fts_search(self, query: str, limit: int = 30) -> list[tuple[int, float]]:
        """(memory id, bm25) for memories sharing words with ``query``; lower is better."""
        terms = [t for t in tokens(query) if len(t) > 1]
        if not terms:
            return []
        match = " OR ".join('"' + t.replace('"', "") + '"' for t in terms[:24])
        with self._lock:
            try:
                rows = self._conn.execute(
                    "SELECT rowid, bm25(memories_fts) FROM memories_fts WHERE memories_fts MATCH ? "
                    "ORDER BY bm25(memories_fts) LIMIT ?", (match, int(limit))).fetchall()
            except sqlite3.OperationalError:
                return []
        return [(int(r[0]), float(r[1])) for r in rows]

    def vectors(self, model: str | None = None) -> dict[int, list[float]]:
        sql = "SELECT id, embedding FROM memories WHERE embedding IS NOT NULL"
        args: tuple = ()
        if model:
            sql += " AND embed_model = ?"
            args = (model,)
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return {r["id"]: v for r in rows if (v := unpack_vector(r["embedding"]))}

    def without_vectors(self, model: str, limit: int = 64) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, text FROM memories WHERE status != 'superseded' AND "
                "(embedding IS NULL OR embed_model IS NOT ?) LIMIT ?", (model, int(limit))).fetchall()
        return [dict(r) for r in rows]

    def set_vector(self, memory_id: int, vec: list[float], model: str) -> None:
        with self._lock, sq.tx(self._conn):
            self._conn.execute(
                "UPDATE memories SET embedding = ?, embed_model = ? WHERE id = ?",
                (pack_vector(vec), model, memory_id),
            )
            self.version += 1

    def find_duplicate(self, text: str, *, exclude: int | None = None,
                       statuses: tuple[str, ...] = ("active", "disabled", "archived", "superseded")
                       ) -> dict[str, Any] | None:
        norm = normalize(text)
        best, best_sim = None, 0.0
        for m in self.all(status=None):
            if m["id"] == exclude or m["status"] not in statuses:
                continue
            if normalize(m["text"]) == norm:
                return m
            sim = lexical_similarity(text, m["text"])
            if sim > best_sim:
                best, best_sim = m, sim
        return best if best_sim >= DUPLICATE_AT else None

    def related(self, text: str, limit: int = 6) -> list[dict[str, Any]]:
        """Existing memories on the same subject (for the extraction pass)."""
        scored = [(lexical_similarity(text, m["text"]), m) for m in self.all(status="active")]
        s_key = slot(text)
        if s_key:
            scored += [(0.99, m) for m in self.all(status="active") if m["slot"] == s_key]
        seen, out = set(), []
        for s, m in sorted(scored, key=lambda s: s[0], reverse=True):
            if s > 0.12 and m["id"] not in seen:
                seen.add(m["id"])
                out.append(m)
        return out[:limit]

    def by_slot(self, key: str) -> list[dict[str, Any]]:
        return [m for m in self.all(status="active") if m["slot"] == key]

    def is_suppressed(self, text: str) -> bool:
        """Was a memory like this deleted by the user? Then it is never learned again."""
        h, toks = _suppress_key(text)
        if not toks:
            return False
        with self._lock:
            rows = self._conn.execute("SELECT hash, tokens FROM suppressed").fetchall()
        mine = set(toks)
        for r in rows:
            if r["hash"] == h:
                return True
            theirs = set(json.loads(r["tokens"]))
            if theirs and len(mine & theirs) / math.sqrt(len(mine) * len(theirs)) >= DUPLICATE_AT:
                return True
        return False

    # -- writing (every change lands in history for undo) ------------------- #

    @staticmethod
    def new_batch() -> str:
        return uuid.uuid4().hex[:12]

    def _log(self, batch: str, action: str, memory_id: int, *, old: dict | None = None,
             new_text: str | None = None, new_category: str | None = None) -> None:
        self._conn.execute(
            "INSERT INTO history(batch, action, memory_id, old_text, new_text, old_category, "
            "new_category, snapshot, at) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (batch, action, memory_id,
             None if old is None else old["text"], new_text,
             None if old is None else old["category"], new_category,
             None if old is None else json.dumps(old), time.time()),
        )

    def _index(self, memory_id: int, text: str | None) -> None:
        self._conn.execute("DELETE FROM memories_fts WHERE rowid = ?", (memory_id,))
        if text is not None:
            self._conn.execute("INSERT INTO memories_fts(rowid, text, entities) VALUES(?, ?, ?)",
                               (memory_id, text, " ".join(entities(text))))

    @staticmethod
    def _add_source(sources: list[dict], chat_id: str | None, chat_title: str | None) -> list[dict]:
        if not chat_id and not chat_title:
            return sources
        if any(s.get("chat") == chat_id and chat_id for s in sources):
            return sources
        return [*sources, {"chat": chat_id, "title": (chat_title or "")[:120] or None, "at": time.time()}][-12:]

    def add(self, text: str, *, category: str | None = None, origin: str = "manual",
            chat_id: str | None = None, chat_title: str | None = None,
            batch: str | None = None, project: str | None = None, confidence: float | None = None,
            expires_at: float | None = None, due_at: float | None = None,
            pinned: bool = False) -> tuple[str, dict[str, Any] | None]:
        """("added" | "duplicate" | "sensitive" | "empty" | "suppressed", memory).

        A duplicate is evidence: the existing memory gains confidence and a source
        (and comes back if it had been archived or superseded)."""
        if is_sensitive(text):
            return "sensitive", None
        text = clean_text(text)
        if len(text) < 3:
            return "empty", None
        if origin != "manual" and self.is_suppressed(text):
            return "suppressed", None
        batch = batch or self.new_batch()
        dup = self.find_duplicate(text)
        if dup is not None:
            self.reinforce(dup["id"], chat_id=chat_id, chat_title=chat_title, batch=batch,
                           revive=origin == "manual" or dup["status"] in ("archived",))
            return "duplicate", self.get(dup["id"])
        cat = clean_category(category) if category else guess_category(text)
        now = time.time()
        conf = confidence if confidence is not None else _ORIGIN_CONFIDENCE.get(origin, 0.7)
        sources = self._add_source([], chat_id, chat_title)
        ents = " ".join(entities(text))
        with self._lock, sq.tx(self._conn):
            cur = self._conn.execute(
                "INSERT INTO memories(text, category, origin, source_chat, source_title, created_at, "
                "updated_at, kind, project, confidence, importance, status, evidence, last_seen, expires_at, "
                "sources, entities, slot, pinned, topic, due_at, task_state) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', 1, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (text, cat, origin, chat_id, (chat_title or "")[:120] or None, now, now, kind_of(cat),
                 (project or "")[:80] or None, max(0.05, min(0.99, conf)), _CATEGORY_IMPORTANCE.get(cat, 0.5),
                 now, expires_at, json.dumps(sources), ents, slot(text), int(bool(pinned)),
                 topic_of(text, cat), due_at, "open" if cat == "tasks" else None),
            )
            mid = int(cur.lastrowid)
            self._index(mid, text)
            self._log(batch, "add", mid, new_text=text, new_category=cat)
            self.version += 1
        return "added", self.get(mid)

    def reinforce(self, memory_id: int, *, chat_id: str | None = None, chat_title: str | None = None,
                  batch: str | None = None, revive: bool = False) -> dict[str, Any] | None:
        """The same fact came up again: more evidence, more confidence."""
        old = self.get(memory_id)
        if old is None:
            return None
        sources = self._add_source(old["sources"], chat_id, chat_title)
        new_source = len(sources) > len(old["sources"])
        status = "active" if revive and old["status"] in ("archived", "superseded") else old["status"]
        if not new_source and status == old["status"]:
            return old
        with self._lock, sq.tx(self._conn):
            self._conn.execute(
                "UPDATE memories SET evidence = evidence + ?, confidence = MIN(0.99, confidence + ?), "
                "sources = ?, last_seen = ?, status = ?, superseded_by = CASE WHEN ? = 'active' THEN NULL "
                "ELSE superseded_by END WHERE id = ?",
                (1 if new_source else 0, 0.08 if new_source else 0.0, json.dumps(sources), time.time(),
                 status, status, memory_id))
            self._log(batch or self.new_batch(), "update", memory_id, old=old, new_text=old["text"],
                      new_category=old["category"])
            self.version += 1
        return self.get(memory_id)

    def update(self, memory_id: int, text: str | None = None, category: str | None = None,
               *, batch: str | None = None, chat_id: str | None = None, chat_title: str | None = None,
               project: str | None = None) -> tuple[str, dict[str, Any] | None]:
        old = self.get(memory_id)
        if old is None:
            return "missing", None
        if text is not None and is_sensitive(text):
            return "sensitive", old
        new_text = clean_text(text) if text is not None else old["text"]
        new_cat = clean_category(category) if category else old["category"]
        if len(new_text) < 3:
            return "empty", old
        if new_text == old["text"] and new_cat == old["category"] and not project:
            return "unchanged", old
        sources = self._add_source(old["sources"], chat_id, chat_title)
        with self._lock, sq.tx(self._conn):
            self._conn.execute(
                "UPDATE memories SET text = ?, category = ?, kind = ?, updated_at = ?, last_seen = ?, "
                "sources = ?, entities = ?, slot = ?, project = COALESCE(?, project), topic = ?, "
                "importance = MAX(importance, ?), "
                "embedding = CASE WHEN ? THEN NULL ELSE embedding END WHERE id = ?",
                (new_text, new_cat, kind_of(new_cat), time.time(), time.time(), json.dumps(sources),
                 " ".join(entities(new_text)), slot(new_text), project, topic_of(new_text, new_cat),
                 _CATEGORY_IMPORTANCE.get(new_cat, 0.5),
                 new_text != old["text"], memory_id),
            )
            self._index(memory_id, new_text)
            self._log(batch or self.new_batch(), "update", memory_id, old=old,
                      new_text=new_text, new_category=new_cat)
            self.version += 1
        return "updated", self.get(memory_id)

    def refresh_slots(self) -> int:
        """Re-derive each active memory's one-value slot with the current rules
        (rules improve; rows written under older rules would never be reconciled)."""
        n = 0
        with self._lock:
            rows = self._conn.execute("SELECT id, text, slot FROM memories WHERE status = 'active'").fetchall()
            changed = [(slot(r["text"]), r["id"]) for r in rows if slot(r["text"]) != r["slot"]]
            if changed:
                with sq.tx(self._conn):
                    self._conn.executemany("UPDATE memories SET slot = ? WHERE id = ?", changed)
                    self.version += 1
                n = len(changed)
        return n

    def set_status(self, memory_id: int, status: str, *, batch: str | None = None,
                   superseded_by: int | None = None) -> dict[str, Any] | None:
        """active | disabled (kept, never used) | archived | superseded."""
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        old = self.get(memory_id)
        if old is None:
            return None
        if old["status"] == status and old["superseded_by"] == superseded_by:
            return old
        with self._lock, sq.tx(self._conn):
            now = time.time()
            self._conn.execute(
                "UPDATE memories SET status = ?, superseded_by = ?, updated_at = ?, "
                "valid_until = CASE WHEN ? IN ('superseded', 'archived') THEN ? ELSE NULL END WHERE id = ?",
                (status, superseded_by, now, status, now, memory_id))
            self._log(batch or self.new_batch(), "status", memory_id, old=old, new_text=old["text"],
                      new_category=old["category"])
            self.version += 1
        return self.get(memory_id)

    def pin(self, memory_id: int, pinned: bool = True, *, batch: str | None = None) -> dict[str, Any] | None:
        """A pinned memory is always given to the model and never archived by decay."""
        old = self.get(memory_id)
        if old is None:
            return None
        with self._lock, sq.tx(self._conn):
            self._conn.execute("UPDATE memories SET pinned = ? WHERE id = ?", (int(bool(pinned)), memory_id))
            self._log(batch or self.new_batch(), "pin" if pinned else "unpin", memory_id, old=old,
                      new_text=old["text"], new_category=old["category"])
            self.version += 1
        return self.get(memory_id)

    def set_task(self, memory_id: int, state: str, *, due_at: float | None = None,
                 batch: str | None = None) -> dict[str, Any] | None:
        """Prospective memory: mark a task done / dropped / open again, or move its date."""
        if state not in TASK_STATES:
            raise ValueError(f"state must be one of {TASK_STATES}")
        old = self.get(memory_id)
        if old is None or old["kind"] != "prospective":
            return None
        with self._lock, sq.tx(self._conn):
            self._conn.execute("UPDATE memories SET task_state = ?, due_at = COALESCE(?, due_at), updated_at = ? "
                               "WHERE id = ?", (state, due_at, time.time(), memory_id))
            self._log(batch or self.new_batch(), "task", memory_id, old=old, new_text=old["text"],
                      new_category=old["category"])
            self.version += 1
        return self.get(memory_id)

    def tasks(self, state: str | None = "open") -> list[dict[str, Any]]:
        items = [m for m in self.all(status="active", kind="prospective")
                 if state is None or (m["task_state"] or "open") == state]
        items.sort(key=lambda m: (m["due_at"] is None, m["due_at"] or 0, -m["updated_at"]))
        return items

    def merge(self, keep_id: int, drop_id: int, *, batch: str | None = None) -> dict[str, Any] | None:
        """Fold a duplicate into ``keep_id``: evidence and sources move over, the
        duplicate is kept as "superseded" (nothing is destroyed)."""
        keep, drop = self.get(keep_id), self.get(drop_id)
        if keep is None or drop is None or keep_id == drop_id:
            return None
        batch = batch or self.new_batch()
        sources = keep["sources"]
        for s in drop["sources"]:
            sources = self._add_source(sources, s.get("chat"), s.get("title"))
        with self._lock, sq.tx(self._conn):
            self._log(batch, "update", keep_id, old=keep, new_text=keep["text"], new_category=keep["category"])
            self._conn.execute(
                "UPDATE memories SET evidence = evidence + ?, confidence = MIN(0.99, MAX(confidence, ?) + 0.05), "
                "sources = ?, hits = hits + ?, last_seen = MAX(COALESCE(last_seen, 0), ?), "
                "importance = MAX(importance, ?) WHERE id = ?",
                (drop["evidence"], drop["confidence"], json.dumps(sources), drop["hits"],
                 drop["last_seen"] or drop["created_at"], drop["importance"], keep_id))
            self._log(batch, "status", drop_id, old=drop, new_text=drop["text"], new_category=drop["category"])
            self._conn.execute("UPDATE memories SET status = 'superseded', superseded_by = ? WHERE id = ?",
                               (keep_id, drop_id))
            self.version += 1
        return self.get(keep_id)

    def touch(self, ids: Iterable[int]) -> None:
        """These memories were used in a reply (recency of use and popularity)."""
        ids = list(ids)
        if not ids:
            return
        with self._lock, sq.tx(self._conn):
            self._conn.executemany("UPDATE memories SET hits = hits + 1, last_used = ? WHERE id = ?",
                                   [(time.time(), i) for i in ids])

    def delete(self, memory_id: int, *, batch: str | None = None, purge: bool = False) -> dict[str, Any] | None:
        """Remove a memory and its search entry and vector (same row). ``purge``
        also erases its undo trail and remembers (as hashes only) not to learn it
        again from old chats."""
        old = self.get(memory_id)
        if old is None:
            return None
        with self._lock:
            with sq.tx(self._conn):
                self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
                self._index(memory_id, None)
                if purge:
                    self._conn.execute("DELETE FROM history WHERE memory_id = ?", (memory_id,))
                    h, toks = _suppress_key(old["text"])
                    self._conn.execute("INSERT OR REPLACE INTO suppressed(hash, tokens, at) VALUES(?, ?, ?)",
                                       (h, json.dumps(toks), time.time()))
                    # Duplicates folded into it go too.
                    for r in self._conn.execute("SELECT id FROM memories WHERE superseded_by = ?",
                                                (memory_id,)).fetchall():
                        self._conn.execute("DELETE FROM memories WHERE id = ?", (r[0],))
                        self._index(r[0], None)
                        self._conn.execute("DELETE FROM history WHERE memory_id = ?", (r[0],))
                else:
                    self._log(batch or self.new_batch(), "delete", memory_id, old=old)
                self.version += 1
            if purge:
                sq.scrub_wal(self._conn)
        return old

    def delete_all(self) -> int:
        """Gone for good: no undo trail is kept for a full wipe."""
        with self._lock:
            with sq.tx(self._conn):
                n = self._conn.execute("DELETE FROM memories").rowcount
                self._conn.execute("DELETE FROM memories_fts")
                self._conn.execute("DELETE FROM history")
                self.version += 1
            sq.scrub_wal(self._conn)
        return int(n or 0)

    def forget(self, query: str, *, batch: str | None = None,
               limit: int = 5) -> list[dict[str, Any]]:
        """Delete the memories a "forget …" names. Conservative: needs a clear match."""
        scored = []
        for m in self.all(status=None):
            if m["status"] == "superseded":
                continue
            cov = coverage(query, m["text"])
            sim = lexical_similarity(query, m["text"])
            score = max(cov, sim)
            if score >= 0.6:
                scored.append((score, m))
        scored.sort(key=lambda s: s[0], reverse=True)
        if not scored:
            return []
        top = scored[0][0]
        # Only the clear winners: a near-tie set, not everything that shares a word.
        chosen = [m for s, m in scored if s >= max(0.6, top - 0.15)][:limit]
        batch = batch or self.new_batch()
        out = []
        for m in chosen:
            d = self.delete(m["id"], batch=batch)
            if d:
                # "Forget" means don't learn it again either (the undo chip still works).
                h, toks = _suppress_key(m["text"])
                with self._lock, sq.tx(self._conn):
                    self._conn.execute("INSERT OR REPLACE INTO suppressed(hash, tokens, at) VALUES(?, ?, ?)",
                                       (h, json.dumps(toks), time.time()))
                out.append(d)
        return out

    def undo(self, batch: str) -> int:
        """Reverse one batch of changes (newest first). Returns how many were undone."""
        cols = ", ".join(_COLUMNS)
        marks = ", ".join("?" for _ in _COLUMNS)
        with self._lock, sq.tx(self._conn):
            rows = self._conn.execute(
                "SELECT * FROM history WHERE batch = ? ORDER BY id DESC", (batch,)
            ).fetchall()
            n = 0
            for r in rows:
                if r["action"] == "add":
                    n += self._conn.execute(
                        "DELETE FROM memories WHERE id = ?", (r["memory_id"],)
                    ).rowcount
                    self._index(r["memory_id"], None)
                elif r["action"] in ("update", "status", "delete") and r["snapshot"]:
                    old = json.loads(r["snapshot"])
                    old.setdefault("sources", [])
                    vals = [json.dumps(old.get(k) or []) if k == "sources" else old.get(k) for k in _COLUMNS]
                    defaults = {"kind": kind_of(old.get("category", "other")), "confidence": 0.8,
                                "importance": 0.5, "status": "active", "evidence": 1, "hits": 0}
                    vals = [defaults.get(k) if v is None and k in defaults else v for k, v in zip(_COLUMNS, vals)]
                    self._conn.execute(f"INSERT OR REPLACE INTO memories({cols}) VALUES({marks})", vals)
                    self._index(old["id"], old["text"])
                    if r["action"] == "delete":
                        h, _ = _suppress_key(old["text"])
                        self._conn.execute("DELETE FROM suppressed WHERE hash = ?", (h,))
                    n += 1
            self._conn.execute("DELETE FROM history WHERE batch = ?", (batch,))
            self.version += 1
        return n

    def prune_history(self, keep_days: float = 30) -> None:
        with self._lock, sq.tx(self._conn):
            self._conn.execute("DELETE FROM history WHERE at < ?",
                               (time.time() - keep_days * 86400,))

    def forget_chat(self, chat_id: str) -> list[dict[str, Any]]:
        """Delete what was learned only from this chat (when the chat is deleted)."""
        gone = []
        for m in self.all(status=None):
            chats = {s.get("chat") for s in m["sources"]} or {m["source_chat"]}
            if chats == {chat_id} and m["origin"] != "manual":
                if self.delete(m["id"], purge=True):
                    gone.append(m)
        return gone

    # -- export / import ---------------------------------------------------- #

    def export_json(self) -> dict[str, Any]:
        return {
            "format": "hivi-memory",
            "version": 2,
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "memories": [
                {"text": m["text"], "category": m["category"], "origin": m["origin"],
                 "created_at": m["created_at"], "updated_at": m["updated_at"],
                 "source_title": m["source_title"], "kind": m["kind"], "status": m["status"],
                 "confidence": round(m["confidence"], 2), "evidence": m["evidence"], "project": m["project"],
                 "sources": [{"title": s.get("title"), "at": s.get("at")} for s in m["sources"]]}
                for m in self.all(status=None) if m["status"] != "superseded"
            ],
        }

    def export_markdown(self) -> str:
        lines = ["# HIVI memory", "",
                 f"Exported {time.strftime('%Y-%m-%d %H:%M')}. One memory per line.", ""]
        items = self.all()
        for cat in CATEGORIES:
            group = [m for m in items if m["category"] == cat]
            if not group:
                continue
            lines += [f"## {cat.capitalize()}", ""]
            lines += [f"- {m['text']}" for m in group]
            lines.append("")
        return "\n".join(lines)

    def import_items(self, items: list[dict[str, Any]], *, batch: str | None = None) -> dict[str, int]:
        batch = batch or self.new_batch()
        counts = {"added": 0, "duplicate": 0, "sensitive": 0, "empty": 0}
        for item in items:
            status, _ = self.add(str(item.get("text", "")), category=item.get("category"),
                                 origin="import", chat_title=item.get("source_title"),
                                 batch=batch, project=item.get("project"))
            counts[status] = counts.get(status, 0) + 1
        return counts

    # -- feedback (SOUL-2) --------------------------------------------------- #

    def add_feedback(self, *, rating: int, prompt: str, reply: str, better: str = "",
                     chat_id: str | None = None, model: str | None = None) -> int:
        with self._lock, sq.tx(self._conn):
            cur = self._conn.execute(
                "INSERT INTO feedback(chat_id, rating, prompt, reply, better, model, at) "
                "VALUES(?, ?, ?, ?, ?, ?, ?)",
                (chat_id, 1 if rating > 0 else -1, prompt[:8000], reply[:16000],
                 (better or "")[:8000] or None, model, time.time()),
            )
            return int(cur.lastrowid)

    def feedback_stats(self) -> dict[str, int]:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*), SUM(rating > 0), SUM(rating < 0), SUM(better IS NOT NULL) "
                "FROM feedback"
            ).fetchone()
        return {"total": row[0] or 0, "up": row[1] or 0, "down": row[2] or 0,
                "rewrites": row[3] or 0}

    def feedback_rows(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM feedback ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def delete_feedback(self) -> int:
        with self._lock:
            with sq.tx(self._conn):
                n = self._conn.execute("DELETE FROM feedback").rowcount
            sq.scrub_wal(self._conn)
        return int(n or 0)

    def stats(self) -> dict[str, Any]:
        size = sum(p.stat().st_size for p in self.path.parent.glob(self.path.name + "*") if p.is_file())
        with self._lock:
            kinds = dict(self._conn.execute(
                "SELECT kind, COUNT(*) FROM memories WHERE status = 'active' GROUP BY kind").fetchall())
            vec = self._conn.execute(
                "SELECT embed_model, COUNT(*) FROM memories WHERE embedding IS NOT NULL GROUP BY embed_model"
            ).fetchall()
        return {"by_status": self.counts(), "by_kind": kinds, "vectors": {r[0]: r[1] for r in vec},
                "bytes": size}




def parse_import(raw: str) -> list[dict[str, Any]]:
    """JSON export from HIVI, a JSON list, or Markdown / plain bullet lines."""
    raw = (raw or "").strip()
    if not raw:
        return []
    if raw[0] in "[{":
        try:
            data = json.loads(raw)
        except ValueError:
            data = None
        if isinstance(data, dict):
            data = data.get("memories")
        if isinstance(data, list):
            out = []
            for item in data:
                if isinstance(item, str):
                    out.append({"text": item})
                elif isinstance(item, dict) and item.get("text"):
                    out.append(item)
            return out
    out, category = [], None
    for line in raw.splitlines():
        s = line.strip()
        if s.startswith("#"):
            heading = s.lstrip("#").strip().lower()
            category = heading if heading in CATEGORIES else None
            continue
        m = re.match(r"^(?:[-*•]|\d+[.)])\s+(.+)$", s)
        if m:
            out.append({"text": m.group(1), "category": category})
    return out




# --------------------------------------------------------------------------- #
# Prompt blocks
# --------------------------------------------------------------------------- #

PROFILE_CHARS = 1800      # ≈ 450 tokens, the "who you are" block in the system prompt
INSTRUCTION_CHARS = 700   # ≈ 175 tokens of standing instructions (procedural memory)
RECALL_CHARS = 900        # ≈ 225 tokens per message for recalled memories
RECALL_MAX = 6
# A learned instruction joins every chat once it is this sure (seen twice, or said
# as "from now on / always / never").
INSTRUCTION_MIN_CONFIDENCE = 0.7


def _usable(m: dict[str, Any]) -> bool:
    return m.get("status", "active") == "active" and not (m.get("expires_at") and m["expires_at"] < time.time())


def profile_memories(items: list[dict[str, Any]], budget: int = PROFILE_CHARS) -> list[dict[str, Any]]:
    """The most important memories that fit the budget: who they are, then preferences…
    Projects and passing facts reach a reply through recall instead."""
    # Project facts stay inside their project (recall brings them when that project
    # is in play); tasks are surfaced by recall when relevant. Pinned facts always come.
    pool = [m for m in items if _usable(m) and m.get("kind") != "procedural"
            and (m.get("pinned") or m.get("kind", "semantic") == "semantic")]
    ordered = sorted(pool, key=lambda m: (not m.get("pinned"), _CATEGORY_ORDER.get(m["category"], 9),
                                          -(m.get("confidence") or 0.8) * (m.get("importance") or 0.5),
                                          -m["updated_at"]))
    chosen, used = [], 0
    for m in ordered:
        cost = len(m["text"]) + 3
        if used + cost > budget:
            continue
        chosen.append(m)
        used += cost
    return chosen


def instruction_memories(items: list[dict[str, Any]], budget: int = INSTRUCTION_CHARS) -> list[dict[str, Any]]:
    """Standing instructions (procedural memory) sure enough to apply to every chat."""
    pool = [m for m in items if _usable(m) and m.get("kind") == "procedural"
            and ((m.get("confidence") or 0) >= INSTRUCTION_MIN_CONFIDENCE or m.get("origin") == "manual"
                 or m.get("pinned"))]
    pool.sort(key=lambda m: (-(m.get("confidence") or 0), -m["updated_at"]))
    out, used = [], 0
    for m in pool:
        cost = len(m["text"]) + 3
        if used + cost > budget:
            continue
        out.append(m)
        used += cost
    return out


def profile_block(items: list[dict[str, Any]], user_name: str = "",
                  instructions: list[dict[str, Any]] | None = None) -> str:
    lines = []
    if user_name:
        lines.append(f"The user's name is {user_name}. Use it now and then, not in every reply.")
    if instructions:
        lines.append("How the user has asked you to work (follow these unless they say otherwise now):")
        lines += [f"- {m['text']}" for m in instructions]
    if items:
        lines.append(
            "What you know about the user from earlier chats (saved on this PC). Use a fact "
            "only when it helps with the current message; never list these back or mention "
            "that you have memory unless the user asks:"
        )
        lines += [f"- {m['text']}" for m in items]
    return "\n".join(lines)


def recall_lexical(query: str, items: list[dict[str, Any]], *, limit: int = RECALL_MAX,
                   threshold: float = 0.2) -> list[tuple[float, dict[str, Any]]]:
    scored = []
    for m in items:
        s = max(lexical_similarity(query, m["text"]), coverage(m["text"], query) * 0.8)
        if s >= threshold:
            scored.append((s, m))
    scored.sort(key=lambda s: s[0], reverse=True)
    return scored[:limit]


def recall_vectors(qvec: list[float], items: list[dict[str, Any]], vectors: dict[int, list[float]],
                   *, limit: int = RECALL_MAX, threshold: float = 0.45) -> list[tuple[float, dict]]:
    scored = []
    for m in items:
        v = vectors.get(m["id"])
        if v is None:
            continue
        s = cosine(qvec, v)
        if s >= threshold:
            scored.append((s, m))
    scored.sort(key=lambda s: s[0], reverse=True)
    return scored[:limit]


def fit_budget(items: list[dict[str, Any]], budget: int = RECALL_CHARS) -> list[dict[str, Any]]:
    out, used = [], 0
    for m in items:
        cost = len(m["text"]) + 3
        if used + cost > budget:
            break
        out.append(m)
        used += cost
    return out


_STORE: MemoryStore | None = None
_STORE_LOCK = threading.Lock()


def store() -> MemoryStore:
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = MemoryStore()
        return _STORE


def set_store(new: MemoryStore | None) -> None:
    """Tests and restore swap the store."""
    global _STORE
    with _STORE_LOCK:
        _STORE = new
