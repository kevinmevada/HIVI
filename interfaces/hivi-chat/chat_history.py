"""MEM-4: chat history, saved on this PC and searchable (and HIVI's episodic memory).

One SQLite file, ``<data_root>/memory/chats.db``:

* ``chats``          one row per conversation: messages (JSON, exactly what the model
                     is sent), per-message times, title and where it came from, a
                     summary written while idle, and learning watermarks.
* ``turns``          every message as text, indexed for full-text search
                     (``turns_fts``): what episodic recall searches.
* ``turn_vectors``   embeddings of turns, made incrementally while idle.
* ``chat_versions``  the previous content whenever a save would drop or replace
                     messages, so nothing a chat once held is lost silently.
* ``deleted_chats``  ids the user deleted: recovery never brings them back.

A chat is saved twice per exchange: by the server when the message arrives and
when the reply ends, and by the page after the reply. Every save is one atomic
transaction; temporary chats are never saved.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import pasted
import sqlite_safety as sq
from hivi_paths import paths

SCHEMA_VERSION = 3
_SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    model TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    messages TEXT NOT NULL,
    message_count INTEGER NOT NULL DEFAULT 0,
    pinned INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS chats_updated ON chats(updated_at DESC);
CREATE VIRTUAL TABLE IF NOT EXISTS chats_fts USING fts5(id UNINDEXED, title, body);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    hash TEXT NOT NULL,
    at REAL NOT NULL,
    UNIQUE(chat_id, idx)
);
CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(text, tokenize='porter unicode61');
CREATE INDEX IF NOT EXISTS turns_at ON turns(at);
CREATE TABLE IF NOT EXISTS turn_vectors (
    turn_id INTEGER PRIMARY KEY,
    hash TEXT NOT NULL,
    model TEXT NOT NULL,
    vec BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL,
    saved_at REAL NOT NULL,
    reason TEXT NOT NULL,
    title TEXT,
    message_count INTEGER NOT NULL,
    messages TEXT NOT NULL,
    times TEXT
);
CREATE INDEX IF NOT EXISTS chat_versions_chat ON chat_versions(chat_id);
CREATE TABLE IF NOT EXISTS deleted_chats (
    id TEXT PRIMARY KEY,
    at REAL NOT NULL,
    fingerprint TEXT
);
CREATE INDEX IF NOT EXISTS deleted_chats_fp ON deleted_chats(fingerprint);
"""
# Columns added in v2 (ALTER TABLE keeps every existing row).
_V2_COLUMNS = {
    "times": "TEXT",                              # JSON list, one timestamp per message
    "title_source": "TEXT NOT NULL DEFAULT 'auto'",  # auto | model | user
    "summary": "TEXT",
    "summary_upto": "INTEGER NOT NULL DEFAULT 0",
    "learned_upto": "INTEGER NOT NULL DEFAULT 0",  # messages the model-based learner has read
    "heur_upto": "INTEGER NOT NULL DEFAULT 0",     # messages the rule-based learner has read
    "recovered": "TEXT",                           # where a recovered chat came from
    "opened_at": "REAL",
}
_V3_COLUMNS = {
    "project": "TEXT",          # the project this chat is about (recall stays inside it)
}

_MAX_MESSAGES_BYTES = 24 * 1024 * 1024  # images are data URLs; text is never dropped
_KEEP_VERSIONS = 5
_ID = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_IMAGE_DROPPED = "[image not kept: this chat grew too large to store it]"


def db_path() -> Path:
    return paths.data_root() / "memory" / "chats.db"


def _backup_root(db_file: Path) -> Path:
    """data/backups for HIVI's own files; next to the file for any other copy."""
    if Path(db_file).resolve() == db_path().resolve():
        return paths.data_root() / "backups"
    return Path(db_file).parent / "backups"


def text_of(message: dict[str, Any]) -> str:
    c = message.get("content")
    if isinstance(c, list):
        return " ".join(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") == "text")
    return str(c or "")


_text_of = text_of  # old name

_THINK = re.compile(r"<think>.*?(?:</think>|$)", re.S | re.I)
_HARMONY_FINAL = re.compile(r"<\|channel\|>final<\|message\|>(.*?)(?=<\|end\|>|<\|start\|>|<\|return\|>|$)", re.S | re.I)
_HARMONY_HIDDEN = re.compile(r"<\|channel\|>(?:analysis|commentary)\b[^<]*?<\|message\|>.*?"
                             r"(?=<\|end\|>|<\|start\|>|<\|channel\|>|$)", re.S | re.I)


def visible_reply(text: str) -> str:
    """What the user saw of a reply: no thinking blocks, no gpt-oss analysis
    channel (the page shows the final channel only; memory must match it)."""
    t = text or ""
    if "<|" in t:
        final = _HARMONY_FINAL.search(t)
        if final:
            t = final.group(1)
        else:
            t = _HARMONY_HIDDEN.sub("", t)
            t = re.sub(r"<\|[^|>]+\|>", "", t) if "<|channel|>" not in t else ""
    if "<think>" in t.lower():
        t = _THINK.sub("", t)
    return t.strip()


def _strip_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """For search: text only."""
    return [{"role": m.get("role"), "text": text_of(m)} for m in messages if isinstance(m, dict)]


def fingerprint(messages: list[dict[str, Any]]) -> str:
    """Identifies a conversation by its opening exchange (for deletion tombstones)."""
    head = [m for m in messages if isinstance(m, dict)][:2]
    return hashlib.sha1(json.dumps(head, sort_keys=True).encode()).hexdigest()


def _hash(role: str, text: str) -> str:
    return hashlib.sha1(f"{role}\x00{text}".encode("utf-8", "replace")).hexdigest()[:20]


# --------------------------------------------------------------------------- #
# Titles
# --------------------------------------------------------------------------- #

_GREETING = re.compile(
    r"^(?:(?:hey+|hi+|hello+|helo|hallo|yo+|sup|hola|namaste|namaskar|hiya|howdy|"
    r"good\s+(?:morning|afternoon|evening|night)|thanks?(?:\s+you)?|thank\s+you|thx|ty|"
    r"ok(?:ay)?|k|cool|nice|great|hmm+|test(?:ing)?|ping|what'?s\s+up|wassup|whats\s+up|"
    r"how\s+are\s+(?:you|u)|how\s+r\s+u|how\s+(?:are\s+)?you\s+doing|how'?s\s+it\s+going|"
    r"what\s+are\s+you\s+doing|wyd|kaise\s+ho|kya\s+haal(?:\s+hai)?|you\s+there)"
    r"(?:\s+(?:hivi|there|bro|buddy|man|dude|again|yaar|bhai|today))*[\s!.,?~:)\\/]*)+$",
    re.IGNORECASE,
)
_COMMAND = re.compile(r"^(?:hivi[,!]?\s+)?(?:please\s+)?(?:remember|forget|note down|yaad rakh|bhool ja)",
                      re.IGNORECASE)


def is_small_talk(text: str) -> bool:
    t = re.sub(r"\s+", " ", (text or "")).strip()
    return not t or bool(_GREETING.match(t))


def _question(m: dict[str, Any]) -> tuple[str, list]:
    docs, question = pasted.split(text_of(m))
    return re.sub(r"\s+", " ", question).strip(), docs


def make_title(messages: list[dict[str, Any]]) -> str:
    """The first message that says what the chat is about (not "hey", not a command)."""
    first = ""
    for m in messages:
        if not (isinstance(m, dict) and m.get("role") == "user"):
            continue
        q, docs = _question(m)
        t = q or (docs[0].name if docs else "")
        if not t:
            continue
        first = first or t
        if is_small_talk(t) or (_COMMAND.match(t) and len(messages) > 2):
            continue
        return (t[:57] + "…") if len(t) > 60 else t
    if first:
        return (first[:57] + "…") if len(first) > 60 else first
    return "New chat"


def weak_title(title: str) -> bool:
    return is_small_talk(title) or title == "New chat"


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #

class ChatStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else db_path()
        self._lock = threading.RLock()
        self.upgrade_snapshot = sq.snapshot_before_upgrade(self.path, SCHEMA_VERSION, _backup_root(self.path))
        self._conn = sq.connect(self.path, _SCHEMA)
        self.version = 0          # bumps on every write: caches key on it
        self._migrate()

    # -- schema ------------------------------------------------------------ #

    def _migrate(self) -> None:
        with self._lock:
            v = sq.user_version(self._conn)
            if v >= SCHEMA_VERSION:
                return
            if v < 2:
                self._migrate_v2()
            with sq.tx(self._conn):
                for col, decl in _V3_COLUMNS.items():
                    sq.add_column(self._conn, "chats", col, decl)
                sq.set_user_version(self._conn, SCHEMA_VERSION)

    def _migrate_v2(self) -> None:
        with self._lock:
            with sq.tx(self._conn):
                for col, decl in _V2_COLUMNS.items():
                    sq.add_column(self._conn, "chats", col, decl)
                sq.add_column(self._conn, "deleted_chats", "fingerprint", "TEXT")
                rows = self._conn.execute("SELECT id, title, messages, created_at, updated_at FROM chats").fetchall()
                for r in rows:
                    try:
                        msgs = json.loads(r["messages"])
                    except ValueError:
                        msgs = []
                    # Saved chats had no per-message times: spread them over the chat's life.
                    n = max(1, len(msgs))
                    span = max(0.0, (r["updated_at"] or 0) - (r["created_at"] or 0))
                    times = [r["created_at"] + span * i / max(1, n - 1) for i in range(len(msgs))]
                    # A title that is not what make_title gives was typed by the user.
                    source = ("auto" if r["title"] in (make_title(msgs), _old_title(msgs)) or weak_title(r["title"])
                              else "user")
                    title = make_title(msgs) if source == "auto" else r["title"]
                    self._conn.execute("UPDATE chats SET times = ?, title_source = ?, title = ? WHERE id = ?",
                                       (json.dumps(times), source, title, r["id"]))
                    self._conn.execute("UPDATE chats_fts SET title = ? WHERE id = ?", (title, r["id"]))
                    self._index_turns(r["id"], msgs, times)
                sq.set_user_version(self._conn, 2)

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    def backup_to(self, target: Path) -> None:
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

    # -- reading ----------------------------------------------------------- #

    @staticmethod
    def _summary(row: sqlite3.Row) -> dict[str, Any]:
        keys = row.keys()
        out = {
            "id": row["id"], "title": row["title"], "model": row["model"],
            "created_at": row["created_at"], "updated_at": row["updated_at"],
            "message_count": row["message_count"], "pinned": bool(row["pinned"]),
        }
        for k in ("title_source", "summary", "recovered", "learned_upto", "project"):
            if k in keys:
                out[k] = row[k]
        return out

    _LIST_COLS = ("id, title, model, created_at, updated_at, message_count, pinned, title_source, "
                  "summary, recovered, learned_upto, project")

    def list(self, limit: int = 200, offset: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {self._LIST_COLS} FROM chats "
                "ORDER BY pinned DESC, updated_at DESC LIMIT ? OFFSET ?", (int(limit), int(offset))
            ).fetchall()
        return [self._summary(r) for r in rows]

    def ids(self) -> list[str]:
        with self._lock:
            return [r[0] for r in self._conn.execute("SELECT id FROM chats")]

    @staticmethod
    def _match(query: str) -> str | None:
        terms = [t for t in re.findall(r"[\wऀ-ॿ]+", query or "") if t]
        return " ".join(f'"{t}"*' for t in terms) if terms else None

    def search(self, query: str, limit: int = 50) -> list[dict[str, Any]]:
        q = (query or "").strip()
        if not q:
            return self.list(limit)
        match = self._match(q)
        if not match:
            return []
        with self._lock:
            try:
                rows = self._conn.execute(
                    "SELECT c.id, c.title, c.model, c.created_at, c.updated_at, c.message_count, c.pinned, "
                    "c.title_source, c.summary, c.recovered, c.learned_upto, "
                    "snippet(chats_fts, 2, '', '', '…', 12) AS snip "
                    "FROM chats_fts JOIN chats c ON c.id = chats_fts.id "
                    "WHERE chats_fts MATCH ? ORDER BY bm25(chats_fts) LIMIT ?", (match, limit)
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
        return [{**self._summary(r), "snippet": r["snip"]} for r in rows]

    def get(self, chat_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if row is None:
            return None
        out = self._summary(row)
        out["messages"] = json.loads(row["messages"])
        try:
            times = json.loads(row["times"]) if row["times"] else []
        except ValueError:
            times = []
        out["times"] = times if len(times) == len(out["messages"]) else []
        out["summary_upto"] = row["summary_upto"]
        out["heur_upto"] = row["heur_upto"]
        return out

    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM chats").fetchone()[0])

    def versions(self, chat_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, saved_at, reason, title, message_count FROM chat_versions "
                "WHERE chat_id = ? ORDER BY id DESC", (chat_id,)).fetchall()
        return [dict(r) for r in rows]

    def version_messages(self, version_id: int) -> dict[str, Any] | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM chat_versions WHERE id = ?", (version_id,)).fetchone()
        if r is None:
            return None
        return {**dict(r), "messages": json.loads(r["messages"])}

    def is_deleted(self, chat_id: str | None = None, messages: list[dict[str, Any]] | None = None) -> bool:
        """Was this chat (by id, or by its opening exchange) deleted by the user?"""
        with self._lock:
            if chat_id and self._conn.execute("SELECT 1 FROM deleted_chats WHERE id = ?",
                                              (chat_id,)).fetchone():
                return True
            if messages:
                return self._conn.execute("SELECT 1 FROM deleted_chats WHERE fingerprint = ?",
                                          (fingerprint(messages),)).fetchone() is not None
        return False

    # -- writing ----------------------------------------------------------- #

    @staticmethod
    def _clean(messages: list[Any]) -> list[dict[str, Any]]:
        return [m for m in messages if isinstance(m, dict) and m.get("role") in ("user", "assistant")]

    @staticmethod
    def _fit(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
        """Under the size cap by dropping image data from the oldest messages first.
        Text is never dropped (older versions of this file cut whole exchanges)."""
        raw = json.dumps(messages)
        if len(raw) <= _MAX_MESSAGES_BYTES:
            return messages, raw
        out = [dict(m) for m in messages]
        for m in out:
            c = m.get("content")
            if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in c):
                m["content"] = [p for p in c if not (isinstance(p, dict) and p.get("type") == "image_url")]
                m["content"].append({"type": "text", "text": _IMAGE_DROPPED})
                raw = json.dumps(out)
                if len(raw) <= _MAX_MESSAGES_BYTES:
                    break
        return out, raw

    def _index_turns(self, chat_id: str, messages: list[dict[str, Any]], times: list[float]) -> None:
        """Bring ``turns`` (and their search index) in line with ``messages``. Only
        changed or new turns are rewritten, so their embeddings stay valid."""
        old = {r["idx"]: (r["id"], r["hash"]) for r in self._conn.execute(
            "SELECT id, idx, hash FROM turns WHERE chat_id = ?", (chat_id,))}
        for i, m in enumerate(messages):
            text = text_of(m)
            if m.get("role") == "user":
                docs, q = pasted.split(text)
                # Attachments are material, not the conversation: index their names only.
                text = q + ("".join(f"\n[attached: {d.name}]" for d in docs) if docs else "")
            elif m.get("role") == "assistant":
                text = visible_reply(text)
            text = text[:20000]
            h = _hash(m.get("role", ""), text)
            at = times[i] if i < len(times) else time.time()
            prev = old.pop(i, None)
            if prev and prev[1] == h:
                continue
            if prev:
                self._conn.execute("DELETE FROM turns_fts WHERE rowid = ?", (prev[0],))
                self._conn.execute("DELETE FROM turn_vectors WHERE turn_id = ?", (prev[0],))
                self._conn.execute("UPDATE turns SET role = ?, text = ?, hash = ?, at = ? WHERE id = ?",
                                   (m.get("role"), text, h, at, prev[0]))
                tid = prev[0]
            else:
                tid = self._conn.execute(
                    "INSERT INTO turns(chat_id, idx, role, text, hash, at) VALUES(?, ?, ?, ?, ?, ?)",
                    (chat_id, i, m.get("role"), text, h, at)).lastrowid
            self._conn.execute("INSERT INTO turns_fts(rowid, text) VALUES(?, ?)", (tid, text))
        for _idx, (tid, _h) in old.items():   # messages that no longer exist
            self._conn.execute("DELETE FROM turns_fts WHERE rowid = ?", (tid,))
            self._conn.execute("DELETE FROM turn_vectors WHERE turn_id = ?", (tid,))
            self._conn.execute("DELETE FROM turns WHERE id = ?", (tid,))

    def _keep_version(self, row: sqlite3.Row, reason: str) -> None:
        self._conn.execute(
            "INSERT INTO chat_versions(chat_id, saved_at, reason, title, message_count, messages, times) "
            "VALUES(?, ?, ?, ?, ?, ?, ?)",
            (row["id"], time.time(), reason, row["title"], row["message_count"], row["messages"], row["times"]))
        self._conn.execute(
            "DELETE FROM chat_versions WHERE chat_id = ? AND id NOT IN "
            "(SELECT id FROM chat_versions WHERE chat_id = ? ORDER BY id DESC LIMIT ?)",
            (row["id"], row["id"], _KEEP_VERSIONS))

    def save(self, chat_id: str, messages: list[dict[str, Any]], *, model: str | None = None,
             title: str | None = None, source: str = "client") -> dict[str, Any]:
        """Save the whole conversation atomically.

        ``source="client"``: the page's copy. A copy that is only an older prefix of
        what is stored (a late, stale save) is ignored instead of cutting the chat.
        Any save that drops or replaces stored messages keeps the old content in
        ``chat_versions`` first.
        """
        if not _ID.match(chat_id or ""):
            raise ValueError("bad chat id")
        messages = self._clean(messages)
        if not messages:
            raise ValueError("messages required")
        messages, raw = self._fit(messages)
        now = time.time()
        with self._lock, sq.tx(self._conn):
            old = self._conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
            old_msgs: list[dict[str, Any]] = json.loads(old["messages"]) if old else []
            common = 0
            for a, b in zip(old_msgs, messages, strict=False):
                if a != b:
                    break
                common += 1
            if old and common == len(messages) and len(messages) < len(old_msgs) and source == "client":
                return {"id": chat_id, "title": old["title"], "updated_at": old["updated_at"],
                        "message_count": old["message_count"], "status": "stale"}
            if old and raw == old["messages"]:
                self._conn.execute("UPDATE chats SET model = COALESCE(?, model) WHERE id = ?", (model, chat_id))
                return {"id": chat_id, "title": old["title"], "updated_at": old["updated_at"],
                        "message_count": old["message_count"], "status": "unchanged"}
            # Keep what is about to be dropped or replaced. Not when only the final
            # reply changes: the server's copy of a reply is provisional (capped while
            # streaming) and the page's full copy replaces it a moment later.
            only_last_reply = (common == len(old_msgs) - 1 and old_msgs[-1].get("role") == "assistant"
                               and len(messages) >= len(old_msgs))
            if old and common < len(old_msgs) and not only_last_reply:
                self._keep_version(old, "replaced" if common < len(messages) else "shortened")
            try:
                old_times = json.loads(old["times"]) if old and old["times"] else []
            except ValueError:
                old_times = []
            times = [old_times[i] if i < common and i < len(old_times) else now for i in range(len(messages))]
            created = old["created_at"] if old else now
            title_source = old["title_source"] if old else "auto"
            if title_source == "auto":
                final_title = make_title(messages)
                if weak_title(final_title) and title and not weak_title(title):
                    final_title = title.strip()[:120]
            else:
                final_title = old["title"]
            body = "\n".join(m["text"] for m in _strip_images(messages))
            learned = min(old["learned_upto"], common) if old else 0
            heur = min(old["heur_upto"], common) if old else 0
            summary_upto = min(old["summary_upto"], common) if old else 0
            self._conn.execute(
                "INSERT INTO chats(id, title, model, created_at, updated_at, messages, message_count, pinned, "
                "times, title_source, learned_upto, heur_upto, summary_upto) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET "
                "title = excluded.title, model = COALESCE(excluded.model, chats.model), "
                "updated_at = excluded.updated_at, messages = excluded.messages, "
                "message_count = excluded.message_count, times = excluded.times, "
                "learned_upto = excluded.learned_upto, heur_upto = excluded.heur_upto, "
                "summary_upto = excluded.summary_upto",
                (chat_id, final_title, model, created, now, raw, len(messages), json.dumps(times),
                 title_source, learned, heur, summary_upto),
            )
            self._conn.execute("DELETE FROM chats_fts WHERE id = ?", (chat_id,))
            self._conn.execute("INSERT INTO chats_fts(id, title, body) VALUES(?, ?, ?)",
                               (chat_id, final_title, body))
            self._index_turns(chat_id, messages, times)
            self._conn.execute("DELETE FROM deleted_chats WHERE id = ?", (chat_id,))
            self.version += 1
        return {"id": chat_id, "title": final_title, "updated_at": now, "message_count": len(messages),
                "status": "saved"}

    def append_reply(self, chat_id: str, before: list[dict[str, Any]], reply: dict[str, Any],
                     *, model: str | None = None) -> bool:
        """Add the finished reply when the stored chat is still exactly ``before``."""
        before = self._clean(before)
        with self._lock:
            row = self._conn.execute("SELECT messages FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if row is None or json.loads(row["messages"]) != before:
            return False
        self.save(chat_id, [*before, reply], model=model, source="server")
        return True

    def rename(self, chat_id: str, title: str) -> bool:
        title = (title or "").strip()[:120]
        if not title:
            return False
        with self._lock, sq.tx(self._conn):
            n = self._conn.execute("UPDATE chats SET title = ?, title_source = 'user' WHERE id = ?",
                                   (title, chat_id)).rowcount
            if n:
                self._conn.execute("UPDATE chats_fts SET title = ? WHERE id = ?", (title, chat_id))
                self.version += 1
        return bool(n)

    def set_generated(self, chat_id: str, *, title: str | None = None, summary: str | None = None,
                      upto: int | None = None) -> bool:
        """A title / summary written by the model while idle. A user's title wins."""
        with self._lock, sq.tx(self._conn):
            row = self._conn.execute("SELECT title_source FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if row is None:
                return False
            if title and row["title_source"] != "user":
                self._conn.execute("UPDATE chats SET title = ?, title_source = 'model' WHERE id = ?",
                                   (title.strip()[:120], chat_id))
                self._conn.execute("UPDATE chats_fts SET title = ? WHERE id = ?", (title.strip()[:120], chat_id))
            if summary is not None:
                self._conn.execute("UPDATE chats SET summary = ?, summary_upto = ? WHERE id = ?",
                                   (summary.strip()[:1200], int(upto or 0), chat_id))
            self.version += 1
        return True

    def mark(self, chat_id: str, **fields: int) -> None:
        """Learning watermarks: ``learned_upto`` / ``heur_upto``."""
        allowed = {k: int(v) for k, v in fields.items() if k in ("learned_upto", "heur_upto")}
        if not allowed:
            return
        sets = ", ".join(f"{k} = MAX({k}, ?)" for k in allowed)
        with self._lock, sq.tx(self._conn):
            self._conn.execute(f"UPDATE chats SET {sets} WHERE id = ?", (*allowed.values(), chat_id))

    def set_project(self, chat_id: str, project: str | None) -> bool:
        """Tie a chat to a project (or untie it with None)."""
        with self._lock, sq.tx(self._conn):
            n = self._conn.execute("UPDATE chats SET project = ? WHERE id = ?",
                                   ((project or "").strip()[:80] or None, chat_id)).rowcount
            self.version += 1
        return bool(n)

    def project_of(self, chat_id: str | None) -> str | None:
        if not chat_id:
            return None
        with self._lock:
            row = self._conn.execute("SELECT project FROM chats WHERE id = ?", (chat_id,)).fetchone()
        return row[0] if row else None

    def chats_between(self, start: float, end: float, limit: int = 8) -> list[dict[str, Any]]:
        """Chats with messages in [start, end), most active first (for "what did we talk about last week")."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT chat_id, COUNT(*) AS n, MIN(at) AS first, MAX(at) AS last FROM turns "
                "WHERE role = 'user' AND at >= ? AND at < ? GROUP BY chat_id ORDER BY n DESC, last DESC LIMIT ?",
                (start, end, int(limit))).fetchall()
        return [dict(r) for r in rows]

    def touch_opened(self, chat_id: str) -> None:
        with self._lock, sq.tx(self._conn):
            self._conn.execute("UPDATE chats SET opened_at = ? WHERE id = ?", (time.time(), chat_id))

    def pin(self, chat_id: str, pinned: bool) -> bool:
        with self._lock, sq.tx(self._conn):
            n = self._conn.execute("UPDATE chats SET pinned = ? WHERE id = ?",
                                   (1 if pinned else 0, chat_id)).rowcount
        return bool(n)

    def _purge(self, chat_id: str) -> int:
        row = self._conn.execute("SELECT messages FROM chats WHERE id = ?", (chat_id,)).fetchone()
        fp = None
        if row is not None:
            try:
                fp = fingerprint(json.loads(row["messages"]))
            except ValueError:
                fp = None
        n = self._conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,)).rowcount
        self._conn.execute("DELETE FROM chats_fts WHERE id = ?", (chat_id,))
        tids = [r[0] for r in self._conn.execute("SELECT id FROM turns WHERE chat_id = ?", (chat_id,))]
        for tid in tids:
            self._conn.execute("DELETE FROM turns_fts WHERE rowid = ?", (tid,))
            self._conn.execute("DELETE FROM turn_vectors WHERE turn_id = ?", (tid,))
        self._conn.execute("DELETE FROM turns WHERE chat_id = ?", (chat_id,))
        self._conn.execute("DELETE FROM chat_versions WHERE chat_id = ?", (chat_id,))
        self._conn.execute("INSERT OR REPLACE INTO deleted_chats(id, at, fingerprint) VALUES(?, ?, ?)",
                           (chat_id, time.time(), fp))
        return int(n or 0)

    def delete(self, chat_id: str) -> bool:
        """Gone everywhere: the chat, its search index, turns, vectors and versions."""
        with self._lock:
            with sq.tx(self._conn):
                n = self._purge(chat_id)
                self.version += 1
            sq.scrub_wal(self._conn)
        return bool(n)

    def delete_all(self) -> int:
        with self._lock:
            with sq.tx(self._conn):
                ids = [r[0] for r in self._conn.execute("SELECT id FROM chats")]
                n = sum(self._purge(i) for i in ids)
                self.version += 1
            sq.scrub_wal(self._conn)
        return n

    def import_chat(self, chat_id: str, messages: list[dict[str, Any]], *, title: str | None,
                    model: str | None, created_at: float, updated_at: float, recovered: str) -> bool:
        """Add a recovered conversation under a new id (never overwrites)."""
        messages = self._clean(messages)
        if not messages or not _ID.match(chat_id):
            return False
        messages, raw = self._fit(messages)
        n = len(messages)
        times = [created_at + (updated_at - created_at) * i / max(1, n - 1) for i in range(n)]
        t = make_title(messages)
        with self._lock, sq.tx(self._conn):
            if self._conn.execute("SELECT 1 FROM chats WHERE id = ?", (chat_id,)).fetchone():
                return False
            self._conn.execute(
                "INSERT INTO chats(id, title, model, created_at, updated_at, messages, message_count, pinned, "
                "times, title_source, recovered) VALUES(?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)",
                (chat_id, (title or t)[:120], model, created_at, updated_at, raw, n, json.dumps(times),
                 "auto" if not title or title == t else "user", recovered[:200]))
            self._conn.execute("INSERT INTO chats_fts(id, title, body) VALUES(?, ?, ?)",
                               (chat_id, (title or t)[:120], "\n".join(x["text"] for x in _strip_images(messages))))
            self._index_turns(chat_id, messages, times)
            self.version += 1
        return True

    def merge_from(self, other: Path) -> dict[str, int]:
        """Add what another chats.db has and this one lacks: chats missing here,
        and longer versions of chats this one has a prefix of. Chats deleted in
        either file stay deleted. Used after a restore so history never rolls back."""
        added = extended = removed = 0
        try:
            src = sqlite3.connect(f"file:{Path(other).as_posix()}?mode=ro", uri=True)
        except sqlite3.Error:
            return {"added": 0, "extended": 0, "removed": 0}
        src.row_factory = sqlite3.Row
        try:
            try:
                tombs = [dict(r) for r in src.execute("SELECT * FROM deleted_chats")]
            except sqlite3.Error:
                tombs = []
            for t in tombs:
                if self.get(t["id"]) is not None and self.delete(t["id"]):
                    removed += 1
                else:
                    with self._lock, sq.tx(self._conn):
                        self._conn.execute(
                            "INSERT OR IGNORE INTO deleted_chats(id, at, fingerprint) VALUES(?, ?, ?)",
                            (t["id"], t["at"], t.get("fingerprint")))
            for r in src.execute("SELECT * FROM chats"):
                try:
                    msgs = json.loads(r["messages"])
                except ValueError:
                    continue
                if self.is_deleted(r["id"]):
                    continue
                mine = self.get(r["id"])
                if mine is None:
                    keys = r.keys()
                    ok = self.import_chat(r["id"], msgs, title=r["title"], model=r["model"],
                                          created_at=r["created_at"], updated_at=r["updated_at"],
                                          recovered="kept through a restore")
                    if ok:
                        with self._lock, sq.tx(self._conn):
                            self._conn.execute("UPDATE chats SET recovered = NULL, pinned = ? WHERE id = ?",
                                               (r["pinned"], r["id"]))
                            if "times" in keys and r["times"]:
                                self._conn.execute("UPDATE chats SET times = ? WHERE id = ?", (r["times"], r["id"]))
                        added += 1
                elif len(msgs) > len(mine["messages"]) and msgs[:len(mine["messages"])] == mine["messages"]:
                    self.save(r["id"], msgs, model=r["model"], source="server")
                    extended += 1
        finally:
            src.close()
        return {"added": added, "extended": extended, "removed": removed}

    # -- episodic memory (used by memory_retrieval) ------------------------- #

    def search_turns(self, query: str, *, exclude_chat: str | None = None,
                     limit: int = 30) -> list[dict[str, Any]]:
        """Full-text hits over every saved message, best first (bm25: lower is better)."""
        terms = [t for t in re.findall(r"[\wऀ-ॿ]+", (query or "").lower()) if len(t) > 1]
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms[:24])
        with self._lock:
            try:
                rows = self._conn.execute(
                    "SELECT t.id, t.chat_id, t.idx, t.role, t.text, t.at, bm25(turns_fts) AS rank, "
                    "c.title, c.summary FROM turns_fts JOIN turns t ON t.id = turns_fts.rowid "
                    "JOIN chats c ON c.id = t.chat_id "
                    "WHERE turns_fts MATCH ? AND t.chat_id IS NOT ? ORDER BY rank LIMIT ?",
                    (match, exclude_chat, int(limit))).fetchall()
            except sqlite3.OperationalError:
                return []
        return [dict(r) for r in rows]

    def turn_pair(self, chat_id: str, idx: int) -> tuple[dict | None, dict | None]:
        """The exchange a turn belongs to: (user turn, assistant reply)."""
        with self._lock:
            rows = {r["idx"]: dict(r) for r in self._conn.execute(
                "SELECT id, idx, role, text, at FROM turns WHERE chat_id = ? AND idx BETWEEN ? AND ?",
                (chat_id, idx - 1, idx + 1))}
        me = rows.get(idx)
        if me is None:
            return None, None
        if me["role"] == "user":
            nxt = rows.get(idx + 1)
            return me, nxt if nxt and nxt["role"] == "assistant" else None
        prev = rows.get(idx - 1)
        return (prev if prev and prev["role"] == "user" else None), me

    def turns_without_vectors(self, model: str, limit: int = 32) -> list[dict[str, Any]]:
        """User turns (with their reply) that have no embedding for ``model`` yet."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT t.id, t.chat_id, t.idx, t.text, t.hash FROM turns t "
                "LEFT JOIN turn_vectors v ON v.turn_id = t.id AND v.model = ? AND v.hash = t.hash "
                "WHERE t.role = 'user' AND v.turn_id IS NULL ORDER BY t.at DESC LIMIT ?",
                (model, int(limit))).fetchall()
        return [dict(r) for r in rows]

    def set_turn_vectors(self, items: list[tuple[int, str, bytes]], model: str) -> None:
        with self._lock, sq.tx(self._conn):
            for tid, h, blob in items:
                self._conn.execute("INSERT OR REPLACE INTO turn_vectors(turn_id, hash, model, vec) "
                                   "VALUES(?, ?, ?, ?)", (tid, h, model, blob))
            self.version += 1

    def turn_vectors(self, model: str) -> list[tuple[int, str, int, bytes]]:
        with self._lock:
            return [(r[0], r[1], r[2], r[3]) for r in self._conn.execute(
                "SELECT v.turn_id, t.chat_id, t.idx, v.vec FROM turn_vectors v JOIN turns t ON t.id = v.turn_id "
                "WHERE v.model = ? AND v.hash = t.hash", (model,))]

    def vector_coverage(self, model: str) -> tuple[int, int]:
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) FROM turns WHERE role = 'user'").fetchone()[0]
            done = self._conn.execute(
                "SELECT COUNT(*) FROM turns t JOIN turn_vectors v ON v.turn_id = t.id AND v.hash = t.hash "
                "WHERE t.role = 'user' AND v.model = ?", (model,)).fetchone()[0]
        return int(done), int(total)

    def learning_backlog(self, field: str = "learned_upto", *, quiet_s: float = 60.0,
                         limit: int = 5) -> list[dict[str, Any]]:
        """Chats with messages the learner has not read yet, newest first (what the
        user just talked about matters most; old chats are caught up after). A chat
        written to in the last ``quiet_s`` seconds is left to the live learner."""
        if field not in ("learned_upto", "heur_upto", "summary_upto"):
            raise ValueError(field)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id, title, message_count, {field} AS upto, updated_at FROM chats "
                f"WHERE {field} < message_count AND updated_at < ? ORDER BY updated_at DESC LIMIT ?",
                (time.time() - quiet_s, int(limit))).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            r = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(message_count), 0), "
                "COALESCE(SUM(learned_upto >= message_count), 0), COALESCE(SUM(summary IS NOT NULL), 0), "
                "COALESCE(SUM(recovered IS NOT NULL), 0) FROM chats").fetchone()
            turns = self._conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
        size = sum(p.stat().st_size for p in self.path.parent.glob(self.path.name + "*") if p.is_file())
        return {"chats": r[0], "messages": r[1], "learned": r[2], "summarized": r[3], "recovered": r[4],
                "turns": turns, "bytes": size}


def _old_title(messages: list[dict[str, Any]]) -> str:
    """How titles were made before v2 (first user message), to tell auto from typed."""
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "user":
            docs, question = pasted.split(text_of(m))
            t = re.sub(r"\s+", " ", question).strip() or (docs[0].name if docs else "")
            if t:
                return (t[:57] + "…") if len(t) > 60 else t
    return "New chat"


_STORE: ChatStore | None = None
_STORE_LOCK = threading.Lock()


def store() -> ChatStore:
    """The chat store for the current data root (reopened if the root changed)."""
    global _STORE
    with _STORE_LOCK:
        if _STORE is None or (not _PINNED and _STORE.path != db_path()):
            _STORE = ChatStore()
        return _STORE


_PINNED = False


def set_store(new: ChatStore | None) -> None:
    """Tests and restore swap the store; a store set here is used whatever the root."""
    global _STORE, _PINNED
    with _STORE_LOCK:
        _STORE = new
        _PINNED = new is not None
