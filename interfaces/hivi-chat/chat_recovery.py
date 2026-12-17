"""Find conversations that were lost from chats.db and bring them back.

Before this fix, loading or stopping a model started a "new chat" in the page
but kept the old chat id, so the next save overwrote the previous conversation.
The overwritten text can survive in three places, all read without writing:

* backup snapshots (``data/backups/*/chats.db``), opened read-only;
* the WAL file: every commit still in it is replayed on a temporary copy;
* stray pages in the WAL and database file, scanned for message JSON.

A conversation is recovered only when no saved chat already contains it (as the
same messages or as the start of a longer chat) and its id was not deleted by
the user. It comes back under a new id, marked as recovered; nothing existing
is changed.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import sqlite3
import struct
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chat_history


@dataclass
class Candidate:
    messages: list[dict[str, Any]]
    source: str
    chat_id: str | None = None
    title: str | None = None
    model: str | None = None
    at: float = field(default_factory=time.time)

    @property
    def key(self) -> str:
        return json.dumps(self.messages, sort_keys=True)


def _valid(msgs: Any) -> bool:
    return (isinstance(msgs, list) and bool(msgs)
            and all(isinstance(m, dict) and m.get("role") in ("user", "assistant") for m in msgs))


def from_backups(backup_root: Path) -> list[Candidate]:
    out: list[Candidate] = []
    for d in sorted(glob.glob(str(Path(backup_root) / "*" / "chats.db"))):
        try:
            at = os.path.getmtime(d)
            manifest = Path(d).parent / "manifest.json"
            if manifest.exists():
                at = float(json.loads(manifest.read_text("utf-8")).get("at") or at)
            conn = sqlite3.connect(f"file:{Path(d).as_posix()}?mode=ro&immutable=1", uri=True)
            try:
                for r in conn.execute("SELECT id, title, model, messages, updated_at FROM chats"):
                    msgs = json.loads(r[3])
                    if _valid(msgs):
                        out.append(Candidate(msgs, f"backup {Path(d).parent.name}", r[0], r[1], r[2],
                                             float(r[4] or at)))
            finally:
                conn.close()
        except (sqlite3.Error, ValueError, OSError):
            pass          # the main file alone may have no tables yet: its WAL can
        # A byte copy taken with its WAL (before an upgrade or a repair) still
        # holds the older versions of rows the WAL recorded.
        if Path(d + "-wal").exists():
            for c in from_wal(Path(d)):
                c.source = f"{c.source} in backup {Path(d).parent.name}"
                out.append(c)
    return out


def _wal_commits(db: bytes, wal: bytes) -> list[bytes]:
    """Every database image the current WAL generation committed, oldest first."""
    if len(wal) < 32:
        return []
    magic, _ver, psz, _ck, s1, s2, _c1, _c2 = struct.unpack(">IIIIIIII", wal[:32])
    if magic not in (0x377F0682, 0x377F0683) or psz < 512:
        return []
    pages = {i: db[i * psz:(i + 1) * psz] for i in range(len(db) // psz)}
    images, off = [], 32
    while off + 24 + psz <= len(wal):
        pno, dbsize, f1, f2, _, _ = struct.unpack(">IIIIII", wal[off:off + 24])
        if (f1, f2) != (s1, s2):
            break
        pages[pno - 1] = wal[off + 24:off + 24 + psz]
        off += 24 + psz
        if dbsize:
            images.append(b"".join(pages.get(i, b"\0" * psz) for i in range(dbsize)))
    return images


_ARRAY = re.compile(rb'\[\{"role": "(?:user|assistant)"')


def _scan_json(blob: bytes) -> list[list[dict[str, Any]]]:
    dec = json.JSONDecoder()
    found = []
    for m in _ARRAY.finditer(blob):
        s = blob[m.start():m.start() + 4_000_000].decode("utf-8", "replace")
        try:
            obj, _ = dec.raw_decode(s)
        except ValueError:
            continue
        if _valid(obj):
            found.append(obj)
    return found


def from_wal(db_file: Path) -> list[Candidate]:
    """Read ``chats.db`` and its WAL as bytes (the live files are never opened by SQLite)."""
    db_file = Path(db_file)
    wal_file = Path(str(db_file) + "-wal")
    try:
        db = db_file.read_bytes()
        wal = wal_file.read_bytes() if wal_file.exists() else b""
    except OSError:
        return []
    at = wal_file.stat().st_mtime if wal_file.exists() else db_file.stat().st_mtime
    out: list[Candidate] = []
    with tempfile.TemporaryDirectory(prefix="hivi-recover-") as tmp:
        snap = Path(tmp) / "snap.db"
        for image in _wal_commits(db, wal):
            snap.write_bytes(image)
            try:
                conn = sqlite3.connect(f"file:{snap.as_posix()}?mode=ro&immutable=1", uri=True)
                try:
                    for r in conn.execute("SELECT id, title, model, messages, updated_at FROM chats"):
                        msgs = json.loads(r[3])
                        if _valid(msgs):
                            out.append(Candidate(msgs, "wal history", r[0], r[1], r[2], float(r[4] or at)))
                finally:
                    conn.close()
            except (sqlite3.Error, ValueError):
                continue
    for blob, name in ((wal, "wal pages"), (db, "free pages")):
        for msgs in _scan_json(blob):
            out.append(Candidate(msgs, name, at=at))
    return out


def _contains(longer: list, shorter: list) -> bool:
    return len(longer) >= len(shorter) and longer[:len(shorter)] == shorter


def plan(store: chat_history.ChatStore, candidates: list[Candidate]) -> list[Candidate]:
    """The conversations worth restoring: not in any saved chat, not a prefix of
    another candidate, not from a chat the user deleted."""
    current = [store.get(i)["messages"] for i in store.ids()]
    uniq: dict[str, Candidate] = {}
    for c in candidates:
        if store.is_deleted(c.chat_id, c.messages):
            continue
        prev = uniq.get(c.key)
        if prev is None or (bool(c.chat_id), -c.at) > (bool(prev.chat_id), -prev.at):
            uniq[c.key] = c
    pool = list(uniq.values())
    keep = []
    for c in pool:
        if any(_contains(cur, c.messages) for cur in current):
            continue
        if any(o is not c and len(o.messages) > len(c.messages) and _contains(o.messages, c.messages)
               for o in pool):
            continue
        keep.append(c)
    keep.sort(key=lambda c: c.at)
    return keep


def recover(store: chat_history.ChatStore | None = None, *, backup_root: Path | None = None,
            include_wal: bool = True, apply: bool = False) -> dict[str, Any]:
    """Find (and with ``apply``, restore) lost conversations. Returns a report."""
    from hivi_paths import paths

    store = store or chat_history.store()
    backup_root = Path(backup_root) if backup_root else paths.data_root() / "backups"
    cands = from_backups(backup_root)
    if include_wal:
        cands += from_wal(store.path)
    found = plan(store, cands)
    restored = []
    for c in found:
        digest = hashlib.sha1(c.key.encode()).hexdigest()[:10]
        new_id = f"rec-{digest}"
        item = {"id": new_id, "source": c.source, "from_chat": c.chat_id, "messages": len(c.messages),
                "title": chat_history.make_title(c.messages), "at": c.at}
        if apply:
            item["restored"] = store.import_chat(
                new_id, c.messages, title=None, model=c.model, created_at=c.at, updated_at=c.at,
                recovered=f"{c.source}" + (f" (was chat {c.chat_id})" if c.chat_id else ""))
        restored.append(item)
    return {"candidates": len(cands), "found": restored, "applied": apply}


def copy_for_inspection(db_file: Path, target_dir: Path) -> Path:
    """Copy a database and its WAL/SHM as bytes (for offline recovery runs)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db_file) + suffix)
        if p.exists():
            shutil.copy2(p, target_dir / p.name)
    return target_dir / Path(db_file).name
