"""Safe SQLite for HIVI's own files (chats, memory): atomic writes, corruption checks.

* ``connect`` opens a database in autocommit mode with WAL, full fsync and secure
  delete, checks it with ``PRAGMA quick_check`` and, if the file is damaged, moves
  it aside (never deletes it) and salvages every row that can still be read into a
  fresh file. What happened is kept in ``RECOVERIES`` for /api/health.
* ``tx`` is one ``BEGIN IMMEDIATE`` ... ``COMMIT`` transaction: either every
  statement of a change lands or none does, even if HIVI is killed mid-write.
"""
from __future__ import annotations

import contextlib
import shutil
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

# path -> what the last open found and did, for health reporting
RECOVERIES: dict[str, dict[str, Any]] = {}
_RLOCK = threading.Lock()


def _configure(conn: sqlite3.Connection) -> None:
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")      # a finished write survives power loss
    conn.execute("PRAGMA secure_delete=ON")      # deleted text is overwritten, not left in free pages
    conn.execute("PRAGMA foreign_keys=ON")


def _check(conn: sqlite3.Connection) -> str:
    try:
        rows = conn.execute("PRAGMA quick_check").fetchall()
    except sqlite3.DatabaseError as e:
        return str(e)
    msg = "; ".join(str(r[0]) for r in rows)
    return "ok" if msg == "ok" else msg or "unknown"


def _salvage_table(src: sqlite3.Connection, dst: sqlite3.Connection, table: str) -> tuple[int, int]:
    """Copy every readable row of ``table``. Returns (copied, unreadable)."""
    try:
        cols = [r[1] for r in src.execute(f'PRAGMA table_info("{table}")')]
        dst_cols = {r[1] for r in dst.execute(f'PRAGMA table_info("{table}")')}
    except sqlite3.DatabaseError:
        return 0, 0
    cols = [c for c in cols if c in dst_cols]
    if not cols:
        return 0, 0
    col_sql = ", ".join(f'"{c}"' for c in cols)
    marks = ", ".join("?" for _ in cols)
    insert = f'INSERT OR IGNORE INTO "{table}"({col_sql}) VALUES({marks})'
    copied = bad = 0
    try:
        rows = src.execute(f'SELECT {col_sql} FROM "{table}"').fetchall()
        for row in rows:
            dst.execute(insert, tuple(row))
            copied += 1
        return copied, 0
    except sqlite3.DatabaseError:
        pass
    # A damaged page stops a full scan: read row by row around it.
    try:
        hi = src.execute(f'SELECT MAX(rowid) FROM "{table}"').fetchone()[0] or 0
    except sqlite3.DatabaseError:
        hi = 100_000
    for rowid in range(1, int(hi) + 1):
        try:
            row = src.execute(f'SELECT {col_sql} FROM "{table}" WHERE rowid = ?', (rowid,)).fetchone()
        except sqlite3.DatabaseError:
            bad += 1
            continue
        if row is not None:
            dst.execute(insert, tuple(row))
            copied += 1
    return copied, bad


def _recover(path: Path, schema: str, problem: str) -> dict[str, Any]:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    aside = path.with_name(f"{path.name}.corrupt-{stamp}")
    aside.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(path) + suffix)
        if p.exists():
            shutil.move(str(p), str(aside / p.name))
    report: dict[str, Any] = {"at": time.time(), "problem": problem, "moved_to": str(aside),
                              "tables": {}}
    dst = sqlite3.connect(str(path), isolation_level=None)
    try:
        _configure(dst)
        dst.executescript(schema)
        try:
            src = sqlite3.connect(f"file:{(aside / path.name).as_posix()}?mode=ro", uri=True)
        except sqlite3.DatabaseError as e:
            report["error"] = str(e)
            return report
        try:
            tables = [r[0] for r in dst.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND sql NOT LIKE 'CREATE VIRTUAL%' "
                "AND name NOT LIKE '%_fts%' AND name NOT LIKE 'sqlite_%'")]
            dst.execute("BEGIN")
            for t in tables:
                copied, bad = _salvage_table(src, dst, t)
                report["tables"][t] = {"copied": copied, "unreadable": bad}
            dst.execute("COMMIT")
        finally:
            src.close()
    finally:
        dst.close()
    return report


def file_user_version(path: Path) -> int | None:
    """``PRAGMA user_version`` read from the file header, without opening SQLite
    (opening and closing a WAL database checkpoints and deletes its WAL)."""
    try:
        with open(path, "rb") as f:
            head = f.read(64)
    except OSError:
        return None
    if len(head) < 64 or not head.startswith(b"SQLite format 3\0"):
        return None
    return int.from_bytes(head[60:64], "big")


def snapshot_before_upgrade(path: Path, target_version: int, backup_root: Path) -> Path | None:
    """Copy a database and its WAL / SHM byte for byte before a schema upgrade.

    The WAL holds older versions of rows (a chat before it was overwritten): the
    copy keeps them for chat recovery after the upgrade has checkpointed the
    live WAL away. Nothing happens for a new file or one already upgraded."""
    path = Path(path)
    v = file_user_version(path)
    if v is None or v >= target_version:
        return None
    target = Path(backup_root) / f"pre-schema-v{target_version}-{time.strftime('%Y%m%d-%H%M%S')}"
    try:
        target.mkdir(parents=True, exist_ok=True)
        for suffix in ("", "-wal", "-shm"):
            src = Path(str(path) + suffix)
            if src.exists():
                shutil.copy2(src, target / src.name)
    except OSError:
        return None
    return target


def connect(path: Path, schema: str, *, check: bool = True) -> sqlite3.Connection:
    """Open (creating if needed), verify and configure one HIVI database."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] | None = None
    if check and path.exists() and path.stat().st_size > 0:
        problem = None
        try:
            probe = sqlite3.connect(str(path), isolation_level=None, timeout=10)
            try:
                problem = _check(probe)
            finally:
                probe.close()
        except sqlite3.DatabaseError as e:
            problem = str(e)
        if problem != "ok":
            report = _recover(path, schema, problem or "unreadable")
    conn = sqlite3.connect(str(path), check_same_thread=False, timeout=15, isolation_level=None)
    _configure(conn)
    conn.executescript(schema)
    with _RLOCK:
        RECOVERIES[str(path)] = report or {"at": time.time(), "problem": None}
    return conn


@contextlib.contextmanager
def tx(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """One atomic write. Nested use joins the outer transaction."""
    if conn.in_transaction:
        yield conn
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def user_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def set_user_version(conn: sqlite3.Connection, v: int) -> None:
    conn.execute(f"PRAGMA user_version = {int(v)}")


def add_column(conn: sqlite3.Connection, table: str, column: str, decl: str) -> None:
    cols = {r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')}
    if column not in cols:
        conn.execute(f'ALTER TABLE "{table}" ADD COLUMN {column} {decl}')


def scrub_wal(conn: sqlite3.Connection) -> None:
    """After a delete: copy the WAL into the main file and empty it, so the deleted
    text is not left behind in old WAL frames.

    Full-text indexes first get merged into one segment: an FTS5 delete only
    records a tombstone, and the deleted words stay in the old segments until
    a merge rewrites them (secure_delete then zeroes the freed pages)."""
    with contextlib.suppress(sqlite3.Error):
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND sql LIKE 'CREATE VIRTUAL TABLE%fts5%'")]
        for name in names:
            with contextlib.suppress(sqlite3.Error):
                conn.execute(f'INSERT INTO "{name}"("{name}") VALUES(\'optimize\')')
    with contextlib.suppress(sqlite3.Error):
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def recoveries() -> dict[str, dict[str, Any]]:
    with _RLOCK:
        return {k: v for k, v in RECOVERIES.items() if v.get("problem")}
