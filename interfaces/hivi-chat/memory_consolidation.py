"""Idle-time memory consolidation: what HIVI does with its memory while you're away.

Every few seconds the consolidator asks "is HIVI idle?" (no chat in flight, no
message for a while, no image being drawn). If so it does one small piece of
work and yields:

* rules backfill    read old chats with the rule-based learner (no model)
* duplicates        fold near-identical memories into one (sources and evidence move over)
* contradictions    for one-value facts (home, employer, editor…) keep the newest,
                    best-supported version; older ones become "superseded"
* decay             temporary facts expire; never-used, low-confidence learned
                    facts are archived after months (still visible, never deleted)
* embeddings        vectors for new memories and messages, a few at a time
* learning backlog  the chat model reads exchanges that were never learned from
                    (a cancelled pass, chats from before this existed)
* summaries         a short summary and title for finished chats

Model work runs only with a local model loaded (never sends anything to a cloud
model), on llama.cpp's background slot, one call per tick, and is cancelled as
soon as a real message arrives. Original conversations are never changed.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

import chat_history
import memory_engine
import pasted
import personal_memory as pm

IDLE_S = float(os.environ.get("HIVI_CONSOLIDATE_IDLE_S", "45"))
EVERY_S = float(os.environ.get("HIVI_CONSOLIDATE_EVERY_S", "15"))
BUSY_EVERY_S = 1.0     # between passes while a backlog is being worked through
MAX_ATTEMPTS = 3       # a chat the model fails on this often is set aside (dead letter)
CPU_BUSY = 85.0        # % - above this, model and embedding jobs wait
RAM_FREE_MIN = 1.5e9   # bytes - below this, model and embedding jobs wait
try:
    import psutil as _psutil
except ImportError:  # pragma: no cover - throttling is then off
    _psutil = None


def pressure() -> str | None:
    """Why the machine is too busy for background model work right now, if it is."""
    if _psutil is None:
        return None
    try:
        cpu = _psutil.cpu_percent(interval=None)
        free = _psutil.virtual_memory().available
    except Exception:  # noqa: BLE001
        return None
    if cpu > CPU_BUSY:
        return f"CPU {cpu:.0f}%"
    if free < RAM_FREE_MIN:
        return f"{free / 1e9:.1f} GB RAM free"
    return None
ARCHIVE_AFTER_DAYS = 120
TASK_KEEP_DAYS = 30          # finished tasks stay visible this long, then archive
_MIN_FREE_RAM_GB = 6.0

SUMMARY_SYSTEM = (
    "You write the history-list entry for one finished conversation. Return JSON only: "
    '{"title":"...","summary":"..."}. title: at most 6 words naming the topic (no quotes, no '
    "emoji, not a greeting). summary: 1-3 short sentences on what the user wanted, what was "
    "decided or produced, and anything left open. Write about 'the user'. No prose outside JSON."
)


def _ram_ok() -> bool:
    try:
        import psutil
        return psutil.virtual_memory().available / 2**30 >= _MIN_FREE_RAM_GB
    except Exception:
        return True


def _pairs(messages: list[dict[str, Any]], start: int) -> list[tuple[int, str, str]]:
    """(index after the pair, user text, reply text) for exchanges starting at ``start``."""
    out = []
    i = start
    while i < len(messages):
        m = messages[i]
        if m.get("role") != "user":
            i += 1
            continue
        reply = messages[i + 1] if i + 1 < len(messages) and messages[i + 1].get("role") == "assistant" else None
        if reply is None:
            break                       # a question still waiting for its answer
        out.append((i + 2, chat_history.text_of(m), chat_history.text_of(reply)))
        i += 2
    return out


class Consolidator:
    def __init__(self, *, mem_fn=pm.store, chat_fn=chat_history.store,
                 embedder: memory_engine.Embedder | None = None,
                 extractor: memory_engine.Extractor | None = None) -> None:
        self._mem_fn = mem_fn
        self._chat_fn = chat_fn
        self.embedder = embedder or memory_engine.EMBEDDER
        self.extractor = extractor or memory_engine.Extractor(store_fn=mem_fn)
        # Wired by the server:
        self.is_idle: Callable[[], bool] = lambda: True
        self.local_model: Callable[[], str | None] = lambda: None
        self.backend_base: Callable[[], str] = lambda: "http://127.0.0.1:7860"
        self.bg_enter: Callable[[], Awaitable[bool]] | None = None
        self.bg_leave: Callable[[], None] | None = None
        self._task: asyncio.Task | None = None
        self._inflight: asyncio.Task | None = None
        self._merged_at_version: tuple[int, int] | None = None
        self.running = False
        self.stats: dict[str, Any] = {
            "ticks": 0, "rule_chats": 0, "learned_chats": 0, "merged": 0, "superseded": 0,
            "archived": 0, "expired": 0, "embedded_memories": 0, "embedded_turns": 0,
            "summaries": 0, "model_calls": 0, "errors": 0, "last_tick": None, "last_action": None,
            "extract_ok": 0, "extract_failed": 0, "throttled": 0, "last_throttle": None,
            "log": [],
        }
        self.failures: dict[str, int] = {}          # chat id → failed learning attempts
        self.dead_letters: list[dict[str, Any]] = []  # chats set aside after MAX_ATTEMPTS

    # -- bookkeeping ---------------------------------------------------------- #

    def _did(self, what: str, n: int = 1, detail: str = "") -> None:
        self.stats[what] = self.stats.get(what, 0) + n
        entry = {"at": time.time(), "what": what, "n": n, "detail": detail[:160]}
        self.stats["last_action"] = entry
        self.stats["log"] = [*self.stats["log"], entry][-30:]

    def enabled(self) -> bool:
        st = self._mem_fn().settings()
        return bool(st.get("memory_enabled") and st.get("consolidate", True))

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self.run_forever())

    async def stop(self) -> None:
        self.cancel_inflight()
        if self._task and not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
        self._task = None

    def cancel_inflight(self) -> None:
        """A real message arrived: drop the background model call now."""
        if self._inflight and not self._inflight.done():
            self._inflight.cancel()

    async def run_forever(self, first_delay: float = 20.0) -> None:
        await asyncio.sleep(first_delay)
        while True:
            delay = EVERY_S
            try:
                if self.enabled() and self.is_idle():
                    done = await self.tick()
                    # Work is queued and the machine is idle: keep going (each step
                    # still yields to the next chat message) instead of one per tick.
                    if done.get("learned") or done.get("summarized") or done.get("embedded"):
                        delay = BUSY_EVERY_S
            except asyncio.CancelledError:
                raise
            except Exception as e:  # never let a bad row stop the loop
                self.stats["errors"] += 1
                self.stats["last_error"] = f"{type(e).__name__}: {e}"[:300]
            await asyncio.sleep(delay)

    # -- one pass ------------------------------------------------------------- #

    async def tick(self, *, model_jobs: bool = True, embed_jobs: bool = True) -> dict[str, Any]:
        """Do the cheap jobs, then at most one embedding batch and one model call."""
        self.running = True
        self.stats["ticks"] += 1
        self.stats["last_tick"] = time.time()
        done: dict[str, Any] = {}
        try:
            done["rules"] = await asyncio.to_thread(self.rules_backfill)
            done["expired"], done["archived"] = await asyncio.to_thread(self.decay)
            done["merged"] = await asyncio.to_thread(self.merge_duplicates)
            done["superseded"] = await asyncio.to_thread(self.resolve_slots)
            busy = pressure() if (embed_jobs or model_jobs) else None
            if busy:
                self.stats["throttled"] += 1
                self.stats["last_throttle"] = {"at": time.time(), "why": busy}
                embed_jobs = model_jobs = False
            if embed_jobs and self.is_idle():
                done["embedded"] = await self.embed_missing()
            if model_jobs and self.is_idle() and self.local_model():
                done["learned"] = await self._guarded(self.learn_backlog)
                if not done["learned"] and self.is_idle():
                    done["summarized"] = await self._guarded(self.summarize_one)
        finally:
            self.running = False
        return done

    async def _guarded(self, job: Callable[[], Awaitable[Any]]) -> Any:
        if self.bg_enter is not None and not await self.bg_enter():
            return None
        try:
            self._inflight = asyncio.get_running_loop().create_task(job())
            return await self._inflight
        except asyncio.CancelledError:
            if asyncio.current_task() and asyncio.current_task().cancelling():
                raise
            return None
        finally:
            self._inflight = None
            if self.bg_leave is not None:
                self.bg_leave()

    # -- jobs without the model ------------------------------------------------ #

    def rules_backfill(self, limit: int = 20) -> int:
        """Run the rule-based learner over messages it has not read yet."""
        chats, store = self._chat_fn(), self._mem_fn()
        if not store.setting("auto_memory"):
            return 0
        n = 0
        for row in chats.learning_backlog("heur_upto", quiet_s=0, limit=limit):
            chat = chats.get(row["id"])
            if chat is None:
                continue
            for m in chat["messages"][row["upto"]:]:
                if m.get("role") == "user":
                    memory_engine.learn_by_rules(store, chat_history.text_of(m), chat_id=chat["id"],
                                                 chat_title=chat["title"])
            chats.mark(chat["id"], heur_upto=chat["message_count"])
            n += 1
        if n:
            self._did("rule_chats", n)
        return n

    def decay(self) -> tuple[int, int]:
        store = self._mem_fn()
        now = time.time()
        expired = archived = 0
        batch = store.new_batch()
        for m in store.all(status="active"):
            if m["pinned"]:
                continue          # the user said: keep this
            if (m["kind"] == "prospective" and m["task_state"] in ("done", "dropped")
                    and (now - m["updated_at"]) / 86400 > TASK_KEEP_DAYS):
                store.set_status(m["id"], "archived", batch=batch)
                archived += 1
                continue
            if m["expires_at"] and m["expires_at"] < now:
                store.set_status(m["id"], "archived", batch=batch)
                expired += 1
                continue
            age_d = (now - (m["last_seen"] or m["updated_at"])) / 86400
            if (m["origin"] in ("auto", "rule") and (m["confidence"] or 0) < 0.5 and not m["hits"]
                    and age_d > ARCHIVE_AFTER_DAYS):
                store.set_status(m["id"], "archived", batch=batch)
                archived += 1
        if expired:
            self._did("expired", expired)
        if archived:
            self._did("archived", archived)
        return expired, archived

    @staticmethod
    def _keeper(a: dict[str, Any], b: dict[str, Any]) -> tuple[dict, dict]:
        def rank(m):
            return (m["origin"] == "manual", m["evidence"], m["confidence"], -m["created_at"])
        return (a, b) if rank(a) >= rank(b) else (b, a)

    def merge_duplicates(self) -> int:
        """Fold near-duplicates (same words, or same meaning by vector) into one."""
        store = self._mem_fn()
        key = (id(store), store.version)
        if self._merged_at_version == key:
            return 0
        items = store.all(status="active")
        toks = [set(pm.tokens(m["text"])) for m in items]
        model = (self.embedder.ready() or (None, None))[1]
        vecs = store.vectors(model) if model else {}
        gone: set[int] = set()
        merged = 0
        batch = store.new_batch()
        for i, a in enumerate(items):
            if a["id"] in gone:
                continue
            for j in range(i + 1, len(items)):
                b = items[j]
                if b["id"] in gone or not toks[i] or not toks[j]:
                    continue
                if a["category"] == "instructions" and b["category"] != "instructions":
                    continue
                same = toks[i] == toks[j]
                if not same:
                    inter = len(toks[i] & toks[j])
                    same = inter / math.sqrt(len(toks[i]) * len(toks[j])) >= pm.DUPLICATE_AT
                if not same and a["id"] in vecs and b["id"] in vecs:
                    same = pm.cosine(vecs[a["id"]], vecs[b["id"]]) >= 0.95 and len(toks[i] & toks[j]) >= 1
                if same:
                    keep, drop = self._keeper(a, b)
                    store.merge(keep["id"], drop["id"], batch=batch)
                    gone.add(drop["id"])
                    merged += 1
                    if drop is a:
                        break
        self._merged_at_version = (id(store), store.version)
        if merged:
            self._did("merged", merged)
        return merged

    def resolve_slots(self) -> int:
        """One current value per one-value fact; the others are kept as superseded."""
        store = self._mem_fn()
        store.refresh_slots()
        groups: dict[str, list[dict[str, Any]]] = {}
        for m in store.all(status="active"):
            if m["slot"]:
                groups.setdefault(m["slot"], []).append(m)
        n = 0
        batch = store.new_batch()
        for _key, group in groups.items():
            if len(group) < 2:
                continue

            def strength(m):
                seen = m["last_seen"] or m["updated_at"]
                return (seen, m["origin"] == "manual", m["evidence"], m["confidence"])
            group.sort(key=strength, reverse=True)
            winner = group[0]
            # The same value said twice ("My name is Kevin" / "User is named Kevin"):
            # keep the one the user typed or the best-supported, not just the newest.
            value = set(pm.entities(winner["text"]))
            same = [m for m in group if value and set(pm.entities(m["text"])) == value]
            if len(same) > 1:
                winner = max(same, key=lambda m: (m["origin"] == "manual", m["confidence"], m["evidence"]))
                group = [winner] + [m for m in group if m["id"] != winner["id"]]
            for loser in group[1:]:
                # A manual fact is only replaced by a newer one, never by an older guess.
                store.set_status(loser["id"], "superseded", batch=batch, superseded_by=winner["id"])
                n += 1
        if n:
            self._did("superseded", n)
        return n

    # -- embeddings ------------------------------------------------------------- #

    async def embed_missing(self, *, mem_limit: int = 64, turn_limit: int = 32) -> int:
        store, chats = self._mem_fn(), self._chat_fn()
        if not store.setting("embed_memories"):
            return 0
        got = self.embedder.ready()
        if not got:
            if not self.embedder.available() or not _ram_ok():
                return 0
            # Only start the service when there is something to embed.
            if not store.without_vectors("__probe__", 1) and not chats.turns_without_vectors("__probe__", 1):
                return 0
            got = await self.embedder.ensure()
            if not got:
                return 0
        model = got[1]
        done = 0
        todo = store.without_vectors(model, mem_limit)
        for k in range(0, len(todo), 16):
            if not self.is_idle():
                return done
            part = todo[k:k + 16]
            res = await self.embedder.vectors([m["text"] for m in part])
            if not res:
                break
            for m, v in zip(part, res[0], strict=False):
                await asyncio.to_thread(store.set_vector, m["id"], v, res[1])
            done += len(part)
            self._did("embedded_memories", len(part))
        turns = chats.turns_without_vectors(model, turn_limit)
        for k in range(0, len(turns), 8):
            if not self.is_idle():
                return done
            part = turns[k:k + 8]
            texts = []
            for t in part:
                _, reply = chats.turn_pair(t["chat_id"], t["idx"])
                texts.append(t["text"][:1500] + ("\n" + reply["text"][:600] if reply else ""))
            res = await self.embedder.vectors(texts)
            if not res:
                break
            await asyncio.to_thread(chats.set_turn_vectors,
                                    [(t["id"], t["hash"], pm.pack_vector(v)) for t, v in zip(part, res[0],
                                                                                            strict=False)],
                                    res[1])
            done += len(part)
            self._did("embedded_turns", len(part))
        return done

    # -- jobs with the model ------------------------------------------------------ #

    async def learn_backlog(self) -> int:
        """Learn from up to three exchanges of the oldest chat not fully read."""
        chats, store = self._chat_fn(), self._mem_fn()
        if not store.setting("auto_memory"):
            return 0
        model = self.local_model()
        if not model:
            return 0
        for row in chats.learning_backlog("learned_upto", quiet_s=IDLE_S, limit=5):
            chat = chats.get(row["id"])
            if chat is None:
                continue
            pairs = _pairs(chat["messages"], row["upto"])
            if not pairs:
                # Only an unanswered message is left: the rule learner covers it.
                chats.mark(chat["id"], learned_upto=chat["message_count"])
                continue
            useful = [(end, u, a) for end, u, a in pairs[:3]
                      if not chat_history.is_small_talk(pasted.question_of(u))]
            end = pairs[:3][-1][0]
            if not useful:
                chats.mark(chat["id"], learned_upto=end)   # nothing to learn there
                continue
            settings = store.settings()
            marked = {"ok": False}

            def mark(cid=chat["id"], end=end) -> None:
                chats.mark(cid, learned_upto=end)
                marked["ok"] = True

            self.stats["model_calls"] += 1
            event = await self.extractor.run(
                backend_base=self.backend_base(), model=model, user_text="", reply_text="",
                chat_id=chat["id"], chat_title=chat["title"], user_name=settings.get("user_name") or "",
                exchanges=[(u, a) for _, u, a in useful], on_done=mark)
            if marked["ok"]:
                self.failures.pop(chat["id"], None)
                self.stats["extract_ok"] += 1
                changed = (len(event.added) + len(event.updated)) if event else 0
                self._did("learned_chats", 1, f"{chat['title']}: {changed} change(s)")
                return 1
            # The model call failed (a cancel by a new message raises instead).
            self.stats["extract_failed"] += 1
            n = self.failures[chat["id"]] = self.failures.get(chat["id"], 0) + 1
            if n >= MAX_ATTEMPTS:
                # Set it aside so one bad chat never blocks the rest; the rule learner has read it.
                chats.mark(chat["id"], learned_upto=end)
                self.failures.pop(chat["id"], None)
                self.dead_letters = [*self.dead_letters, {"chat": chat["id"], "title": chat["title"],
                                                          "upto": end, "at": time.time()}][-50:]
                self._did("dead_letters", 1, chat["title"])
            return 0
        return 0

    async def summarize_one(self) -> int:
        chats = self._chat_fn()
        model = self.local_model()
        if not model:
            return 0
        pick = None
        for row in chats.list(limit=400):
            if time.time() - row["updated_at"] < max(IDLE_S, 300):
                continue
            full = chats.get(row["id"])
            if full is None:
                continue
            n = full["message_count"]
            weak = row["title_source"] == "auto" and chat_history.weak_title(row["title"])
            stale = n >= 6 and full["summary_upto"] <= n - 4
            if (weak and n >= 2) or stale or (row["title_source"] == "auto" and full["summary_upto"] == 0 and n >= 4):
                pick = full
                break
        if pick is None:
            return 0
        lines, used = [], 0
        for m in pick["messages"]:
            t = chat_history.text_of(m)
            if m.get("role") == "user":
                t = pasted.question_of(t)
            t = re.sub(r"\s+", " ", t).strip()[:600]
            line = f"{'USER' if m.get('role') == 'user' else 'ASSISTANT'}: {t}"
            if used + len(line) > 8000:
                break
            lines.append(line)
            used += len(line)
        messages = [{"role": "system", "content": SUMMARY_SYSTEM},
                    {"role": "user", "content": "Conversation:\n" + "\n".join(lines) + "\n\nJSON:"}]
        self.stats["model_calls"] += 1
        content = await self.extractor.call_model(backend_base=self.backend_base(), model=model,
                                                  messages=messages, max_tokens=220)
        if content is None:
            return 0
        obj = memory_engine._json_obj(content) or {}
        title = pm.clean_text(str(obj.get("title") or "")).strip(" .\"'")[:60]
        summary = re.sub(r"\s+", " ", str(obj.get("summary") or "")).strip()[:600]
        if pm.is_sensitive(summary):
            summary = ""
        if title and (chat_history.weak_title(title) or len(title) < 3):
            title = ""
        chats.set_generated(pick["id"], title=title or None,
                            summary=summary or (pick.get("summary") or ""), upto=pick["message_count"])
        self._did("summaries", 1, title or pick["title"])
        return 1

    # -- status ------------------------------------------------------------------- #

    def status(self) -> dict[str, Any]:
        chats, store = self._chat_fn(), self._mem_fn()
        model = (self.embedder.ready() or (None, None))[1]
        backlog = chats.learning_backlog("learned_upto", quiet_s=0, limit=100000)
        cs = chats.stats()
        vec_done, vec_total = chats.vector_coverage(model) if model else (0, cs["turns"])
        ms = store.stats()
        return {
            "enabled": self.enabled(), "running": self.running, "idle": self.is_idle(),
            "local_model": self.local_model(), "embedding_model": model,
            "learning_backlog": {"chats": len(backlog),
                                 "messages": sum(r["message_count"] - r["upto"] for r in backlog)},
            "chats": cs, "memories": ms,
            "vectors": {"memories": ms["vectors"].get(model, 0) if model else 0,
                        "turns": vec_done, "turns_total": vec_total},
            "stats": {k: v for k, v in self.stats.items() if k != "log"},
            "queue": {"learning_chats": len(backlog), "retrying": dict(self.failures),
                      "dead_letters": list(reversed(self.dead_letters))[:20]},
            "pressure": pressure(),
            "recall": memory_engine.RECALL.metrics(),
            "log": list(reversed(self.stats["log"]))[:15],
        }


CONSOLIDATOR = Consolidator()


def to_json(obj: Any) -> str:
    return json.dumps(obj, default=str)
