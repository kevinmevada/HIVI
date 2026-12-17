# HIVI memory system: repair and upgrade report

Date: 2026-12-17. Scope: chat history, long-term memory, learning, retrieval,
background consolidation, the Memory UI, tests and benchmarks.
Nothing is committed yet.

## 1. Root causes found

| # | Symptom | Root cause (verified) |
|---|---------|-----------------------|
| 1 | Previous conversations missing | Loading or stopping a model cleared the messages in the UI but kept the same `chatId`. The next save overwrote the earlier chat. Proven twice: chat `cmwmrnpx6arddr` in the 18 Nov backup was overwritten, and the WAL still held an 8-message earlier version of `cmxi8tyf5t6pwe`. |
| 2 | Chats incomplete after a crash or tab close | Only the page saved chats, after the reply, through a 400 ms debounce. There was no flush on `pagehide`, no server-side save and no session restore. A chat over 12 MB silently lost its oldest exchanges. |
| 3 | Titles useless | 20 of 22 chats were titled after their first message ("Hey", "hi"). |
| 4 | HIVI not learning | There was a single extraction task, and every new message cancelled it, with no backlog. About 90 exchanges produced 3 facts. |
| 5 | Semantic recall never worked | `Recall.embed_base` was never set, so no embedding was ever made (all 4 stored memories had NULL vectors). |
| 6 | No memory of earlier conversations | Recall searched stored facts only. Nothing searched past chats. |
| 7 | Contradictions accumulated | There was no notion of one-value facts (home, employer). "Lives in Boston" and "Lives in Denver" were both injected. |
| 8 | Deleting wasn't deleting | There was no secure delete. Deleted text stayed in free pages, WAL frames and FTS5 segments, and deleted facts could be re-learned. |
| 9 | Restore lost data | Restoring a backup replaced `chats.db` wholesale, dropping every chat newer than the backup. |
| 10 | History capped | The sidebar list stopped at 200 chats, with no paging. There was no corruption check on open. |
| 11 | Project memory | `src/hivi/memory` (Hindsight) is not connected to chat. Chat now has its own project memory (below); Hindsight is unchanged. |

## 2. Data safety and historical recovery

- **Backups (all byte copies, including WAL files):**
  - `data/backups/pre-memory-repair-20261217-104327/`: before any change.
  - `data/backups/pre-migration-20261217-112923/`: just before migration.
  - `data/backups/pre-schema-v2-20261217-113138/`: made automatically by the new code before it upgraded the schema.
- **Migration** (v1 → v2, in place, 0.11 s): 22 chats, 172 messages indexed, integrity `ok`. Titles were regenerated where they had been auto-made (a greeting title became the chat's topic). Titles you typed yourself were kept.
- **Recovered conversations** (imported as new chats marked *recovered*, existing chats untouched):
  - `rec-6fe48ed1d1`: 8 messages. This is the version of `cmxi8tyf5t6pwe` that was overwritten after a model switch.
  - `rec-9c3f38fdef`: 8 messages, rebuilt from WAL pages.
  - `rec-db9eb96cab`: 2 messages, rebuilt from WAL pages.
- **Result:** 25 chats and 190 messages. A second recovery run finds nothing new (idempotent).
- **Checked and not missing:** the overwritten 18 Nov version of `cmwmrnpx6arddr` was a 2-message greeting that still exists word for word in another chat.
- **Memories:** all 4 kept. The stored home-location fact now carries the `home` slot, so a move replaces it instead of contradicting it.

## 3. Architecture now

```
page ──► /v1/chat/completions ──► server: save on arrival ─┐
          ▲   per-turn note (<hivi_context>)               │   chats.db (WAL, FULL sync,
          │   = Retriever.retrieve(message)                │   secure_delete, quick_check)
          │     facts: words + FTS + names + project       ├─► chats, turns, turns_fts,
          │            + embeddings (if service is up)     │   turn_vectors, chat_versions,
          │     episodes: past chats' turns                │   deleted_chats (tombstones)
          │   system prompt: profile + instructions        │
          │   (frozen per chat, so the KV cache is reused) │   memory.db
          └── reply ──► save reply ──► rule learner ───────┼─► memories (+kind, project, slot,
                                                           │   confidence, sources, status),
     idle (45 s, background llama.cpp slot) ───────────────┘   memories_fts, suppressed, history
       Consolidator: rules backfill → decay/expire → merge duplicates →
       resolve one-value slots → embed new rows → learn backlog (newest
       chats first) → summarise chats. Yields at once to a new message.
```

- **Memory kinds:**
  - *Semantic:* facts about the user.
  - *Procedural:* category `instructions`, e.g. "Always end your answers with a one-line TL;DR". These go into the system prompt once confidence is at least 0.7.
  - *Project:* category `projects`, with a project name, e.g. "Is building Ledgerly … Supabase … RLS".
  - *Episodic:* passages from past chats, recalled with date and chat title.
  - *Working memory:* the chat itself.
- **Learning:**
  - **Rules** act at once on plain statements: "my name is", "I live in", "from now on…", "I prefer…".
  - **The model** extracts facts while HIVI is idle. A fact must be grounded in the user's own words, or it is dropped as a guess.
  - **Corrections** replace the value of a one-value slot (home, employer, name and so on). The old value is kept as *superseded*.
  - **Repeated** statements raise confidence. **Temporary** facts expire after 14 days.
  - **Protected:** facts you typed yourself are never reworded by the model; rewordings only add evidence. Persona prompts ("act as…") are not stored as facts about you.
- **Deleting:**
  - A purge removes the row, its history, folded duplicates, FTS entries and caches, then compacts the FTS index and scrubs the WAL. Test: the text is absent from the file bytes.
  - The fact goes on a suppression list (token hashes only), so it isn't learned again unless you say it yourself.
  - Deleting a chat can optionally forget what was learned from it.
- **UI:**
  - History has dates, paging, a "recovered" badge, and restores the open chat after a reload.
  - The Memory tab has filters by category and status, kind and status badges, sources linked to their chats, confidence, a disable switch, delete-everywhere, a health panel ("Tidy up now", "Find lost chats") and "Why?" on each reply, which shows what was recalled and why.
  - Nothing shown is placeholder data: every list comes from the database.

## 4. Before / after benchmark

`scripts/bench_memory.py` measures recall on the same scripted history:
- **Inputs:** 12 facts, 2 corrections, 4 past chats, 21 probes. Five probes are unrelated and must recall nothing.
- **"before":** the code at `HEAD` (lexical recall over facts).
- **"after":** the new code with no embedding service.
- **"after+vec":** the new code with Qwen3-Embedding-4B, vectors made by the consolidator.

| metric (2,016 memories) | before | after | after+vec |
|---|---|---|---|
| recall (probes answered from memory) | 0.56 | 0.81 | **0.94** |
| — facts / corrections / past chats | 0.70 / 1.00 / **0.00** | 0.70 / 1.00 / 1.00 | 0.90 / 1.00 / 1.00 |
| precision (injected items that were relevant) | 0.27 | 0.72 | 0.75 |
| unrelated messages that got memory injected | **0.60** | 0.00 | 0.00 |
| stale value injected after a correction | 2 | 0 | 0 |
| recall latency p50 / p95 | 13.2 / 17.2 ms | 1.9 / 4.4 ms | 4.2 / 6.8 ms |
| tokens added per message, avg / max | 15 / 77 | 27 / 83 | 29 / 83 |
| storage (memories + chats) | 0.5 MB | 0.9 MB | 23 MB |
| facts learned without a model | 0 | 2 | 2 |

With 16 memories the "after" columns are the same, except precision: 0.72 / 0.75 (before 0.60). The "before" false-injection rate there is 0.20.

Notes:
- **Tokens and storage:** the higher token count is the past-conversation passages, which the old code never sent. The budget is capped at about 475 tokens, and the KV cache is untouched because recall goes into the newest message, not the system prompt. Storage with vectors is the 2,560-dimension embeddings (about 11 KB per item).
- **The one remaining miss** ("suggest a latte recipe" → "drinks oat milk") needs an inference the embedder doesn't make.
- **Embedding cost:** a one-off 33 s for 2,016 memories on the GPU. In normal use only new items are embedded, while HIVI is idle.

## 5. Verification

- **Automated tests:**
  - **Full suite:** 368 passed, 14 skipped (the baseline was 341 passed, 14 skipped). That's 0 regressions and 27 new tests in `tests/chat/test_memory_system.py`.
  - **Persistence and recovery:**
    - restart with times, titles and order kept
    - stale or partial saves never cut a chat
    - image-heavy chats drop images, not text
    - server saves on arrival
    - recovery from backups and WAL
    - corrupt database moved aside and salvaged
    - upgrade keeps the old WAL
    - v1 migration
    - restore never rolls back newer chats
  - **Learning and recall:**
    - cross-chat recall
    - preferences and instructions from plain words
    - repeated instructions gain confidence
    - corrections replace, not accumulate
    - narrower statements never overwrite
    - same value keeps the typed fact
    - model guesses dropped
    - project continuity
    - model switch keeps memory and never mixes embedding models
  - **Deletion and privacy:** byte-level checks for memories and chats.
  - **Concurrency and scale:** concurrent chats, and 2,000 memories plus 1,500 turns under 300 ms.
  - **Consolidator:** catches up on backlog, summaries and duplicates; expiry; incremental embedding.
  - **API:** history and memory endpoints.
- **Live end-to-end:** `scripts/e2e_memory_live.py` ran against Qwen3.5-9B and then Nemotron-3.5-Bolt-E4B. It used an isolated copy of your migrated data (`HIVI_DATA_ROOT`, spare ports). All checks passed on the final code.
  - **Learn phase (5/5):**
    - project and decisions learned
    - TL;DR instruction learned
    - "I live in Denver now" replaced the earlier home
    - real titles
  - **Hard kill of the server:** no corruption on restart, and both chats intact.
  - **Recall phase (11/11):**
    - a new chat recalled Supabase from the earlier conversation
    - Denver, with no stale earlier home
    - followed the TL;DR instruction
    - switched to Nemotron mid-chat with no lost message, and Nemotron still knew the project (Postgres)
    - earlier chats untouched
    - a deleted fact left recall and was not re-learned
  - **Background catch-up:** 26 old chats in about 60 s of idle, 0 errors, existing facts unchanged.
  - **Speed:** first token 0.2–0.8 s with memory on.

## 6. Files

- **New:**
  - `interfaces/hivi-chat/sqlite_safety.py`
  - `interfaces/hivi-chat/chat_recovery.py`
  - `interfaces/hivi-chat/memory_retrieval.py`
  - `interfaces/hivi-chat/memory_consolidation.py`
  - `tests/chat/test_memory_system.py`
  - `scripts/bench_memory.py`
  - `scripts/e2e_memory_live.py`
  - this report
- **Changed:**
  - `chat_history.py`: schema v2 and the save/versions/turns/recovery API
  - `personal_memory.py`: schema v2, kinds, slots, suppression, purge
  - `memory_engine.py`: rules, grounded extraction, embedder, hybrid recall
  - `server.py`: server-side saves, consolidator, memory and history endpoints, traces
  - `backups.py`: restore merges instead of replacing
  - `index.html`: new-chat-per-model fix, save flushing, history paging, Memory tab
  - `tests/chat/conftest.py`
  - two test stubs
  - `README.md`

## 7. Remaining limitations

- **Model judgment.** A 9B model still makes the odd weak inference from old chats. Examples: "Is learning Python" from a debugging request, and a persona prompt saved before the prompt fix. These show in the Memory tab with source, confidence and a delete or disable switch, and low-confidence unused facts are archived after 120 days.
- **Paraphrase recall without embeddings.** If the embedding model is missing or there is less than 6 GB of free RAM, recall is lexical plus names. Fact recall is then 0.70 instead of 0.90.
- **Vector storage** is float32 (about 11 KB per item). It is fine for tens of thousands of items. float16 would halve it, but it's not done.
- **Hindsight project memory** (`src/hivi/memory`) is still separate from chat memory.
- **Unrecoverable chats.** Chats overwritten before the oldest backup whose WAL had already been checkpointed can't be recovered. Nothing else in the backups was found missing.
- **Orphaned embedding service.** If the server is killed, an orphaned embedding service stays until the next one starts and replaces it. The chat backend is already reaped on the next model load.
