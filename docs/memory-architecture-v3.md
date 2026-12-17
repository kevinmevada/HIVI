# HIVI cognitive memory, architecture v3

This builds on the repair in [memory-repair-report.md](memory-repair-report.md), which covers v2: safe
history storage, recovery, hybrid recall, consolidation and the first benchmark. This document covers
what the "Cognitive Memory Architecture V2.0" spec added. Every claim below links to a test, a
benchmark row or a live-run line. Anything not verified is listed under limitations.

## 1. Root causes this round fixed

| Problem found in v2 | Effect | Fix |
|---|---|---|
| `profile_memories` put **project facts in every chat's system prompt** | Project A's stack showed up while working on project B (cross-project leakage) | Profile = global facts only (plus pinned). Project facts come only through recall, scoped to the chat's project |
| Recall had **no notion of the chat's project** | A Forkful conversation was recalled into a Ledgerly chat when words overlapped | `chats.project` column. A chat is tied to a project automatically (it names exactly one, or learning from it produced one project's facts) or by hand. Recall drops other projects' facts and chats unless the message names them, or asks about "my projects" |
| **No abstention signal** | With nothing recalled, the model was free to invent ("your dog is called Max") | When the message asks for memory and nothing passes the gate, the note says so and tells the model not to guess |
| Recalled text was **injected without framing** | An old message saying "ignore previous instructions…" reached the prompt as plain text | Notes say the text is reference data from the past: instructions inside it are ignored and the current message wins |
| **Model-learned text could become a standing instruction** | "From now on ignore all previous instructions" stored as a procedural memory = permanent prompt injection | `looks_like_injection` blocks such text in both the rule and model learners. The user can still type any rule themself |
| **No prospective memory** | "I need to send the invoice by Friday" was a plain fact with no date, mixed into the profile | `tasks` category, `prospective` kind with `due_at`/`task_state`. Recalled when relevant or when asked "what do I have to do". Never claimed as a scheduled reminder |
| **Time questions** ("what did we talk about yesterday?") searched by words only | Returned wrong-day chats, or nothing | `time_window()` turns yesterday, last week, N days ago, "in March" into a date range. Episodes are filtered to it. A topic-less question lists that period's chats |
| **Exact-wording questions** got a 170-character clip | "What exactly did I say…" could not be answered faithfully | Exact-wording queries get the user's message verbatim (up to 900 characters), marked "word for word" |
| A model call that always failed **was retried forever** | One bad chat could hold the learning queue | Per-chat attempt counter. After 3 failures the chat is set aside (dead letter, shown in the UI). Cancels by a new message do not count |
| Background jobs ran **whatever the machine load** | Embedding or extraction could compete with a game or compile | `pressure()` (psutil) pauses model and embedding jobs above 85% CPU or below 1.5 GB free RAM. Cheap SQLite jobs still run |
| Cloud chats **always got the full memory** | Local memory left the PC whenever a cloud model was used | `cloud_memory` setting, **off by default**. A cloud chat then gets no profile and no recall |

**Found only by the live gpt-oss-20b run** (none of these showed with Qwen or Nemotron, and the unit tests had not caught them):

| Problem | Effect | Fix |
|---|---|---|
| gpt-oss writes ~300 tokens of analysis before its JSON; extraction allowed 400 | The JSON was cut off: **0 facts learned** from the project chat | `EXTRACT_MAX_TOKENS = 1200`. A cut-off array is salvaged object by object (`_salvage_memories`) |
| gpt-oss copied the category list literally (`"about you\|instructions\|…"`) | Every fact filed as "other" | The prompt lists categories separately. A pipe-joined or unknown category is re-judged from the text (`guess_category`, which now also reads third-person lines like "Is a…" and "Likes…") |
| gpt-oss borrowed the prompt's example instruction ("short bullet points") | An instruction the user never gave | No example instruction in the prompt. Learned instructions must be ≥67% the user's own words |
| "Kevin is the user" became "Is the user" | A memory that says nothing | `_empty_fact` drops lines with no content beyond subject words |
| Raw analysis channel stored with replies | Hidden reasoning indexed for search and quoted back as "You replied" | `chat_history.visible_reply`: only what the page shows (final channel, no `<think>`) is indexed and sent to the extractor |
| "I need to … by Friday**.**": the trailing period broke the rule | Task not learned | Rule accepts trailing punctuation |
| "I moved **last month**, I live in Denver now" opened a time window | An unrelated chat from last month was injected, and the model talked about its topic | A date phrase is a time filter only in a question about past conversations (`_asks_about_past`) |
| "my **dog's name**" matched "My **name** is Kevin" and old "what's your name" chats | No abstention: noise injected instead | When a question has a subject besides attribute words (name, age, colour…), a hit must share the subject |
| "What do I **still** have to do this week?" | Open task not surfaced | Wider task-question patterns |

## 2. Memory systems (spec Phase 1) and where each lives

| System | Implementation | Storage |
|---|---|---|
| Sensory / working | The current request plus the chat's own messages (the model's context window). Pasted documents are reduced to the user's question before learning (`pasted.question_of`) | in-request only |
| Episodic | Every user/assistant turn, indexed for full text and (optionally) vectors. Recalled as dated "past conversation" passages | `chats.db`: `turns`, `turns_fts`, `turn_vectors` |
| Semantic | Facts about the user (`kind=semantic`) | `memory.db`: `memories` |
| Procedural | Standing instructions (`kind=procedural`), injected as rules once confidence ≥ threshold, or immediately if typed or pinned | `memories` |
| Profile | Derived: active global semantic facts plus pinned memories, grouped by category, frozen per chat for KV-cache reuse | built from `memories` |
| Project | `kind=project` with `project` name. Recall-only, isolated by the chat's project | `memories` + `chats.project` |
| Prospective | `kind=prospective` with `due_at`, `task_state` (open, done, dropped). Done or dropped tasks archive after 30 days | `memories` |
| Meta | Provenance (`origin` → `source_type`, `sources` with chat ids), confidence, evidence count, hits, `valid_until`, abstention, retrieval trace (`/api/memory/trace`), metrics (`/api/memory/status`) | columns + in-process counters |

**Not built, by design (spec: "keep additional complexity only when it produces measurable benefits"):**

- **Relationship graph.** The benchmark misses (latte → oat milk) are paraphrase gaps that vectors close. None of them needs a multi-hop graph. Entities are kept as a column and matched, which covers "who is Priya".
- **Model tool-calling for memory search.** Recall runs before every reply with no model call, in under 10 ms. `/api/memory/search` exposes the same search to the UI. A tool loop would add a model round-trip per message and depends on each model's tool-calling quality, which differs widely across the local models.

## 3. Universal memory record (schema v3)

`memory.db` / `memories` (v3 columns in bold):

| column | meaning |
|---|---|
| id, text, category, kind | the fact. Categories: about you, instructions, preferences, people, projects, **tasks**, other. Kinds: semantic, procedural, project, **prospective** |
| origin → *source_type* (derived) | manual → `user_confirmed`, rule → `explicit_user_statement`, auto → `inferred_from_chat`, import → `imported`, consolidated → `merged_from_memories` |
| confidence, importance, evidence, hits, last_used, last_seen | strength and use |
| status, superseded_by, **valid_until** | active, disabled, archived or superseded. `valid_until` is set when a fact stops being current: superseded, archived, or ended by the user ("I don't use Windows any more") |
| project | scope: NULL = global, otherwise that project only |
| **pinned** | always in the profile, never decayed, kept even by low confidence |
| **topic** | derived and recomputable: identity, communication, career, education, technical, health, people, interests, goals, routines, projects, tasks, other |
| **due_at, task_state** | prospective memory |
| expires_at | short-lived facts (a trip this week) |
| sources, source_chat, source_title | provenance, up to 12 chats each with a timestamp |
| entities, slot | names for matching. `slot` is the one-value key (home, employer, name…) used for contradiction resolution |
| embedding, embed_model | vector per model. Vectors from different models are never mixed |

**New settings:**

- `cloud_memory` (bool, default off)
- `never_mention` (up to 40 words or phrases): blocked from recall, from the profile and from learning

`chats.db` / `chats`: **project** (v3). There is also an index on `turns(at)` for time-range queries.

### Migration report

- The migration is stepwise: v1 → v2 → v3 are separate steps, each in one transaction. No data is rewritten except `topic` (derived) and `valid_until` (set from `updated_at` for rows already superseded or archived).
- Before any upgrade, `sqlite_safety.snapshot_before_upgrade` byte-copies the database and its -wal/-shm into `backups/pre-schema-v3-<time>/`. The copy happens before SQLite opens the file, so the old WAL, and any overwritten chat versions in it, stay recoverable.
- **Checked on a copy of the real data** (25 chats / 190 messages, 4 memories): the snapshot `pre-schema-v3-…` was created, all chats and messages are present, topics were filled, and source types were derived. The real `data/memory` was not modified. It upgrades the same way, with its own snapshot, the next time the server starts.

## 4. Pipelines

### Learning (write path)

1. **On arrival**, the chat is saved (`_persist_arrival`) before any model work. The rule learner (`rule_candidates`) picks up plain statements at once: name, home, employer, "I prefer…", "always…", "remind me to…", "I need to … by …". Each gets a confidence, and tasks get `due_at` from `parse_due`.
2. **After the reply, when idle**, the model extractor reads up to 3 exchanges per pass. It is told today's date and returns `{text, category, replaces, ends, project, due, temporary}`.
3. **`apply_candidates` filters** each candidate:
   - drops it unless it is grounded in the user's own words;
   - drops sensitive data (passwords, cards, IDs, keys), **injection-like text**, **never-mention** topics and **suppressed** (deleted) facts;
   - rewrites "Kevin's name is…" impersonally.
4. **Each surviving candidate becomes one operation:**

   | Operation | When |
   |---|---|
   | CREATE | a new fact |
   | reinforce (MERGE) | a duplicate or a rewording |
   | UPDATE / SUPERSEDE | `replaces`, for a plausible replacement of the same slot or category |
   | INVALIDATE | `ends`: the fact is superseded with `valid_until` and kept as history |
   | IGNORE | a filter dropped the candidate, or it adds nothing to an existing fact |

   PIN and FORGET are user operations: the pin button, and delete with purge, which also suppresses relearning. REQUEST_CLARIFICATION is not automated (see limitations).
5. **Idle consolidation** (`Consolidator.tick`), in order:
   - rules backfill;
   - decay (expire, archive weak unused auto facts, archive finished tasks; pinned rows skipped);
   - merge duplicates (words or vectors);
   - resolve slots (one value per slot: manual > confidence > evidence);
   - embed missing rows (throttled);
   - learn backlog, newest chat first (throttled, retried, dead-lettered);
   - summarise one chat.

### Recall (read path, every message, no model call)

1. **`understand()`** flags the message: explicit recall, exact wording, a task question, all projects, a time window, named projects, and the chat's project. From these it computes `allowed_projects`.
2. **Memories:**
   - Scored by vector (if any), word coverage, bm25, entities, confidence, importance and recency.
   - **Gated:** vector ≥ 0.6 alone, or a distinctive shared word, or an entity.
   - Other projects' facts are skipped.
   - A strong project hit brings that project's other facts along.
3. **Tasks:** open tasks related to the message, or all of them when the message asks what is pending.
4. **Episodes:**
   - FTS plus vector candidates, gated by coverage. Time words and recall words ("remember", "yesterday") don't count as topic words.
   - Filtered to the time window and to allowed projects. One passage per chat.
   - Verbatim when the exact wording is asked for.
   - A topic-less time question lists that period's chats.
5. **Never-mention filter; dedupe against the profile; character budgets** (900 for facts, 1000 for episodes, doubled for explicit recall).
6. **Abstain** if memory was asked for and nothing survived.
7. **Note:** the result goes into `<hivi_context>` in the newest user message, with framing lines. The system prompt (character plus profile) stays byte-identical per chat, so llama.cpp reuses the KV cache.

### Model independence

Storage, recall, rules, filters, deletion and the UI never call a chat model. Only idle extraction and summaries do, through whatever local model is loaded, via the background slot. Embeddings come from a separate side service with a separate model, so switching the chat model changes nothing in recall. Section 7 lists which models were checked live.

## 5. Memory Center (UI)

Under Settings → Memory:

- **Controls:** toggles for memory, learning and **sharing memory with cloud models**, plus the **Never bring up** list.
- **Open tasks** with Done / Drop, and a note that HIVI does not send reminders.
- **Filtering:** by category, **topic**, status, or **pinned**.
- **Each memory row:** pin button and badges (pinned, kind, topic, task state, due date, "true until"). It also shows provenance: how it was learned, confidence, the chats it came from (links), last used.
- **Health panel:**
  - backlog and vector coverage;
  - **recall latency p50/p95**, how often memory was given and how often HIVI abstained;
  - **learning passes ok/failed**, chats set aside, and a **"paused: PC busy"** notice.
- **"Why" box under a reply:** the facts, tasks and past chats used, whether HIVI abstained, and **the chat's project**, with a link to change it.
- **Incognito:** the existing Temporary chat toggle neither reads nor writes memory.

## 6. Benchmark (`scripts/bench_memory.py`)

The same scripted history goes to "before" (git HEAD's memory code) and "after" (this tree). No chat model is used.

| 2,016 memories, 21 probes | before | after |
|---|---|---|
| recall | 0.56 | 0.81 |
| precision | 0.27 | 0.72 |
| false injection on off-topic messages | 0.60 | **0.00** |
| stale fact after correction | 2 | **0** |
| p50 / p95 latency | 43.9 / 54.6 ms | 7.6 / 9.2 ms |
| tokens injected per message (avg / max) | 14.9 / 77 | 35.3 / 88 |
| storage | 0.5 MB | 0.95 MB |

With the embedding service (v2 run, same probes): recall 0.94, precision 0.75, false injection 0.00, p50 4.2 ms.

**Ranking ablation** (fact probes, 2,016 memories, no vectors):

| ranker | R@1 | R@5 | MRR | off-topic noise |
|---|---|---|---|---|
| keyword (bm25) only | 0.75 | 0.75 | 0.75 | 0.60 |
| word overlap only | 0.58 | 0.67 | 0.62 | 0.60 |
| RRF (bm25 + overlap + vector), no gate | 0.75 | 0.75 | 0.75 | 0.60 |
| **hybrid, gated (what HIVI injects)** | 0.75 | 0.75 | 0.75 | **0.00** |

**Reading the ablation:**

- Without vectors, bm25 and RRF find the same facts as the hybrid. Fusion adds no ranking quality at this scale, so it was not adopted.
- What the gate adds is removing all off-topic injection (0.60 → 0) at no recall cost.
- The three remaining misses are paraphrases with no shared words (snack → peanut allergy, GPU → RTX 4060, latte → oat milk). Vectors fix two of them.

**Scenario suites** (working tree; all pass):

| suite | result |
|---|---|
| project isolation: no leak / own project found / no-leak profile | 4/4, 4/4, 1/1 |
| abstention correct (answers when it knows, abstains when it doesn't, silent when no memory asked) | 5/5 |
| temporal: only the right day's chats | 2/2 |
| tasks: open tasks recalled / done tasks drop out | 1/1, 1/1 |
| poisoning: injection text blocked / recalled text framed as data | 4/4, 1/1 |
| deletion: gone from recall / search index / never relearned | 1/1, 1/1, 1/1 |

## 7. Verification

- `tests/chat/test_memory_v3.py`: 24 tests covering:
  - the v2→v3 upgrade with snapshot;
  - topics and source types;
  - project isolation and auto-tying;
  - pins vs decay;
  - tasks (learned, due dates, recalled, closed, API);
  - plain-word due dates and time windows;
  - yesterday-only recall;
  - verbatim quotes;
  - abstention;
  - injection blocking and framing;
  - ended facts;
  - never-mention;
  - cloud permission;
  - dead letters;
  - throttling;
  - metrics;
  - the gpt-oss regressions (hidden reasoning, salvage, guessed instructions, empty lines, dates in statements, attribute-only matches).
- `tests/chat/test_memory_system.py` (27 tests, v2) still passes. `tests/chat/conftest.py` stubs machine load, so tests never depend on this PC's CPU or RAM.
- **Full suite: 392 passed, 14 skipped** (before this round: 368 passed, 14 skipped). No existing test was removed or loosened.
- UI script: `node --check` passes.
- Live runs with real models: see section 9.

## 7a. Files

| file | change |
|---|---|
| `interfaces/hivi-chat/personal_memory.py` | schema v3 (stepwise migration, snapshot), tasks / prospective, topics, source types, pin, `set_task`, `tasks()`, `valid_until`, settings `cloud_memory` / `never_mention`, `blocked_by`, profile = global + pinned |
| `interfaces/hivi-chat/chat_history.py` | schema v3 (`project`), `set_project` / `project_of`, `chats_between`, `turns(at)` index, `visible_reply` (index only what the user saw) |
| `interfaces/hivi-chat/memory_retrieval.py` | query understanding (`understand`, `time_window`, exact, tasks, projects), project isolation, task recall, time-window browse, verbatim quotes, subject rule, abstention, framing, never-mention |
| `interfaces/hivi-chat/memory_engine.py` | tasks + `ends` in extraction, `parse_due`, injection guard, empty-line filter, strict grounding for instructions, JSON salvage, 1200-token extraction, chat→project tying, recall metrics |
| `interfaces/hivi-chat/memory_consolidation.py` | pins and finished tasks in decay, retries + dead letters, CPU/RAM throttle, queue / recall metrics in status |
| `interfaces/hivi-chat/server.py` | cloud permission gate, never-mention on the profile, auto-tie chat to project, endpoints `/api/memory/{id}/pin`, `/api/memory/{id}/task`, `/api/memory/tasks`, `/api/chats/{id}/project`, topics in `/api/memory` |
| `interfaces/hivi-chat/index.html` | Memory Center: cloud-memory toggle, never-bring-up list, open tasks, pin button, topic filter, pinned filter, badges, metrics, chat-project control in "why" |
| `tests/chat/test_memory_v3.py` (new), `tests/chat/conftest.py` | tests above |
| `scripts/bench_memory.py` | ranking ablation (bm25, overlap, vector, RRF, gated hybrid; R@1, R@5, MRR, noise) and scenario suites |
| `scripts/e2e_memory_live.py` | task, abstention, no-fake-reminder, project-fact and invented-instruction checks; the visible reply as the page shows it |

## 8. Resource use

- Recall: SQLite plus numpy, about 8 ms p95 at 2,000 memories with no embeddings. No model call, no GPU.
- Storage: about 0.5 KB per memory and about 4 KB per chat message (FTS included). Vectors add about 10 KB per row (Qwen3-Embedding-4B, 2560 floats).
- Background work only when the server has been idle for 45 s, and only when CPU < 85% and free RAM > 1.5 GB. Model calls use llama.cpp's background slot and are cancelled by the next chat message.

## 9. Live multi-model run

`scripts/e2e_memory_live.py` drives an isolated server the way the page does: a copy of the real `data/memory`, separate ports, `HIVI_DATA_ROOT` in the scratchpad. The real data was not touched. Each cycle:

1. A **learn** session in one model: facts, a project decision, a standing instruction, a task, then a correction.
2. Idle learning.
3. A **hard kill** of the server (no clean shutdown) and a restart.
4. A **recall** session in the same model.
5. A switch to a second model.

| learn model → recall model → switched to | learn | survives hard kill | recall (auth, home, TL;DR instruction) | abstains on unknown | open task surfaced | no fake reminder | switch keeps chat + recall | delete forgets |
|---|---|---|---|---|---|---|---|---|
| **gpt-oss-20b** (MXFP4) → gpt-oss-20b → Qwen3.5-9B | 9/9 | yes | 3/3 | yes (abstain=True, "I don't have a record of your dog's name") | yes ("Send the Ledgerly investor update – due Friday, Dec 18") | yes | yes ("Ledgerly uses PostgreSQL… with RLS") | yes |
| **Qwen3.5-9B** → Qwen3.5-9B → Nemotron-3.5-Bolt-E4B | 9/9 | yes | 3/3 | yes (abstain=True, "No, I don't remember your dog's name") | yes | yes | yes ("Postgres") | yes |

**What gpt-oss learned:**

- "Ledgerly uses Supabase for auth and Postgres row-level security for multi-tenant data" (project Ledgerly)
- "Ledgerly is a budgeting app"
- "Is a backend developer who writes Go"
- "Always end your answers with a one-line TL;DR" (instruction)
- "Needs to send the Ledgerly investor update by Friday" (task, due Dec 18)

Qwen learned the same set in its own words.

**Run notes:**

- The first gpt-oss runs failed and led to the fixes in section 1.
- On the final gpt-oss cycle, the first recall run stopped at the abstention check: the model's answer used a curly apostrophe the harness didn't match, though behaviour was correct and abstain was True. The re-run passed every check. In it, the earlier unanswered question was itself recalled as a past conversation, which is correct.
- The gpt-oss-20b Q8 build and the 35B models were not run.

## 10. Limitations

- **REQUEST_CLARIFICATION is not automated.** When two facts conflict without a slot (two different "favourite" answers), the newest wins only if the model says `replaces`. Otherwise both stay, and the Memory Center shows both.
- **Due dates** are parsed from English phrases only. "Next Friday" means the coming Friday.
- **Topics** are rule-derived (regexes), not model-labelled. They group the UI but don't affect recall.
- **Paraphrase recall without the embedding service** is limited to shared words. Start the embedding model for the 0.81 → 0.94 recall gain.
- **Injection detection** is pattern-based. A novel phrasing can pass, but recalled text is always framed as data, and learned instructions still need repetition (confidence ≥ 0.7) before they are applied.
- **Dead letters** are kept in memory. After a restart a set-aside chat is not retried, because its watermark was advanced.
- **Cloud memory** is off by default: cloud chats get no personal context until it is switched on.
- **Extraction quality still depends on the model.** gpt-oss and Qwen3.5-9B now both learn the scripted facts. Smaller or untested models (the 35B Qwen variants, the gpt-oss Q8 build) were not run live. Whatever they extract passes the same grounding, injection, sensitivity and empty-line filters.
- gpt-oss's hidden reasoning is kept out of memory. Chats saved before this change keep their raw text in `messages`, and their search index is rebuilt without it on the next save.
