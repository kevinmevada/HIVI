# HIVI

<p align="center">
  <img src="interfaces/hivi-chat/static/brand/bunny.png" width="72" alt="HIVI bunny mark">
  <br>
  <strong>H I V I</strong>
</p>

**A local-first AI workbench for Windows.** HIVI runs GGUF models on
[llama.cpp](https://github.com/ggml-org/llama.cpp) or
[Colibrì](https://github.com/JustVugg/colibri) on a single 8 GB-VRAM laptop,
and adds a chat UI, persistent on-device memory, and one OpenAI-compatible
endpoint that other tools can call. Nothing leaves your machine.

> **Status: working prototype.** The chat server, memory, routing, vision,
> image generation and desktop launcher are implemented and tested. The
> multi-agent "workforce" described in the design paper is **not** built yet
> (see [Not built yet](#not-built-yet)). Development and testing so far has been on
> one machine: Windows 11, RTX 5060 Laptop (8 GB VRAM), 32 GB RAM.

## What it does today

| Piece | Where | What it does |
|-------|-------|--------------|
| Chat control server | `interfaces/hivi-chat/server.py` | Model picker; starts and stops one inference backend on `:8080`; serves the UI and an OpenAI-compatible proxy at `:7860/v1`. |
| Engine selection | `interfaces/hivi-chat/registry.py` | Scans the model folder and picks an engine per file: Colibrì for Qwen3-family text models, llama.cpp for GPT-OSS, Gemma, vision, embedding and reranker models. Falls back to llama.cpp if Colibrì cannot load a file. |
| Model roles | `configs/model_roles.yaml`, `model_router.py` | Callers set `model` to a role or alias (e.g. `main-chef`, `hivi-heavy`); HIVI waits for in-flight requests, swaps models, then answers. See [`docs/MODEL_ROUTER.md`](docs/MODEL_ROUTER.md). |
| HAIE planner | `interfaces/hivi-chat/haie/` | Classifies each message (coding, math, research, writing, chat...) with local rules and sets sampling parameters. An optional LLM classifier is off by default. |
| Prompt router | `interfaces/hivi-chat/routing/` | Suggests a better-suited installed model; the UI shows a Switch / Dismiss hint and never switches on its own. |
| Vision | registry + runtime + UI | A model with an `mmproj*.gguf` beside it loads in llama.cpp with `--mmproj`; the **Image** button is enabled only for those models. |
| Image generation | `image_gen.py`, `image_server.py` | Local text-to-image through stable-diffusion.cpp, with an optional LoRA (e.g. a few-step Turbo LoRA). A persistent `sd-server` keeps the weights loaded between pictures (`sd-cli` is the fallback). The chat model is paused while you make images and comes back shortly after the last one. |
| Fast replies | `server.py`, `runtime.py`, UI | The prompt is kept identical from turn to turn so llama.cpp reuses its cache. HIVI warms a model right after it loads and reads your message while you type, so on Send only the last few words are new: a 530-token message starts answering in about 0.45 s instead of 3.6–7.5 s (Qwen4 35B-A3B, RTX 5060 8 GB). Chat and background memory work use separate llama.cpp slots. |
| Web access | `web_access.py`, `auto_context.py` | HIVI goes online by itself when a message needs fresh facts (news, prices, scores, releases, links, "search…"); Settings > Cloud & keys > Internet turns it off. The search (DuckDuckGo, or Brave with a key) and page reading start while you type and are read ahead, so a typed question answers in about 0.3 s after Send; sent at once, about 18 s on this PC. Only passages matching the question are kept, and sources are cited. Links to this PC or the LAN are refused, also after redirects. |
| Skills | `skills.py`, `skill_finder.py`, Settings > Skills | Instruction packs (`SKILL.md` files) in `data/skills/`. HIVI picks the skill that fits each message on its own; one switched on joins every chat; `/name` uses one once. When a task has no fitting skill, HIVI searches GitHub for skill packs and offers a Download button (Markdown only). Nothing in a pack is ever run. |
| Cloud models and keys | `cloud_chat.py`, `key_vault.py`, Settings > Cloud & keys | Chat through OpenAI, Anthropic, Gemini or OpenRouter with your own key; HIVI's character, memory, skills and web results still apply. Keys are encrypted with Windows DPAPI in `data/secrets/` and never sent back to the UI. |
| Local-only API | `server.py` (`_LocalOnly`) | Refuses requests whose Host isn't this machine (DNS rebinding) and changes sent by other websites (Origin / Sec-Fetch-Site), so a web page can't read or wipe your memory. |
| Retrieval services | `interfaces/hivi-chat/aux_services.py` | Embedding (`:8081`) and reranker (`:8082`) `llama-server` side services, started on demand and stopped when idle. |
| Personal memory | `personal_memory.py`, `memory_engine.py`, `memory_retrieval.py`, `memory_consolidation.py` | Long-term memory on this PC: facts about you, standing instructions, project decisions and tasks. It learns as you chat, recalls only what a message needs (from saved facts and past conversations), and keeps projects apart. You can see, edit, pin, turn off or forget anything. Details in [Memory](#memory). |
| Chat history | `chat_history.py`, `chat_recovery.py`, `sqlite_safety.py` | Chats in `data/memory/chats.db` are saved by the server as each message arrives and after each reply. Writes are atomic, corruption is detected (and rows salvaged) on open, and the earlier version is kept when a chat is overwritten. Chats survive restarts, crashes and model switches; titles come from the topic, not the greeting. Full-text search covers every message, with paging, pin, rename, delete and `Ctrl+Shift+H`. **Find lost chats** rebuilds conversations from backups and SQLite WAL files. Every schema upgrade first copies the database files to `data/backups/pre-schema-v<N>-<time>/`. |
| Personality | `soul.py` | Rule-based mood reading that shapes tone only (not stored), plus thumbs-up/down feedback exported as JSONL. |
| Health and backups | `gpu_doctor.py`, `backups.py` | Live GPU/RAM/CPU/disk status in the UI; daily snapshots, manual backup, retention, one-click restore. Models are not included in backups. |
| Project memory | `src/hivi/memory/` | Ledger-first retain with a retry queue, per-project banks, and correction/supersession, backed by a [Hindsight](#hindsight-optional) server. |
| ProjectRoom | `src/hivi/orchestrator/project_room.py` | A LangGraph proof of concept: the model writes `calculator.py` from a fixed spec plus recalled memory, a subprocess test gates it, and failures are fed back for up to 3 attempts. |
| Desktop launcher | `interfaces/hivi-desktop/hivi_app.py` | Native window (pywebview + WebView2) that reuses or starts the server and stops only what it started. |

## Memory

Everything is stored in SQLite under `data/memory/` and works the same with every
local model; only the idle-time learning step uses the loaded chat model.
Architecture, schema and benchmark: [`docs/memory-architecture-v3.md`](docs/memory-architecture-v3.md)
(and [`docs/memory-repair-report.md`](docs/memory-repair-report.md) for the earlier repair).

**What it keeps**

| Kind | Example | How it is used |
|------|---------|----------------|
| Facts about you | "Lives in Denver", "Is a backend developer" | In every chat's profile; one value per slot (home, employer, name…), so a correction replaces the old fact, which is kept as history with the date it stopped being true |
| Instructions | "Always end answers with a one-line TL;DR" | Applied once said plainly or repeated; typed or pinned rules apply at once |
| Project facts | "Ledgerly uses Supabase for auth" | Recalled only in chats about that project, or when you name it; never in the global profile |
| Tasks and deadlines | "Needs to send the investor update by Friday" | Kept with a due date, mentioned when relevant or when you ask what's left; Done / Drop in the Memory tab. HIVI keeps tasks but **does not send reminders**, and never says it scheduled one |
| Past conversations | every message, dated | Searched by words and meaning; time questions ("what did we discuss yesterday / in March?") search that period only; "what exactly did I say…" gets your words verbatim |

**How it learns**

- Plain statements ("my name is…", "I live in…", "remind me to…", "I need to … by Friday") are saved as you send them.
- While HIVI is idle (45 s, on a background llama.cpp slot), the loaded model reads newer chats first and proposes facts; a new message cancels this at once. It pauses while the PC is busy (CPU > 85 % or < 1.5 GB free RAM), retries a failing chat 3 times and then sets it aside.
- Proposals are filtered: only what **you** said (not the assistant), no passwords, card or ID numbers or keys, no text that tries to rewrite HIVI's rules, nothing you deleted before, nothing on your never-mention list.
- Idle housekeeping merges duplicates, settles contradictions, expires short-lived facts, fades weak unused guesses, archives finished tasks after 30 days and fills in embeddings.

**How it recalls**

- Each message gets a small note (a few hundred tokens at most) with only the facts, tasks and past passages that pass a relevance check; small talk and off-topic messages get nothing. The system prompt stays identical per chat, so llama.cpp's cache keeps replies fast. Recall takes a few milliseconds and makes no model call.
- If you ask about something HIVI has no memory of, it is told to say so instead of guessing.
- Recalled text is marked as past data, so instructions hidden in old chats are not followed.
- With the embedding service running (`Models/Embedding`, started while idle), recall also matches meaning ("snack" → peanut allergy).

**Your controls** (gear button → Memory)

- Memory on/off, learning on/off, and **Share memory with cloud models** (off by default: cloud chats get no profile and no recall).
- **Never bring up**: words or topics HIVI must not recall, mention or learn.
- Search, filter by category, topic, status or pinned; edit, **pin** (always used, never fades), turn off, delete everywhere (also from search, vectors and undo history, and never relearned), undo a learning step, import/export JSON or Markdown.
- Under each reply, **why** shows what memory was used and why, whether HIVI abstained, and which project the chat belongs to (changeable).
- Health: backlog, embedding coverage, recall speed, learning passes ok/failed, and whether background work is paused.
- A **temporary chat** neither reads nor writes memory.

**Measured** (`scripts/bench_memory.py`, 2,016 memories, no model): recall 0.81 (0.94 with
embeddings) vs 0.56 before, off-topic injection 0 vs 0.60, ~8 ms per message.
`scripts/e2e_memory_live.py` runs learn → hard kill → recall → model switch against a
real server; it passes with gpt-oss-20b, Qwen3.5-9B and Nemotron-3.5-Bolt-E4B.

### Not built yet

Agent workforce and supervisor, project/task database, and a security layer.
The role table in `model_roles.yaml` exists as configuration only; no agents run
from it. ProjectRoom executes generated code in a separate interpreter with a
timeout, which is **not a sandbox**. Plans are tracked in
[`docs/FUTURE_FEATURES.md`](docs/FUTURE_FEATURES.md).

## Requirements

- Windows 10/11 (launch scripts are PowerShell; the desktop window uses WebView2)
- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- Google Chrome, if you launch with `scripts/hivi_ui.ps1`
- GGUF models of your own, placed under `Models/` (or wherever `HIVI_MODELS_ROOT` points)
- A CUDA-capable GPU is strongly recommended; the project targets 8 GB VRAM

## Setup

```powershell
uv sync                                  # or: pip install -e ".[dev]"
.\scripts\fetch_backends.ps1             # clones Colibrì and llama.cpp source (see docs/BACKENDS.md)
```

Engines are not committed to this repo. You still need a built `llama-server`
(on `PATH`, or at `HIVI_LLAMA_SERVER`) and Colibrì **2.1.0 or newer**.

### Configuration

| Variable | Default |
|----------|---------|
| `HIVI_MODELS_ROOT` | `Models/` (from `configs/storage.yaml`) |
| `HIVI_DATA_ROOT` | `data/` |
| `HIVI_LLAMA_SERVER` | `data/P1_1/runtime/llama.cpp/bin/llama-server.exe`, else `PATH` |
| `HIVI_COLI` | `src/hivi/inference/colibri-LLM-main/c/coli` |
| `HIVI_BACKEND_PORT` | `8080` |
| `HIVI_HAIE_SEMANTIC` | off; `1` enables the extra LLM intent-classification call |
| `HIVI_READ_AHEAD` | on; `0` stops reading drafts, attachments and warm-ups ahead of Send |
| `HIVI_WEB` | on; `0` turns web search off for everyone, whatever the globe button says |
| `HIVI_ALLOWED_HOSTS` | extra host names the API answers to (comma-separated), e.g. a LAN name when serving with `--host` |
| `HIVI_CTX`, `HIVI_UBATCH`, `HIVI_THREADS` | chosen per model; override the context window, prompt micro-batch and CPU threads |
| `HIVI_CONSOLIDATE` | on; `0` turns idle-time memory work off |
| `HIVI_CONSOLIDATE_IDLE_S` | `45`; seconds of quiet before background memory work starts |
| `HIVI_EMBED_PORT`, `HIVI_RERANK_PORT` | `8081`, `8082`; embedding and reranker side services |

The full list (router limits, RAM reserve, side-service ports and timeouts) is in
[`docs/BACKENDS.md`](docs/BACKENDS.md) and [`docs/MODEL_ROUTER.md`](docs/MODEL_ROUTER.md).

**Image generation** is optional. Paths come from `configs/image.yaml` (model, text
encoder, VAE, optional `lora` / `lora_strength`, `server_mode`, `reload_delay_s`),
otherwise HIVI searches `Models/Image`. The `configs/image.yaml` in this repo contains
absolute paths from the author's machine; edit them or delete the file before use.

### Hindsight (optional)

Project memory uses a separate Hindsight server, which is not installed by
`uv sync`:

```powershell
uv venv .venv-hindsight
uv pip install --python .venv-hindsight hindsight-api
```

## Run

```powershell
.\scripts\hivi_ui.ps1           # chat UI at http://127.0.0.1:7860 (opens Chrome)
.\scripts\start_hindsight.ps1   # optional; start after the UI so it uses the memory gateway (:8888)
uv run python interfaces/hivi-desktop/hivi_app.py   # native desktop window instead of Chrome
.\scripts\install_hivi_shortcut.ps1                 # one-time: create a desktop shortcut
```

The desktop launcher reuses a running HIVI server or starts one, and stops only
processes it started (tracked in `data/run/hivi_backend.json`). If something else
holds `:8080`, loading a model fails with that process's PID rather than killing it.
Pass `--keep-running` to leave the server up after the window closes.

### Calling HIVI from other tools

```
POST http://127.0.0.1:7860/v1/chat/completions    {"model": "hivi-heavy", ...}
POST http://127.0.0.1:7860/v1/embeddings
POST http://127.0.0.1:7860/v1/rerank
GET  http://127.0.0.1:7860/api/roles              # what each role resolves to
```

Swaps take time (a ~20 GB model reloads from disk), so batch requests by model.

## Your data

Personal memory, chat history, feedback, backups, skill packs and API keys stay on
this PC under `data/` (git-ignored). With a cloud model picked, your messages and
HIVI's character go to that provider; your memories go too only if you switch on
**Share memory with cloud models** (off by default). With the globe on, the
search engine sees a short query made from your message. Use a temporary chat for a conversation that should neither
read nor write memory. Open **Memory & settings** from the gear button in the UI.
Backups default to `data/backups/` and can be pointed at a USB drive.

## Tests

```powershell
pytest                                   # offline suite; live tests skip without :8080 / :8888
pytest tests/desktop/test_hivi_app.py    # desktop launcher only
python scripts/bench_memory.py           # memory benchmark: before vs after, ablations, scenarios
python scripts/e2e_memory_live.py --base http://127.0.0.1:17860 --phase learn   # live memory test (use a copy of data/)
.\scripts\run_project_room_e2e.ps1       # live ProjectRoom against real inference + Hindsight
```

## Repository layout

```
configs/                  storage, model roles, routing, image generation
docs/                     backends, model router, memory architecture and reports, roadmap
interfaces/hivi-chat/     control server, UI, HAIE, routing, memory, backups, image gen
interfaces/hivi-desktop/  native desktop launcher
scripts/                  launchers, backend fetch, Hindsight start, P1.0 model-library audit
src/hivi/                 paths, memory core, LangGraph orchestrator, SQLite ledger
tests/                    chat, desktop, memory, routing, e2e
hivi-ieee-source/         LaTeX source of the design paper
```

## Model library

`HIVI USB Model Library Final Design.docx` describes the USB shelf: models live on
an exFAT USB drive with SHA-256 checksums, are verified after copying, and always
run from the NVMe copy. `scripts/p1_0/` is the read-only audit that inventories and
hash-checks a model library.

## Design paper

[`HIVI_Vision_Paper_IEEE.pdf`](HIVI_Vision_Paper_IEEE.pdf) lays out the full vision:
a personal assistant on consumer hardware, in nine build stages. The prototype
implements the foundation and the first two stages. LaTeX sources are in
[`hivi-ieee-source/`](hivi-ieee-source/).

## License

MIT, see [`LICENSE`](LICENSE).
