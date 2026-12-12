"""Skills: instruction packs (SKILL.md files) HIVI follows in chat.

A skill pack is a folder in data/skills (one per source, e.g. obra_superpowers).
Every SKILL.md inside is one skill: a little YAML front matter (name, description)
and Markdown instructions. Nothing in a pack is ever run; HIVI only reads the text.

Two ways a skill reaches the model:
- Turned on in Settings > Skills: its instructions join the system prompt, which
  stays identical turn to turn, so llama.cpp keeps its cache.
- Named in a message as /skill-name: its instructions ride along for that turn only.
"""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path

from hivi_paths import paths

# What all turned-on skills may add to the system prompt, in characters (~6k tokens).
BUDGET_CHARS = 24_000
# One skill named with /name in a message.
TURN_CHARS = 16_000
_SKIP_DIRS = {".git", "node_modules", "template", "templates", "examples", "i18n", "assets"}
_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")

_lock = threading.Lock()
_cache: dict[str, object] = {}


@dataclass(frozen=True)
class Skill:
    id: str           # "<pack>/<name>"
    pack: str
    name: str
    description: str
    path: Path
    chars: int


def root() -> Path:
    return paths.data_root() / "skills"


def _state_file() -> Path:
    return root() / "enabled.json"


def _front_matter(text: str) -> tuple[dict[str, str], str]:
    """Split '---\\nname: x\\ndescription: y\\n---\\nbody'. Handles quoted values and
    folded/literal blocks (description: >). Not a YAML parser: keys at column 0 only."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end < 0:
        return {}, text
    head, body = text[3:end], text[end + 4:]
    body = body.split("\n", 1)[1] if "\n" in body else ""
    meta: dict[str, str] = {}
    key = None
    for line in head.splitlines():
        m = re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", line)
        if m:
            key, value = m.group(1).lower(), m.group(2).strip()
            if value in (">", "|", ">-", "|-"):
                value = ""
            meta[key] = value.strip("'\"")
        elif key and line.startswith((" ", "\t")):
            meta[key] = (meta[key] + " " + line.strip()).strip()
    return meta, body.lstrip("\n")


def _rank(path: Path, pack_dir: Path) -> tuple[int, int]:
    """Prefer skills/<name>/SKILL.md over copies kept for other agents (.claude/, cli/assets/)."""
    rel = path.relative_to(pack_dir).parts
    hidden = sum(1 for p in rel if p.startswith("."))
    return hidden, len(rel)


def scan(base: Path | None = None) -> list[Skill]:
    base = base or root()
    found: dict[str, tuple[tuple[int, int], Skill]] = {}
    if not base.is_dir():
        return []
    for pack_dir in sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for path in pack_dir.rglob("SKILL.md"):
            rel = path.relative_to(pack_dir).parts
            if any(part in _SKIP_DIRS for part in rel[:-1]):
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            meta, body = _front_matter(text)
            name = (meta.get("name") or path.parent.name).strip().lower().replace(" ", "-")
            if not _NAME.match(name):
                name = re.sub(r"[^a-z0-9._-]+", "-", path.parent.name.lower()).strip("-")[:64] or "skill"
            desc = meta.get("description") or next(
                (ln.strip() for ln in body.splitlines() if ln.strip() and not ln.startswith("#")), "")
            sid = f"{pack_dir.name}/{name}"
            skill = Skill(sid, pack_dir.name, name, desc[:400], path, len(body))
            rank = _rank(path, pack_dir)
            if sid not in found or rank < found[sid][0]:
                found[sid] = (rank, skill)
    return sorted((s for _, s in found.values()), key=lambda s: (s.pack.lower(), s.name))


def all_skills(refresh: bool = False) -> list[Skill]:
    with _lock:
        if refresh or "skills" not in _cache:
            _cache["skills"] = scan()
        return list(_cache["skills"])  # type: ignore[arg-type]


def enabled_ids() -> list[str]:
    try:
        data = json.loads(_state_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [str(x) for x in data if isinstance(x, str)] if isinstance(data, list) else []


def set_enabled(skill_id: str, on: bool) -> list[str]:
    known = {s.id for s in all_skills()}
    if skill_id not in known:
        raise KeyError(skill_id)
    with _lock:
        ids = [i for i in enabled_ids() if i in known and i != skill_id]
        if on:
            ids.append(skill_id)
        root().mkdir(parents=True, exist_ok=True)
        tmp = _state_file().with_suffix(".tmp")
        tmp.write_text(json.dumps(ids, indent=1), encoding="utf-8")
        tmp.replace(_state_file())
        _cache.pop("block", None)
        return ids


def body_of(skill: Skill) -> str:
    try:
        return _front_matter(skill.path.read_text(encoding="utf-8", errors="replace"))[1].strip()
    except OSError:
        return ""


def _section(skill: Skill, text: str, limit: int) -> str:
    if len(text) > limit:
        text = text[:limit].rsplit("\n", 1)[0] + "\n[… cut to fit]"
    return f'<skill name="{skill.name}">\n{text}\n</skill>'


_PREAMBLE = (
    "Skills: instruction packs the user turned on. Follow them when they fit the request. "
    "They were written for coding agents that can run tools; you are in a chat, so where a "
    "skill says to run a command, edit files or call a tool, tell the user what to run or "
    "show the code instead. Never claim you ran something.")


def system_block() -> str:
    """The text turned-on skills add to the system prompt (same every turn)."""
    ids = enabled_ids()
    key = tuple(ids)
    with _lock:
        cached = _cache.get("block")
        if isinstance(cached, tuple) and cached[0] == key:
            return cached[1]
    by_id = {s.id: s for s in all_skills()}
    chosen = [by_id[i] for i in ids if i in by_id]
    parts, left, listed = [], BUDGET_CHARS, []
    for s in chosen:
        text = body_of(s)
        if text and len(text) <= left:
            parts.append(_section(s, text, len(text)))
            left -= len(text)
        else:
            listed.append(s)
    block = ""
    if parts or listed:
        block = _PREAMBLE + "\n\n" + "\n\n".join(parts)
        if listed:
            block += ("\n\nAlso on, but too long to include (the user can send /name to use one):\n"
                      + "\n".join(f"- {s.name}: {s.description}" for s in listed))
    with _lock:
        _cache["block"] = (key, block.strip())
    return block.strip()


_INVOKE = re.compile(r"(?:^|\s)/([a-z0-9][a-z0-9._-]{1,63})\b", re.IGNORECASE)


def invoked(user_text: str) -> list[Skill]:
    """Skills named in a message as /name (first two), unless already turned on."""
    if "/" not in user_text:
        return []
    on = set(enabled_ids())
    by_name: dict[str, Skill] = {}
    for s in all_skills():
        by_name.setdefault(s.name, s)
    out: list[Skill] = []
    for m in _INVOKE.finditer(user_text):
        s = by_name.get(m.group(1).lower())
        if s and s.id not in on and s not in out:
            out.append(s)
        if len(out) == 2:
            break
    return out


def turn_note(user_text: str) -> tuple[str, list[str]]:
    skills = invoked(user_text)
    if not skills:
        return "", []
    sections = [_section(s, body_of(s), TURN_CHARS) for s in skills]
    note = ("The user asked for these skills in this message; follow them. Where one says to "
            "run a tool, show what to do instead.\n\n" + "\n\n".join(sections))
    return note, [s.name for s in skills]


# --- picking a skill for a message on its own -------------------------------

# A skill picked automatically rides along for one message: keep it short enough
# to read in a few seconds (local models read ~100-700 tokens/s).
AUTO_CHARS = 3_500
_WORD = re.compile(r"[a-z][a-z0-9+#-]{2,}")
_GENERIC = frozenset({
    "the", "and", "for", "with", "this", "that", "you", "your", "use", "used", "using", "when", "user",
    "users", "asks", "ask", "wants", "want", "any", "all", "from", "into", "about", "skill", "skills",
    "claude", "agent", "agents", "code", "work", "help", "make", "need", "also", "can", "will", "should",
    "like", "such", "other", "more", "than", "them", "they", "their", "what", "which", "who", "how",
    "are", "was", "were", "been", "have", "has", "had", "not", "but", "one", "new", "get", "just",
    "please", "thing", "things", "something", "trigger", "triggers", "mention", "mentions", "says",
    "before", "after", "via", "etc", "e-g", "i-e", "it's", "don't", "i'm", "me", "my", "our",
    "task", "tasks", "request", "requests", "write", "writing", "create", "build",
})


def _stem(w: str) -> str:
    for suf in ("ings", "ing", "ies", "ied", "es", "ed", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf in ("ies", "ied") else "")
    return w


def _words(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(text.lower()) if w not in _GENERIC}


# A message says "crash", the skill says "debug": widen the message's words.
_SYNONYMS = {
    "bug": "debug diagnos", "crash": "debug diagnos bug", "error": "debug diagnos bug", "broken": "debug bug",
    "fail": "debug bug test", "segfault": "debug diagnos bug", "exception": "debug bug", "fix": "debug bug",
    "slow": "performance", "test": "tdd test-driven", "unit": "test tdd", "simpler": "minimal simplif ponytail",
    "simplify": "minimal ponytail", "bloat": "minimal ponytail", "lean": "minimal", "refactor": "architecture",
    "ui": "frontend interface design", "ux": "frontend interface design", "landing": "frontend web design",
    "page": "frontend web", "website": "frontend web", "css": "frontend styling", "premium": "design taste",
    "slide": "pptx presentation", "deck": "pptx presentation slide", "powerpoint": "pptx presentation",
    "excel": "xlsx spreadsheet", "spreadsheet": "xlsx", "word": "docx document", "resume": "docx document",
    "letter": "docx document", "pr": "pull-request review", "merge": "review branch", "plan": "plan",
    "spec": "prd spec", "requirement": "prd spec", "idea": "brainstorm", "feature": "brainstorm",
}
_BODY_CHARS = 2_000


def _expand(words: set[str]) -> set[str]:
    out = set(words)
    for w in words:
        out |= {_stem(x) for x in _SYNONYMS.get(w, "").split()}
    return out


def _index() -> tuple[list[tuple[Skill, set[str], set[str], set[str]]], dict[str, float]]:
    with _lock:
        cached = _cache.get("index")
        found = _cache.get("skills")
        if isinstance(cached, tuple) and cached[0] is found:
            return cached[1], cached[2]
    rows = []
    for s in all_skills():
        name_words = {_stem(w) for w in re.split(r"[-_.]+", s.name) if len(w) > 2} - _GENERIC
        desc = _words(s.description)
        rows.append((s, name_words, desc, _words(body_of(s)[:_BODY_CHARS]) - desc - name_words))
    import math
    df: dict[str, int] = {}
    for _, nw, dw, bw in rows:
        for w in nw | dw | bw:
            df[w] = df.get(w, 0) + 1
    n = max(len(rows), 1)
    idf = {w: math.log(1 + n / c) for w, c in df.items()}
    with _lock:
        _cache["index"] = (_cache.get("skills"), rows, idf)
    return rows, idf


# Below this a match is a coincidence of one or two common words.
PICK_MIN_SCORE = 5.5


def pick(text: str) -> tuple[Skill | None, float]:
    """The installed skill that best fits a message, if one clearly does."""
    words = _words(text)
    if len(words) < 2:
        return None, 0.0
    words = _expand(words)
    rows, idf = _index()
    best: tuple[float, Skill | None] = (0.0, None)
    for s, nw, dw, bw in rows:
        score = (sum(idf.get(w, 0) * 2.0 for w in words & nw) + sum(idf.get(w, 0) for w in words & dw)
                 + sum(idf.get(w, 0) * 0.35 for w in words & bw))
        if score > best[0]:
            best = (score, s)
    return (best[1], best[0]) if best[0] >= PICK_MIN_SCORE else (None, best[0])


def auto_block(skill: Skill) -> str:
    return ("A skill that fits this message (picked automatically). Follow it where it helps; you "
            "are in a chat, so where it says to run a tool, show what to do instead.\n\n"
            + _section(skill, body_of(skill), AUTO_CHARS))


_TASK = re.compile(r"\b(make|create|build|write|design|draft|generate|plan|review|refactor|audit|optimi[sz]e|"
                   r"convert|analy[sz]e|set ?up|deploy|test|debug|fix|improve|outline|prepare|translate|"
                   r"summari[sz]e|edit|style|scaffold|migrate|document)\b", re.IGNORECASE)


def task_like(text: str) -> bool:
    """A request to do a piece of work (where a skill could help), not chat or a quick fact."""
    return bool(_TASK.search(text)) and len(_words(text)) >= 3
