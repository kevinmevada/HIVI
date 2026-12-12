"""Find a skill pack on GitHub when no installed skill fits, and install one on request.

Search: GitHub's repository search for the message's key words plus "skill", then
a look inside the best few repositories for SKILL.md files. Only repositories that
really contain skills, with some stars, are suggested. Nothing is downloaded until
the user presses Download, and then only Markdown text (SKILL.md and the notes
beside it, plus the license): no scripts, nothing that runs.
"""
from __future__ import annotations

import asyncio
import re
import time
from pathlib import PurePosixPath

import httpx
import skills

API = "https://api.github.com"
RAW = "https://raw.githubusercontent.com"
MIN_STARS = 20
MAX_FILES = 300
MAX_BYTES = 6_000_000
_HEADERS = {"Accept": "application/vnd.github+json", "User-Agent": "HIVI-local-assistant"}
_REPO = re.compile(r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")

_RESULTS: dict[str, dict] = {}       # token -> {"status", "suggestions", "query"}
_BY_QUERY: dict[str, tuple[float, list[dict]]] = {}
_TASKS: dict[str, asyncio.Task] = {}
_last_search = 0.0


def keywords(text: str) -> list[str]:
    words = [w for w in skills._words(text) if not w.isdigit()]
    words.sort(key=len, reverse=True)
    return words[:3]


async def _tree(client: httpx.AsyncClient, repo: str, branch: str) -> list[dict]:
    r = await client.get(f"{API}/repos/{repo}/git/trees/{branch}", params={"recursive": "1"})
    r.raise_for_status()
    return [t for t in r.json().get("tree") or [] if t.get("type") == "blob"]


async def search(text: str) -> list[dict]:
    """Up to three repositories with SKILL.md files that fit the message."""
    words = keywords(text)
    if not words:
        return []
    query = " ".join(words)
    hit = _BY_QUERY.get(query)
    if hit and time.time() - hit[0] < 3600:
        return hit[1]
    installed = {p.name.lower() for p in skills.root().glob("*")} if skills.root().is_dir() else set()
    out: list[dict] = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(12.0, connect=5.0), headers=_HEADERS) as client:
        r = await client.get(f"{API}/search/repositories",
                             params={"q": f"{query} skill in:name,description,readme", "sort": "stars",
                                     "per_page": 8})
        r.raise_for_status()
        for item in r.json().get("items") or []:
            repo = item.get("full_name", "")
            if (not _REPO.match(repo) or item.get("stargazers_count", 0) < MIN_STARS
                    or item.get("archived") or repo.replace("/", "_").lower() in installed):
                continue
            try:
                files = await _tree(client, repo, item.get("default_branch") or "HEAD")
            except httpx.HTTPError:
                continue
            found = [f["path"] for f in files if f["path"].endswith("SKILL.md")]
            if not found:
                continue
            names = sorted({PurePosixPath(p).parent.name for p in found if PurePosixPath(p).parent.name})[:8]
            out.append({"repo": repo, "url": item.get("html_url", f"https://github.com/{repo}"),
                        "stars": item.get("stargazers_count", 0),
                        "license": (item.get("license") or {}).get("spdx_id") or "none",
                        "description": (item.get("description") or "")[:200],
                        "skills": names, "count": len(found),
                        "updated": (item.get("pushed_at") or "")[:10]})
            if len(out) == 3:
                break
    _BY_QUERY[query] = (time.time(), out)
    return out


def start(token: str, text: str) -> bool:
    """Look for a missing skill in the background (at most one search every 20 s)."""
    global _last_search
    if time.time() - _last_search < 20 or not keywords(text):
        return False
    _last_search = time.time()
    _RESULTS[token] = {"status": "searching", "query": " ".join(keywords(text)), "suggestions": []}

    async def run() -> None:
        try:
            _RESULTS[token]["suggestions"] = await search(text)
            _RESULTS[token]["status"] = "done"
        except Exception as exc:  # noqa: BLE001 -- offline, rate-limited: just no suggestion
            _RESULTS[token].update(status="failed", error=type(exc).__name__)
        finally:
            _TASKS.pop(token, None)

    _TASKS[token] = asyncio.get_running_loop().create_task(run())
    while len(_RESULTS) > 50:
        _RESULTS.pop(next(iter(_RESULTS)))
    return True


async def result(token: str, wait_s: float = 10.0) -> dict | None:
    task = _TASKS.get(token)
    if task is not None:
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=wait_s)
        except TimeoutError:
            pass
    return _RESULTS.get(token)


def _wanted(path: str, skill_dirs: list[PurePosixPath]) -> bool:
    """Markdown inside a folder that holds a SKILL.md, and a top-level license."""
    p = PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts:
        return False
    if len(p.parts) == 1 and p.name.upper().startswith("LICENSE"):
        return True
    return p.suffix.lower() == ".md" and any(d == PurePosixPath(".") or d in p.parents for d in skill_dirs)


async def install(repo: str) -> dict:
    """Download a repository's skills (Markdown only) into data/skills/<owner>_<repo>."""
    if not _REPO.match(repo or ""):
        raise ValueError("Not a GitHub repository name.")
    async with httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=6.0), headers=_HEADERS,
                                 follow_redirects=True) as client:
        r = await client.get(f"{API}/repos/{repo}")
        r.raise_for_status()
        branch = r.json().get("default_branch") or "main"
        files = await _tree(client, repo, branch)
        skill_dirs = [PurePosixPath(f["path"]).parent for f in files if f["path"].endswith("SKILL.md")]
        if not skill_dirs:
            raise ValueError("That repository has no SKILL.md files.")
        picked = [f for f in files if _wanted(f["path"], skill_dirs)][:MAX_FILES]
        if sum(int(f.get("size") or 0) for f in picked) > MAX_BYTES:
            raise ValueError("Too large to install as a skill pack.")
        dest = skills.root() / repo.replace("/", "_")
        sem = asyncio.Semaphore(8)

        async def fetch(f: dict) -> int:
            async with sem:
                resp = await client.get(f"{RAW}/{repo}/{branch}/{f['path']}")
                resp.raise_for_status()
            target = dest.joinpath(*PurePosixPath(f["path"]).parts)
            if dest.resolve() not in target.resolve().parents:
                return 0
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(resp.content)
            return len(resp.content)

        sizes = await asyncio.gather(*(fetch(f) for f in picked))
    found = [s for s in skills.all_skills(refresh=True) if s.pack == dest.name]
    return {"repo": repo, "files": len(picked), "bytes": sum(sizes), "skills": [s.name for s in found]}
