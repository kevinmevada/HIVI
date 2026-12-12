"""API keys the user gives HIVI (cloud models, web search).

Stored in data/secrets/keys.json, each key encrypted with Windows DPAPI: only this
Windows account on this PC can decrypt it, so a copied file or a backup is useless
elsewhere. Keys never leave through HIVI's API: the UI only ever sees the last four
characters. On other systems the file is written readable by the owner only.
"""
from __future__ import annotations

import base64
import ctypes
import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from hivi_paths import paths


@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    kind: str            # "chat" (OpenAI-compatible) or "search"
    base_url: str = ""
    hint: str = ""


PROVIDERS: dict[str, Provider] = {p.id: p for p in (
    Provider("openai", "OpenAI", "chat", "https://api.openai.com/v1", "sk-…"),
    Provider("anthropic", "Anthropic (Claude)", "chat", "https://api.anthropic.com/v1", "sk-ant-…"),
    Provider("gemini", "Google Gemini", "chat",
             "https://generativelanguage.googleapis.com/v1beta/openai", "AIza…"),
    Provider("openrouter", "OpenRouter", "chat", "https://openrouter.ai/api/v1", "sk-or-…"),
    Provider("brave", "Brave Search", "search", "https://api.search.brave.com/res/v1", "BSA…"),
)}

_lock = threading.Lock()


def _file() -> Path:
    return paths.data_root() / "secrets" / "keys.json"


class _Blob(ctypes.Structure):
    _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _dpapi(data: bytes, protect: bool) -> bytes:
    crypt32 = ctypes.windll.crypt32      # type: ignore[attr-defined]
    kernel32 = ctypes.windll.kernel32    # type: ignore[attr-defined]
    buf = ctypes.create_string_buffer(data, len(data))
    src = _Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    out = _Blob()
    ui_forbidden = 0x1
    fn = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    if not fn(ctypes.byref(src), None, None, None, None, ui_forbidden, ctypes.byref(out)):
        raise OSError("DPAPI failed")
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        kernel32.LocalFree(out.pbData)


def _seal(secret: str) -> dict[str, str]:
    raw = secret.encode("utf-8")
    if sys.platform == "win32":
        return {"dpapi": base64.b64encode(_dpapi(raw, True)).decode("ascii")}
    return {"plain": base64.b64encode(raw).decode("ascii")}


def _open(entry: dict) -> str | None:
    try:
        if "dpapi" in entry and sys.platform == "win32":
            return _dpapi(base64.b64decode(entry["dpapi"]), False).decode("utf-8")
        if "plain" in entry:
            return base64.b64decode(entry["plain"]).decode("utf-8")
    except (OSError, ValueError):
        return None
    return None


def _load() -> dict[str, dict]:
    try:
        data = json.loads(_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save(data: dict[str, dict]) -> None:
    path = _file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    if sys.platform != "win32":
        os.chmod(tmp, 0o600)
    tmp.replace(path)


def clean_key(value: object) -> str:
    key = str(value or "").strip()
    if not 8 <= len(key) <= 400 or any(c.isspace() or ord(c) < 33 or ord(c) > 126 for c in key):
        raise ValueError("That doesn't look like an API key (8–400 characters, no spaces).")
    return key


def put(provider: str, key: str) -> None:
    if provider not in PROVIDERS:
        raise KeyError(provider)
    key = clean_key(key)
    with _lock:
        data = _load()
        data[provider] = {**_seal(key), "last4": key[-4:], "added": int(time.time())}
        _save(data)


def delete(provider: str) -> bool:
    with _lock:
        data = _load()
        gone = data.pop(provider, None) is not None
        if gone:
            _save(data)
        return gone


def get(provider: str) -> str | None:
    """The key itself: for HIVI's own calls to that provider only."""
    entry = _load().get(provider)
    return _open(entry) if isinstance(entry, dict) else None


def has(provider: str) -> bool:
    return isinstance(_load().get(provider), dict)


def listing() -> list[dict]:
    data = _load()
    out = []
    for p in PROVIDERS.values():
        entry = data.get(p.id) if isinstance(data.get(p.id), dict) else None
        out.append({"id": p.id, "label": p.label, "kind": p.kind, "hint": p.hint,
                    "set": entry is not None, "last4": (entry or {}).get("last4", ""),
                    "added": (entry or {}).get("added")})
    return out
