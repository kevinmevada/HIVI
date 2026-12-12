"""Chat through a cloud model (OpenAI, Anthropic, Gemini, OpenRouter) with the user's key.

Every provider here speaks the OpenAI chat-completions format, so one path serves
all of them. HIVI still builds the conversation (character, memory, skills, web
results); only llama.cpp-specific fields are dropped. Note for the user: whatever
goes into the conversation, memories included, is sent to that provider.
"""
from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import key_vault
from fastapi.responses import JSONResponse, StreamingResponse

_MODELS: dict[str, tuple[float, list[str]]] = {}
_MODELS_TTL = 600.0
_SKIP = ("embed", "tts", "whisper", "dall-e", "image", "audio", "realtime", "transcribe",
         "moderation", "search", "computer-use", "imagen", "aqa", "veo", "davinci", "babbage")


def parse_target(value: str | None) -> tuple[str, str] | None:
    """'openai/gpt-5' -> ('openai', 'gpt-5'). Model ids may contain '/' (OpenRouter)."""
    if not value or "/" not in value:
        return None
    provider, model = value.strip().split("/", 1)
    p = key_vault.PROVIDERS.get(provider)
    if p is None or p.kind != "chat" or not model or len(model) > 200:
        return None
    return provider, model


def _headers(provider: str, key: str) -> dict[str, str]:
    h = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    if provider == "anthropic":
        h.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
    return h


async def list_models(provider: str, *, refresh: bool = False) -> list[str]:
    key = key_vault.get(provider)
    p = key_vault.PROVIDERS[provider]
    if not key:
        return []
    cached = _MODELS.get(provider)
    if cached and not refresh and time.time() - cached[0] < _MODELS_TTL:
        return cached[1]
    async with httpx.AsyncClient(timeout=httpx.Timeout(15.0, connect=6.0)) as client:
        r = await client.get(f"{p.base_url}/models", headers=_headers(provider, key))
        r.raise_for_status()
        data = r.json()
    ids = []
    for item in data.get("data") or data.get("models") or []:
        mid = str(item.get("id") or item.get("name") or "")
        mid = mid.removeprefix("models/")
        if not mid or any(s in mid.lower() for s in _SKIP):
            continue
        ids.append(mid)
    ids = sorted(set(ids))[:400]
    _MODELS[provider] = (time.time(), ids)
    return ids


def _clean_messages(msgs: list[Any]) -> list[dict[str, Any]]:
    out = []
    for m in msgs:
        if isinstance(m, dict) and m.get("role") in ("system", "user", "assistant") and m.get("content") is not None:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def request_body(body: dict[str, Any], provider: str, model: str) -> dict[str, Any]:
    out: dict[str, Any] = {"model": model, "messages": _clean_messages(body.get("messages") or []),
                           "stream": bool(body.get("stream"))}
    for k in ("temperature", "top_p", "stop"):
        if body.get(k) is not None:
            out[k] = body[k]
    if provider == "anthropic":
        out["max_tokens"] = 8192
    return out


def _error_text(status: int, raw: bytes) -> str:
    try:
        data = json.loads(raw)
        err = data.get("error") if isinstance(data, dict) else None
        msg = (err.get("message") if isinstance(err, dict) else err) or data.get("message") or raw[:300].decode()
    except (ValueError, AttributeError, UnicodeDecodeError):
        msg = raw[:300].decode("utf-8", "replace")
    hint = {401: " Check the key in Settings > Keys.", 403: " The key isn't allowed to use this model.",
            404: " That model name isn't available with this key.", 429: " Rate limit or out of credit."}
    return f"Cloud model error ({status}): {str(msg)[:300]}{hint.get(status, '')}"


def _sse(text: str, model: str) -> bytes:
    chunk = {"object": "chat.completion.chunk", "model": model,
             "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}
    return f"data: {json.dumps(chunk)}\n\n".encode()


async def respond(body: dict[str, Any], provider: str, model: str, extra: dict[str, str],
                  on_reply: Callable[[str], None] | None = None):
    key = key_vault.get(provider)
    label = key_vault.PROVIDERS[provider].label
    headers = {**extra, "X-HIVI-Cloud": f"{provider}/{model}"[:200]}
    payload = request_body(body, provider, model)
    if not key:
        text = f"No {label} key saved. Add one in Settings > Keys."
        if payload["stream"]:
            async def gen_missing() -> AsyncIterator[bytes]:
                yield _sse(text, model)
                yield b"data: [DONE]\n\n"
            return StreamingResponse(gen_missing(), media_type="text/event-stream", headers=headers)
        return JSONResponse({"choices": [{"message": {"role": "assistant", "content": text}}]}, headers=headers)
    url = f"{key_vault.PROVIDERS[provider].base_url}/chat/completions"
    timeout = httpx.Timeout(300.0, connect=10.0)

    if not payload["stream"]:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(url, json=payload, headers=_headers(provider, key))
        if r.status_code >= 400:
            return JSONResponse({"choices": [{"message": {"role": "assistant",
                                                          "content": _error_text(r.status_code, r.content)}}]},
                                headers=headers)
        data = r.json()
        if on_reply:
            on_reply(str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""))
        return JSONResponse(data, headers=headers)

    async def gen() -> AsyncIterator[bytes]:
        reply: list[str] = []
        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                async with client.stream("POST", url, json=payload, headers=_headers(provider, key)) as r:
                    if r.status_code >= 400:
                        yield _sse(_error_text(r.status_code, await r.aread()), model)
                        yield b"data: [DONE]\n\n"
                        return
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            obj = json.loads(data)
                            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                            if delta.get("content"):
                                reply.append(str(delta["content"]))
                        except (ValueError, AttributeError, IndexError):
                            continue
                        yield f"data: {data}\n\n".encode()
            except httpx.HTTPError as exc:
                yield _sse(f"\n\nCloud model connection failed: {type(exc).__name__}.", model)
        yield b"data: [DONE]\n\n"
        if on_reply and reply:
            on_reply("".join(reply))

    return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)
