"""Engine-specific request field filters (llama vs Colibrì)."""
from __future__ import annotations

from typing import Any

from .types import SampleParams


def apply_params_to_body(
    body: dict[str, Any],
    params: SampleParams,
    engine: str | None,
) -> dict[str, Any]:
    """Inject params only where the client left them unset. Explicit client wins."""
    out = dict(body)
    eng = (engine or "").lower()

    def missing(key: str) -> bool:
        return key not in out or out[key] is None

    if missing("temperature"):
        out["temperature"] = params.temperature
    if missing("top_p"):
        out["top_p"] = params.top_p
    if missing("max_tokens"):
        out["max_tokens"] = params.max_tokens

    if eng == "llama":
        if missing("top_k"):
            out["top_k"] = params.top_k
        if params.thinking_budget_tokens > 0 and missing("thinking_budget_tokens"):
            out["thinking_budget_tokens"] = params.thinking_budget_tokens
        if params.reasoning_effort and missing("reasoning_effort"):
            # gpt-oss / reasoning templates; harmless if ignored
            out["reasoning_effort"] = params.reasoning_effort
        if params.enable_thinking is not None:
            kwargs = out.get("chat_template_kwargs")
            kwargs = dict(kwargs) if isinstance(kwargs, dict) else {}
            kwargs.setdefault("enable_thinking", params.enable_thinking)  # client wins
            out["chat_template_kwargs"] = kwargs

    elif eng == "colibri":
        # `coli serve` reads thinking from top-level fields only; chat_template_kwargs
        # is ignored. Left unset, Qwen3.8 thinks at xhigh on every message.
        kwargs = out.get("chat_template_kwargs")
        client_think = kwargs.get("enable_thinking") if isinstance(kwargs, dict) else None
        if missing("enable_thinking"):
            if isinstance(client_think, bool):
                out["enable_thinking"] = client_think  # e.g. the UI's refusal retry
            elif params.enable_thinking is not None:
                out["enable_thinking"] = params.enable_thinking
        if out.get("enable_thinking") is True and missing("reasoning_effort"):
            # Qwen3.8 accepts low|medium|high|xhigh; never send none/minimal with thinking on.
            out["reasoning_effort"] = {"high": "high", "medium": "medium"}.get(
                params.reasoning_effort, "low"
            )

    return out


def consistent_thinking(body: dict[str, Any], *, toggle: bool,
                        efforts: list[str] | None) -> dict[str, Any]:
    """Make a llama.cpp request's thinking fields agree with each other and with
    what the model's chat template accepts. Changes ``body`` in place.

    HAIE, the UI, memory learning and the context fitter each set
    ``enable_thinking`` / ``reasoning_effort`` on their own. Most templates ignore
    a mismatch; strict ones (Qwen4) raise "Conflicting thinking settings" or
    "Unexpected reasoning effort" and the whole reply fails with a 500.

    toggle: the template has an ``enable_thinking`` switch (gguf_context.thinking_kind).
    efforts: the effort values the template accepts, when it lists them.
    """
    effort = body.get("reasoning_effort")
    if effort is None:
        return body
    if toggle:
        kwargs = body.get("chat_template_kwargs")
        think = kwargs.get("enable_thinking") if isinstance(kwargs, dict) else None
        if not isinstance(think, bool):
            think = body.get("enable_thinking") if isinstance(body.get("enable_thinking"), bool) else None
        # The on/off switch is the real decision; the effort only tunes thinking that is on.
        if think is False or (think is True and effort in ("off", "none")):
            body.pop("reasoning_effort", None)
            return body
    if efforts and effort not in efforts:
        body.pop("reasoning_effort", None)   # the template's own default applies
    return body
