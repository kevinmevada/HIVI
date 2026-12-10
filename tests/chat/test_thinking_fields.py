"""Thinking fields sent to llama.cpp must agree with each other and with what the
model's chat template accepts (Qwen4's template raises on any mismatch)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "interfaces" / "hivi-chat"))

import gguf_context  # noqa: E402
from haie.adapters import consistent_thinking  # noqa: E402

QWEN4 = ["xhigh", "high", "low", "off"]


def fix(body, toggle=True, efforts=QWEN4):
    return consistent_thinking(dict(body), toggle=toggle, efforts=efforts)


def test_thinking_off_drops_the_effort():
    body = fix({"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "low"})
    assert "reasoning_effort" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_top_level_switch_counts_when_kwargs_say_nothing():
    assert "reasoning_effort" not in fix({"enable_thinking": False, "reasoning_effort": "none"})


def test_thinking_on_keeps_a_supported_effort():
    body = {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "low"}
    assert fix(body)["reasoning_effort"] == "low"


def test_thinking_on_with_effort_off_drops_the_effort():
    body = {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "off"}
    assert "reasoning_effort" not in fix(body)


def test_unsupported_effort_falls_back_to_template_default():
    assert "reasoning_effort" not in fix({"reasoning_effort": "medium"})


def test_effort_only_models_are_left_alone():
    # gpt-oss style: no on/off switch, no restricted list
    body = {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "low"}
    assert fix(body, toggle=False, efforts=None)["reasoning_effort"] == "low"


def test_effort_list_read_from_template():
    tpl = ("{%- if reasoning_effort is not none and reasoning_effort not in "
           "('xhigh', 'high', 'low', 'off') -%}{{ raise_exception('x') }}{%- endif -%}")
    assert gguf_context.reasoning_efforts(tpl) == QWEN4
    assert gguf_context.reasoning_efforts("{{ reasoning_effort }}") is None
