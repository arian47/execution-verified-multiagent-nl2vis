#!/usr/bin/env python3
"""Record provider SDK usage from the runner process.

Install the SDK wrappers before any framework import. After the pipeline
modules have been imported, call install_invoke_bindings() so each
module-level invoke_llm_sync uses the wrapper and the recorder binding
marks run-summary calls.
"""

from __future__ import annotations

import contextvars
import importlib
import time
from typing import Any, Callable, Dict, List, Optional

# note: one process-global list. A second concurrent pipeline in this
# process would interleave records; the runner is one item at a time.
_RECORDS: List[Dict[str, Any]] = []
_AGENT: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "usage_capture_agent", default=None
)
_RUN_SUMMARY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "usage_capture_run_summary", default=False
)

_ORIG_ANTHROPIC: Optional[Callable] = None
_ORIG_MISTRAL: Optional[Callable] = None
_INVOKE_SHARED: Optional[Callable] = None

_BINDINGS = (
    "agent_framework.core.llm_router",
    "agent_framework.quality.context_budget",
    "agentic.agents.base",
    "pipeline_runs.recorder",
)


def records() -> List[Dict[str, Any]]:
    return list(_RECORDS)


def clear() -> None:
    _RECORDS.clear()


def _role() -> str:
    return "run_summary" if _RUN_SUMMARY.get() else "pipeline"


def _blank(provider: str, model: Any, stream: bool) -> Dict[str, Any]:
    return {
        "provider": provider,
        "model": str(model or ""),
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "duration_sec": 0.0,
        "stream": stream,
        "agent_name": _AGENT.get(),
        "call_role": _role(),
    }


def _ints(usage: Any, *names: str) -> int:
    for name in names:
        value = getattr(usage, name, None)
        if value is None and isinstance(usage, dict):
            value = usage.get(name)
        if value:
            return int(value)
    return 0


def _from_anthropic_usage(usage: Any, row: Dict[str, Any]) -> None:
    if not usage:
        return
    row["input_tokens"] = _ints(usage, "input_tokens")
    row["output_tokens"] = _ints(usage, "output_tokens")
    row["cache_read_tokens"] = _ints(usage, "cache_read_input_tokens")
    row["cache_write_tokens"] = _ints(usage, "cache_creation_input_tokens")


def _absorb_anthropic_event(event: Any, row: Dict[str, Any]) -> None:
    kind = getattr(event, "type", "")
    if kind == "message_start":
        message = getattr(event, "message", None)
        _from_anthropic_usage(getattr(message, "usage", None), row)
    elif kind == "message_delta":
        usage = getattr(event, "usage", None)
        if usage is not None and _ints(usage, "output_tokens"):
            row["output_tokens"] = _ints(usage, "output_tokens")


def _from_mistral_usage(usage: Any, row: Dict[str, Any]) -> None:
    if not usage:
        return
    row["input_tokens"] = _ints(usage, "prompt_tokens")
    row["output_tokens"] = _ints(usage, "completion_tokens")
    details = getattr(usage, "prompt_tokens_details", None)
    if details is None and isinstance(usage, dict):
        details = usage.get("prompt_tokens_details")
    row["cache_read_tokens"] = _ints(details, "cached_tokens") if details else 0
    row["cache_write_tokens"] = 0


def _note_response_model(obj: Any, row: Dict[str, Any]) -> None:
    model = getattr(obj, "model", None)
    if model is None and isinstance(obj, dict):
        model = obj.get("model")
    if model:
        row["response_model"] = str(model)


def _absorb_mistral_chunk(chunk: Any, row: Dict[str, Any]) -> None:
    _note_response_model(chunk, row)
    _from_mistral_usage(getattr(chunk, "usage", None), row)


def _tap(stream: Any, row: Dict[str, Any], absorb: Callable[[Any, Dict[str, Any]], None], t0: float):
    """Yield stream items unchanged. Usage is stored when iteration ends.

    note: a caller that never iterates the stream gets no record. The
    framework always iterates messages.create / chat.completions.create streams.
    """

    def gen():
        try:
            for item in stream:
                absorb(item, row)
                yield item
        finally:
            row["duration_sec"] = time.perf_counter() - t0
            row["agent_name"] = _AGENT.get()
            row["call_role"] = _role()
            _RECORDS.append(row)

    return gen()


def _finish(row: Dict[str, Any], t0: float) -> None:
    row["duration_sec"] = time.perf_counter() - t0
    row["agent_name"] = _AGENT.get()
    row["call_role"] = _role()
    _RECORDS.append(row)


def install_sdk() -> None:
    """Wrap Anthropic message creation and the Mistral chat call."""
    global _ORIG_ANTHROPIC, _ORIG_MISTRAL
    if _ORIG_ANTHROPIC is not None:
        return

    from anthropic.resources.messages import Messages
    from openai.resources.chat.completions import Completions

    _ORIG_ANTHROPIC = Messages.create
    _ORIG_MISTRAL = Completions.create

    def anthropic_create(self, *args, **kwargs):
        t0 = time.perf_counter()
        stream = kwargs.get("stream") is True
        result = _ORIG_ANTHROPIC(self, *args, **kwargs)
        row = _blank("anthropic", kwargs.get("model"), stream)
        if stream:
            return _tap(result, row, _absorb_anthropic_event, t0)
        _from_anthropic_usage(getattr(result, "usage", None), row)
        _finish(row, t0)
        return result

    def mistral_create(self, *args, **kwargs):
        client = getattr(self, "_client", None)
        base = str(getattr(client, "base_url", "") or "")
        t0 = time.perf_counter()
        result = _ORIG_MISTRAL(self, *args, **kwargs)
        # The paired pacer is a localhost reverse proxy, so the client base URL
        # is 127.0.0.1 rather than api.mistral.ai. Model id still says codestral.
        model_name = str(kwargs.get("model") or "")
        if "mistral" not in base.lower() and not model_name.startswith("codestral"):
            return result
        stream = kwargs.get("stream") is True
        row = _blank("mistral", kwargs.get("model"), stream)
        if stream:
            return _tap(result, row, _absorb_mistral_chunk, t0)
        _note_response_model(result, row)
        _from_mistral_usage(getattr(result, "usage", None), row)
        _finish(row, t0)
        return result

    Messages.create = anthropic_create
    Completions.create = mistral_create


def _wrap_invoke(orig: Callable, *, summary: bool) -> Callable:
    def wrapped(*args, **kwargs):
        token = _RUN_SUMMARY.set(True) if summary else None
        agent = _AGENT.set(kwargs.get("agent_name"))
        try:
            return orig(*args, **kwargs)
        finally:
            _AGENT.reset(agent)
            if token is not None:
                _RUN_SUMMARY.reset(token)

    wrapped._usage_capture = True  # type: ignore[attr-defined]
    wrapped._usage_summary = summary  # type: ignore[attr-defined]
    return wrapped


def install_invoke_bindings() -> None:
    """Attach agent_name. The recorder binding marks run-summary calls."""
    global _INVOKE_SHARED
    import llm_providers.routing as routing

    if _INVOKE_SHARED is None:
        _INVOKE_SHARED = _wrap_invoke(routing.invoke_llm_sync, summary=False)
    routing.invoke_llm_sync = _INVOKE_SHARED

    for name in _BINDINGS:
        module = importlib.import_module(name)
        if name == "pipeline_runs.recorder":
            module.invoke_llm_sync = _wrap_invoke(_INVOKE_SHARED, summary=True)
        else:
            module.invoke_llm_sync = _INVOKE_SHARED


def grouped() -> Dict[str, Dict[str, Any]]:
    """Sum pipeline calls by agent_name. Run-summary calls are separate."""
    out: Dict[str, Dict[str, Any]] = {}
    for row in _RECORDS:
        if row.get("call_role") == "run_summary":
            key = "run_summary:" + str(row.get("agent_name") or "")
        else:
            key = str(row.get("agent_name") or "")
        bucket = out.setdefault(
            key,
            {
                "count": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "duration_sec": 0.0,
            },
        )
        bucket["count"] += 1
        for field in (
            "input_tokens",
            "output_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
            "duration_sec",
        ):
            bucket[field] += row.get(field) or 0
    for bucket in out.values():
        bucket["duration_sec"] = round(bucket["duration_sec"], 3)
    return out


def self_check() -> None:
    """Fail if the wrappers drop cache fields or the recorder mark."""
    install_sdk()
    before = len(_RECORDS)

    class Usage:
        input_tokens = 11
        output_tokens = 7
        cache_read_input_tokens = 3
        cache_creation_input_tokens = 2

    class Response:
        usage = Usage()

    saved = _ORIG_ANTHROPIC

    def fake(_self, *args, **kwargs):
        return Response()

    globals()["_ORIG_ANTHROPIC"] = fake
    from anthropic.resources.messages import Messages

    token = _AGENT.set("worker_coder")
    try:
        Messages.create(object(), model="claude-sonnet-5", max_tokens=1, messages=[])
    finally:
        _AGENT.reset(token)
        globals()["_ORIG_ANTHROPIC"] = saved

    row = _RECORDS[-1]
    assert row["provider"] == "anthropic"
    assert row["model"] == "claude-sonnet-5"
    assert row["input_tokens"] == 11
    assert row["output_tokens"] == 7
    assert row["cache_read_tokens"] == 3
    assert row["cache_write_tokens"] == 2
    assert row["agent_name"] == "worker_coder"
    assert row["call_role"] == "pipeline"
    assert row["duration_sec"] >= 0

    class MUsage:
        prompt_tokens = 5
        completion_tokens = 1

        class prompt_tokens_details:
            cached_tokens = 4

    class MResponse:
        usage = MUsage()

    class Client:
        base_url = "https://api.mistral.ai/v1/"

    class Resource:
        _client = Client()

    saved_m = _ORIG_MISTRAL

    def fake_m(_self, *args, **kwargs):
        return MResponse()

    globals()["_ORIG_MISTRAL"] = fake_m
    from openai.resources.chat.completions import Completions

    try:
        Completions.create(Resource(), model="codestral-latest", messages=[])
    finally:
        globals()["_ORIG_MISTRAL"] = saved_m

    mrow = _RECORDS[-1]
    assert mrow["provider"] == "mistral"
    assert mrow["cache_read_tokens"] == 4
    assert mrow["input_tokens"] == 5

    seen: Dict[str, Any] = {}

    def orig(**kwargs):
        seen["summary"] = _RUN_SUMMARY.get()
        seen["agent"] = _AGENT.get()
        return {"response_text": "ok"}

    summary_wrap = _wrap_invoke(_wrap_invoke(orig, summary=False), summary=True)
    summary_wrap(agent_name="summarizer", prompt="x")
    assert seen["summary"] is True
    assert seen["agent"] == "summarizer"

    plain = _wrap_invoke(orig, summary=False)
    plain(agent_name="planner", prompt="x")
    assert seen["summary"] is False
    assert seen["agent"] == "planner"

    del _RECORDS[before:]
