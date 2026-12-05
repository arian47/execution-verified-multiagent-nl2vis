"""Codegen quality harness — transport, structural, and execution gates."""

from agent_framework.quality.harness import CodegenHarness, HarnessResult
from agent_framework.quality.models import GateResult, QualityReport
from agent_framework.quality.transport import (
    REASONING_MAX_CHARS_FULL_FILE,
    TRANSPORT_EMPTY_FULL_SOURCE,
    TRANSPORT_FENCE_TRANSPORT_DISABLED,
    TRANSPORT_FENCES_IN_FULL_SOURCE,
    TRANSPORT_MISSING_FULL_SOURCE,
    TRANSPORT_REASONING_TOO_LONG,
    TRANSPORT_UNRESOLVED_MARKER,
    format_transport_feedback,
    looks_like_truncated_json,
)

__all__ = [
    "CodegenHarness",
    "GateResult",
    "HarnessResult",
    "QualityReport",
    "REASONING_MAX_CHARS_FULL_FILE",
    "TRANSPORT_EMPTY_FULL_SOURCE",
    "TRANSPORT_FENCE_TRANSPORT_DISABLED",
    "TRANSPORT_FENCES_IN_FULL_SOURCE",
    "TRANSPORT_MISSING_FULL_SOURCE",
    "TRANSPORT_REASONING_TOO_LONG",
    "TRANSPORT_UNRESOLVED_MARKER",
    "format_transport_feedback",
    "looks_like_truncated_json",
]
