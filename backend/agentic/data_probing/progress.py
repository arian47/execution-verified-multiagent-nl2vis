"""Pipeline progress/status helpers for custom metadata probing."""

from __future__ import annotations

from typing import Callable, Optional


def emit_probe_progress(
    message: str,
    *,
    stream_callback: Optional[Callable[[str], None]] = None,
    on_status: Optional[Callable[..., None]] = None,
    status_agent: str = "custom_data_probing",
) -> None:
    del stream_callback
    if on_status:
        try:
            on_status(message, agent=status_agent)
        except TypeError:
            on_status(message)
