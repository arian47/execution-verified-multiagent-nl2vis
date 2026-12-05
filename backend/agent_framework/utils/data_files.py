"""Find data filenames without an extension allowlist."""

from __future__ import annotations

import re

_QUOTED = re.compile(r"""['"]([^'"\s]+)['"]""")
_BULLET = re.compile(r"(?m)^-\s+(\S+)")
_EXT = re.compile(r"^[A-Za-z0-9]+$")


def basename_of(reference: str) -> str:
    """Last path segment, with a query string removed."""
    text = (reference or "").strip()
    if not text or " " in text:
        return ""
    api = re.search(r"/api/file\?path=([^&\s\"']+)", text, re.IGNORECASE)
    if api:
        text = api.group(1)
    text = text.split("?", 1)[0]
    return text.rsplit("/", 1)[-1]


def is_named_file(name: str) -> bool:
    """True when the basename has a stem and an alphanumeric extension."""
    base = basename_of(name)
    if not base or "." not in base:
        return False
    stem, ext = base.rsplit(".", 1)
    return bool(stem) and bool(_EXT.match(ext))


def filenames_in_text(text: str) -> list[str]:
    """Unique basenames from quotes or '- name.ext' lines."""
    found: list[str] = []
    seen: set[str] = set()
    blob = text or ""
    for pattern in (_QUOTED, _BULLET):
        for match in pattern.finditer(blob):
            name = basename_of(match.group(1))
            if is_named_file(name) and name not in seen:
                seen.add(name)
                found.append(name)
    return found
