#!/usr/bin/env python3
"""Repository root helper. Every path in scripts and evaluation joins from here."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parent
