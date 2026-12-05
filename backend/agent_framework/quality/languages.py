"""Language profiles for codegen quality gates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from agent_framework.utils.language import is_python, normalize_language

LanguageId = Literal["python", "html_js_d3"]


@dataclass(frozen=True)
class LanguageProfile:
    profile_id: LanguageId
    target_file: str
    worker_language: str  # AgentContext.language value: python | javascript
    artifact_label: str


_PROFILES = {
    "python": LanguageProfile(
        profile_id="python",
        target_file="viz.py",
        worker_language="python",
        artifact_label="Python",
    ),
    "html_js_d3": LanguageProfile(
        profile_id="html_js_d3",
        target_file="index.html",
        worker_language="javascript",
        artifact_label="HTML/JS",
    ),
}


def resolve_profile(*, target_language: str) -> LanguageProfile:
    if is_python(target_language):
        return _PROFILES["python"]
    return _PROFILES["html_js_d3"]


def profile_from_worker_language(language: str) -> LanguageProfile:
    return resolve_profile(target_language=normalize_language(language))
