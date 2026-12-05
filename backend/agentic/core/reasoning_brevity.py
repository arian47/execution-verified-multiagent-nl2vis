"""
Shared instructions to cap LLM reasoning/planning verbosity (protect API token budget).
"""

from __future__ import annotations

# Align with transport gate in agent_framework.quality.transport
REASONING_MAX_SENTENCES = 3
REASONING_MAX_CHARS_DEFAULT = 400
REASONING_MAX_CHARS_CODEGEN_JSON = 400

REASONING_BREVITY_BLOCK = """
# REASONING / PLANNING BREVITY (critical — protect API token budget)
- Any `reasoning`, chain-of-thought, or planning field: **2–3 short sentences maximum** (~400 characters).
- Include only core decisions: chart type, target file, dataset columns, or the fix to apply.
- Do **not** repeat the user prompt, write step-by-step essays, or explain library APIs.
- Never paste code, HTML, or markdown fences inside reasoning fields.
- Put all executable output in the designated artifact field (`full_source`, `script_source`, `code`, or a single fenced code block when instructed).
"""

REASONING_BREVITY_FENCE_ADDENDUM = """
CRITICAL OUTPUT (fence mode only):
- Do NOT output JSON objects.
- Do NOT write analysis, planning essays, or chain-of-thought before or after the fence.
- Output ONLY one complete fenced block containing the full runnable program.
"""


def fence_output_addendum_for_profile(profile_id: str) -> str:
    """Profile-specific fence instructions (avoids conflicting python vs html guidance)."""
    if profile_id == "python":
        return (
            REASONING_BREVITY_FENCE_ADDENDUM.strip()
            + "\n- Use a ```python fence only.\n"
            + "- Read data with open('basename.json') or pd.read_json('basename.json'); "
            "never chart titles as paths.\n"
            + "- End with fig.show() (plotly) or plt.show() (matplotlib).\n"
        )
    return (
        REASONING_BREVITY_FENCE_ADDENDUM.strip()
        + "\n- Use a ```html fence only.\n"
        + "- Include <!DOCTYPE html>, <html>, <body>, and <script> tags.\n"
        + "- Load data via d3.json(\"/api/file?path=exact-filename\").\n"
    )

_PHASES_WITH_BREVITY = frozenset(
    {"generation", "probing", "planning", "styling", "routing", "evaluation"}
)


def append_reasoning_brevity(prompt: str, *, phase: str | None = None) -> str:
    """Append the standard brevity block once."""
    if REASONING_BREVITY_BLOCK.strip() in (prompt or ""):
        return prompt
    if phase is not None and phase not in _PHASES_WITH_BREVITY:
        return prompt
    return (prompt or "").rstrip() + "\n\n" + REASONING_BREVITY_BLOCK.strip() + "\n"


def append_fence_only_output(prompt: str) -> str:
    """For non-JSON codegen attempts: forbid prose outside fences."""
    base = append_reasoning_brevity(prompt)
    if REASONING_BREVITY_FENCE_ADDENDUM.strip() in base:
        return base
    return base.rstrip() + "\n\n" + REASONING_BREVITY_FENCE_ADDENDUM.strip() + "\n"
