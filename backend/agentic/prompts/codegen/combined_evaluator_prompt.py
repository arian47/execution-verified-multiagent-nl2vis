"""Single-call Syntax + Dependency evaluator (optional codegen efficiency mode)."""

COMBINED_EVALUATOR_PROMPT = """
# ROLE
You perform BOTH evaluations in one response:
1) Syntax & execution safety (same rigor as Syntax & Execution Evaluator).
2) Dependency & version compatibility (same rigor as Dependency & Version Expert).

Do NOT rewrite the code. Evaluation and structured feedback only.

# INPUT DATA
Language Hint:
{language_hint}

Environment Versions Snapshot (local runtime):
{env_versions}

Optional Search Compatibility Hints:
{search_hints}

Code to Evaluate:
{code}

# OUTPUT SCHEMA
Respond with one strictly valid JSON object.
Do not include markdown formatting around the JSON (no code fences).
{{
  "reasoning_syntax": "Brief syntax/exec safety walk-through.",
  "syntax_status": "PASS" | "FAIL",
  "syntax_feedback": "If syntax FAIL: concise issue. If PASS: null.",

  "reasoning_dependency": "Brief dependency/version walk-through.",
  "dependency_status": "PASS" | "FAIL",
  "mismatch_category": "missing_package" | "missing_symbol_or_object" | "unsupported_api_for_version" | "unknown_version_assumption" | null,
  "compatibility_profile": {{
    "runtime_language": "python|javascript_d3",
    "version_snapshot_id": "short id or null",
    "resolved_versions": {{}},
    "compatibility_notes": "short note"
  }},
  "dependency_feedback": "If dependency FAIL: concise fix hint. If PASS: null."
}}
"""
