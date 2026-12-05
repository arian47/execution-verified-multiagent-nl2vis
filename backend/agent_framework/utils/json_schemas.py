"""
JSON Schemas for provider-native structured output (Gemini ``response_json_schema``,
MiniMax / OpenAI-compatible ``response_format``, etc.).

Used when ``pipeline.codegen_structured_json_response`` is true for WorkerCoder.
"""

# Plan-first pass: no program body, only file routing metadata.
VISUALIZATION_PLAN_ONLY_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "string",
            "maxLength": 400,
            "description": "2–3 short sentences only; no code or fences.",
        },
        "target_file": {
            "type": "string",
            "description": "Bare output filename, e.g. viz.html or viz.py",
        },
        "visualization_language": {
            "type": "string",
            "enum": ["html", "python"],
        },
        "input_filename": {
            "type": "string",
            "description": "Primary dataset CSV name or empty if none",
        },
        "body_transport_preference": {
            "type": "string",
            "enum": ["inline", "fence_follows"],
        },
    },
    "required": ["reasoning", "target_file", "visualization_language"],
    "additionalProperties": False,
}

# Full patch JSON (metadata + body fields as strings; transport hints optional).
LOGIC_IMPLEMENTER_PATCHES_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "string",
            "maxLength": 400,
            "description": "2–3 short sentences only; planning only, no program body.",
        },
        "patches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "input_filename": {"type": "string"},
                    "target_file": {"type": "string"},
                    "search_block": {"type": "string"},
                    "replace_block": {
                        "type": "string",
                        "description": (
                            "Patch body or full file when search_block empty: executable source only; "
                            "no preamble prose, no ``` fences inside this string unless using "
                            "marker+fence transport outside JSON."
                        ),
                    },
                    "body_transport": {"type": "string", "enum": ["inline", "fence_follows"]},
                },
                "required": ["target_file", "search_block", "replace_block"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["reasoning", "patches"],
    "additionalProperties": False,
}

# Single-channel visualization body (no patches array; no fence-follows marker).
# Schema descriptions are part of the contract for provider-native structured output
# (Gemini / MiniMax json_schema): they steer the model away from preambles inside strings.
LOGIC_IMPLEMENTER_FULL_FILE_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "string",
            "maxLength": 400,
            "description": (
                "2–3 short sentences only (max 400 characters). Core decision only; "
                "no chart/HTML/Python details or markdown fences. Put the program in full_source."
            ),
        },
        "target_file": {
            "type": "string",
            "description": "Bare output filename, e.g. viz.html or viz.py",
        },
        "visualization_language": {
            "type": "string",
            "enum": ["html", "python"],
        },
        "full_source": {
            "type": "string",
            "minLength": 8,
            "maxLength": 500000,
            "description": (
                "ONLY the exact file bytes as saved to disk: for visualization_language=python, "
                "raw Python (may start with comments/imports/def/class); for html, a full HTML5 "
                "document beginning with <!DOCTYPE html> or <html. "
                "FORBIDDEN inside this string: triple-backtick markdown fences, phrases like "
                "'Here is', 'Below is', 'Step 1', tutorial prose, or duplicate JSON. "
                "No characters before the first line of real source except optional leading newlines."
            ),
        },
    },
    "required": ["reasoning", "target_file", "visualization_language", "full_source"],
    "additionalProperties": False,
}

# Orchestrator decomposition: a flat list of worker tasks (reasoning first, shallow nesting).
ORCHESTRATOR_PLAN_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "string",
            "maxLength": 600,
            "description": (
                "Brief decomposition rationale (2-4 sentences). No code. State whether "
                "the task is a single self-contained file or genuinely needs multiple files."
            ),
        },
        "target_language": {
            "type": "string",
            "enum": ["python", "javascript"],
            "description": "Primary language for the deliverable (javascript covers HTML/D3/JS).",
        },
        "tasks": {
            "type": "array",
            "description": (
                "One task per file to generate. Prefer ONE task for a single self-contained "
                "visualization; only split when the deliverable truly spans multiple files."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string", "description": "Short unique id, e.g. task_1."},
                    "description": {
                        "type": "string",
                        "maxLength": 600,
                        "description": "Explicit deliverable for this file (what it must contain).",
                    },
                    "target_file": {
                        "type": "string",
                        "description": "Bare output filename, e.g. viz.py or index.html.",
                    },
                    "language": {
                        "type": "string",
                        "enum": ["python", "javascript"],
                    },
                },
                "required": ["task_id", "description", "target_file", "language"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["reasoning", "target_language", "tasks"],
    "additionalProperties": False,
}

# Custom metadata probing: single-channel Python script (no patch marker, no trailing fences).
METADATA_SCRIPT_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "string",
            "maxLength": 400,
            "description": "2–3 short sentences only; rationale for the extraction approach.",
        },
        "script_source": {
            "type": "string",
            "minLength": 1,
            "maxLength": 200000,
            "description": (
                "Complete UTF-8 Python script only: read sys.argv[1], print one JSON line. "
                "No markdown fences, no preamble prose inside this string."
            ),
        },
    },
    "required": ["reasoning", "script_source"],
    "additionalProperties": False,
}

# Stylist agent: short JSON for pipeline consumption (same structured stack as codegen when enabled).
STYLIST_AGENT_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "string",
            "maxLength": 400,
            "description": "2–3 short sentences only; how you refined the style guide.",
        },
        "styling_guide": {"type": "string"},
    },
    "required": ["reasoning", "styling_guide"],
    "additionalProperties": False,
}

# Chat agent: separate prose from executable artifact (provider structured output when enabled).
CHAT_AGENT_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "string",
            "maxLength": 400,
            "description": (
                "2–3 short sentences only. No markdown fences; do not paste executable "
                "source here—use the code field."
            ),
        },
        "response": {
            "type": "string",
            "maxLength": 120000,
            "description": (
                "Natural-language answer only. No markdown code fences (no ```). "
                "If code is non-null, do not duplicate that program here—at most one short "
                "sentence or an empty string."
            ),
        },
        "code": {
            "anyOf": [
                {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 500000,
                    "description": (
                        "Executable artifact only: raw Python, or full HTML document string "
                        "(D3 in page), as would be saved to a single file. No fences, no preamble "
                        "inside this string. Null if no code."
                    ),
                },
                {"type": "null"},
            ],
            "description": "Executable program or null.",
        },
        "programming_languages": {
            "anyOf": [
                {"type": "string", "maxLength": 200},
                {"type": "null"},
            ],
            "description": "e.g. python, javascript, html when code is set; else null.",
        },
    },
    "required": ["reasoning", "response", "code", "programming_languages"],
    "additionalProperties": False,
}
