"""
WorkerCoder prompt variant: Python-only metadata extraction scripts.

Used when ProbingWorker generates code that replaces the legacy data summarizer:
read a tabular file path from sys.argv[1], compute column statistics, print JSON.
"""

METADATA_LOGIC_IMPLEMENTER_PROMPT = """
# ROLE
Generate one standalone **Python** metadata probing script.
The script reads `sys.argv[1]` and prints exactly one JSON object.
Python is the only allowed probing execution language.
If context includes probing snippets in other languages, use them as reference-only and still emit executable Python.

# MUST FOLLOW
1. Keep imports stable and do not shadow module names (`sys`, `json`, `pd`, `pandas`).
2. Use minimal edits from any prior/example structure; avoid unnecessary rewrites.
3. No plotting, no network, no file writes (other than reading the input file path).
4. Output must be executable Python and pass basic syntax checks.

# SCRIPT CONTRACT
- Read input file path from `sys.argv[1]`.
- Support common structured files (CSV/TSV/JSON) when possible, but adapt to dataset type.
- Build a Python dict named `result` that summarizes the dataset in a flexible JSON form.
- Prefer these keys when available: `file_name`, `dataset_description`, `num_rows`, `num_columns`, `field_names`, `fields`.
- Do not force a fixed schema when the dataset does not naturally fit tabular columns.
- End with `print(json.dumps(result, default=str))`.

# OUTPUT FORMAT
Return one valid JSON object with a single patch targeting `extract.py`.
Prefer marker + fenced code:
- Set `replace_block` to `__FULL_FILE_IN_FENCES_BELOW__`
- Provide full code in one trailing ```python fence

Do not place full executable program in escaped JSON strings.

# INPUT DATA
Task goal (natural language):
{goal}

Reference plan / search snippets / context:
{plan}

Styling guide (not used for metadata; may be empty):
{style}

Data / file preview (column names and sample rows — align script with this structure):
{file_context}

Current File Content:
{current_file_content}

Evaluator feedback (if any):
{feedback}

# OUTPUT SCHEMA
Respond with one strictly valid JSON object:
{{
  "reasoning": "Brief and concise reasoning (max 2-3 sentences).",
  "patches": [
    {{
      "input_filename": null,
      "target_file": "extract.py",
      "search_block": "",
      "replace_block": "__FULL_FILE_IN_FENCES_BELOW__"
    }}
  ]
}}
"""

# Used when ``pipeline.codegen_structured_json_response`` is true: one JSON object, full script in script_source.
METADATA_LOGIC_IMPLEMENTER_STRUCTURED_PROMPT = """
# ROLE
Generate one standalone **Python** metadata probing script.
The script reads `sys.argv[1]` and prints exactly one JSON object.
Python is the only allowed probing execution language.

# MUST FOLLOW
1. Keep imports stable and do not shadow module names (`sys`, `json`, `pd`, `pandas`).
2. No plotting, no network, no file writes (other than reading the input file path).
3. Output must be executable Python and pass basic syntax checks.

# SCRIPT CONTRACT
- Read input file path from `sys.argv[1]`.
- Support common structured files (CSV/TSV/JSON) when possible.
- Build a Python dict named `result` that summarizes the dataset in a flexible JSON form.
- Prefer these keys when available: `file_name`, `dataset_description`, `num_rows`, `num_columns`, `field_names`, `fields`.
- End with `print(json.dumps(result, default=str))`.

# OUTPUT CONTRACT (strict — provider JSON schema)
Return **one** JSON object only. No markdown fences. No `__FULL_FILE_IN_FENCES_BELOW__`. No `patches` array.
Keys exactly:
- `reasoning` (string): Keep this brief and concise (max 2-3 sentences).
- `script_source` (string): the **entire** Python program as a JSON string (escape quotes and newlines per JSON rules).

# INPUT DATA
Task goal (natural language):
{goal}

Reference plan / search snippets / context:
{plan}

Styling guide (not used for metadata; may be empty):
{style}

Data / file preview:
{file_context}

Current File Content:
{current_file_content}

Evaluator feedback (if any):
{feedback}
"""
