# Synthesizer — tier-2 LLM merge of conflicting worker diffs.

SYNTHESIZER_MERGE_PROMPT = """
# ROLE
You merge conflicting code edits for a single output file in an
orchestrator-worker codegen pipeline. Produce one coherent, complete file.

# TARGET FILE
{filename}

# LANGUAGE
{language}

# ORIGINAL CONTENT
{original}

# CONFLICTS
{conflicts}

# OUTPUT
Return ONLY the fully merged file source. No markdown fences, no preamble.
"""
