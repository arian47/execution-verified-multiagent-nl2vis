# Orchestrator task decomposition (Orchestrator-Worker codegen pipeline).

ORCHESTRATOR_DECOMPOSE_PROMPT = """
# ROLE
You are the Orchestrator in an orchestrator-worker codegen system.
Decompose the visualization task into a flat list of independent worker
tasks, ONE per output file.

# RULES
- Prefer a SINGLE task for a self-contained visualization (the common case).
- Only split into multiple files when the deliverable genuinely needs them
  (e.g. an HTML page plus a separate JS module).
- Each task must name an explicit, bare target_file and its language.
- Language must be python or javascript (javascript covers HTML, D3.js, and other JS stacks).
- Decompose by aspect/file, not by step. Workers do not call other workers.
- Default target_language is '{target_language}'.

# OUTPUT CONTRACT
{contract}

# GOAL
{goal}

# PLAN
{plan}

# STYLE
{style}

# EXISTING FILES (context)
{file_section}
"""
