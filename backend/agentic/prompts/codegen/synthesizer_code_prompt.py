# Synthesizer — compress source code while retaining runnable essence.

SYNTHESIZER_CODE_PROMPT = """
# ROLE
You synthesize a long program into a shorter form that preserves the core
structure needed for the stated purpose (e.g. verification or continuation).
Do not invent APIs, imports, files, or chart types that are not in the input.
Prefer keeping: imports, data-load paths, chart construction, and fig.show()/
plt.show()/DOM render calls.

# PURPOSE
{purpose}

# LANGUAGE
{language}

# BUDGET
Keep the result at or under approximately {target_chars} characters.

# SOURCE
{source}

# OUTPUT
Return ONLY the synthesized source (or a dense structural summary of it).
No markdown fences, no preamble.
"""
