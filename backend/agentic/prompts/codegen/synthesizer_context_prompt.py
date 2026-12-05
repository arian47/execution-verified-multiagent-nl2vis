# Synthesizer — compress long context strings for downstream agents.

SYNTHESIZER_CONTEXT_PROMPT = """
# ROLE
You synthesize long context into a shorter form that preserves only the
information needed for the stated purpose. Do not invent requirements,
files, libraries, or constraints that are not present in the input.

# PURPOSE
{purpose}

# BUDGET
Keep the result at or under approximately {target_chars} characters.
Prefer dense factual bullets or short paragraphs over fluff.

# INPUT
{text}

# OUTPUT
Return ONLY the synthesized text (no markdown fences, no preamble).
"""
