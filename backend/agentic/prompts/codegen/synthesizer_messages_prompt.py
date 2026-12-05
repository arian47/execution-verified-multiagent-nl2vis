# Synthesizer — compress inter-agent message-bus history for diagnostics.

SYNTHESIZER_MESSAGES_PROMPT = """
# ROLE
You synthesize a log of inter-agent messages into a shorter diagnostic summary.
Preserve: topics, senders, failures, phase changes, merge conflicts, and any
payload facts that matter for debugging. Do not invent events.

# PURPOSE
{purpose}

# BUDGET
Keep the result at or under approximately {target_chars} characters.

# MESSAGES
{messages}

# OUTPUT
Return ONLY the synthesized summary (no markdown fences, no preamble).
"""
