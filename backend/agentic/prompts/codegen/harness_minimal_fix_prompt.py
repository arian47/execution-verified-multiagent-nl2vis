# Appended to execution-repair feedback after the first harness attempt.

HARNESS_MINIMAL_FIX_PROMPT = """
{prior_feedback}

FOCUS (repair round): apply the smallest change that fixes the specific error above. Preserve the parts of the program that already worked; do not rewrite unrelated logic or switch the chart type/library unless that is the cause.
"""
