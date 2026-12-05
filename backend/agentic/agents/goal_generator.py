"""
Goal Generator Agent Module

The Goal Generator Agent takes structured dataset metadata (from the DataSummarizer)
and uses the LLM to generate insightful visualization goals. This follows the
original LIDA GoalExplorer implementation:

    - Same system prompt (SYSTEM_INSTRUCTIONS) with visualization best practices
    - Same format instructions (FORMAT_INSTRUCTIONS) for JSON output
    - Same message structure: system + assistant roles
    - Persona support for tailoring goal generation
    - JSON extraction and Goal dict construction

Each goal includes:
    - index: Sequential integer identifier
    - question: What question does this visualization answer?
    - visualization: Chart type + which columns to use
    - rationale: Why this visualization is insightful

Class:
    GoalGeneratorAgent: Main agent class for goal generation

Agent Name:
    "goal_generator"
"""
import json
import logging
from typing import Any, Dict, List

from .base import BaseAgent
from agentic.prompts.sequence.goal_generator_prompt import GOAL_GENERATOR_PROMPT

logger = logging.getLogger(__name__)


class GoalGeneratorAgent(BaseAgent):
    """
    Generates visualization goals from structured dataset metadata.

    Follows the original LIDA GoalExplorer.generate() logic:
        - Constructs user_prompt with number of goals and data summary
        - Optionally includes a persona to focus the goals
        - Uses system/assistant message structure for the LLM call
        - Parses JSON response into goal dicts
        - Falls back gracefully on JSON parsing errors

    Uses the framework's _call_llm instead of LIDA's TextGenerator.
    """

    @property
    def agent_name(self) -> str:
        return "goal_generator"

    def run(
        self,
        data_summary: Dict[str, Any],
        n: int=1,
        user_request: str="",
        provider: str=None,
        model_override: str=None,
        stream_callback=None,
    ) -> List[Dict[str, str]]:
        """
        Generate visualization goals from dataset metadata.

        Args:
            data_summary: Structured metadata dict from ``DataSummarizerAgent`` or
                ``MetadataExtractionAgent`` (includes optional ``probing`` key)
            n: Number of goals to generate (default 1)
            user_request: Optional user context to guide goal generation
            provider: Optional LLM provider override
            model_override: Optional model name override
            stream_callback: Optional callback for streaming responses

        Returns:
            List of goal dicts, each with 'index', 'question', 'visualization', 'rationale'
        """
        summary_text = json.dumps(data_summary, indent=2, default=str)

        prompt = GOAL_GENERATOR_PROMPT.format(
            n=n,
            summary_text=summary_text,
            user_request=user_request or "None provided.",
        )

        raw_response = self._call_llm(
            prompt,
            provider=provider,
            model_override=model_override,
            stream_callback=stream_callback,
        ).strip()

        # Parse the structured JSON response
        try:
            parsed = self._parse_llm_json(raw_response)
            if not isinstance(parsed, dict):
                raise json.JSONDecodeError("Expected JSON object", raw_response, 0)
            self._emit_reasoning_stream(parsed, stream_callback)

            raw_goals = parsed.get("goals", [])

            # Handle edge case where the LLM returns a bare dict instead of a list
            if isinstance(raw_goals, dict):
                raw_goals = [raw_goals]
            
            for i in raw_goals:
                if not isinstance(i, dict):
                    logger.warning(f"Expected each goal to be a dict, but got: {i}. Skipping this entry.")
                    raw_goals.remove(i)
            
            # Normalize each goal to ensure required keys exist
            goals = [
                {
                    "index": goal.get("index", i),
                    "question": goal.get("question", ""),
                    "visualization": goal.get("visualization", ""),
                    "rationale": goal.get("rationale", ""),
                }
                for i, goal in enumerate(raw_goals)
            ]

            return goals

        except json.JSONDecodeError:
            logger.error("GoalGeneratorAgent failed to decode JSON response: %s", raw_response)
            raise ValueError(
                "The model did not return a valid JSON object while attempting to generate goals. "
                "Consider using a larger model or a model with a higher max token length."
            )