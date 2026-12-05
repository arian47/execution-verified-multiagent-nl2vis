"""
PlannerAgent Module

Reads the generated goal, user request, attached files, and few-shot examples,
then outputs a detailed step-by-step architectural blueprint for WorkerCoder
and the stylist agent to build the data visualization.
"""
import json
import logging

from .base import BaseAgent, parse_first_json_object
from agentic.prompts.sequence.planner_agent_prompt import PLANNER_PROMPT
from common.text_coerce import coerce_llm_text

logger = logging.getLogger(__name__)


def _fallback_plan(note: str = "") -> dict:
    """Minimal JSON-shaped plan when LLM output is missing or invalid."""
    msg = (note or "").strip()
    return {
        "reasoning": f"Fallback plan (restore codegen instructions). {msg}".strip(),
        "visualization_library": "D3.js embedded in a single HTML document",
        "codegen_instructions": (
            "Deliver one self-contained HTML file with embedded JavaScript (D3 or vanilla) that "
            "parses the uploaded data file by exact filename from the working directory, builds "
            "column types appropriately, and renders one primary chart (bar, line, or scatter) "
            "with title, labeled axes, and legend."
        ),
        "stylist_instructions": (
            "Light theme, generous padding, accessible contrast, legible font sizes."
        ),
    }


class PlannerAgent(BaseAgent):
    """
    The Planner Agent reads the user request and outputs a highly detailed,
    step-by-step architectural blueprint for building the data visualization.
    """

    @property
    def agent_name(self) -> str:
        return "planner"

    def run(
        self,
        generated_goal: str,
        user_request: str="",
        files: str="",
        examples: list[dict]=[],
        provider: str=None,
        model_override: str=None,
        stream_callback=None,
    ) -> dict:
        """
        Generate an execution plan based on the goal.

        Returns:
            Parsed execution plan dict with keys: reasoning, visualization_library,
            codegen_instructions, stylist_instructions
        """
        prompt = PLANNER_PROMPT.format(
            generated_goal=generated_goal,
            user_request=user_request or "None",
            files=files or "None",
            examples=json.dumps(examples, indent=2) if examples else "None",
        )

        try:
            raw_response = self._call_llm(
                prompt,
                provider=provider,
                model_override=model_override,
                stream_callback=stream_callback,
            ).strip()

        except Exception as e:
            logger.error("LLM error in PlannerAgent: %s", e)
            fb = _fallback_plan(str(e))
            return self._build_envelope(
                status="error",
                payload=fb,
                reasoning=fb.get("reasoning", ""),
                error=str(e),
                legacy_fields=fb,
            )

        try:
            try:
                parsed = self._parse_llm_json(raw_response)
            except json.JSONDecodeError as parse_err:
                parsed = parse_first_json_object(raw_response)
                if not isinstance(parsed, dict):
                    raise parse_err
                logger.info("PlannerAgent: recovered via parse_first_json_object after fenced JSON failed.")
            if not isinstance(parsed, dict):
                raise json.JSONDecodeError("Expected JSON object", raw_response, 0)
            self._emit_reasoning_stream(parsed, stream_callback)
            self._coerce_parsed_text_fields(
                parsed,
                "reasoning",
                "codegen_instructions",
                "stylist_instructions",
                "visualization_library",
            )
            base = _fallback_plan()
            base.update(parsed)
            if not coerce_llm_text(base.get("codegen_instructions")):
                base["codegen_instructions"] = _fallback_plan()["codegen_instructions"]
            if not coerce_llm_text(base.get("stylist_instructions")):
                base["stylist_instructions"] = _fallback_plan()["stylist_instructions"]
            return self._build_envelope(
                status="ok",
                payload=base,
                reasoning=coerce_llm_text(base.get("reasoning")),
                legacy_fields=base,
            )

        except json.JSONDecodeError as e:
            logger.warning("Could not parse PlannerAgent JSON response: %s", e)
            fb = _fallback_plan(str(e))
            fb["raw_response"] = raw_response
            return self._build_envelope(
                status="fallback",
                payload=fb,
                reasoning=fb.get("reasoning", ""),
                error=str(e),
                legacy_fields=fb,
            )
