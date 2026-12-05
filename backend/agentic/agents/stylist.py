"""
Stylist Agent Module

The Stylist Agent defines visual styling rules for the generated visualization.
It works with the Planner to ensure the output follows design best practices
and matches the user's aesthetic preferences.

The agent considers:
    - Color schemes and palettes
    - Typography and text styling
    - Layout and spacing
    - Animation and transitions
    - Accessibility considerations

Class:
    StylistAgent: Main agent class for style generation

Agent Name:
    "stylist"
"""
import copy
import json
import logging

from .base import BaseAgent
from agentic.core.config import get_agent_config, get_codegen_structured_json_response
from agentic.prompts.sequence.stylist_agent_prompt import STYLIST_PROMPT
from agent_framework.utils.provider_schema import build_json_schema_kwargs
from agent_framework.utils.json_schemas import STYLIST_AGENT_JSON_SCHEMA
from common.text_coerce import coerce_llm_text

logger = logging.getLogger(__name__)


class StylistAgent(BaseAgent):
    """
    Dictates visual styling rules based on the goal and plan.

    The Stylist creates a comprehensive style guide that WorkerCoder will
    follow when implementing the visualization.
    """

    @property
    def agent_name(self) -> str:
        return "stylist"

    def _stylist_structured_kwargs(self, provider: str, *, streaming: bool = False) -> dict:
        if not get_codegen_structured_json_response():
            return {}
        prov = (provider or "").strip().lower()
        return build_json_schema_kwargs(
            prov,
            copy.deepcopy(STYLIST_AGENT_JSON_SCHEMA),
            schema_name="stylist_agent",
            streaming=streaming,
        )

    def run(
        self,
        goal: str,
        plan: str,
        retriever_examples: list[dict]=[],
        provider: str=None,
        model_override: str=None,
        stream_callback=None,
    ) -> dict:
        """
        Creates the styling guide.

        Args:
            goal: The structured goal from the SummarizerAgent
            plan: The architectural plan from the PlannerAgent
            retriever_examples: Optional examples/context (legacy RetrieverAgent slot;
                name kept for prompts — often empty)
            provider: Optional LLM provider override
            model_override: Optional model name override
            stream_callback: Optional callback for streaming responses

        Returns:
            Parsed styling guide dict with keys: reasoning, styling_guide
        """
        prompt = STYLIST_PROMPT.format(
            goal=goal,
            plan=plan,
            retriever_examples=retriever_examples or "None",
        )

        cfg = get_agent_config(self.agent_name)
        resolved_provider = (provider or cfg.get("provider") or "minimax").strip().lower()
        skw = self._stylist_structured_kwargs(
            resolved_provider,
            streaming=stream_callback is not None,
        )

        try:
            raw_response = self._call_llm(
                prompt,
                provider=provider,
                model_override=model_override,
                stream_callback=stream_callback,
                **skw,
            ).strip()
        except Exception as e:
            logger.error("LLM error in StylistAgent: %s", e)
            payload = {
                "reasoning": "",
                "styling_guide": (
                    "High-contrast palette, readable font sizes, comfortable padding, clear hierarchy."
                ),
            }
            return self._build_envelope(
                status="error",
                payload=payload,
                reasoning="",
                error=str(e),
                legacy_fields=payload,
            )

        try:
            parsed = self._parse_llm_json(raw_response)
            if not isinstance(parsed, dict):
                raise json.JSONDecodeError("Expected JSON object", raw_response, 0)
            self._emit_reasoning_stream(parsed, stream_callback)
            self._coerce_parsed_text_fields(parsed, "reasoning", "styling_guide")
            payload = {
                "reasoning": coerce_llm_text(parsed.get("reasoning", "")),
                "styling_guide": coerce_llm_text(parsed.get("styling_guide", "")),
            }
            return self._build_envelope(
                status="ok",
                payload=payload,
                reasoning=payload["reasoning"],
                legacy_fields=payload,
            )

        except json.JSONDecodeError as e:
            logger.warning("Could not parse StylistAgent JSON response: %s", e)
            if get_codegen_structured_json_response() and raw_response:
                repair = (
                    "Return ONE valid JSON object only with keys reasoning and styling_guide. "
                    "Fix invalid JSON (close strings, escape double quotes). No markdown fences.\n\n"
                    f"Parse error: {str(e)[:280]}\n\nTruncated broken output:\n{raw_response[:4500]}"
                )
                try:
                    raw_response = self._call_llm(
                        repair,
                        provider=provider,
                        model_override=model_override,
                        stream_callback=stream_callback,
                        **skw,
                    ).strip()
                    parsed = self._parse_llm_json(raw_response)
                    if isinstance(parsed, dict):
                        self._emit_reasoning_stream(parsed, stream_callback)
                        self._coerce_parsed_text_fields(parsed, "reasoning", "styling_guide")
                        payload = {
                            "reasoning": coerce_llm_text(parsed.get("reasoning", "")),
                            "styling_guide": coerce_llm_text(parsed.get("styling_guide", "")),
                        }
                        return self._build_envelope(
                            status="ok",
                            payload=payload,
                            reasoning=payload["reasoning"],
                            legacy_fields=payload,
                        )
                except Exception as e2:
                    logger.warning("Stylist structured repair retry failed: %s", e2)
            payload = {
                "reasoning": "",
                "styling_guide": (
                    "High-contrast palette, readable font sizes (>=12px body), comfortable spacing, "
                    "clear axis labels and legend."
                ),
                "raw_response": raw_response,
            }
            return self._build_envelope(
                status="fallback",
                payload=payload,
                reasoning="",
                error=str(e),
                legacy_fields=payload,
            )