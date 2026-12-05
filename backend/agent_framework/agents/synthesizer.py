"""
SynthesizerAgent — multi-method synthesis for the Orchestrator-Worker framework.

Methods:
  - synthesize_context / synthesize_context_fields — prompt context compression
  - synthesize_code — program source compression for verifier/repair
  - synthesize_messages — message-bus / event-log compression
  - synthesize_worker_outputs — multi-worker merge (diff + LLM conflict resolve)
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Sequence, Union

from pydantic import BaseModel, Field

from agent_framework.agents.base_agent import AgentResult, BaseAgent
from agent_framework.core.prompt_registry import create_prompt_registry
from agent_framework.tools.file_system import apply_diff

logger = logging.getLogger(__name__)


class MergeReport(BaseModel):
    success: bool
    resolved_conflicts: List[str] = Field(default_factory=list)
    unresolved_conflicts: List[str] = Field(default_factory=list)
    strategy_used: str = ""
    quality_reports: List[Dict] = Field(default_factory=list)


def head_tail_fallback(text: str, target_chars: int) -> str:
    """Deterministic fallback when synthesizer LLM fails or returns empty."""
    raw = text or ""
    if target_chars <= 0 or len(raw) <= target_chars:
        return raw
    head = int(target_chars * 0.4)
    tail = target_chars - head
    if head < 1 or tail < 1:
        return raw[:target_chars]
    return raw[:head].rstrip() + "\n...\n" + raw[-tail:].lstrip()


class SynthesizerAgent(BaseAgent):
    """
    Flexible synthesizer used across the framework.

    Extensible: add new synthesize_* methods as call sites need them.
    """

    def __init__(
        self,
        *,
        deliver_partial: bool = False,
        prefer_shippable_worker: bool = False,
    ) -> None:
        self.deliver_partial = deliver_partial
        self.prefer_shippable_worker = prefer_shippable_worker
        self.registry = create_prompt_registry(load_legacy=True)

    @property
    def agent_name(self) -> str:
        return "synthesizer"

    # ── Context (strings / prompt fields) ─────────────────────────────

    async def synthesize_context(
        self,
        text: str,
        *,
        purpose: str,
        target_chars: int,
        stream_callback=None,
    ) -> str:
        raw = text or ""
        if target_chars <= 0 or len(raw) <= target_chars:
            return raw

        prompt = self.registry.render(
            "synthesizer_context",
            purpose=purpose or "Retain core facts for downstream codegen.",
            target_chars=str(target_chars),
            text=raw,
        )
        try:
            out = await self.call_llm(prompt, stream_callback=stream_callback)
            synthesized = (out.get("response_text") or "").strip()
            if not synthesized:
                logger.warning(
                    "synthesize_context returned empty; using head/tail fallback."
                )
                return head_tail_fallback(raw, target_chars)
            if len(synthesized) > target_chars * 2:
                return head_tail_fallback(synthesized, target_chars * 2)
            return synthesized
        except Exception:
            logger.exception("synthesize_context LLM failed; using head/tail fallback.")
            return head_tail_fallback(raw, target_chars)

    async def synthesize_context_fields(
        self,
        fields: Dict[str, str],
        *,
        budgets: Dict[str, int],
        purpose: str,
        stream_callback=None,
    ) -> Dict[str, str]:
        result: Dict[str, str] = {}
        for key, value in fields.items():
            budget = budgets.get(key)
            if budget is None:
                result[key] = value or ""
                continue
            result[key] = await self.synthesize_context(
                value or "",
                purpose=f"{purpose} (field={key})",
                target_chars=budget,
                stream_callback=stream_callback,
            )
        return result

    # ── Code (program source) ─────────────────────────────────────────

    async def synthesize_code(
        self,
        source: str,
        *,
        purpose: str,
        target_chars: int,
        language: str = "python",
        stream_callback=None,
    ) -> str:
        raw = source or ""
        if target_chars <= 0 or len(raw) <= target_chars:
            return raw

        prompt = self.registry.render(
            "synthesizer_code",
            purpose=purpose or "Retain core program structure for downstream use.",
            target_chars=str(target_chars),
            language=language or "python",
            source=raw,
        )
        try:
            out = await self.call_llm(prompt, stream_callback=stream_callback)
            synthesized = (out.get("response_text") or "").strip()
            if not synthesized:
                logger.warning(
                    "synthesize_code returned empty; using head/tail fallback."
                )
                return head_tail_fallback(raw, target_chars)
            if len(synthesized) > target_chars * 2:
                return head_tail_fallback(synthesized, target_chars * 2)
            return synthesized
        except Exception:
            logger.exception("synthesize_code LLM failed; using head/tail fallback.")
            return head_tail_fallback(raw, target_chars)

    # ── Messages (bus history / event logs) ────────────────────────────

    @staticmethod
    def _format_messages_for_synthesis(
        messages: Sequence[Union[str, Dict[str, Any], Any]],
    ) -> str:
        lines: List[str] = []
        for i, msg in enumerate(messages):
            if msg is None:
                continue
            if isinstance(msg, str):
                lines.append(f"[{i}] {msg}")
                continue
            if hasattr(msg, "model_dump"):
                try:
                    data = msg.model_dump()
                except Exception:
                    data = {"repr": str(msg)}
            elif isinstance(msg, dict):
                data = msg
            else:
                data = {"repr": str(msg)}
            topic = data.get("topic", "")
            sender = data.get("sender", "")
            payload = data.get("payload", data)
            try:
                payload_s = json.dumps(payload, default=str, ensure_ascii=False)
            except Exception:
                payload_s = str(payload)
            lines.append(f"[{i}] topic={topic} sender={sender} payload={payload_s}")
        return "\n".join(lines)

    async def synthesize_messages(
        self,
        messages: Sequence[Union[str, Dict[str, Any], Any]],
        *,
        purpose: str = "Summarize inter-agent message history for diagnostics.",
        target_chars: int = 2000,
        stream_callback=None,
    ) -> str:
        """
        Compress a list of AgentMessage-like objects (or dicts/strings) into
        a diagnostic summary without naive list/string slicing of the log.
        """
        formatted = self._format_messages_for_synthesis(messages)
        if not formatted:
            return ""
        if target_chars <= 0 or len(formatted) <= target_chars:
            return formatted

        prompt = self.registry.render(
            "synthesizer_messages",
            purpose=purpose or "Summarize inter-agent message history for diagnostics.",
            target_chars=str(target_chars),
            messages=formatted,
        )
        try:
            out = await self.call_llm(prompt, stream_callback=stream_callback)
            synthesized = (out.get("response_text") or "").strip()
            if not synthesized:
                logger.warning(
                    "synthesize_messages returned empty; using head/tail fallback."
                )
                return head_tail_fallback(formatted, target_chars)
            if len(synthesized) > target_chars * 2:
                return head_tail_fallback(synthesized, target_chars * 2)
            return synthesized
        except Exception:
            logger.exception(
                "synthesize_messages LLM failed; using head/tail fallback."
            )
            return head_tail_fallback(formatted, target_chars)

    # ── Worker merge ──────────────────────────────────────────────────

    async def synthesize_worker_outputs(
        self,
        worker_results: List[AgentResult],
        initial_file_contents: Dict[str, str],
        target_language: str,
    ) -> tuple[Dict[str, str], MergeReport]:
        if self.prefer_shippable_worker and len(worker_results) > 1:
            shippable = [r for r in worker_results if r.status == "success"]
            if len(shippable) == 1:
                worker_results = shippable
            elif shippable:
                worker_results = shippable[:1]

        merged_contents = dict(initial_file_contents)
        resolved: List[str] = []
        unresolved: List[str] = []
        quality_reports: List[Dict] = []

        if len(worker_results) == 1:
            res = worker_results[0]
            if res.quality_report:
                quality_reports.append(res.quality_report)

            for fname, content in (res.outputs or {}).items():
                if content and content.strip():
                    merged_contents[fname] = content

            if res.status == "success" and merged_contents:
                return merged_contents, MergeReport(
                    success=True,
                    resolved_conflicts=resolved,
                    unresolved_conflicts=unresolved,
                    strategy_used="tier1_full_replace",
                    quality_reports=quality_reports,
                )

            if res.status == "partial" and merged_contents and self.deliver_partial:
                unresolved.append(
                    f"Worker {res.agent_id} partial: {res.error or 'quality harness'}"
                )
                return merged_contents, MergeReport(
                    success=False,
                    resolved_conflicts=resolved,
                    unresolved_conflicts=unresolved,
                    strategy_used="tier1_partial_preserved",
                    quality_reports=quality_reports,
                )

            unresolved.append(f"Worker {res.agent_id} failed: {res.error}")
            return merged_contents, MergeReport(
                success=False,
                resolved_conflicts=resolved,
                unresolved_conflicts=unresolved,
                strategy_used="none",
                quality_reports=quality_reports,
            )

        for res in worker_results:
            if res.quality_report:
                quality_reports.append(res.quality_report)
            if res.status != "success":
                unresolved.append(f"Worker {res.agent_id} failed.")
                continue

            for diff in res.diffs:
                fname = diff.target_file
                orig = merged_contents.get(fname, "")
                merge_res = apply_diff(fname, orig, diff)
                if merge_res.success:
                    merged_contents[fname] = merge_res.merged_code
                    resolved.append(f"Applied diff to {fname} successfully.")
                else:
                    unresolved.extend(merge_res.conflicts)

        strategy = "tier1_optimistic"

        if unresolved:
            strategy = "tier2_llm_semantic"

            async def _llm_merge(fname: str, orig_content: str, confs: List[str]):
                conflicts_block = "\n".join(f"- {c}" for c in confs)
                prompt = self.registry.render(
                    "synthesizer_merge",
                    filename=fname,
                    language=target_language or "python",
                    original=orig_content or "(empty)",
                    conflicts=conflicts_block,
                )
                try:
                    res = await self.call_llm(prompt)
                    merged = res.get("response_text", "")
                    from agent_framework.utils.code_extraction import pick_best_code_fence

                    extracted = pick_best_code_fence(
                        merged, prefer_python=(target_language == "python")
                    )
                    return extracted if extracted else merged
                except Exception as e:
                    logger.error("LLM Merge failed: %s", e)
                    return None

            for fname in {diff.target_file for res in worker_results for diff in res.diffs}:
                file_confs = [c for c in unresolved if fname in c]
                if file_confs:
                    merged = await _llm_merge(
                        fname, merged_contents.get(fname, ""), file_confs
                    )
                    if merged:
                        merged_contents[fname] = merged
                        unresolved = [u for u in unresolved if u not in file_confs]
                        resolved.extend(file_confs)
                    else:
                        unresolved.append(
                            f"MERGE_FAILED: LLM merge could not resolve conflicts in {fname}."
                        )

        if unresolved:
            strategy = "tier3_sequential_lock_required"

        return merged_contents, MergeReport(
            success=len(unresolved) == 0 and bool(merged_contents),
            resolved_conflicts=resolved,
            unresolved_conflicts=unresolved,
            strategy_used=strategy,
            quality_reports=quality_reports,
        )

    # Backward-compatible alias for callers not yet renamed.
    async def synthesize(
        self,
        worker_results: List[AgentResult],
        initial_file_contents: Dict[str, str],
        target_language: str,
    ) -> tuple[Dict[str, str], MergeReport]:
        return await self.synthesize_worker_outputs(
            worker_results, initial_file_contents, target_language
        )
