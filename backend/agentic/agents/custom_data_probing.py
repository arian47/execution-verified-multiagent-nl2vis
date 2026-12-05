"""Custom metadata probing via codegen-authored extraction scripts."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from agentic.agents.base import BaseAgent
from agentic.data_probing.pipeline import run_metadata_probe_pipeline


class CustomDataProbingAgent(BaseAgent):
    """Codegen + subprocess metadata extraction for dataset pipeline intents."""

    @property
    def agent_name(self) -> str:
        return "custom_data_probing"

    def run(
        self,
        files: List[Dict[str, Any]],
        user_request: str = "",
        intent: str = "",
        n_samples: int = 3,
        summary_method: str = "default",
        provider: Optional[str] = None,
        model_override: Optional[str] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
        codegen_stream_callback: Optional[Callable[[str], None]] = None,
        on_status: Optional[Callable[..., None]] = None,
        file_section: str = "",
        max_codegen_loops: int = 4,
    ) -> Dict[str, Any]:
        del n_samples, summary_method

        def llm_fn(prompt: str) -> str:
            return self._call_llm(
                prompt,
                history=None,
                provider=provider,
                model_override=model_override,
                stream_callback=stream_callback,
            )

        return run_metadata_probe_pipeline(
            llm_fn=llm_fn,
            files=files,
            user_request=user_request,
            intent=intent,
            file_section=file_section,
            max_codegen_loops=max_codegen_loops,
            stream_callback=stream_callback,
            codegen_stream_callback=codegen_stream_callback,
            on_status=on_status,
            probe_only=True,
        )
