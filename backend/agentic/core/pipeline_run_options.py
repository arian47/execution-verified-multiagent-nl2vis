"""Pipeline run options and mutable cross-stage context."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from pipeline_runs.recorder import RunRecorder


@dataclass
class PipelineRunOptions:
    force_intent: Optional[str] = None
    stop_after: Optional[str] = None
    viz_fastpath_override: Optional[bool] = None
    start_from_stage: Optional[str] = None


@dataclass
class PipelineContext:
    """Mutable state shared across pipeline stages."""

    user_request: str
    files: List[Dict[str, Any]]
    provider: Optional[str]
    model_override: Optional[str]
    conversation_id: str
    history: List[Dict[str, Any]]
    user_id: Optional[str] = None
    path: str = "MANUAL"
    codegen_loop_limit: int = 3
    summarizer_n_samples: int = 3
    summarizer_summary_method: str = "default"
    run_options: PipelineRunOptions = field(default_factory=PipelineRunOptions)

    intent: Optional[str] = None
    file_gate: Dict[str, Any] = field(default_factory=dict)
    effective_request: str = ""
    user_goal_explicit: bool = False
    env_snapshot: Dict[str, Any] = field(default_factory=dict)
    env_summary: Dict[str, Any] = field(default_factory=dict)
    session_points: str = ""
    file_section: str = ""
    probe_output: Optional[Dict[str, Any]] = None
    data_summary: Optional[Dict[str, Any]] = None
    generated_goal: Optional[Dict[str, Any]] = None
    generated_goal_question: str = ""
    retriever_examples: List[Dict[str, Any]] = field(default_factory=list)
    use_viz_fastpath: bool = False
    plan: Dict[str, Any] = field(default_factory=dict)
    styling_instructions: str = ""
    coding_instructions: str = ""
    style: Dict[str, Any] = field(default_factory=dict)
    current_code: str = ""
    chat_result: Optional[Dict[str, Any]] = None

    code_artifacts: Dict[str, Any] = field(default_factory=dict)
    run_mode: str = "new_run"
    edit_target_stage: str = ""
    edit_instruction: str = ""
    edit_base_code: str = ""
    editor_code: str = ""
    editor_language: str = ""
    editor_artifact_stage: str = ""
    active_artifact_id: str = ""

    recorder: Optional[RunRecorder] = None
    last_complete_payload: Optional[Dict[str, Any]] = None
    completed_stages: List[str] = field(default_factory=list)
    send_update: Optional[Callable[[Dict[str, Any]], None]] = None
    make_stream_callback: Optional[Callable[..., Callable[[str], None]]] = None

    def stage_done(self, name: str) -> None:
        if name not in self.completed_stages:
            self.completed_stages.append(name)

    def is_stage_complete(self, name: str) -> bool:
        return name in self.completed_stages
