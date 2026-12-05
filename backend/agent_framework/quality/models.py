"""Shared types for the codegen quality harness."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

GateName = Literal["transport", "structural", "execution", "verifier"]


class GateResult(BaseModel):
    gate: GateName
    passed: bool
    failure_code: str = ""
    message: str = ""
    details: Dict[str, Any] = Field(default_factory=dict)


class QualityReport(BaseModel):
    shippable: bool = False
    language_profile: str = ""
    failure_codes: List[str] = Field(default_factory=list)
    gate_results: List[GateResult] = Field(default_factory=list)
    execution_outcome: str = ""
    stderr_excerpt: str = ""
    preview_artifact_count: int = 0
    attempts: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class HarnessResult(BaseModel):
    shippable: bool
    code: str = ""
    target_file: str = ""
    quality_report: QualityReport = Field(default_factory=QualityReport)
    last_error: str = ""
    usage_metadata: Dict[str, Any] = Field(default_factory=dict)
