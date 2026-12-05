"""
Metadata Extraction Agent

Runs custom probing code on the input file and normalizes the result to
structured JSON for downstream pipeline stages.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base import BaseAgent
from agentic.prompts.sequence.metadata_extraction_agent_prompt import (
    METADATA_EXTRACTION_AGENT_PROMPT,
)
from execution.sandbox import get_data_dir
from execution.metadata_script_exec import run_metadata_python


class MetadataExtractionAgent(BaseAgent):
    @property
    def agent_name(self) -> str:
        return "metadata_extraction"

    def _first_data_file(self, files: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        for f in files or []:
            if not isinstance(f, dict):
                continue
            name = str(f.get("name", "")).strip()
            if not name:
                continue
            if f.get("on_disk") or "content" in f:
                return f
        return None

    def _resolve_input_path(self, f: Dict[str, Any]) -> Path:
        name = str(f.get("name", "unknown"))
        if f.get("on_disk"):
            path = Path(get_data_dir()) / os.path.basename(name)
            if path.is_file():
                return path
        content = f.get("content")
        suffix = Path(name).suffix
        tmp = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=suffix,
            delete=False,
        )
        tmp.write(str(content or ""))
        tmp.flush()
        tmp_path = Path(tmp.name)
        tmp.close()
        return tmp_path

    def _optional_metadata_response(
        self,
        *,
        file_name: str = "unknown",
        error: str = "",
    ) -> Dict[str, Any]:
        base = {
            "file_name": file_name,
            "dataset_description": "",
            "fields": [],
            "field_names": [],
            "num_rows": 0,
            "num_columns": 0,
        }
        payload = {
            "reasoning": "",
            "criteria": {},
            "metadata": base,
            "raw_metadata_execution": {},
            "probing": {
                "skipped": True,
                "error": error or "metadata_optional_skipped",
            },
        }
        return self._build_envelope(
            status="fallback",
            payload=payload,
            reasoning="",
            error=error or "metadata_optional_skipped",
            legacy_fields={**payload, **base},
        )

    def run(
        self,
        *,
        files: List[Dict[str, Any]],
        probing_code: str,
        probe_output: Optional[Dict[str, Any]] = None,
        user_request: str = "",
        provider: Optional[str] = None,
        model_override: Optional[str] = None,
        stream_callback=None,
    ) -> Dict[str, Any]:
        if (
            not probing_code
            or not probing_code.strip()
            or probing_code.strip() == "__FULL_FILE_IN_FENCES_BELOW__"
        ):
            return self._optional_metadata_response(
                error="missing_or_unresolved_probing_code_marker",
            )

        f = self._first_data_file(files)
        if not f:
            return self._optional_metadata_response(error="no_input_file")

        name = str(f.get("name", "unknown"))
        input_path = self._resolve_input_path(f)
        temp_copy = not f.get("on_disk")

        try:
            try:
                raw = run_metadata_python(probing_code, input_path)
            except Exception as e:
                return self._optional_metadata_response(
                    file_name=name,
                    error=str(e),
                )
        finally:
            if temp_copy:
                input_path.unlink(missing_ok=True)

        probe_ctx = json.dumps(probe_output or {}, indent=2, default=str)[:6000]
        prompt = METADATA_EXTRACTION_AGENT_PROMPT.format(
            user_request=user_request or "None",
            file_name=name,
            probing_code=(probing_code or "")[:12000],
            raw_metadata_json=json.dumps(raw, indent=2, default=str)[:12000],
            probe_context=probe_ctx,
        )

        raw_response = self._call_llm(
            prompt,
            provider=provider,
            model_override=model_override,
            stream_callback=stream_callback,
        )

        parsed: Dict[str, Any] = {}
        try:
            parsed = self._parse_llm_json(raw_response)
            if not isinstance(parsed, dict):
                raise json.JSONDecodeError("Expected object", raw_response, 0)
            self._emit_reasoning_stream(parsed, stream_callback)
        except Exception:
            parsed = {}

        reasoning = str(parsed.get("reasoning") or "").strip()
        criteria = parsed.get("criteria")
        if not isinstance(criteria, dict):
            criteria = {}
        meta = parsed.get("metadata")
        if not isinstance(meta, dict):
            meta = {}

        # Deterministic fallback/merge
        fields = meta.get("fields") if isinstance(meta.get("fields"), list) else raw.get("fields", [])
        field_names = meta.get("field_names") if isinstance(meta.get("field_names"), list) else raw.get("field_names", [])
        if not field_names and isinstance(fields, list):
            field_names = [x.get("column") for x in fields if isinstance(x, dict) and x.get("column")]

        norm_meta = {
            "file_name": meta.get("file_name") or raw.get("file_name") or name,
            "dataset_description": meta.get("dataset_description") or raw.get("dataset_description") or "",
            "fields": fields if isinstance(fields, list) else [],
            "field_names": field_names if isinstance(field_names, list) else [],
            "num_rows": int(meta.get("num_rows") if meta.get("num_rows") is not None else raw.get("num_rows", 0) or 0),
            "num_columns": int(meta.get("num_columns") if meta.get("num_columns") is not None else raw.get("num_columns", 0) or 0),
        }

        payload = {
            "reasoning": reasoning,
            "criteria": criteria,
            "metadata": norm_meta,
            "raw_metadata_execution": raw if isinstance(raw, dict) else {},
        }
        legacy = {
            **payload,
            "file_name": norm_meta["file_name"],
            "dataset_description": norm_meta["dataset_description"],
            "fields": norm_meta["fields"],
            "field_names": norm_meta["field_names"],
            "num_rows": norm_meta["num_rows"],
            "num_columns": norm_meta["num_columns"],
        }
        return self._build_envelope(
            status="ok",
            payload=payload,
            reasoning=reasoning,
            legacy_fields=legacy,
        )
