"""
Data Summarizer Agent Module

The Data Summarizer Agent extracts structured metadata from uploaded dataset files
(CSV, TSV, etc.) using Pandas. It follows the original LIDA Summarizer implementation:

    - get_column_properties: Extracts per-column metadata (dtype, min/max/std,
      samples, cardinality, semantic_type placeholder)
    - enrich: Optional LLM-based enrichment that annotates columns with
      semantic types and descriptions (LIDA's two-stage summarization)
    - summarize: Orchestrates the summary construction with support for
      summary_method = "default" | "llm" | "columns"

The agent preserves compatibility with the framework's BaseAgent interface while
keeping its core logic faithful to the original LIDA Summarizer.

Class:
    DataSummarizerAgent: Main agent class for data summarization

Agent Name:
    "data_summarizer"
"""

import io
import json
import re
import warnings
import logging
import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional

from agentic.prompts.sequence.summarizer_agent_prompt import ENRICH_PROMPT
from common.text_coerce import coerce_llm_text
from .base import BaseAgent

logger = logging.getLogger(__name__)


class DataSummarizerAgent(BaseAgent):
    """
    Extracts structured metadata from uploaded dataset files.

    Core logic follows the original LIDA Summarizer:
        - get_column_properties() for per-column metadata extraction
        - enrich() for optional LLM-based annotation
        - summarize() for orchestrating the full summary pipeline

    Framework-specific additions:
        - _filter_data_files() for uploaded file handling
        - _parse_content() for string-to-DataFrame conversion
        - run() as the BaseAgent interface entry point
    """

    def __init__(self):
        super().__init__()
        self.summary = None

    @property
    def agent_name(self) -> str:
        return "data_summarizer"

    def check_type(
            self, 
            dtype: str, 
            value
        ):
        """Cast value to right type to ensure it is JSON serializable."""
        if "float" in str(dtype):
            return float(value)
        elif "int" in str(dtype):
            return int(value)
        else:
            return value

    def get_column_properties(
            self, 
            df: pd.DataFrame, 
            n_samples: int=3
            ) -> list[dict]:
        """Get properties of each column in a pandas DataFrame."""

        properties_list = []

        for column in df.columns:
            dtype = df[column].dtype
            properties = {}

            if dtype in [int, float, complex]:
                properties["dtype"] = "number"
                properties["std"] = self.check_type(dtype, df[column].std())
                properties["min"] = self.check_type(dtype, df[column].min())
                properties["max"] = self.check_type(dtype, df[column].max())

            elif dtype == bool:
                properties["dtype"] = "boolean"

            elif dtype == object:

                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        pd.to_datetime(df[column], errors="raise")
                        properties["dtype"] = "date"

                except ValueError:

                    if df[column].nunique() / len(df[column]) < 0.5:
                        properties["dtype"] = "category"

                    else:
                        properties["dtype"] = "string"

            elif pd.api.types.is_categorical_dtype(df[column]):
                properties["dtype"] = "category"

            elif pd.api.types.is_datetime64_any_dtype(df[column]):
                properties["dtype"] = "date"

            else:
                properties["dtype"] = str(dtype)


            if properties["dtype"] == "date":

                try:
                    properties["min"] = self._make_serializable(df[column].min())
                    properties["max"] = self._make_serializable(df[column].max())

                except TypeError:
                    cast_date_col = pd.to_datetime(df[column], errors="coerce")
                    properties["min"] = self._make_serializable(cast_date_col.min())
                    properties["max"] = self._make_serializable(cast_date_col.max())

            nunique = df[column].nunique()
            if "samples" not in properties:
                non_null_values = df[column][df[column].notnull()].unique()
                n_samples_actual = min(n_samples, len(non_null_values))
                samples = pd.Series(non_null_values).sample(
                    n_samples_actual, random_state=42
                ).tolist()
                properties["samples"] = [self._make_serializable(s) for s in samples]

            properties["num_unique_values"] = nunique
            properties["semantic_type"] = ""
            properties["description"] = ""
            properties_list.append({"column": column, "properties": properties})

        return properties_list

    def enrich(
        self,
        base_summary: dict,
        provider: str=None,
        model_override: str=None,
        stream_callback=None,
    ) -> dict:
        """
        Enrich the data summary with LLM-generated annotations.

        Merges the returned field annotations (field_description, semantic_type)
        back into the base_summary fields by matching on field_name/column name.
        Falls back to base_summary if JSON parsing fails.
        """
        logger.info("Enriching the data summary with descriptions")

        base_json = json.dumps(base_summary, indent=2, default=str)
        prompt = ENRICH_PROMPT.format(base_summary=base_json)

        response = self._call_llm(
            prompt,
            provider=provider,
            model_override=model_override,
            stream_callback=stream_callback,
        )

        try:
            parsed = self._parse_llm_json(response)
            if not isinstance(parsed, dict):
                raise json.JSONDecodeError("Expected JSON object", response, 0)
            self._emit_reasoning_stream(parsed, stream_callback)

            # Build a lookup from the enriched fields by field_name
            enriched_fields = {
                f.get("field_name"): f
                for f in parsed.get("fields", [])
            }

            # Merge annotations back into base_summary fields
            enriched_summary = dict(base_summary)
            enriched_summary["dataset_name"] = parsed.get(
                "dataset_name", 
                base_summary.get("name", "")
            )
            enriched_summary["dataset_description"] = parsed.get("dataset_description", "")

            for field_entry in enriched_summary.get("fields", []):
                col_name = field_entry.get("column")
                match = enriched_fields.get(col_name, {})
                if match:
                    field_entry["properties"]["semantic_type"] = match.get("semantic_type", "")
                    field_entry["properties"]["description"] = match.get("field_description", "")

            return enriched_summary

        except json.JSONDecodeError:
            error_msg = (
                f"The model did not return a valid JSON object while attempting "
                f"to generate an enriched data summary. Consider using a default "
                f"summary or a larger model with higher max token length. | {response}"
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

    def run(
        self,
        files: List[Dict[str, Any]],
        n_samples: int=3,
        summary_method: str="default",
        provider: str=None,
        model_override: str=None,
        stream_callback=None,
    ) -> Dict[str, Any]:
        """
        Extract structured metadata from uploaded data files.

        Args:
            files: List of uploaded file dicts with 'name' and 'content' keys
            n_samples: Number of sample values to include per column
            summary_method: "default" (no LLM), "llm" (LLM enrichment),
                            or "columns" (column names only)
            provider: Optional LLM provider override (used when summary_method="llm")
            model_override: Optional model name override
            stream_callback: Optional callback for progress updates

        Returns:
            Structured summary dict with fields, field_names, etc.
            Returns empty summary if no data files are found.
        """
        data_files = self._filter_data_files(files)

        if not data_files:
            logger.warning("No data files found in uploaded files")
            return self._empty_summary()

        logger.info("Only processing the first data file: %s", data_files[0].get("name", "unknown"))
        file_info = data_files[0]
        file_name, file_content = self._load_file_content(file_info)

        try:
            df = self._parse_content(file_name, file_content)
            data_properties = self.get_column_properties(df, n_samples)

            # base_summary = {
            #     "name": file_name,
            #     "file_name": file_name,
            #     "dataset_description": "",
            #     "fields": data_properties,
            # }

            base_summary = {
                "file_name": file_name,
                "dataset_description": "",
                "fields": data_properties,
            }

            data_summary = base_summary

            if summary_method == "llm":
                data_summary = self.enrich(
                    base_summary,
                    provider=provider,
                    model_override=model_override,
                    stream_callback=stream_callback,
                )
            elif summary_method == "columns":
                data_summary = {
                    "name": file_name,
                    "file_name": file_name,
                    "dataset_description": "",
                }

            data_summary["field_names"] = df.columns.tolist()
            data_summary["file_name"] = file_name
            data_summary["num_rows"] = len(df)
            data_summary["num_columns"] = len(df.columns)

            if stream_callback:
                stream_callback(
                    f"Extracted metadata: {len(df.columns)} columns, {len(df)} rows"
                    )

            self.summary = data_summary
            return data_summary

        except Exception as e:
            logger.error("Failed to summarize data file %s: %s", file_name, e)
            return self._empty_summary(file_name)

    # ─── Framework-specific helpers ─────────────────────────────────────

    def _filter_data_files(self, files: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter files to only include named uploads with content or an on-disk path."""
        from agentic.data_probing.context import filter_data_files

        return filter_data_files(files)

    def _load_file_content(self, file_info: Dict[str, Any]) -> tuple[str, str]:
        """Return (file_name, content) from inline payload or uploads directory."""
        from agentic.data_probing.context import load_file_content

        return load_file_content(file_info)

    def _parse_content(self, file_name: str, content: str) -> pd.DataFrame:
        """Parse file content by shape: JSON object/array, else delimited text."""
        stripped = (content or "").lstrip()
        if stripped.startswith("{") or stripped.startswith("["):
            df = pd.read_json(io.StringIO(content), orient="records")
        else:
            first = stripped.splitlines()[0] if stripped else ""
            sep = "\t" if first.count("\t") > first.count(",") else ","
            df = pd.read_csv(io.StringIO(content), sep=sep)

        # Clean column names: replace special chars with underscores
        df.columns = [re.sub(r"[^0-9a-zA-Z_]", "_", col) for col in df.columns]

        # Sample down large datasets to keep metadata extraction fast
        if len(df) > 5000:
            logger.info("Dataset has %d rows, sampling down to 5000", len(df))
            df = df.sample(5000, random_state=42)

        return df

    @staticmethod
    def _make_serializable(value):
        """Convert numpy/pandas types to Python native types for JSON."""
        if isinstance(value, np.integer):
            return int(value)
        elif isinstance(value, np.floating):
            return float(value)
        elif isinstance(value, np.bool_):
            return bool(value)
        elif isinstance(value, pd.Timestamp):
            return str(value)
        return value

    @staticmethod
    def _empty_summary(file_name: str="unknown") -> Dict[str, Any]:
        """Return an empty summary structure."""
        return {
            "name": file_name,
            "file_name": file_name,
            "dataset_description": "",
            "fields": [],
            "field_names": [],
            "num_rows": 0,
            "num_columns": 0,
        }